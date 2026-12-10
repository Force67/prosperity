# One GPU copy per guest byte
Status: draft

## Context
Compute keeps guest buffer memory in up to three places at once: the mirror
(sparse VRAM, one copy per guest byte, block ownership), compute ranges
(`CsRange`, a private staged copy per bound range, each with its own dirty
state, shadow and write-back), and the per-dispatch guest-pointer table
(windows onto those ranges, built from addresses the CPU replay resolved).
Every GTA VI bug of the last week is a disagreement between these copies:
- write-backs of a stale range copy over newer file data (ADR 0003, shadows,
  write marks);
- truth ranges and RT bridges with no shadow, published whole;
- pointers only the GPU resolves (a descriptor picked from a table at a
  GPU-written index) fall outside every window and read 0: the culling
  kernel's object count reads 0, every scene draw gets 0 vertices, the
  G-buffer stays empty (capture f3052);
- mapping the missed chunks as more ranges made staging 8x slower (reverted
  741aa69a); 7f28d42b reads misses from guest memory, which can be older than
  a range copy that has not been written back.
Other PS5 emulators keep a single GPU copy and translate any address on the
GPU (KytyPS5: merged non-overlapping buffers plus a page table of the whole
guest space and a fault buffer; AnyPS5: guest memory imported in place, small
shadows only for written spans).

## Decision
The mirror becomes the only GPU copy of guest buffer memory for compute.
- Residency is the direct page table: a block whose entry is redirected to
  `mirror_address + MirrorOffset(block)` holds the newest bytes in the mirror
  (`DirectRedirect`, the block size is the mirror block, 64 KiB). No second
  residency structure.
- Guest pointers (FLAT, runtime-address and GPU-resolved V#s) read through
  the direct page table (7f28d42b already falls back to it on a window miss).
  A miss is recorded in the existing direct miss ring and filled before the
  next submission (`Fill` -> `MirrorCacheBlock`); the shader never waits for
  it: that read returns the guest-memory or zero value once. Stores to a
  non-resident block stay dropped, as today.
- A block is redirected only while the write tracker is armed on it; if
  `Arm` fails it stays unredirected (reads go to guest memory every time).
  CPU writes (`MirrorNoteGuestWrites`) and remaps (`CsGuestRemapped`) restore
  the entry and drop the block's clean state.
- Buffer bindings bind the mirror at `MirrorOffset(base)` whenever the range
  is in a mirror window; a refused commit binds the host import in place
  (`MirrorImport`) instead of building a `CsRange` copy.
- CPU visibility is the mirror's ownership protocol (owned blocks fault and
  copy out; fences publish). Blocks shared with CPU heap data keep the shadow
  merge; whole-block buffers no longer need shadows or write marks.
- Images keep linear `CsRange` staging; owned blocks already read from the
  mirror. Mirror-sourced image staging waits for measurements.
- Labels, GDS copies and pending-write waits (`NotePendingGuestWrite`,
  `WaitPendingGuestWrites`) stay as they are.
- Behind `DELTA_GPU_ONE_COPY` (default off) until the acceptance below holds.

Phases, each committed and run on its own:
1. Invalidation holes (Arm-failure, CPU write, remap) fixed; read-only
   mappings cacheable in `Fill`; under the option, guest-pointer reads skip the
   window table and use the direct table only.
2. Every eligible buffer binding through the mirror; refused commits bind the
   import; `CsRange` buffer copies off under the option.
3. Delete the window table, buffer `CsRange` copies, and whole-block buffer
   shadows and marks.

No GPU code may wait on host-written memory: a miss resolves on the host
after the batch, never by a shader loop.

## Alternatives
- Keep ranges, map more of them (f902dad8): reverted, 8x staging cost.
- Direct page table for misses only (7f28d42b): cheap, but reads guest memory
  that can be older than an unwritten range copy; keeps three copies.
- KytyPS5-style merged buffer cache: same goal, but the mirror already is a
  per-byte VRAM home with ownership and fault handling; building a second
  cache duplicates it.
- AnyPS5-style host import everywhere: NVIDIA reads host imports slowly; kept
  only as the VRAM-refused fallback.

## Consequences
- Better: no stale copy to publish (the class behind every clobber crash);
  GPU-only pointers just work; no per-dispatch staging of buffer ranges; less
  code once phase 4 lands.
- Worse: mirror VRAM residency becomes the limit (GTA VI already ran the
  mirror out of VRAM; the import fallback must hold up); the first touch of a
  block costs a miss round-trip (one dispatch reads guest memory); CPU access
  to GPU-written blocks costs a fault and a block copy-out.
- Commits us to: every new GPU memory path goes through mirror offsets.
- Found on the way: a remap leaves clean mirror blocks clean, so the GPU can
  read the old mapping's bytes today (fixed in phase 1).

## Acceptance
- Phase 1: GTA VI culling args nonzero in a capture (the G-buffer draws get
  vertices), no Xid in 3 runs of 1300 s; tests where the host stalls before
  filling a block, and where a commit is refused, still complete.
- Phase 2: GTA VI scene renders in the G-buffer; Dead Cells, Isaac, Astro
  Bot and Minecraft PS5: visual parity and fps within 5%.
- Phase 3: the removed paths' options are gone; `gcn_exec_mem_test` and the
  RDNA suites pass.

Review: DeepSeek (residency is the direct table, invalidation holes, no
host-wait loops, shadows stay for shared blocks), pi (phase sizes, every
reason a buffer skips the mirror today, dispatch.cc:874-919, mirror.cc:135).
