# Publish exactly the dwords a compute dispatch wrote
Status: draft

## Context
A compute range (`CsRange`) stages guest memory into a GPU buffer; dispatches
write the buffer; a write-back later copies it to guest memory. Today the
write-back either copies the whole range, or merges against a staged shadow
(`CaptureStageShadow`, word-merge shader) and publishes words that differ from
the shadow.

Both are wrong in a way a PS5 title crashes on (GTA VI, ~50% of runs after the
loading screens, crash reports in 1e623d7a/b37df54e):
- Write-backs run late (seconds to minutes after the dispatch). By then the
  title may have loaded new data into the same memory with a file read. A
  whole-range write-back puts the old GPU copy over it.
- The shadow often covers only the staged prefix (`stage_bytes`, e.g. 0x100 of
  0x8be8): `shadow_bytes < staged_bytes`, so the write-back is unmerged.
- Truth ranges (image/linear views) have no shadow at all.

Three attempts to patch this by changing which words a write-back publishes
(drop CPU-overlapped spans, keep guest words that moved, full-buffer shadows)
each produced a recovered GPU hang (Xid 8/109): when a dispatch writes a value
equal to the snapshot (a counter reset to 0), "unchanged" heuristics drop a
real GPU write and a later shader spins on the stale value. A diff against a
snapshot cannot tell "not written" from "written with the same value".

## Decision
Track writes, not values.
- Every compute range that a dispatch writes gets a write mask: one bit per
  dword of the range, in a device buffer next to `e.buf`
  (`CsRange::written_mask`, `ceil(bytes / 4 / 8)` bytes, cleared with
  `FillBuffer` when the range is (re)staged and after each publish).
- The RDNA/GCN compute translators emit, for every store to a buffer binding
  (MUBUF/MTBUF/FLAT/global stores, buffer atomics, LDS-to-buffer is not a
  store), an `OpAtomicOr` of the dword's bit into the binding's mask, right
  after the store and under the same EXEC predicate (`CsStoreInBounds`,
  10882da7). Image stores to staged images do the same on their linear byte
  offset. The mask binding is an extra storage buffer per written resource;
  bindings without writes get none.
- Write-back (`GpuWriteBack`, `GpuWriteBackSpan`) records a scatter copy:
  a small compute kernel reads the mask and copies only marked dwords from
  `e.buf` to the guest destination (import or mirror). The word-merge shader
  and the shadow path go away for masked ranges. Ranges whose writes cannot be
  masked (unsupported store forms, ranges written by copies/fills) keep the
  whole-range publish and are counted (`[cswb] unmasked=`).
- Behind `DELTA_GPU_CS_WRITE_MASK` (default off) until the acceptance below
  passes, then default on.

Review (DeepSeek, spar11) tightened the decision:
- Coverage per store path, each inside its own gate: `CsSsboStore` inside the
  `CsStoreInBounds` body; runtime-address/physical stores (`CsGuestStore`,
  `EmitGuestGlobal`, `CsGuestStoreMasked`, linear image stores) inside their
  `allowed`/`valid` blocks, keyed by the guest window's range base; staged
  image stores and image atomics in the linear staging index. Storage-image
  (`runtime_image`) writes, truth views and mirror/bypass bindings are out of
  scope first: their ranges stay unmasked and counted.
- Retry loops (CAS, `EmitLockedRmw64`) set the bit only on the success path.
- One mask base push constant per binding; every binding of a written-capable
  shader keeps a mask slot (unwritten ones bound to a scratch buffer) so the
  set layout depends on the shader, not the dispatch.
- The OR is wave-coalesced (ballot per mask word, one atomic per word per
  wave) with relaxed, device-local semantics.
- Clearing: only the published span's bits after `GpuWriteBackSpan`; the
  `e.published` early return tests the mask; staging clears at every stage
  point (`RefreshGuestWindow`, RT/image staging, buffer reallocation) but
  never on a shadow capture; folds and truth retiles move bits with the data.
  The mask buffer joins batch hazard tracking like the data buffer.
- The scatter ANDs out `cpu_writes`/`fill_kept` spans and writes un-owned
  mirror blocks straight to the import (the `kByOwner` split), so no stale
  mirror word is republished.

## Alternatives
- Merge against a snapshot (today): cannot see same-value writes; caused hangs.
- Eager write-back right after each dispatch: correct for ordering but
  publishes the whole staged buffer, so a file read between stage and dispatch
  is still overwritten; also multiplies traffic.
- Track CPU writes and skip them (`kCsTrack`): unarmed pages (AMM window) never
  report; a CPU write between record and execution is missed.
- Coarser masks (64 KiB pages): a partial page write republishes the rest of
  the page; the clobbered objects are smaller than a page.

## Consequences
- Better: a GPU write always lands, an untouched word never moves. Late
  write-backs stop clobbering streamed data; zero-writes are kept.
- Worse: a wave-coalesced atomic per store in written bindings (store-bound
  kernels may still lose 2x); mask buffers (1/32 of written range bytes); a
  scatter kernel per write-back instead of a copy; a mask slot per binding.
  Must be measured.
- Commits us to: every new store path in the translators also writes the mask,
  or the range falls back to unmasked publish.

## Acceptance
- CPU oracle first: `tools/gcn_interp.py` replays a captured dispatch and the
  mask it predicts matches the GPU mask bit for bit on three captured GTA VI
  dispatches (including one that writes zeros) before any default-on run.
- GTA VI, 5 runs of 1300 s with the option on: no `gpu-writeback-full`/`-span`
  entry in any crash's `[wrote]` lines, no Xid, crash rate below 1/5.
- Dead Cells PS5 and Isaac PS5: no visual change (frame-capture hash at a fixed
  frame, see frame-capture-ab-determinism) and fps within 5%.
- `[cswb] unmasked=` reported per frame; below 5% of write-back bytes in GTA VI.
