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
Track writes, not values, by marking them in the staged shadow the word merge
already compares against.
- Every store a compute shader makes through a resource binding (buffer and
  typed stores, d16/sub-dword stores, buffer and image atomics, image stores to
  staged images) also writes the dword's shadow word: the stored value xor a
  nonzero key derived from the dword index. A compare-swap marks only when it
  matched. The merge ("publish where result != shadow") then publishes every
  marked dword, a same-value write included, and no unmarked dword it did not
  change.
- The shadow is bound at `kCsShadowBindingBase + binding` with the same
  offset and range as the data binding (the shadow is a copy of the range
  buffer from offset 0), so stores need no extra push constants. A binding
  without a usable shadow (imported, truth view, mirror, bypass, zero fill)
  gets a 256-byte sink; the shader skips indices past the shadow's length.
- With marks the shadow is captured over the whole range buffer at staging,
  not only the staged prefix, so partially staged ranges (and subset
  stagings, which keep the range's tail) merge instead of publishing whole.
  Truth ranges keep their old capture.
- Keyed, not inverted: a later unmarked write to the same dword (FLAT through
  the guest table writes the range buffer directly) of the complement must
  still differ from the mark. A collision needs that write to equal value xor
  key exactly.
- Behind `DELTA_GPU_CS_WRITE_MASK` (default off) until the acceptance below
  passes, then default on.

Out of scope for now (still value-diffed or unmerged): FLAT/runtime-address
stores, storage-image (`runtime_image`) writes, truth ranges, ranges written
by copies, fills or the RT bridge. Tiled (retile) write-backs of texels under
4 bytes tile the marks bytewise: a key byte of 0 (1 in 256) loses a
same-value texel, and a marked dword can republish its tiled neighbours.

## Alternatives
- Merge against a snapshot (today): cannot see same-value writes; caused hangs.
- Eager write-back right after each dispatch: correct for ordering but
  publishes the whole staged buffer, so a file read between stage and dispatch
  is still overwritten; also multiplies traffic.
- Track CPU writes and skip them (`kCsTrack`): unarmed pages (AMM window) never
  report; a CPU write between record and execution is missed.
- Coarser masks (64 KiB pages): a partial page write republishes the rest of
  the page; the clobbered objects are smaller than a page.
- A separate bit-per-dword mask buffer with an atomic OR per store and a
  scatter publish kernel (the first draft of this ADR): no collisions, but
  needs a mask base per binding (push constants are full), new hazards and a
  new publish path. Marking the shadow reuses the existing merge.

## Consequences
- Better: a GPU store always lands, an untouched word never moves. Late
  write-backs stop clobbering streamed data; zero-writes are kept.
- Worse: one more store (and a length check) per store in written bindings;
  full-range shadow copies at staging (VRAM and copy bandwidth); a 2^-32-ish
  chance per dword that an unmarked FLAT write collides with a mark.
- Commits us to: every new store path through a resource binding calls
  `CsMarkWritten`.

## Acceptance
- Oracle first: `GcnExecMem.WriteBackPublishesExactlyTheStoredDwords` (a
  dispatch stores its staged value back and runs a missed and a same-value
  compare-swap; CPU writes the tracking missed land before the write-back)
  passes with the option on, and the compute exec suites pass unchanged.
- GTA VI, 5 runs of 1300 s with the option on: no `gpu-writeback-full`/`-span`
  entry in any crash's `[wrote]` lines, no Xid, crash rate below 1/5.
- `[cswb] unmerged write-back` lines (whole-range publishes) stay below 5
  per GTA VI run, against 6-64 before.
- Dead Cells PS5 and Isaac PS5: no visual change (frame-capture hash at a fixed
  frame, see frame-capture-ab-determinism) and fps within 5%.
