# Mark written dwords in a bitmask, not a full shadow copy
Status: draft

## Context
ADR 0003 publishes exactly the dwords a compute dispatch wrote by marking them
in the range's staged shadow: a full copy of the range buffer, captured at
staging, that stores also write (value xor key) and the word merge compares
against. That fixed the clobber crashes, but every written range now holds a
second copy of itself:
- GTA VI in-game: the 60 largest compute ranges hold 4.15 GB and their shadows
  another 4.15 GB (`DELTA_GPU_MEMSTAT`, gta152). Shadows live in the mirror pool
  (`Pool::kMirror`, VRAM first).
- On a 12 GB card with ~2.6 GB taken by other apps and a 10 GB watchdog the
  renderer gets ~5.5 GB. The shadows push textures and render targets into
  system memory (tex 18 MB VRAM / 1.5 GB system), and the scene runs at 0.1 fps
  with the GPU busy reading across PCIe.
- Capturing a shadow also copies the whole range at every staging.

## Decision
Replace the shadow copy with one bit per dword of the range buffer.
- The mask buffer is `ceil(dwords / 32) * 4` bytes, bound where the shadow was
  (`kCsShadowBindingBase + binding`). A store, sub-dword store or atomic that
  wrote sets its dword's bit with an atomic OR. A compare-swap sets it only
  when it matched (as today).
- Staging clears the mask (a fill) instead of copying the range.
- A write-back publishes the dwords whose bit is set, copied from the range
  buffer to guest memory or the mirror, then clears the mask. No value compare.
- Writes that do not mark (FLAT/runtime-address stores into a range buffer,
  RT-bridge writes, fills and copies) keep today's behaviour: a range that
  receives one is published whole, as ranges without a shadow are now. The
  FLAT arena and buffer views (`view.shadow`) keep their value merge; they are
  small.
- The mirror's publish against the staged shadow (`MirrorWriteBack` with a
  `MirrorShadow`) takes the mask instead.
- Behind `DELTA_GPU_CS_WRITE_BITS` (default off) until the acceptance below
  holds; then it replaces the shadow path.

## Alternatives
- Free shadows after each write-back: the next write-back of a range that was
  not re-staged has nothing to merge against and publishes the whole range,
  the clobber ADR 0003 fixed.
- Shadows in system memory: marks become PCIe writes and every merge a PCIe
  read of the whole range; GTA VI writes back 5-10 GB per frame.
- Keep ADR 0003 and raise the VRAM limit: the user's watchdog and other apps
  fix the limit.

## Consequences
- Better: ~1/32 of the shadow memory (GTA VI: ~4 GB -> ~130 MB), no shadow copy
  at staging, publish reads one buffer instead of two.
- Worse: one atomic OR per marked store instead of a plain store; unmarked
  writers publish their range whole (same as a range without a shadow today).
- Commits us to: every store path through a resource binding sets the bit
  (the ADR 0003 commitment, cheaper form).

## Acceptance
- `GcnExecMem.WriteBackPublishesExactlyTheStoredDwords` passes with the option
  on, and the compute exec suites match the option off.
- GTA VI in-game with the option on: mirror-pool VRAM drops by the shadow
  total, textures and render targets fit in VRAM at a headroom that stays
  under the watchdog, fps rises, no Xid and no clobber crash in 3 runs.
- Dead Cells PS5 and Isaac PS5: no visual change and fps within 5%.
