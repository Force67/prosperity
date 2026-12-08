# GCN (GFX7 / Liverpool) shader backend

Translates PS4 guest shaders straight to SPIR-V and runs them as Vulkan
pipelines. This is the only shader execution path (no interpreter, no GLSL
intermediate).

## Layout

| File | Role |
| --- | --- |
| `gcn_decode.{h,cpp}` | Instruction decoder: bytecode -> `Program` (flat `Inst` list). Footer-aware length recovery (`OrbShdr`), plus `CachedProgram()`, a hash-validated per-address cache so per-draw analysis never re-decodes. |
| `gcn_disasm.{h,cpp}` | Full GFX7 disassembler (mnemonic tables for every encoding + operand rendering). Debug surface only. |
| `gcn_audit.{h,cpp}` | Shader translation audit: per-instruction fates (translated / unsupported / silently-dropped / dead), run-wide ranked report (`DELTA_GPU_SHAUDIT`), per-shader dump files (`DELTA_GPU_SHDUMP`). |
| `gcn_resource.{h,cpp}` | Descriptor ("sharp") decode: V#/T#/S#, and per-draw tracking of the resources a decoded shader references (`TrackTextures` / `TrackVertexBuffers`). Consumes a `Program`. |
| `gcn_detile.{h,cpp}` | 32bpp texture de-tiling (AddrLib-faithful micro/macro swizzle, mips, arrays). |
| `gcn_translate.{h,cpp}` | Public recompiler facade: `Recompile` (VS+PS) / `RecompileCompute` (CS) + the binding-plan structs the renderer consumes. |
| `spirv/spv_emit.{h,cpp}` | Minimal SPIR-V module builder (types/constants de-duped via packed-integer cache). |
| `spirv/spv_opt.{h,cc}` | The SPIR-V optimizer: promotes the register file to SSA, folds, value-numbers, drops dead code; plus a structural module check. |
| `spirv/spv_post.{h,cpp}` | Finalize: check + optimize with an on-disk cache and a worker pool. |
| `spirv/translator.h` | Internal shared translator context (`Translator`, `StageContext`) + emitter declarations. |
| `spirv/translate_alu.cc` | Scalar + vector ALU (SOP1/SOP2/SOPC/SOPK, VOP1/VOP2/VOP3, full VOPC predicate set incl. `cmpx` -> EXEC). |
| `spirv/translate_f64.{h,cc}` | 64-bit float VALU ops (host `Float64` or exact 32-bit integer emulation), 64-bit operand decoding, and the `v_div_scale/fmas/fixup` family. |
| `spirv/translate_mem.cc` | Memory ops: graphics cbuffers (SMRD) + MIMG (sample/load/gather/resinfo); compute SSBO model (SMRD/MUBUF/MTBUF/MIMG), LDS (DS). |
| `spirv/gcn_spirv.{h,cpp}` | Per-instruction dispatch, control-flow lowering (structured, with a while/switch fallback), stage drivers (VS/PS/CS), RECTLIST geometry expansion, entry points. |

## Execution model

One wave lane == one SPIR-V invocation. The register file is modelled as
Private-storage `uint` arrays (`sgpr[128]`, `vgpr[256]`); EXEC is a single
"this lane active" bit, VCC (`sgpr[106]`) a 0/1 scalar. The optimizer's SSA
promotion (`spv_opt`) takes it all out of memory. Branchy shaders are lowered
to structured control flow (if/else merging at the immediate post-dominator,
natural loops with break/continue; lock-step shaders vote each branch across
the group). A CFG that does not fit falls back to a `while/switch` state
machine over basic blocks, which drivers compile several times slower.
Single-basic-block shaders emit straight-line.

Compute models guest memory as one storage buffer per descriptor (the buffer
aliases `[base, base+size)`), the 16 `COMPUTE_USER_DATA` dwords as push
constants, and LDS as a `Workgroup` array sized from `RSRC2.LDS_SIZE`
(128-dword granules); FLAT and runtime addresses go through a guest address
map. An op the model cannot express declines the recompile, and the dispatch
is skipped loudly rather than corrupting memory.

## Coverage and known gaps

Every GFX7 opcode, and every Neo addition, translates in each stage where
the hardware runs it: `gcn_isa_coverage_test` assembles each named opcode
(1194 base, 1438 Neo) for VS, PS and CS as applicable and requires the
recompile to accept it with the instruction emitted and every generated
module valid under `spirv-val` (0 failing stage cases). Image ops are swept
against 2D, 3D, 1D, cube, uint and 3D-uint textures; operand forms are swept
too: `LDS_DIRECT` (base and Neo) and Neo SDWA/DPP on every VOP1/VOP2/VOPC
opcode that allows them (188 base / 2475 Neo variants).
Numeric GPU execution tests against CPU models of the ISA pseudo-code live in
`tests/gcn_exec_{valu,scalar,mem,mimg,img3d,flat_gfx,flat_cs,sdwa_dpp}_test.cc`. Declines warn once
via `[gcnspv] UNSUPPORTED`; approximations are recorded in the audit
(`DELTA_GPU_SHAUDIT`).

How the less obvious families are handled:

- Memory in graphics stages: MUBUF/MTBUF loads read raw storage-buffer
  bindings (one per distinct V#, up to the device's dynamic storage buffers,
  at most 16, one fewer when the draw runs FLAT); stores and atomics write a
  staged copy of the guest bytes that the renderer publishes after the draw,
  changed dwords only. A pixel quad's helper lanes skip every side effect.
  Bytes past `kRawBufWindow` of a written binding are not writable.
- FLAT runs in every stage. Compute resolves the 64-bit address through the
  dispatch's guest address map (the CS mirror ranges). A vertex, geometry or
  pixel shader uses the draw's map, bound at the last raw-buffer binding: the
  renderer stages windows of guest memory into one device-addressable buffer
  (the 64 KiB chunks at and after each pointer in the VS/PS user data, the
  chunks around addresses earlier draws missed, and the bytes of the draw's
  read-only buffers when FLAT writes), points the map at the draw's written
  buffer views for their bytes, and publishes the changed dwords afterwards.
  So buffer and FLAT accesses of one draw see each other's writes. An
  address in no window reads 0 and drops stores, as unmapped memory does,
  and is reported: later draws get a window there (so the first draw to
  touch such memory misses). The map needs `bufferDeviceAddress`; without it
  a FLAT draw declines.
- Atomics: buffer and FLAT atomics (32- and 64-bit) in every stage, image
  atomics (32-bit) in CS and PS. Without Int64 atomics the 64-bit forms run under
  lock words (GDS in compute; words past the staged bytes, or beside the
  FLAT windows, in graphics). 64-bit image atomics decline: no GFX7 image
  format holds one.
- MTBUF and `buffer_*_format_*` convert every data/number format both ways.
- MIMG samples, gathers and loads in every stage, compute included
  (implicit-LOD forms derive their LOD from the lane's quad).
- 64-bit floats (`translate_f64.cc`): the VOP1/VOP3 f64 ops run on host
  `Float64` when the device has `shaderFloat64` (`HostFloat64()`), and on an
  exact software implementation over 32-bit integers otherwise (one fused
  multiply-add with a single rounding underlies add/mul/fma; ldexp, the
  conversions, rounding, frexp, min/max, class and the output modifiers are
  bit operations on both paths). `v_rcp/rsq/sqrt_f64` approximate on the
  hardware; here they are within an ulp or two (the emulated reciprocal is
  correctly rounded, which the LLVM division sequence relies on). The 64-bit
  compares (VOPC f64/i64/u64, `v_cmp_class_f64`, and their VOP3 forms) read
  the register pair. 64-bit operands give constants their 64-bit meaning: a
  float inline constant is the double, an integer one is sign-extended, and
  a literal is the high dword of a double (sign/zero-extended for i64/u64);
  VOP3 neg/abs act on bit 63.
- `v_div_scale`/`v_div_fmas`/`v_div_fixup` (f32, f64, Neo f16) follow the
  ISA pseudocode with three corrections that the LLVM division sequence
  needs to come out correctly rounded: `v_div_fmas` scales by 2^±64 (f64:
  2^±128) chosen by the magnitude of S2 (hardware-observed); for a huge
  denominator with a denormal quotient `v_div_scale` scales the denominator
  down, not up; `v_div_fixup` returns ±inf for the NaN of an overflowed
  quotient and ±0 (not the smallest denormal) on underflow. The f32 sequence
  passes through f32 denormals that LLVM enables with `s_setreg`; that mode
  switch is not modelled, so such quotients follow the host's f32 denormal
  behaviour.
- The `_clamp` and `_legacy` transcendentals and `v_min/max_legacy_f32`
  follow the ISA exactly, including the DX9 NaN rule and
  `ClampInfToFltMax` / `ConvertInfToZero` touching only infinities.
- Output modifiers (OMOD) on integer results and on VOPC lane masks are
  ignored, which is what the hardware does.
- `s_getreg`/`s_setreg` model the hardware registers a shader can read;
  only MODE and TRAPSTS are writable outside a trap handler.
- `SPI_PS_INPUT_ENA` seeds the PS input VGPRs (barycentrics, frag coord,
  face) the guest enabled.

Still declined or approximated:

- DS in a graphics stage: LDS is `Private` storage, one array per
  invocation (SPIR-V allows `Workgroup` only in compute/task/mesh). Exact
  for per-lane addressing, which is what the Orbis compiler emits (spills
  addressed by `v_mbcnt`); recorded as `ds.private` where the translator
  cannot prove it. DS atomics (no atomics on `Private`), cross-lane LDS, GDS,
  GWS and ordered count decline in graphics (`ds.graphics`).
  `gcn_isa_coverage_test` sweeps DS in compute only.
- `LDS_DIRECT` in a pixel shader declines (`lds_direct.ps`): there the LDS
  holds the SPI's interpolation parameters, whose layout is not modelled. In
  compute it reads the group's LDS at M0; in a VS (no LDS) it reads 0.
- Neo modifier forms the hardware ignores are ignored rather than declined
  (neg/abs on integer operands, OMOD on integer results and compares, clamp
  on the ops LLVM's gfx9 tables give no clamp: perm, xad, lshl_add,
  add_lshl, add3, lshl_or, and_or, or3). `v_swap_b32` with modifiers, and
  op_sel on the f16 conversions, still decline.
- Graphics FLAT reaches only its windows (see above); the first draw to
  touch memory outside them misses. A FLAT address inside a read-only buffer
  binding whose offset breaks the device's storage-offset alignment keeps
  its own staged copy, so a buffer load there does not see the draw's FLAT
  stores.
- 64-bit DS RMW without a lock word (`ds.64-unlocked`) updates each half
  atomically: exact unless lanes race on one qword.
- `v_readlane`/`v_readfirstlane` where a 64-lane wave spans several host
  subgroups without a sync point (`*.no-sync-point`); 3D depth-compare or
  gather (`mimg.3d-dref-gather`).
- Binding limits decline the shader: more distinct T#/S# pairs than
  `kMaxPsSamplers` (64), raw buffers or constant buffers past the device's
  binding counts.
- Tessellation (LS/HS stages) is not implemented. Guest GS (ES + GS + copy
  shader) is; the GS slot otherwise carries the fixed RECTLIST expansion.

## References

- AMD Sea Islands ISA: https://docs.amd.com/v/u/en-US/sea-islands-instruction-set-architecture_0
- GFX7 register/enum layouts: `drivers/gpu/drm/amd/include/asic_reg/gca/gfx_7_2_{enum,sh_mask}.h` (Linux)
- shadPS4 (`src/shader_recompiler/`) for opcode tables and semantics
  cross-checks.

## Diagnostics (env vars)

`DELTA_GPU_SHTRACE` (translator log), `DELTA_GPU_SHDIS` (dump first branchy
shaders), `DELTA_GPU_SPIRV` (accept/decline tally), `DELTA_GPU_SPIRV_CFG`
(force the CFG path), `DELTA_GPU_SPIRV_NOOPT` (skip spirv-opt),
`DELTA_GPU_NOKILL` (disable the PS discard lowering), `DELTA_GPU_VSFLIPZ`
(z-sign diagnostic), `DELTA_GPU_CSDUMP` (dump dispatches), `DELTA_GPU_NOCS`
(skip compute), `DELTA_GPU_TRACE`, `DELTA_GPU_TILEHIST`.

### Finding unimplemented / wrongly-implemented translations

- `DELTA_GPU_SHAUDIT=1` (or `=<report-path>`): audits every translated
  shader and prints, at exit, a ranked report: each unsupported/approximated
  op with how many shaders it appears in (fix order = report order), every
  instruction that **silently emitted no SPIR-V** (the "an ignored load is
  silently wrong" class: a non-nop instruction with 0 emitted words and no
  warning), and every declined shader, each with an example
  `stage_hash pc=` to reproduce.
- `DELTA_GPU_SHDUMP=<dir>`: per unique shader writes
  `<stage>_<hash>.txt` (annotated disassembly: real mnemonics + operands,
  per-instruction emitted-word counts, `!UNSUPPORTED` / `!SILENT` / `dead`
  markers, binding plan header), `.gcn` (raw bytecode), and `.spv` (the
  unoptimized module, where every op is preceded by an `OpLine` whose line
  number is the GCN dword pc, so `spirv-dis`/RenderDoc show exactly which
  guest instruction produced which SPIR-V, for auditing suspected
  mistranslations by eye).
- SPIR-V validation failures of translator-emitted modules now always log
  (a module we emitted that fails validation is a translator bug, never a
  guest gap).
