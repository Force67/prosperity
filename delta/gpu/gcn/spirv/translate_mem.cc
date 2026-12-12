/*
 * PS4Delta : PS4 emulation and research project
 */


#include <cstdint>
#include <initializer_list>
#include "base/arch.h"

#include "base/algorithm.h"
#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/pair.h"
#include "base/containers/set.h"
#include "base/containers/vector.h"
#include "base/math/value_bounds.h"
#include "base/strings/to_string.h"
#include "gpu/gcn/gcn_abi.h"
#include "gpu/gcn/gcn_audit.h"
#include "gpu/gcn/spirv/translator.h"
#include "gpu/gcn/translate_options.h"
#include "options/options.h"

namespace {
DELTA_OPTION(float, kDebugUv, "DELTA_GPU_DEBUGUV", 0.f);
}  // namespace

namespace {
DELTA_OPTION(int, kIdxStride, "DELTA_GPU_IDXSTRIDE", 0);
}  // namespace

namespace gpu::gcn {
namespace {

Id SsboPtr(Translator& t, Id var, Id dword_idx) {
  const Id p_u = t.m.TypePointer(spv::StorageClass::StorageBuffer, t.t_u);
  return t.m.AccessChain(p_u, var, {t.U32(0), dword_idx});
}
Id SsboLoad(Translator& t, Id var, Id dword_idx) {
  return t.m.Load(t.t_u, SsboPtr(t, var, dword_idx));
}
// Dwords of guest data a graphics buffer binding holds: a written binding
// carries its lock words after them.
Id GfxSsboDwords(Translator& t, Id var) {
  const Id count = t.m.Emit(spv::Op::OpArrayLength, t.t_u, {var, 0});
  if (!t.gfx_written_vars.count(var))
    return count;
  return t.Sub(t.UMax(count, t.U32(kGfxWriteTailDwords)),
               t.U32(kGfxWriteTailDwords));
}
Id GfxSsboLoad(Translator& t, Id var, Id dword_idx) {
  const Id count = GfxSsboDwords(t, var);
  const Id index = t.UMin(dword_idx, t.Sub(count, t.U32(1)));
  return t.SelectB(t.Ult(dword_idx, count), SsboLoad(t, var, index), t.U32(0));
}
}  // namespace

bool CsBindingValid(StageContext& sc, u32 binding) {
  if (binding < sc.cs_ssbo.size() && sc.cs_ssbo[binding])
    return true;
  WarnUnsupported("cs.binding-range", binding,
                  static_cast<u32>(sc.cs_ssbo.size()), sc.cs_cur_pc);
  sc.cs_unsupported = true;
  return false;
}

constexpr u32 kBoundBiasShift = 26;

Id CsSsboBoundWord(Translator& t, StageContext& sc, u32 binding) {
  const Id p_u = t.m.TypePointer(spv::StorageClass::PushConstant, t.t_u);
  return t.m.Load(t.t_u, t.m.AccessChain(p_u, sc.cs_bounds_var,
                                         {t.U32(1), t.U32(binding)}));
}

Id CsSsboBound(Translator& t, StageContext& sc, u32 binding) {
  if (!CsBindingValid(sc, binding))
    return t.U32(0);
  if (binding >= kCsBoundWords || !sc.cs_bounds_var)
    return t.m.Emit(spv::Op::OpArrayLength, t.t_u, {sc.cs_ssbo[binding], 0});
  return t.And(CsSsboBoundWord(t, sc, binding),
               t.U32((1u << kBoundBiasShift) - 1));
}

// The dword of the binding a guest dword index lands on: clamped into the
// bound and shifted by the view's alignment bias.
static Id CsSsboIndex(Translator& t,
                      StageContext& sc,
                      u32 binding,
                      Id dword_idx) {
  if (sc.cs_bounds_var && binding < kCsBoundWords) {
    const Id word = CsSsboBoundWord(t, sc, binding);
    const Id bound = t.And(word, t.U32((1u << kBoundBiasShift) - 1));
    dword_idx = t.SelectB(t.IsNonZero(bound),
                          t.UMin(dword_idx, t.Sub(bound, t.U32(1))), dword_idx);
    dword_idx = t.Add(dword_idx, t.Shr(word, t.U32(kBoundBiasShift)));
  } else if (sc.cs_bounds_var) {
    const Id bound = CsSsboBound(t, sc, binding);
    dword_idx = t.SelectB(t.IsNonZero(bound),
                          t.UMin(dword_idx, t.Sub(bound, t.U32(1))), dword_idx);
  }
  return dword_idx;
}

// Emits `store` only for an index inside the binding's bound. Hardware drops
// stores past a buffer's end; clamped instead, every such lane lands on the
// last dword, and masked stores there retry against each other for seconds.
template <typename Fn>
static void CsStoreInBounds(Translator& t,
                            StageContext& sc,
                            u32 binding,
                            Id dword_idx,
                            Fn store) {
  if (!sc.cs_bounds_var) {
    store();
    return;
  }
  const Id bound = CsSsboBound(t, sc, binding);
  const Id inside = t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                             {t.IsZero(bound), t.Ult(dword_idx, bound)});
  const Id body = t.m.NewBlock(), merge = t.m.NewBlock();
  t.m.SelectionMerge(merge);
  t.m.BranchConditional(inside, body, merge);
  t.m.OpenBlock(body);
  store();
  t.m.Branch(merge);
  t.m.OpenBlock(merge);
}

Id CsSsboPtr(Translator& t, StageContext& sc, u32 binding, Id dword_idx) {
  if (!CsBindingValid(sc, binding))
    return t.U32(0);
  return SsboPtr(t, sc.cs_ssbo[binding], CsSsboIndex(t, sc, binding, dword_idx));
}

// Marks a dword the dispatch wrote, when `wrote` (or always): its staged
// shadow word becomes the dword xor a nonzero per-index key, so the write-back
// publishes it even when the value is unchanged. Keyed rather than inverted:
// a later unmarked write (FLAT through the guest table) of the complement
// must still differ. `value` 0 reloads the dword.
static void CsMarkWrittenAt(Translator& t,
                            StageContext& sc,
                            u32 binding,
                            Id idx,
                            Id value,
                            Id wrote) {
  if (!value)
    value = SsboLoad(t, sc.cs_ssbo[binding], idx);
  Id mark = t.Ult(idx, t.m.Emit(spv::Op::OpArrayLength, t.t_u,
                                {sc.cs_shadow[binding], 0}));
  if (wrote)
    mark = t.m.Emit(spv::Op::OpLogicalAnd, t.t_bool, {wrote, mark});
  const Id body = t.m.NewBlock(), merge = t.m.NewBlock();
  t.m.SelectionMerge(merge);
  t.m.BranchConditional(mark, body, merge);
  t.m.OpenBlock(body);
  const Id key = t.Or(t.Mul(t.Add(idx, t.U32(1)), t.U32(0x9E3779B9u)),
                     t.U32(1));
  t.m.Store(SsboPtr(t, sc.cs_shadow[binding], idx), t.Xor(value, key));
  t.m.Branch(merge);
  t.m.OpenBlock(merge);
}

void CsMarkWritten(Translator& t,
                   StageContext& sc,
                   u32 binding,
                   Id dword_idx,
                   Id value,
                   Id wrote) {
  if (binding >= sc.cs_shadow.size() || !sc.cs_shadow[binding])
    return;
  CsMarkWrittenAt(t, sc, binding, CsSsboIndex(t, sc, binding, dword_idx),
                  value, wrote);
}

// The two dwords of a 64-bit atomic through CsSsbo64Ptr: the aligned pair of
// the binding's (biased) index.
static void CsMarkWrittenPair(Translator& t,
                              StageContext& sc,
                              u32 binding,
                              Id dword_idx,
                              Id wrote) {
  if (binding >= sc.cs_shadow.size() || !sc.cs_shadow[binding])
    return;
  const Id even =
      t.And(CsSsboIndex(t, sc, binding, dword_idx), t.U32(~1u));
  CsMarkWrittenAt(t, sc, binding, even, 0, wrote);
  CsMarkWrittenAt(t, sc, binding, t.Add(even, t.U32(1)), 0, wrote);
}

// A 64-bit view of a binding for the _x2 atomics: a second variable on the
// same descriptor. The qword is the aligned pair holding `dword_idx`.
static Id CsSsbo64Ptr(Translator& t,
                      StageContext& sc,
                      u32 binding,
                      Id dword_idx) {
  t.m.Capability(spv::Capability::Int64);
  const Id u64 = t.m.TypeInt(64, false);
  Id& var = sc.cs_ssbo64[binding];
  if (!var) {
    const Id block = t.EnsureRawBlockType(64);
    var = t.m.Variable(t.m.TypePointer(spv::StorageClass::StorageBuffer, block),
                       spv::StorageClass::StorageBuffer);
    t.m.Decorate(var, spv::Decoration::DescriptorSet, {0});
    t.m.Decorate(var, spv::Decoration::Binding, {binding});
    t.m.Name(var, "buf64_" + base::ToString(binding));
  }
  const Id idx = t.Shr(CsSsboIndex(t, sc, binding, dword_idx), t.U32(1));
  return t.m.AccessChain(t.m.TypePointer(spv::StorageClass::StorageBuffer, u64),
                         var, {t.U32(0), idx});
}
bool MubufAtomic(u32 op) {
  AtomicOp kind;
  bool wide;
  return DecodeVmemAtomic(op, &kind, &wide);
}

// buffer_wbinvl1 / buffer_wbinvl1_vol: the L1 write-back/invalidate. Host
// caches are coherent at the memory-model level, so this is a device-scope
// barrier ordering the wave's buffer and image accesses around it.
static bool MubufCacheOp(u32 op) {
  return op == 0x70 || op == 0x71;
}

void EmitBufferCacheInvalidate(Translator& t) {
  t.m.EmitVoid(spv::Op::OpMemoryBarrier,
               {t.U32(static_cast<u32>(spv::Scope::Device)),
                t.U32(0x8 | 0x40 | 0x800)});
}

Id CsSsboLoad(Translator& t, StageContext& sc, u32 binding, Id dword_idx) {
  if (sc.cs_runtime_resources.count(binding))
    return CsGuestLoad(t, sc, binding, dword_idx);
  if (!CsBindingValid(sc, binding))
    return t.U32(0);
  return t.m.Load(t.t_u, CsSsboPtr(t, sc, binding, dword_idx));
}
base::Vector<Id> CsSsboLoads(Translator& t,
                             StageContext& sc,
                             u32 binding,
                             Id dword_idx,
                             u32 n) {
  if (n > 1 && sc.cs_runtime_resources.count(binding))
    return CsGuestLoads(t, sc, binding, dword_idx, n);
  base::Vector<Id> values;
  for (u32 i = 0; i < n; i++)
    values.push_back(CsSsboLoad(t, sc, binding, t.Add(dword_idx, t.U32(i))));
  return values;
}
void CsSsboStore(Translator& t,
                 StageContext& sc,
                 u32 binding,
                 Id dword_idx,
                 Id value) {
  if (sc.cs_runtime_resources.count(binding)) {
    CsGuestStore(t, sc, binding, dword_idx, value);
    return;
  }

  if (!CsBindingValid(sc, binding))
    return;
  CsStoreInBounds(t, sc, binding, dword_idx, [&] {
    t.m.Store(CsSsboPtr(t, sc, binding, dword_idx), value);
    CsMarkWritten(t, sc, binding, dword_idx, value);
  });
}
int CsBindingFor(StageContext& sc, u32 pc) {
  auto it = sc.cs_bind.find(pc);
  if (it == sc.cs_bind.end())
    return -1;
  if (sc.direct && sc.cs_runtime_resources.count(it->second))
    return static_cast<int>(it->second);
  if (it->second >= sc.cs_ssbo.size()) {
    WarnUnsupported("cs.binding-for", pc, it->second,
                    static_cast<u32>(sc.cs_ssbo.size()));
    return -1;
  }
  return static_cast<int>(it->second);
}

namespace {

Id Max1(Translator& t, Id value) {
  return t.UMax(value, t.U32(1));
}

Id BitCeil(Translator& t, Id value) {
  Id v = t.Sub(Max1(t, value), t.U32(1));
  for (u32 s : {1u, 2u, 4u, 8u, 16u})
    v = t.Or(v, t.Shr(v, t.U32(s)));
  return t.Add(v, t.U32(1));
}

Id LinearMipPitch(Translator& t,
                  Id base_pitch,
                  Id height,
                  Id mip,
                  Id linear_general,
                  Id pow2_pad) {
  Id raw = Max1(t, t.Shr(base_pitch, mip));
  raw = t.SelectB(pow2_pad, BitCeil(t, raw), raw);
  Id aligned = t.And(t.Add(raw, t.U32(15)), t.U32(~15u));
  for (u32 i = 0; i < 3; i++) {
    const Id ok = t.IsZero(t.And(t.Mul(aligned, height), t.U32(63)));
    aligned = t.SelectB(ok, aligned, t.Add(aligned, t.U32(16)));
  }
  return t.SelectB(linear_general, raw, aligned);
}

Id MipChainOffset(Translator& t,
                  Id base_pitch,
                  Id base_height,
                  Id layers,
                  Id physical_mip,
                  Id linear_general,
                  Id pow2_pad) {
  const Id acc = t.m.Variable(t.p_priv_u, spv::StorageClass::Private,
                              t.m.ConstNull(t.t_u));
  const Id level_var = t.m.Variable(t.p_priv_u, spv::StorageClass::Private,
                                    t.m.ConstNull(t.t_u));
  t.m.Store(acc, t.U32(0));
  t.m.Store(level_var, t.U32(0));
  const Id levels = t.UMin(physical_mip, t.U32(16));
  const Id head = t.m.NewBlock(), body = t.m.NewBlock(), cont = t.m.NewBlock(),
           merge = t.m.NewBlock();
  t.m.Branch(head);
  t.m.OpenBlock(head);
  const Id level = t.m.Load(t.t_u, level_var);
  const Id more = t.Ult(level, levels);
  t.m.LoopMerge(merge, cont);
  t.m.BranchConditional(more, body, merge);
  t.m.OpenBlock(body);
  const Id level_height = Max1(t, t.Shr(base_height, level));
  const Id level_stored =
      t.SelectB(pow2_pad, BitCeil(t, level_height), level_height);
  const Id level_pitch = LinearMipPitch(t, base_pitch, level_stored, level,
                                        linear_general, pow2_pad);
  t.m.Store(acc, t.Add(t.m.Load(t.t_u, acc),
                       t.Mul(t.Mul(level_pitch, level_stored), layers)));
  t.m.Branch(cont);
  t.m.OpenBlock(cont);
  t.m.Store(level_var, t.Add(level, t.U32(1)));
  t.m.Branch(head);
  t.m.OpenBlock(merge);
  return t.m.Load(t.t_u, acc);
}

Id BufferByteOffset(Translator& t,
                    const Inst& inst,
                    u32 inst_offset,
                    bool idxen,
                    bool offen,
                    u32 vaddr,
                    u32 srsrc,
                    u32 soffset_field) {
  Id byte_off =
      t.Add(t.SrcRaw(soffset_field, inst.literal), t.U32(inst_offset));
  u32 va = vaddr;
  if (idxen) {
    const Id stride =
        kIdxStride ? t.U32(static_cast<u32>(kIdxStride))
                   : t.And(t.Shr(t.Sg(srsrc + 1), t.U32(16)), t.U32(0x3FFF));
    byte_off = t.Add(byte_off, t.Mul(t.Vg(va++), stride));
  }
  if (offen)
    byte_off = t.Add(byte_off, t.Vg(va));
  return byte_off;
}

bool MtbufIsRawDwords(const Inst& inst, u32 n) {
  const u32 w = inst.raw[0];
  if (inst.opcode >= 8)
    return false;
  const u32 nfmt = (w >> 23) & 0x7;
  if (nfmt != 4 && nfmt != 5 && nfmt != 7)
    return false;
  switch ((w >> 19) & 0xF) {
    case 4:
      return n == 1;
    case 11:
      return n <= 2;
    case 13:
      return n <= 3;
    case 14:
      return n <= 4;
    default:
      return false;
  }
}

Id LoadSubDword(Translator& t,
                Id var,
                Id byte_off,
                u32 bits,
                bool sign_extend) {
  const Id word = GfxSsboLoad(t, var, t.Shr(byte_off, t.U32(2)));
  const Id shift = t.Shl(t.And(byte_off, t.U32(3)), t.U32(3));
  if (sign_extend)
    return t.m.Bitcast(
        t.t_u, t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_i,
                        {t.m.Bitcast(t.t_i, word), shift, t.U32(bits)}));
  return t.m.Emit(spv::Op::OpBitFieldUExtract, t.t_u,
                  {word, shift, t.U32(bits)});
}

struct BufferFormat {
  Id dfmt_known, nfmt, bytes, bits, is32, integer, ncomp, umax, smax;
  // 10_11_11 / 11_11_10 / 10_10_10_2 / 2_10_10_10: every component in one
  // dword, at the offsets and widths below (x in the low byte).
  Id packed, packed_widths, packed_offsets;
};

constexpr u32 FormatLut(std::initializer_list<base::Pair<u32, u32>> v) {
  u32 lut = 0;
  for (const auto& [dfmt, code] : v)
    lut |= code << (dfmt * 2);
  return lut;
}
constexpr u32 kFormatWidth = FormatLut({{1, 1},
                                        {2, 2},
                                        {3, 1},
                                        {4, 3},
                                        {5, 2},
                                        {6, 3},
                                        {7, 3},
                                        {8, 3},
                                        {9, 3},
                                        {10, 1},
                                        {11, 3},
                                        {12, 2},
                                        {13, 3},
                                        {14, 3}});
constexpr u32 kFormatComps = FormatLut({{3, 1},
                                        {5, 1},
                                        {6, 2},
                                        {7, 2},
                                        {8, 3},
                                        {9, 3},
                                        {10, 3},
                                        {11, 1},
                                        {12, 3},
                                        {13, 2},
                                        {14, 3}});
// Component widths and bit offsets of the packed formats, named MSB first:
// 10_11_11 holds x in [10:0], y in [21:11], z in [31:22].
constexpr u32 kPackedWidths[4] = {0x000a0b0b, 0x000b0b0a, 0x0a0a0a02,
                                  0x020a0a0a};
constexpr u32 kPackedOffsets[4] = {0x00160b00, 0x00150a00, 0x160c0200,
                                   0x1e140a00};

BufferFormat DecodeBufferFormat(Translator& t, Id dfmt, Id nfmt) {
  BufferFormat f;
  const Id shift = t.Shl(dfmt, t.U32(1));
  const Id width = t.And(t.Shr(t.U32(kFormatWidth), shift), t.U32(3));
  f.dfmt_known = t.IsNonZero(width);
  f.nfmt = nfmt;
  f.bytes = t.SelectB(f.dfmt_known, t.Shr(t.Shl(t.U32(1), width), t.U32(1)),
                      t.U32(4));
  f.bits = t.Shl(f.bytes, t.U32(3));
  const Id packed_index = t.Sub(dfmt, t.U32(6));
  f.packed = t.Ult(packed_index, t.U32(4));
  f.packed_widths = t.U32(kPackedWidths[3]);
  f.packed_offsets = t.U32(kPackedOffsets[3]);
  for (u32 k = 0; k < 3; k++) {
    const Id is = t.Eq(packed_index, t.U32(k));
    f.packed_widths = t.SelectB(is, t.U32(kPackedWidths[k]), f.packed_widths);
    f.packed_offsets =
        t.SelectB(is, t.U32(kPackedOffsets[k]), f.packed_offsets);
  }
  f.is32 = t.LAnd(t.Eq(f.bytes, t.U32(4)),
                  t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {f.packed}));
  f.integer = t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                       {t.Eq(nfmt, t.U32(4)), t.Eq(nfmt, t.U32(5))});
  f.ncomp = t.Add(t.And(t.Shr(t.U32(kFormatComps), shift), t.U32(3)), t.U32(1));
  const auto max_of = [&](Id bits) {
    return t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                    {t.Sub(t.Shl(t.U32(1), bits), t.U32(1))});
  };
  f.umax = max_of(f.bits);
  f.smax = max_of(t.Sub(f.bits, t.U32(1)));
  return f;
}

// Where component `i` lives: its byte address (the dword is at >> 2), the
// bit offset in that dword and its width.
struct FormatField {
  Id at, shift, bits;
};
FormatField FieldOf(Translator& t, const BufferFormat& f, Id byte_off, u32 i) {
  const Id plain_at = t.Add(byte_off, t.Mul(f.bytes, t.U32(i)));
  FormatField c;
  c.at = t.SelectB(f.packed, byte_off, plain_at);
  const Id plain_shift =
      t.SelectB(f.is32, t.U32(0), t.Shl(t.And(plain_at, t.U32(3)), t.U32(3)));
  c.shift = t.SelectB(
      f.packed, t.And(t.Shr(f.packed_offsets, t.U32(8 * i)), t.U32(0xFF)),
      plain_shift);
  c.bits = t.SelectB(
      f.packed, t.And(t.Shr(f.packed_widths, t.U32(8 * i)), t.U32(0xFF)),
      f.bits);
  return c;
}

// Mantissa width and sign of the float stored in a `bits`-wide field: 16 is
// a half, 11 and 10 the unsigned e5m6 / e5m5 of the packed formats.
Id SmallFloatMantissa(Translator& t, Id bits) {
  return t.SelectB(t.Eq(bits, t.U32(11)), t.U32(6),
                   t.SelectB(t.Eq(bits, t.U32(10)), t.U32(5), t.U32(10)));
}
Id SmallFloatSigned(Translator& t, Id bits) {
  return t.m.Emit(spv::Op::OpLogicalNot, t.t_bool,
                  {t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                            {t.Eq(bits, t.U32(11)), t.Eq(bits, t.U32(10))})});
}

// A 5-bit-exponent float (bias 15, `mant` fraction bits, optional sign above
// the exponent) widened to f32 bits, exactly: denormals normalise, inf and
// NaN keep their payload.
Id SmallFloatToF32(Translator& t, Id raw, Id mant, Id is_signed) {
  const Id exp = t.And(t.Shr(raw, mant), t.U32(31));
  const Id frac = t.And(raw, t.Sub(t.Shl(t.U32(1), mant), t.U32(1)));
  const Id sign = t.SelectB(
      is_signed, t.Shl(t.And(t.Shr(raw, t.Add(mant, t.U32(5))), t.U32(1)),
                       t.U32(31)),
      t.U32(0));
  const Id up = t.Sub(t.U32(23), mant);
  const Id normal = t.Or(t.Shl(t.Add(exp, t.U32(112)), t.U32(23)),
                         t.Shl(frac, up));
  const Id special = t.Or(t.U32(0x7f800000), t.Shl(frac, up));
  const Id top = t.m.ExtInst(t.t_u, GLSLstd450FindUMsb, {frac});
  const Id denormal =
      t.Or(t.Shl(t.Sub(t.Add(top, t.U32(113)), mant), t.U32(23)),
           t.And(t.Shl(frac, t.Sub(t.U32(23), top)), t.U32(0x7fffff)));
  Id v = t.SelectB(t.Eq(exp, t.U32(31)), special, normal);
  v = t.SelectB(t.IsZero(exp),
                t.SelectB(t.IsZero(frac), t.U32(0), denormal), v);
  return t.Or(v, sign);
}

// f32 bits narrowed to such a float, rounding to nearest even. Overflow
// becomes infinity; an unsigned target takes negatives (and -inf) to 0.
Id F32ToSmallFloat(Translator& t, Id x, Id mant, Id is_signed) {
  const Id neg = t.IsNonZero(t.Shr(x, t.U32(31)));
  const Id exp = t.And(t.Shr(x, t.U32(23)), t.U32(0xff));
  const Id frac = t.And(x, t.U32(0x7fffff));
  const Id drop = t.Sub(t.U32(23), mant);
  const Id inf = t.Shl(t.U32(31), mant);
  const Id nan_frac = t.Shr(frac, drop);
  const Id nan = t.Or(inf, t.SelectB(t.IsZero(nan_frac), t.U32(1), nan_frac));
  const auto round = [&](Id base, Id rem, Id shift) {
    const Id half = t.Shl(t.U32(1), t.Sub(shift, t.U32(1)));
    const Id up = t.m.Emit(
        spv::Op::OpLogicalOr, t.t_bool,
        {t.Ult(half, rem),
         t.LAnd(t.Eq(rem, half), t.IsNonZero(t.And(base, t.U32(1))))});
    return t.Add(base, t.SelectB(up, t.U32(1), t.U32(0)));
  };
  const Id normal_base =
      t.Or(t.Shl(t.Sub(exp, t.U32(112)), mant), t.Shr(frac, drop));
  const Id normal =
      round(normal_base,
            t.And(frac, t.Sub(t.Shl(t.U32(1), drop), t.U32(1))), drop);
  // e <= 112: below the smallest normal, shift = drop + 113 - e.
  const Id shift = t.Sub(t.Add(drop, t.U32(113)), exp);
  const Id full = t.Or(frac, t.U32(0x800000));
  const Id small_shift = t.UMin(shift, t.U32(31));
  const Id denormal = t.SelectB(
      t.Ult(t.U32(24), shift), t.U32(0),
      round(t.Shr(full, small_shift),
            t.And(full, t.Sub(t.Shl(t.U32(1), small_shift), t.U32(1))),
            small_shift));
  Id v = t.SelectB(t.Ult(t.U32(112), exp), normal, denormal);
  v = t.SelectB(t.Ult(t.U32(142), exp), inf, v);
  v = t.SelectB(t.Eq(exp, t.U32(255)),
                t.SelectB(t.IsZero(frac), inf, nan), v);
  const Id is_nan = t.LAnd(t.Eq(exp, t.U32(255)), t.IsNonZero(frac));
  const Id sign_bit = t.Shl(t.U32(1), t.Add(mant, t.U32(5)));
  return t.SelectB(
      is_signed, t.Or(v, t.SelectB(neg, sign_bit, t.U32(0))),
      t.SelectB(t.LAnd(neg, t.m.Emit(spv::Op::OpLogicalNot, t.t_bool,
                                     {is_nan})),
                t.U32(0), v));
}

template <typename LoadWord>
Id FormattedComponentWith(Translator& t,
                          const BufferFormat& f,
                          const LoadWord& load_word,
                          Id byte_off,
                          u32 i) {
  const auto fbits = [&](Id v) { return t.m.Bitcast(t.t_u, v); };
  const FormatField c = FieldOf(t, f, byte_off, i);
  const Id word = load_word(t.Shr(c.at, t.U32(2)));
  const Id raw =
      t.m.Emit(spv::Op::OpBitFieldUExtract, t.t_u, {word, c.shift, c.bits});
  const Id sraw =
      t.m.Bitcast(t.t_u, t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_i,
                                  {t.m.Bitcast(t.t_i, word), c.shift, c.bits}));
  const Id uf = t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {raw});
  const Id sf =
      t.m.Emit(spv::Op::OpConvertSToF, t.t_f, {t.m.Bitcast(t.t_i, sraw)});
  const auto max_of = [&](Id bits) {
    return t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                    {t.Sub(t.Shl(t.U32(1), bits), t.U32(1))});
  };
  const Id umax = max_of(c.bits), smax = max_of(t.Sub(c.bits, t.U32(1)));
  const Id small = SmallFloatToF32(t, raw, SmallFloatMantissa(t, c.bits),
                                   SmallFloatSigned(t, c.bits));
  const auto is = [&](u32 k) { return t.Eq(f.nfmt, t.U32(k)); };
  Id v = fbits(t.FDiv(uf, umax));
  v = t.SelectB(
      is(1), fbits(t.Ext2(GLSLstd450FMax, t.FDiv(sf, smax), t.F32(-1.f))), v);
  v = t.SelectB(is(2), fbits(uf), v);
  v = t.SelectB(is(3), fbits(sf), v);
  v = t.SelectB(is(4), raw, v);
  v = t.SelectB(is(5), sraw, v);
  v = t.SelectB(is(7), small, v);
  v = t.SelectB(f.is32, raw, v);
  const Id missing =
      i == 3 ? t.SelectB(f.integer, t.U32(1), fbits(t.F32(1.f))) : t.U32(0);
  v = t.SelectB(t.Ult(t.U32(i), f.ncomp), v, missing);
  return t.SelectB(f.dfmt_known, v, word);
}

Id FormattedComponent(Translator& t,
                      const BufferFormat& f,
                      Id var,
                      Id byte_off,
                      u32 i) {
  return FormattedComponentWith(
      t, f,
      [&](Id idx) {
        return GfxSsboLoad(t, var, t.UMin(idx, t.U32(kGfxBufferDwords - 1)));
      },
      byte_off, i);
}

// What a formatted store of component `i` writes: the field bits `raw`
// (already converted), where, and whether the format has the component.
struct FormattedStore {
  Id idx, raw, shift, bits, keep, whole;
};
FormattedStore FormatStoreValue(Translator& t,
                                const BufferFormat& f,
                                Id byte_off,
                                u32 i,
                                Id value) {
  const FormatField c = FieldOf(t, f, byte_off, i);
  const Id fv = t.m.Bitcast(t.t_f, value);
  // NaN converts to 0 for the normalised formats.
  const Id fn = t.SelectF(t.m.Emit(spv::Op::OpIsNan, t.t_bool, {fv}),
                          t.F32(0.f), fv);
  const auto is = [&](u32 k) { return t.Eq(f.nfmt, t.U32(k)); };
  const auto max_of = [&](Id bits) {
    return t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                    {t.Sub(t.Shl(t.U32(1), bits), t.U32(1))});
  };
  const Id umax = max_of(c.bits), smax = max_of(t.Sub(c.bits, t.U32(1)));
  const Id to_u = [&](Id x) {
    return t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {x});
  }(t.Ext1(GLSLstd450RoundEven, t.FMul(t.FClamp01(fn), umax)));
  const Id to_s = t.m.Bitcast(
      t.t_u, t.m.Emit(spv::Op::OpConvertFToS, t.t_i,
                      {t.Ext1(GLSLstd450RoundEven,
                              t.FMul(t.m.ExtInst(t.t_f, GLSLstd450FClamp,
                                                 {fn, t.F32(-1.f), t.F32(1.f)}),
                                     smax))}));
  const Id uscaled = t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {fv});
  const Id sscaled =
      t.m.Bitcast(t.t_u, t.m.Emit(spv::Op::OpConvertFToS, t.t_i, {fv}));
  const Id small = F32ToSmallFloat(t, value, SmallFloatMantissa(t, c.bits),
                                   SmallFloatSigned(t, c.bits));
  Id raw = to_u;
  raw = t.SelectB(is(1), to_s, raw);
  raw = t.SelectB(is(2), uscaled, raw);
  raw = t.SelectB(is(3), sscaled, raw);
  raw = t.SelectB(t.m.Emit(spv::Op::OpLogicalOr, t.t_bool, {is(4), is(5)}),
                  value, raw);
  raw = t.SelectB(is(7), small, raw);
  raw = t.SelectB(f.is32, value, raw);
  FormattedStore st;
  st.idx = t.Shr(c.at, t.U32(2));
  st.raw = raw;
  st.shift = c.shift;
  st.bits = c.bits;
  st.keep = t.Ult(t.U32(i), t.SelectB(f.dfmt_known, f.ncomp, t.U32(4)));
  st.whole = t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                      {f.is32, t.m.Emit(spv::Op::OpLogicalNot, t.t_bool,
                                        {f.dfmt_known})});
  return st;
}

// Writes a formatted component through `ptr_of(dword)`: the whole dword for
// 32-bit fields, else only the field's bits, atomically against neighbours
// other lanes may be writing.
template <typename PtrOf, typename StoreWhole>
void WriteFormatted(Translator& t,
                    const FormattedStore& st,
                    spv::StorageClass storage,
                    const PtrOf& ptr_of,
                    const StoreWhole& store_whole) {
  const Id write = t.m.NewBlock(), done = t.m.NewBlock();
  t.m.SelectionMerge(done);
  t.m.BranchConditional(st.keep, write, done);
  t.m.OpenBlock(write);
  const Id full = t.m.NewBlock(), part = t.m.NewBlock();
  const Id merged = t.m.NewBlock();
  t.m.SelectionMerge(merged);
  t.m.BranchConditional(st.whole, full, part);
  t.m.OpenBlock(full);
  store_whole(st.idx, st.raw);
  t.m.Branch(merged);
  t.m.OpenBlock(part);
  const Id mask =
      t.Shl(t.Sub(t.Shl(t.U32(1), st.bits), t.U32(1)), st.shift);
  EmitAtomic32(t, ptr_of(st.idx), storage, spv::Scope::Device, AtomicOp::kMskor,
               mask, t.And(t.Shl(st.raw, st.shift), mask));
  t.m.Branch(merged);
  t.m.OpenBlock(merged);
  t.m.Branch(done);
  t.m.OpenBlock(done);
}

Id FormattedEnd(Translator& t, const BufferFormat& f, Id byte_off, u32 i) {
  return t.Add(byte_off,
               t.SelectB(f.packed, t.U32(4), t.Mul(f.bytes, t.U32(i + 1))));
}

void StoreFormattedComponent(Translator& t,
                             StageContext& sc,
                             u32 binding,
                             const BufferFormat& f,
                             Id byte_off,
                             u32 i,
                             Id value) {
  const FormattedStore st = FormatStoreValue(t, f, byte_off, i, value);
  if (sc.cs_runtime_resources.count(binding)) {
    const Id wide = t.m.TypeInt(64, false);
    const auto widen = [&](Id v) {
      return t.m.Emit(spv::Op::OpUConvert, wide, {v});
    };
    const u32 sgpr = sc.cs_runtime_resources.at(binding).second;
    const Id stride = t.And(t.Shr(t.Sg(sgpr + 1), t.U32(16)), t.U32(0x3fff));
    const Id bytes =
        t.m.Emit(spv::Op::OpIMul, wide,
                 {widen(t.UMax(stride, t.U32(1))), widen(t.Sg(sgpr + 2))});
    const Id end = FormattedEnd(t, f, byte_off, i);
    const Id valid = t.LAnd(
        t.Ult(byte_off, end),
        t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool, {widen(end), bytes}));
    const Id write = t.m.NewBlock(), done = t.m.NewBlock();
    const Id keep = t.LAnd(st.keep, valid);
    t.m.SelectionMerge(done);
    t.m.BranchConditional(keep, write, done);
    t.m.OpenBlock(write);
    const Id mask =
        t.SelectB(st.whole, t.U32(~0u),
                  t.Shl(t.Sub(t.Shl(t.U32(1), st.bits), t.U32(1)), st.shift));
    const Id address =
        t.m.Emit(spv::Op::OpIAdd, wide,
                 {CsGuestBase(t, sc, binding), widen(t.Shl(st.idx, t.U32(2)))});
    CsGuestStoreMasked(t, sc, address,
                       t.SelectB(st.whole, st.raw, t.Shl(st.raw, st.shift)),
                       mask);
    t.m.Branch(done);
    t.m.OpenBlock(done);
    return;
  }
  if (!CsBindingValid(sc, binding))
    return;
  CsStoreInBounds(t, sc, binding, st.idx, [&] {
    WriteFormatted(
        t, st, spv::StorageClass::StorageBuffer,
        [&](Id idx) { return CsSsboPtr(t, sc, binding, idx); },
        [&](Id idx, Id raw) {
          t.m.Store(CsSsboPtr(t, sc, binding, idx), raw);
        });
    CsMarkWritten(t, sc, binding, st.idx, 0, st.keep);
  });
}

void StoreSubDword(Translator& t,
                   StageContext& sc,
                   u32 binding,
                   Id byte_off,
                   u32 bits,
                   Id value) {
  // Only the field's bits change, atomically: the lanes storing the other
  // bytes of the dword run at the same time.
  const Id idx = t.Shr(byte_off, t.U32(2));
  const Id shift = t.Shl(t.And(byte_off, t.U32(bits == 8 ? 3 : 2)), t.U32(3));
  const Id mask = t.Shl(t.U32((1u << bits) - 1), shift);
  const Id field = t.And(t.Shl(value, shift), mask);
  if (sc.cs_runtime_resources.count(binding)) {
    const Id u64 = t.m.TypeInt(64, false);
    CsGuestStoreMasked(
        t, sc,
        t.m.Emit(spv::Op::OpIAdd, u64,
                 {CsGuestBase(t, sc, binding),
                  t.m.Emit(spv::Op::OpUConvert, u64, {t.Shl(idx, t.U32(2))})}),
        field, mask);
    return;
  }
  if (!CsBindingValid(sc, binding))
    return;
  CsStoreInBounds(t, sc, binding, idx, [&] {
    EmitAtomic32(t, CsSsboPtr(t, sc, binding, idx),
                 spv::StorageClass::StorageBuffer, spv::Scope::Device,
                 AtomicOp::kMskor, mask, field);
    CsMarkWritten(t, sc, binding, idx);
  });
}

}  // namespace

u32 SmrdLoadCount(u32 op) {
  if (op < 0x08 || op > 0x0c)
    return 0;
  return op == 0x08 ? 1 : op == 0x09 ? 2 : op == 0x0a ? 4 : op == 0x0b ? 8 : 16;
}

u32 SmrdDwordCount(u32 op) {
  return op <= 0x04 ? (1u << op) : SmrdLoadCount(op);
}

void EmitCbufSmrd(Translator& t,
                  const Inst& inst,
                  const base::HashMap<u32, u32>& bindings) {
  const u32 w = inst.raw[0], n = SmrdDwordCount(inst.opcode);
  const u32 sdst = (w >> 15) & 0x7F, base_sgpr = ((w >> 9) & 0x3F) * 2;
  const auto it = bindings.find(inst.pc);
  if (!n || it == bindings.end())
    return;
  const SmrdOffset so = DecodeSmrdOffset(inst);
  if (!so.in_sgpr) {
    for (u32 i = 0; i < n; i++)
      t.SetSg(sdst + i, t.CbufDword(it->second, so.dwords + i));
  } else {
    const Id base = t.Shr(t.SrcRaw(so.sgpr, inst.literal), t.U32(2));
    for (u32 i = 0; i < n; i++)
      t.SetSg(sdst + i, t.CbufDwordId(it->second, t.Add(base, t.U32(i))));
  }
}

bool PlanCbufs(const Program& program,
               u32 first_binding,
               base::Vector<ShaderCbuf>& cbufs,
               base::HashMap<u32, u32>& bindings,
               const u8* reachable,
               u32 max_bindings) {
  DescriptorVersions versions;
  base::HashMap<u64, u32> by_key;
  u32 index = 0;
  for (const Inst& inst : program) {
    if (reachable && !reachable[index]) {
      index++;
      continue;
    }
    index++;
    if (inst.enc != Enc::kSmrd)
      continue;
    const u32 n = SmrdDwordCount(inst.opcode);
    if (!n)
      continue;
    const u32 w = inst.raw[0], base_sgpr = ((w >> 9) & 0x3F) * 2;
    const bool pointer = inst.opcode <= 0x04;
    const u32 version = versions.Of(base_sgpr, pointer ? 2 : 4);
    versions.Note(inst);
    const auto [it, inserted] =
        by_key.emplace(CbufKey(base_sgpr, pointer, version),
                       first_binding + static_cast<u32>(cbufs.size()));
    if (inserted) {
      if (it->second >= max_bindings) {
        WarnUnsupported("smrd.cbuf-binding-count", it->second, w, inst.raw[1]);
        return false;
      }
      ShaderCbuf cb{};
      cb.binding = it->second;
      cb.ud_sgpr = base_sgpr;
      cb.pointer = pointer;
      cb.version = version;
      cbufs.push_back(cb);
    }
    bindings[inst.pc] = it->second;
    const SmrdOffset so = DecodeSmrdOffset(inst);
    const u32 end = so.in_sgpr ? 256 : so.dwords + n;
    for (ShaderCbuf& cb : cbufs)
      if (cb.binding == it->second)
        cb.num_dwords = base::Max(cb.num_dwords, end);
  }
  return true;
}

Id BindlessTable(Translator& t, StageContext& sc, u32 which) {
  Id& var = sc.bindless_tables[which];
  if (!var) {
    var = t.m.Variable(
        t.m.TypePointer(spv::StorageClass::StorageBuffer, t.EnsureRawBlockType()),
        spv::StorageClass::StorageBuffer);
    t.m.Decorate(var, spv::Decoration::DescriptorSet, {u32(sc.is_cs)});
    t.m.Decorate(var, spv::Decoration::Binding,
                 {kBindlessTableBinding + which});
    t.m.Name(var, which ? "bindless_sampler_table" : "bindless_texture_table");
    if (sc.iface)
      sc.iface->push_back(var);
  }
  return var;
}

Id BindlessLookup(Translator& t, StageContext& sc, u32 which) {
  Id& fn = sc.bindless_lookup[which];
  if (fn)
    return fn;
  const u32 words = kBindlessKeyWords[which];
  const Id table = BindlessTable(t, sc, which);
  base::Vector<Id> params(words + 1, t.t_u);
  base::Vector<Id> args;
  // Avoid cloning the hash probe loop and its atomics at every sample.
  fn = t.m.BeginFunction(t.t_u, t.m.TypeFunction(t.t_u, params), params,
                         &args, spv::FunctionControlMask::DontInline);
  t.m.Name(fn, which ? "bindless_sampler" : "bindless_texture");
  const Id fptr = t.m.TypePointer(spv::StorageClass::Function, t.t_u);
  const auto local = [&] {
    return t.m.Emit(spv::Op::OpVariable, fptr,
                    {static_cast<u32>(spv::StorageClass::Function)});
  };
  const Id probe = local(), seen = local();
  const Id kind = t.Add(args[0], t.U32(1));
  Id h = t.Mul(kind, t.U32(0x9E3779B1u));
  for (u32 i = 0; i < words; i++)
    h = t.Mul(t.m.Emit(spv::Op::OpBitwiseXor, t.t_u, {h, args[1 + i]}),
              t.U32(0x01000193u));
  h = t.m.Emit(spv::Op::OpBitwiseXor, t.t_u, {h, t.Shr(h, t.U32(15))});
  t.m.Store(probe, t.U32(0));
  const Id p_u = t.m.TypePointer(spv::StorageClass::StorageBuffer, t.t_u);
  const auto at = [&](Id word) {
    return t.m.AccessChain(p_u, table, {t.U32(0), word});
  };
  const Id header = t.m.NewBlock(), body = t.m.NewBlock(),
           cont = t.m.NewBlock(), merge = t.m.NewBlock();
  t.m.Branch(header);
  t.m.OpenBlock(header);
  const Id p = t.m.Load(t.t_u, probe);
  const Id more = t.Ult(p, t.U32(kBindlessProbes));
  t.m.LoopMerge(merge, cont);
  t.m.BranchConditional(more, body, merge);
  t.m.OpenBlock(body);
  const Id slot = t.And(t.Add(h, p), t.U32(kBindlessSlots[which] - 1));
  const Id base = t.Mul(slot, t.U32(kBindlessStride[which]));
  const Id k0 = t.m.Load(t.t_u, at(base));
  t.m.Store(seen, k0);
  const Id claim = t.m.NewBlock(), claimed = t.m.NewBlock(),
           won = t.m.NewBlock(), check = t.m.NewBlock();
  const Id empty = t.IsZero(k0);
  t.m.SelectionMerge(check);
  t.m.BranchConditional(empty, claim, check);
  t.m.OpenBlock(claim);
  const Id device = t.U32(static_cast<u32>(spv::Scope::Device));
  const Id old = t.m.Emit(
      spv::Op::OpAtomicCompareExchange, t.t_u,
      {at(base), device, t.U32(0), t.U32(0),
       t.m.Emit(spv::Op::OpBitwiseOr, t.t_u, {kind, t.U32(kBindlessPending)}),
       t.U32(0)});
  t.m.Store(seen, old);
  const Id took = t.IsZero(old);
  t.m.SelectionMerge(claimed);
  t.m.BranchConditional(took, won, claimed);
  t.m.OpenBlock(won);
  for (u32 i = 0; i < words; i++)
    t.m.Store(at(t.Add(base, t.U32(1 + i))), args[1 + i]);
  t.m.EmitVoid(spv::Op::OpReturnValue, {t.U32(0)});
  t.m.OpenBlock(claimed);
  t.m.Branch(check);
  t.m.OpenBlock(check);
  const Id k = t.m.Load(t.t_u, seen);
  Id match = t.m.Emit(
      spv::Op::OpIEqual, t.t_bool,
      {t.And(k, t.U32(~kBindlessPending)), kind});
  for (u32 i = 0; i < words; i++)
    match = t.LAnd(match, t.m.Emit(spv::Op::OpIEqual, t.t_bool,
                                   {t.m.Load(t.t_u,
                                             at(t.Add(base, t.U32(1 + i)))),
                                    args[1 + i]}));
  match = t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                   {match, t.m.Emit(spv::Op::OpIEqual, t.t_bool,
                                    {k, t.m.Emit(spv::Op::OpBitwiseOr, t.t_u,
                                                 {kind, t.U32(kBindlessPending)})})});
  const Id found = t.m.NewBlock(), next = t.m.NewBlock();
  t.m.SelectionMerge(next);
  t.m.BranchConditional(match, found, next);
  t.m.OpenBlock(found);
  const Id index = t.m.Load(t.t_u, at(t.Add(base, t.U32(words + 1))));
  const Id now = t.m.Load(
      t.t_u, at(t.U32(kBindlessSlots[which] * kBindlessStride[which])));
  const Id stamp = at(t.Add(base, t.U32(words + 2)));
  const Id stale = t.m.Emit(spv::Op::OpINotEqual, t.t_bool,
                            {t.m.Load(t.t_u, stamp), now});
  const Id touch = t.m.NewBlock(), touched = t.m.NewBlock();
  t.m.SelectionMerge(touched);
  t.m.BranchConditional(stale, touch, touched);
  t.m.OpenBlock(touch);
  t.m.Store(stamp, now);
  t.m.Branch(touched);
  t.m.OpenBlock(touched);
  t.m.EmitVoid(spv::Op::OpReturnValue,
               {t.SelectB(t.IsNonZero(t.And(k, t.U32(kBindlessPending))),
                          t.U32(0), index)});
  t.m.OpenBlock(next);
  t.m.Branch(cont);
  t.m.OpenBlock(cont);
  t.m.Store(probe, t.Add(p, t.U32(1)));
  t.m.Branch(header);
  t.m.OpenBlock(merge);
  t.m.EmitVoid(spv::Op::OpReturnValue, {t.U32(0)});
  t.m.EndFunction();
  return fn;
}

Id BindlessSampledImage(Translator& t,
                        StageContext& sc,
                        u32 type_idx,
                        u32 srsrc,
                        u32 ssamp,
                        bool dref) {
  const u32 kind = (type_idx & 1u) | ((type_idx & 4u) ? 2u : 0u) |
                   ((type_idx & 8u) ? 4u : 0u);
  t.m.Capability(spv::Capability::ShaderNonUniform);
  t.m.Capability(spv::Capability::SampledImageArrayNonUniformIndexing);
  t.m.Capability(spv::Capability::RuntimeDescriptorArray);
  const Id image_ty = t.img_types[type_idx];
  Id& images = sc.bindless_images[kind];
  if (!images) {
    images = t.m.Variable(
        t.m.TypePointer(spv::StorageClass::UniformConstant,
                        t.m.TypeRuntimeArray(image_ty)),
        spv::StorageClass::UniformConstant);
    t.m.Decorate(images, spv::Decoration::DescriptorSet, {u32(sc.is_cs)});
    t.m.Decorate(images, spv::Decoration::Binding, {kind});
    t.m.Name(images, "bindless_images" + base::ToString(kind));
  }
  if (!sc.bindless_samplers) {
    sc.bindless_samplers = t.m.Variable(
        t.m.TypePointer(spv::StorageClass::UniformConstant,
                        t.m.TypeRuntimeArray(t.m.TypeSampler())),
        spv::StorageClass::UniformConstant);
    t.m.Decorate(sc.bindless_samplers, spv::Decoration::DescriptorSet,
                 {u32(sc.is_cs)});
    t.m.Decorate(sc.bindless_samplers, spv::Decoration::Binding,
                 {kBindlessSamplerBinding});
    t.m.Name(sc.bindless_samplers, "bindless_samplers");
  }
  const auto lookup = [&](u32 which, u32 key, u32 first) {
    base::Vector<Id> args{BindlessLookup(t, sc, which), t.U32(key)};
    for (u32 i = 0; i < kBindlessKeyWords[which]; i++)
      args.push_back(t.Sg(first + i));
    // Resolved indices stay fixed during a dispatch. New entries remain
    // pending until the host publishes them in a later frame.
    auto& last = sc.last_lookup[which];
    if (last.block == t.m.CurrentBlock() && last.args == args)
      return last.index;
    const Id index = t.m.Emit(spv::Op::OpFunctionCall, t.t_u, args);
    t.m.Decorate(index, spv::Decoration::NonUniform);
    last = {t.m.CurrentBlock(), index, base::move(args)};
    return index;
  };
  const Id ti = lookup(0, kind, srsrc);
  const Id si = ssamp == ~0u ? t.U32(0) : lookup(1, dref ? 1u : 0u, ssamp);
  const Id image_ptr =
      t.m.AccessChain(t.m.TypePointer(spv::StorageClass::UniformConstant,
                                      image_ty),
                      images, {ti});
  t.m.Decorate(image_ptr, spv::Decoration::NonUniform);
  const Id image = t.m.Load(image_ty, image_ptr);
  t.m.Decorate(image, spv::Decoration::NonUniform);
  const Id sampler_ptr = t.m.AccessChain(
      t.m.TypePointer(spv::StorageClass::UniformConstant, t.m.TypeSampler()),
      sc.bindless_samplers, {si});
  t.m.Decorate(sampler_ptr, spv::Decoration::NonUniform);
  const Id sampler = t.m.Load(t.m.TypeSampler(), sampler_ptr);
  t.m.Decorate(sampler, spv::Decoration::NonUniform);
  const Id sampled = t.m.Emit(spv::Op::OpSampledImage,
                              t.sampled_types[type_idx], {image, sampler});
  t.m.Decorate(sampled, spv::Decoration::NonUniform);
  return sampled;
}

namespace {

// Bits per channel, R first, of the GFX7 image data formats. AMD names packed
// formats most significant field first, so 2_10_10_10 keeps R in its low ten
// bits and 10_11_11 is R11 G11 B10.
constexpr u8 kImageChannelBits[20][4] = {
    {0, 0, 0, 0},     {8, 0, 0, 0},     {16, 0, 0, 0},    {8, 8, 0, 0},
    {32, 0, 0, 0},    {16, 16, 0, 0},   {11, 11, 10, 0},  {10, 11, 11, 0},
    {2, 10, 10, 10},  {10, 10, 10, 2},  {8, 8, 8, 8},     {32, 32, 0, 0},
    {16, 16, 16, 16}, {32, 32, 32, 0},  {32, 32, 32, 32}, {0, 0, 0, 0},
    {5, 6, 5, 0},     {5, 5, 5, 1},     {1, 5, 5, 5},     {4, 4, 4, 4},
};

Id ImageChannelBits(Translator& t, Id dfmt, u32 channel) {
  Id bits = t.U32(0);
  for (u32 d = 1; d < 20; d++)
    if (kImageChannelBits[d][channel])
      bits = t.SelectB(t.Eq(dfmt, t.U32(d)),
                       t.U32(kImageChannelBits[d][channel]), bits);
  return bits;
}

// Where a channel starts: its dword within the texel, and its bit within that
// dword.
void ImageChannelPlace(Translator& t, Id dfmt, u32 channel, Id* dword,
                       Id* shift) {
  *dword = t.U32(0);
  *shift = t.U32(0);
  for (u32 d = 1; d < 20; d++) {
    u32 word = 0, bit = 0;
    for (u32 c = 0; c < channel; c++) {
      bit += kImageChannelBits[d][c];
      if (bit >= 32) {
        word++;
        bit = 0;
      }
    }
    if (!kImageChannelBits[d][channel] || (!word && !bit))
      continue;
    const Id is = t.Eq(dfmt, t.U32(d));
    *dword = t.SelectB(is, t.U32(word), *dword);
    *shift = t.SelectB(is, t.U32(bit), *shift);
  }
}

// The low `bits` bits of `v`, zero- or sign-extended; `bits` is 1..32.
Id ExtendBits(Translator& t, Id v, Id bits, bool sign) {
  const Id wide = t.Uge(bits, t.U32(32));
  const Id up = t.Sub(t.U32(32), bits);
  const Id narrow = sign ? t.Sar(t.Shl(v, up), up) : t.Shr(t.Shl(v, up), up);
  return t.SelectB(wide, v, t.SelectB(t.IsZero(bits), t.U32(0), narrow));
}

// 2^bits - 1 and 2^(bits-1) - 1 as floats, the UNORM and SNORM scales.
Id UnormScale(Translator& t, Id bits) {
  const Id max = t.SelectB(t.Uge(bits, t.U32(32)), t.U32(~0u),
                           t.Sub(t.Shl(t.U32(1), bits), t.U32(1)));
  return t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {max});
}
Id SnormScale(Translator& t, Id bits) {
  const Id max = t.Sub(t.Shl(t.U32(1), t.Sub(bits, t.U32(1))), t.U32(1));
  return t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {max});
}

// Unsigned small floats (the 11- and 10-bit channels): 5 exponent bits over
// `m` mantissa bits, no sign.
Id UfloatToF32(Translator& t, Id field, u32 m) {
  const Id mant = t.And(field, t.U32((1u << m) - 1));
  const Id expo = t.And(t.Shr(field, t.U32(m)), t.U32(31));
  const Id normal =
      t.m.Bitcast(t.t_f, t.Or(t.Shl(t.Add(expo, t.U32(112)), t.U32(23)),
                              t.Shl(mant, t.U32(23 - m))));
  const Id denormal =
      t.FMul(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {mant}),
             t.m.Bitcast(t.t_f, t.U32((127u - 14u - m) << 23)));
  const Id special =
      t.SelectF(t.IsZero(mant), t.m.Bitcast(t.t_f, t.U32(0x7F800000)),
                t.m.Bitcast(t.t_f, t.U32(0x7FC00000)));
  return t.SelectF(t.Eq(expo, t.U32(0)), denormal,
                   t.SelectF(t.Eq(expo, t.U32(31)), special, normal));
}
Id F32ToUfloat(Translator& t, Id f, u32 m) {
  const Id bits = t.m.Bitcast(t.t_u, f);
  const Id e32 = t.And(t.Shr(bits, t.U32(23)), t.U32(0xFF));
  const Id normal = t.Or(t.Shl(t.Sub(e32, t.U32(112)), t.U32(m)),
                         t.Shr(t.And(bits, t.U32(0x7FFFFF)), t.U32(23 - m)));
  const Id denormal = t.m.Emit(
      spv::Op::OpConvertFToU, t.t_u,
      {t.FMul(f, t.m.Bitcast(t.t_f, t.U32((127u + 14u + m) << 23)))});
  const Id largest = t.U32((30u << m) | ((1u << m) - 1));
  const Id value =
      t.SelectB(t.Ult(e32, t.U32(113)), denormal,
                t.SelectB(t.Ult(t.U32(142), e32), largest, normal));
  const Id nan = t.m.Emit(spv::Op::OpIsNan, t.t_bool, {f});
  return t.SelectB(nan, t.U32((31u << m) | 1u),
                   t.SelectB(t.FLt(t.F32(0.f), f), value, t.U32(0)));
}

Id SrgbEncode(Translator& t, Id linear) {
  const Id v = t.FClamp01(linear);
  const Id curved = t.FSub(
      t.FMul(t.m.ExtInst(t.t_f, GLSLstd450Pow, {v, t.F32(1.f / 2.4f)}),
             t.F32(1.055f)),
      t.F32(.055f));
  return t.SelectF(t.m.Emit(spv::Op::OpFOrdLessThanEqual, t.t_bool,
                            {v, t.F32(.0031308f)}),
                   t.FMul(v, t.F32(12.92f)), curved);
}
Id SrgbDecode(Translator& t, Id value) {
  const Id curved =
      t.m.ExtInst(t.t_f, GLSLstd450Pow,
                  {t.FMul(t.FAdd(value, t.F32(.055f)), t.F32(1.f / 1.055f)),
                   t.F32(2.4f)});
  return t.SelectF(
      t.m.Emit(spv::Op::OpFOrdLessThanEqual, t.t_bool, {value, t.F32(.04045f)}),
      t.FMul(value, t.F32(1.f / 12.92f)), curved);
}

// The raw bits of one channel the texture unit converted to `value` (the
// float or integer the sampled view returned), per the T#'s NUM_FORMAT.
// This is what the _pck loads return: no format conversion, zero- or
// sign-extended to 32 bits.
Id ChannelToRaw(Translator& t,
                Id value,
                bool int_view,
                Id nfmt,
                Id bits,
                bool color,
                bool sign) {
  const Id f = t.m.Bitcast(t.t_f, value);
  const auto round_u = [&](Id x) {
    return t.m.Emit(spv::Op::OpConvertFToU, t.t_u,
                    {t.m.ExtInst(t.t_f, GLSLstd450RoundEven, {x})});
  };
  const auto round_s = [&](Id x) {
    return t.m.Bitcast(
        t.t_u, t.m.Emit(spv::Op::OpConvertFToS, t.t_i,
                        {t.m.ExtInst(t.t_f, GLSLstd450RoundEven, {x})}));
  };
  const Id unorm = round_u(t.FMul(t.FClamp01(f), UnormScale(t, bits)));
  const Id snorm = round_s(
      t.FMul(t.m.ExtInst(t.t_f, GLSLstd450NClamp, {f, t.F32(-1.f), t.F32(1.f)}),
             SnormScale(t, bits)));
  const Id uscaled = t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {f});
  const Id sscaled = t.m.Bitcast(
      t.t_u, t.m.Emit(spv::Op::OpConvertFToS, t.t_i, {f}));
  const Id half = t.m.ExtInst(
      t.t_u, GLSLstd450PackHalf2x16,
      {t.m.CompositeConstruct(t.t_v2, {f, t.F32(0.f)})});
  Id fp = t.SelectB(t.Eq(bits, t.U32(16)), half, value);
  fp = t.SelectB(t.Eq(bits, t.U32(11)), F32ToUfloat(t, f, 6), fp);
  fp = t.SelectB(t.Eq(bits, t.U32(10)), F32ToUfloat(t, f, 5), fp);
  const Id srgb =
      color ? round_u(t.FMul(SrgbEncode(t, f), UnormScale(t, bits))) : unorm;
  Id raw = unorm;
  raw = t.SelectB(t.Eq(nfmt, t.U32(1)), snorm, raw);
  raw = t.SelectB(t.Eq(nfmt, t.U32(6)), snorm, raw);
  raw = t.SelectB(t.Eq(nfmt, t.U32(2)), uscaled, raw);
  raw = t.SelectB(t.Eq(nfmt, t.U32(3)), sscaled, raw);
  raw = t.SelectB(t.Eq(nfmt, t.U32(7)), fp, raw);
  raw = t.SelectB(t.Eq(nfmt, t.U32(9)), srgb, raw);
  const Id integer = int_view ? value : t.SelectB(t.Eq(nfmt, t.U32(5)),
                                                  sscaled, uscaled);
  raw = t.SelectB(t.Eq(nfmt, t.U32(4)), integer, raw);
  raw = t.SelectB(t.Eq(nfmt, t.U32(5)), integer, raw);
  return ExtendBits(t, raw, bits, sign);
}

// The value an image_store_pck's raw `bits`-wide channel stands for, in the
// representation the storage view converts back to those bits.
Id RawToChannel(Translator& t, Id raw, Id nfmt, Id bits, bool color) {
  const Id u = ExtendBits(t, raw, bits, false);
  const Id s = ExtendBits(t, raw, bits, true);
  const Id uf = t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {u});
  const Id sf = t.m.Emit(spv::Op::OpConvertSToF, t.t_f, {t.m.Bitcast(t.t_i, s)});
  const Id unorm = t.FDiv(uf, UnormScale(t, bits));
  const Id snorm =
      t.Ext2(GLSLstd450FMax, t.FDiv(sf, SnormScale(t, bits)), t.F32(-1.f));
  Id fp = t.m.Bitcast(t.t_f, raw);
  fp = t.SelectF(t.Eq(bits, t.U32(16)),
                 t.m.CompositeExtract(
                     t.t_f, t.m.ExtInst(t.t_v2, GLSLstd450UnpackHalf2x16, {u}),
                     0),
                 fp);
  fp = t.SelectF(t.Eq(bits, t.U32(11)), UfloatToF32(t, u, 6), fp);
  fp = t.SelectF(t.Eq(bits, t.U32(10)), UfloatToF32(t, u, 5), fp);
  Id v = unorm;
  v = t.SelectF(t.Eq(nfmt, t.U32(1)), snorm, v);
  v = t.SelectF(t.Eq(nfmt, t.U32(6)), snorm, v);
  v = t.SelectF(t.Eq(nfmt, t.U32(2)), uf, v);
  v = t.SelectF(t.Eq(nfmt, t.U32(3)), sf, v);
  v = t.SelectF(t.Eq(nfmt, t.U32(7)), fp, v);
  if (color)
    v = t.SelectF(t.Eq(nfmt, t.U32(9)), SrgbDecode(t, unorm), v);
  const Id out = t.m.Bitcast(t.t_u, v);
  return t.SelectB(
      t.LAnd(t.Uge(nfmt, t.U32(4)), t.Ule(nfmt, t.U32(5))), raw, out);
}

// GCN computes texture derivatives per 2x2 quad of lanes: lane 1 of the quad
// minus lane 0 horizontally, lane 2 minus lane 0 vertically (coarse, shared
// by the quad), in every stage. Outside a pixel shader Vulkan has no implicit
// derivatives, so read the quad's lanes directly. A wave's quads are four
// consecutive invocations, which a host subgroup never splits.
void QuadDerivatives(Translator& t,
                     StageContext& sc,
                     Id value,
                     Id* ddx,
                     Id* ddy) {
  Id lane = 0;
  if (sc.subgroup_local_id)
    lane = t.m.Load(t.t_u, sc.subgroup_local_id);
  else if (t.lane_id)
    lane = t.WaveLane();
  if (!lane) {
    *ddx = *ddy = t.F32(0.f);
    return;
  }
  const Id bits = t.m.Bitcast(t.t_u, value);
  const Id quad = t.And(lane, t.U32(~3u));
  const auto at = [&](u32 k) {
    return t.m.Bitcast(t.t_f,
                       t.SubgroupShuffle(bits, t.Add(quad, t.U32(k))));
  };
  const Id p0 = at(0);
  *ddx = t.FSub(at(1), p0);
  *ddy = t.FSub(at(2), p0);
}

// The isotropic level of detail of a footprint, per the Vulkan formula:
// log2 of the longer of its two texel-space axes.
Id LodFromGradients(Translator& t,
                    const Id* ddx,
                    const Id* ddy,
                    const Id* size,
                    u32 dims) {
  Id lx = t.F32(0.f), ly = t.F32(0.f);
  for (u32 i = 0; i < dims; i++) {
    const Id x = t.FMul(ddx[i], size[i]), y = t.FMul(ddy[i], size[i]);
    lx = t.FAdd(lx, t.FMul(x, x));
    ly = t.FAdd(ly, t.FMul(y, y));
  }
  return t.FMul(t.Ext1(GLSLstd450Log2, t.Ext2(GLSLstd450FMax, lx, ly)),
                t.F32(.5f));
}

// Per-component OpSelect, which SPIR-V before 1.4 cannot do on a vector with
// a scalar condition.
Id SelectVec(Translator& t, Id cond, Id a, Id b, Id comp_ty, u32 n) {
  if (n == 1)
    return t.m.Emit(spv::Op::OpSelect, comp_ty, {cond, a, b});
  base::Vector<Id> parts;
  for (u32 i = 0; i < n; i++)
    parts.push_back(t.m.Emit(spv::Op::OpSelect, comp_ty,
                             {cond, t.m.CompositeExtract(comp_ty, a, i),
                              t.m.CompositeExtract(comp_ty, b, i)}));
  return t.m.CompositeConstruct(t.m.TypeVec(comp_ty, n), parts);
}

// image_atomic_* that SPIR-V has no single instruction for, as a
// compare-exchange loop. Returns the value the winning exchange replaced.
template <typename Fn>
Id AtomicCasLoop(Translator& t, Id ptr, Fn next) {
  const Id scope = t.U32(static_cast<u32>(spv::Scope::Device));
  const Id relaxed = t.U32(0);
  const Id seen = t.m.Variable(t.p_priv_u, spv::StorageClass::Private,
                               t.m.ConstNull(t.t_u));
  t.m.Store(seen, t.m.Emit(spv::Op::OpAtomicLoad, t.t_u, {ptr, scope, relaxed}));
  const Id rounds = t.BeginRetry();
  const Id head = t.m.NewBlock(), body = t.m.NewBlock(), cont = t.m.NewBlock(),
           merge = t.m.NewBlock();
  t.m.Branch(head);
  t.m.OpenBlock(head);
  t.m.LoopMerge(merge, cont);
  t.m.Branch(body);
  t.m.OpenBlock(body);
  const Id expected = t.m.Load(t.t_u, seen);
  const Id got = t.m.Emit(spv::Op::OpAtomicCompareExchange, t.t_u,
                          {ptr, scope, relaxed, relaxed, next(expected),
                           expected});
  t.m.Store(seen, got);
  t.m.Branch(cont);
  t.m.OpenBlock(cont);
  t.m.BranchConditional(t.RetryStop(rounds, t.Eq(got, expected)), merge, head);
  t.m.OpenBlock(merge);
  return t.m.Load(t.t_u, seen);
}

// One 32-bit image atomic on `ptr`; `data` and `cmp` are the instruction's
// first two data VGPRs. Returns the pre-op value.
// A 64-bit image atomic (dmask names two data dwords, four for the swaps) on
// an R64 view of the image: lo/hi in vdata, vdata+1, the compare value after.
template <typename LiveOnly>
static void EmitImageAtomic64(Translator& t,
                              StageContext& sc,
                              u32 op,
                              u32 bind,
                              u32 type_idx,
                              bool is_3d,
                              bool arrayed,
                              Id coord,
                              u32 vdata,
                              bool glc,
                              u32 w0,
                              u32 w1,
                              const LiveOnly& live_only) {
  const bool known = op == 0x0f || op == 0x10 || op == 0x11 || op == 0x12 ||
                     (op >= 0x14 && op <= 0x1a);
  if (!HostImageInt64Atomics() || !known || sc.atomic_tex_vars[bind]) {
    WarnUnsupported("mimg.atomic64", op, w0, w1);
    return;
  }
  t.m.Capability(spv::Capability::Int64);
  t.m.Capability(spv::Capability::Int64Atomics);
  t.m.Capability(spv::Capability::Int64ImageEXT);
  t.m.Extension("SPV_EXT_shader_image_int64");
  const Id u64 = t.m.TypeInt(64, false);
  if (!t.atomic64_img_types[type_idx]) {
    t.atomic64_img_types[type_idx] = t.m.TypeImage(
        u64, is_3d ? spv::Dim::Dim3D : spv::Dim::Dim2D, 0, arrayed ? 1 : 0, 0,
        2, spv::ImageFormat::R64ui);
    t.atomic64_img_ptrs[type_idx] = t.m.TypePointer(
        spv::StorageClass::UniformConstant, t.atomic64_img_types[type_idx]);
  }
  if (!sc.atomic64_tex_vars[bind]) {
    const Id var = t.m.Variable(t.atomic64_img_ptrs[type_idx],
                                spv::StorageClass::UniformConstant);
    t.m.Decorate(var, spv::Decoration::DescriptorSet, {0});
    t.m.Decorate(var, spv::Decoration::Binding, {bind + sc.tex_binding_base});
    t.m.Name(var, "aimg64_" + base::ToString(bind + sc.tex_binding_base));
    sc.atomic64_tex_vars[bind] = var;
    if (sc.iface)
      sc.iface->push_back(var);
  }
  const Id v2u = t.m.TypeVec(t.t_u, 2);
  const auto join = [&](u32 reg) {
    return t.m.Bitcast(
        u64, t.m.CompositeConstruct(v2u, {t.Vg(reg), t.Vg(reg + 1)}));
  };
  live_only([&] {
    const Id ptr = t.m.Emit(spv::Op::OpImageTexelPointer,
                            t.m.TypePointer(spv::StorageClass::Image, u64),
                            {sc.atomic64_tex_vars[bind], coord, t.U32(0)});
    const Id scope = t.U32(static_cast<u32>(spv::Scope::Device));
    const Id relaxed = t.U32(0);
    const Id data = join(vdata);
    spv::Op rmw = spv::Op::OpAtomicExchange;
    switch (op) {
      case 0x11: rmw = spv::Op::OpAtomicIAdd; break;
      case 0x12: rmw = spv::Op::OpAtomicISub; break;
      case 0x14: rmw = spv::Op::OpAtomicSMin; break;
      case 0x15: rmw = spv::Op::OpAtomicUMin; break;
      case 0x16: rmw = spv::Op::OpAtomicSMax; break;
      case 0x17: rmw = spv::Op::OpAtomicUMax; break;
      case 0x18: rmw = spv::Op::OpAtomicAnd; break;
      case 0x19: rmw = spv::Op::OpAtomicOr; break;
      case 0x1a: rmw = spv::Op::OpAtomicXor; break;
    }
    const Id old =
        op == 0x10
            ? t.m.Emit(spv::Op::OpAtomicCompareExchange, u64,
                       {ptr, scope, relaxed, relaxed, data, join(vdata + 2)})
            : t.m.Emit(rmw, u64, {ptr, scope, relaxed, data});
    if (glc) {
      const Id halves = t.m.Bitcast(v2u, old);
      t.SetVg(vdata, t.m.CompositeExtract(t.t_u, halves, 0));
      t.SetVg(vdata + 1, t.m.CompositeExtract(t.t_u, halves, 1));
    }
  });
}

Id ImageAtomicOp(Translator& t, u32 op, Id ptr, Id data, Id cmp) {
  const Id scope = t.U32(static_cast<u32>(spv::Scope::Device));
  const Id relaxed = t.U32(0);
  const auto rmw = [&](spv::Op a) {
    return t.m.Emit(a, t.t_u, {ptr, scope, relaxed, data});
  };
  const auto nan = [&](Id u) {
    return t.Ult(t.U32(0x7f800000), t.And(u, t.U32(0x7fffffff)));
  };
  switch (op) {
    case 0x0f:
      return rmw(spv::Op::OpAtomicExchange);
    case 0x10:
      return t.m.Emit(spv::Op::OpAtomicCompareExchange, t.t_u,
                      {ptr, scope, relaxed, relaxed, data, cmp});
    case 0x11:
      return rmw(spv::Op::OpAtomicIAdd);
    case 0x12:
      return rmw(spv::Op::OpAtomicISub);
    case 0x14:
      return rmw(spv::Op::OpAtomicSMin);
    case 0x15:
      return rmw(spv::Op::OpAtomicUMin);
    case 0x16:
      return rmw(spv::Op::OpAtomicSMax);
    case 0x17:
      return rmw(spv::Op::OpAtomicUMax);
    case 0x18:
      return rmw(spv::Op::OpAtomicAnd);
    case 0x19:
      return rmw(spv::Op::OpAtomicOr);
    case 0x1a:
      return rmw(spv::Op::OpAtomicXor);
    case 0x1b:  // inc: wraps to 0 past the data value
      return AtomicCasLoop(t, ptr, [&](Id old) {
        return t.SelectB(t.Uge(old, data), t.U32(0), t.Add(old, t.U32(1)));
      });
    case 0x1c:  // dec: wraps to the data value below 0 or above it
      return AtomicCasLoop(t, ptr, [&](Id old) {
        return t.SelectB(
            t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                     {t.IsZero(old), t.Ult(data, old)}),
            data, t.Sub(old, t.U32(1)));
      });
    case 0x1d:  // fcmpswap: float equality, so -0 matches +0 and NaN nothing
      // Compared as bits so that denormals stay exact whatever the host's
      // float mode.
      return AtomicCasLoop(t, ptr, [&](Id old) {
        const Id same = t.LAnd(t.Eq(old, cmp), t.m.Emit(spv::Op::OpLogicalNot,
                                                        t.t_bool, {nan(old)}));
        const Id zeros = t.IsZero(t.And(t.Or(old, cmp), t.U32(0x7fffffff)));
        return t.SelectB(
            t.m.Emit(spv::Op::OpLogicalOr, t.t_bool, {same, zeros}), data, old);
      });
    case 0x1e:
    case 0x1f: {
      // fmin/fmax: a NaN operand yields the other one, and -0 orders below
      // +0. Ordered as sign-magnitude integers, denormals included.
      const bool is_min = op == 0x1e;
      const auto key = [&](Id v) {
        return t.SelectB(t.IsNonZero(t.And(v, t.U32(0x80000000u))), t.Not(v),
                         t.Or(v, t.U32(0x80000000u)));
      };
      return AtomicCasLoop(t, ptr, [&](Id old) {
        const Id data_first = is_min ? t.Ult(key(data), key(old))
                                     : t.Ult(key(old), key(data));
        Id r = t.SelectB(data_first, data, old);
        r = t.SelectB(nan(old), data, r);
        return t.SelectB(nan(data), old, r);
      });
    }
    default:
      return 0;
  }
}

}  // namespace

// Packs two 32-bit channel values (float bits, or integers) into one D16
// register.
static Id PackD16(Translator& t, Id lo, Id hi, bool integer) {
  if (integer)
    return t.Or(t.And(lo, t.U32(0xffff)), t.Shl(hi, t.U32(16)));
  return t.m.ExtInst(t.t_u, GLSLstd450PackHalf2x16,
                     {t.m.CompositeConstruct(t.t_v2, {t.m.Bitcast(t.t_f, lo),
                                                      t.m.Bitcast(t.t_f, hi)})});
}

void EmitMimg(Translator& t,
              const Inst& inst,
              StageContext& sc,
              const Id* address) {
  const u32 w0 = inst.raw[0], w1 = inst.raw[1], op = inst.opcode;
  // RDNA D16: channels travel as packed 16-bit halves, two per register.
  const bool d16 = t.rdna_sources && ((w1 >> 31) & 1);
  const u32 dmask = (w0 >> 8) & 0xF, vaddr = w1 & 0xFF;
  const u32 vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
  const MimgForm form = DecodeMimgForm(op);
  const bool gather = form.gather;
  const bool dref = form.compare;
  const bool offset = form.offset;
  const bool bias = form.bias;
  const bool pck = (op >= 0x02 && op <= 0x05) || op == 0x0a || op == 0x0b;
  // TFE / LWE append a status dword to the data: 0, every texel resident.
  const bool status = ((w0 >> 16) & 3) != 0;
  const bool unnormalized = ((w0 >> 12) & 1) != 0 && !t.rdna_sources;
  const auto finish = [&](u32 written) {
    if (status)
      t.SetVg(vdata + written, t.U32(0));
  };
  const auto addr_u = [&](u32 index) {
    return address ? address[index] : t.Vg(vaddr + index);
  };
  const auto addr_f = [&](u32 index) {
    return t.m.Bitcast(t.t_f, addr_u(index));
  };

  const bool dynamic = sc.is_cs && !sc.cs_bindless.empty() &&
                       sc.cs_bindless.count(CsBindingFor(sc, inst.pc));
  const bool bindless = dynamic || sc.bindless;
  u32 bind = StageContext::kMaxPsSamplers;
  if (!dynamic && sc.mimg_plan) {
    const auto plan_it = sc.mimg_plan->binding_by_pc.find(inst.pc);
    if (plan_it != sc.mimg_plan->binding_by_pc.end())
      bind = plan_it->second;
  }
  if (!dynamic && bind >= StageContext::kMaxPsSamplers) {
    WarnUnsupported("mimg.unplanned", op, w0, w1);
    return;
  }
  if (pck && t.rdna_sources) {
    WarnUnsupported("mimg.pck.rdna", op, w0, w1);
    return;
  }

  const u32 dim = (w0 >> 3) & 7;
  const bool is_3d = dynamic ? dim == 2 : MaskBit(sc.tex_3d_mask, bind);
  const bool is_cube = dynamic ? dim == 3 : MaskBit(t.tex_cube_mask, bind) && !is_3d;
  const bool arrayed = ((w0 & 0x4000) != 0 || is_cube) && !is_3d;
  const u32 coord_components = arrayed || is_3d ? 3u : 2u;
  const bool is_1d = dynamic ? dim == 0 || dim == 4
                             : MaskBit(sc.tex_1d_mask, bind) && !is_3d;
  const u32 addr_components = is_1d ? (arrayed ? 2u : 1u) : coord_components;
  if (is_3d && (dref || gather)) {
    NoteApproximated("mimg.3d-dref-gather", op);
    const u32 n = gather ? 4u : (dmask ? 1u : 0u);
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i, t.U32(0));
    finish(n);
    return;
  }
  const auto int_coord = [&] {
    const Id ix = t.m.Bitcast(t.t_i, addr_u(0));
    const Id iy =
        is_1d ? t.m.Bitcast(t.t_i, t.U32(0)) : t.m.Bitcast(t.t_i, addr_u(1));
    // A 3D image takes x, y, z like an array takes x, y, slice.
    return arrayed || is_3d
               ? t.m.CompositeConstruct(
                     t.m.TypeVec(t.t_i, 3),
                     {ix, iy, t.m.Bitcast(t.t_i, addr_u(is_1d ? 1 : 2))})
               : t.m.CompositeConstruct(t.m.TypeVec(t.t_i, 2), {ix, iy});
  };
  // Stores and atomics write only from live lanes.
  const auto live_only = [&](auto&& body) {
    if (!t.predicate_vector) {
      body();
      return;
    }
    const Id live = t.LaneActive(t.Exec());
    const Id write = t.m.NewBlock(), merge = t.m.NewBlock();
    t.m.SelectionMerge(merge);
    t.m.BranchConditional(live, write, merge);
    t.m.OpenBlock(write);
    body();
    t.m.Branch(merge);
    t.m.OpenBlock(merge);
  };
  // Storage images (stores, atomics) bind the whole volume of a 3D T#, so
  // (x, y, z) addresses it directly; a 1D one binds as a one-row 2D image.
  const u32 storage_kind = is_3d ? 2u : arrayed ? 1u : 0u;
  const Id dw1 = t.Sg(srsrc + 1), dw3 = t.Sg(srsrc + 3);
  const Id dfmt = t.And(t.Shr(dw1, t.U32(20)), t.U32(0x3F));
  const Id nfmt = t.And(t.Shr(dw1, t.U32(26)), t.U32(0xF));

  if (MimgIsAtomic(op)) {
    // dmask names the data size: one dword (two for cmpswap) is a 32-bit
    // atomic, twice that a 64-bit one, which no GFX7 image format holds.
    const bool swap2 = op == 0x10 || op == 0x1d;
    if (dmask == (swap2 ? 0xFu : 0x3u)) {
      EmitImageAtomic64(t, sc, op, bind, storage_kind, is_3d, arrayed,
                        int_coord(), vdata, (w0 >> 13) & 1, w0, w1,
                        live_only);
      if ((w0 >> 13) & 1)
        finish(2);
      return;
    }
    const u32 type_idx = storage_kind;
    if (!t.atomic_img_types[type_idx]) {
      t.atomic_img_types[type_idx] = t.m.TypeImage(
          t.t_u, is_3d ? spv::Dim::Dim3D : spv::Dim::Dim2D, 0, arrayed ? 1 : 0,
          0, 2, spv::ImageFormat::R32ui);
      t.atomic_img_ptrs[type_idx] = t.m.TypePointer(
          spv::StorageClass::UniformConstant, t.atomic_img_types[type_idx]);
    }
    if (!sc.atomic_tex_vars[bind]) {
      const Id var = t.m.Variable(t.atomic_img_ptrs[type_idx],
                                  spv::StorageClass::UniformConstant);
      t.m.Decorate(var, spv::Decoration::DescriptorSet, {0});
      t.m.Decorate(var, spv::Decoration::Binding,
                   {bind + sc.tex_binding_base});
      t.m.Name(var, "aimg" + base::ToString(bind + sc.tex_binding_base));
      sc.atomic_tex_vars[bind] = var;
      if (sc.iface)
        sc.iface->push_back(var);
    }
    const Id coord = int_coord();
    live_only([&] {
      const Id ptr = t.m.Emit(
          spv::Op::OpImageTexelPointer,
          t.m.TypePointer(spv::StorageClass::Image, t.t_u),
          {sc.atomic_tex_vars[bind], coord, t.U32(0)});
      const Id old = ImageAtomicOp(t, op, ptr, t.Vg(vdata),
                                   swap2 ? t.Vg(vdata + 1) : t.U32(0));
      // GLC returns the pre-op value in the first data VGPR.
      if ((w0 >> 13) & 1)
        t.SetVg(vdata, old);
    });
    if ((w0 >> 13) & 1)
      finish(1);
    return;
  }

  if (MimgIsStore(op)) {
    const u32 type_idx = storage_kind;
    if (!t.storage_img_types[type_idx]) {
      t.m.Capability(spv::Capability::StorageImageWriteWithoutFormat);
      t.storage_img_types[type_idx] = t.m.TypeImage(
          t.t_f, is_3d ? spv::Dim::Dim3D : spv::Dim::Dim2D, 0, arrayed ? 1 : 0,
          0, 2, spv::ImageFormat::Unknown);
      t.storage_img_ptrs[type_idx] = t.m.TypePointer(
          spv::StorageClass::UniformConstant, t.storage_img_types[type_idx]);
    }
    if (!sc.tex_vars[bind]) {
      const Id var = t.m.Variable(t.storage_img_ptrs[type_idx],
                                  spv::StorageClass::UniformConstant);
      t.m.Decorate(var, spv::Decoration::DescriptorSet, {0});
      t.m.Decorate(var, spv::Decoration::Binding,
                   {bind + sc.tex_binding_base});
      t.m.Name(var, "img" + base::ToString(bind + sc.tex_binding_base));
      sc.tex_vars[bind] = var;
      sc.tex_types[bind] = type_idx;
    }
    const Id coord = int_coord();
    Id components[4] = {t.F32(0.f), t.F32(0.f), t.F32(0.f), t.F32(1.f)};
    u32 source = 0;
    for (u32 channel = 0; channel < 4; channel++) {
      if (!(dmask & (1u << channel)))
        continue;
      if (d16) {
        const Id pair = t.m.ExtInst(t.t_v2, GLSLstd450UnpackHalf2x16,
                                    {t.Vg(vdata + source / 2)});
        components[channel] = t.m.CompositeExtract(t.t_f, pair, source & 1);
        source++;
        continue;
      }
      const Id raw = t.Vg(vdata + source++);
      // _pck data is the format's raw channel bits, not values to convert.
      components[channel] =
          pck ? t.m.Bitcast(t.t_f,
                            RawToChannel(t, raw, nfmt,
                                         ImageChannelBits(t, dfmt, channel),
                                         channel < 3))
              : t.m.Bitcast(t.t_f, raw);
    }
    const Id texel = t.m.CompositeConstruct(
        t.t_v4, {components[0], components[1], components[2], components[3]});
    const Id image = t.m.Load(t.storage_img_types[type_idx], sc.tex_vars[bind]);
    live_only(
        [&] { t.m.EmitVoid(spv::Op::OpImageWrite, {image, coord, texel}); });
    return;
  }

  u32 dynamic_type = 0;
  u32& texture_type = dynamic ? dynamic_type : sc.tex_types[bind];
  if (dynamic || (!sc.tex_vars[bind] && !(bindless && texture_type))) {
    const bool int_img = !dref && MaskBit(sc.tex_uint_mask, bind);
    const u32 type_idx = (arrayed ? 1u : 0u) | (dref ? 2u : 0u) |
                         (is_3d ? 4u : 0u) | (int_img ? 8u : 0u);
    if (!t.img_types[type_idx]) {
      t.img_types[type_idx] = t.m.TypeImage(
          int_img ? t.t_u : t.t_f, is_3d ? spv::Dim::Dim3D : spv::Dim::Dim2D,
          dref ? 1 : 0, arrayed ? 1 : 0, 0, 1, spv::ImageFormat::Unknown);
      t.sampled_types[type_idx] = t.m.TypeSampledImage(t.img_types[type_idx]);
      t.sampled_ptrs[type_idx] = t.m.TypePointer(
          spv::StorageClass::UniformConstant, t.sampled_types[type_idx]);
    }
    if (!bindless) {
      const Id var = t.m.Variable(t.sampled_ptrs[type_idx],
                                  spv::StorageClass::UniformConstant);
      t.m.Decorate(var, spv::Decoration::DescriptorSet, {0});
      t.m.Decorate(var, spv::Decoration::Binding,
                   {bind + sc.tex_binding_base});
      t.m.Name(var, "tex" + base::ToString(bind + sc.tex_binding_base));
      sc.tex_vars[bind] = var;
    }
    texture_type = type_idx | 0x100u;
  }
  const u32 type_idx = texture_type & 0xFFu;
  const Id img_ty = t.img_types[type_idx];
  const Id si =
      bindless
          ? BindlessSampledImage(t, sc, type_idx, ((w1 >> 16) & 0x1F) * 4,
                                 op < 0x20 ? ~0u : ((w1 >> 21) & 0x1F) * 4, dref)
          : t.m.Load(t.sampled_types[type_idx], sc.tex_vars[bind]);
  const bool int_img = (type_idx & 8u) != 0;
  const Id comp_ty = int_img ? t.t_u : t.t_f;
  const Id texel_ty = int_img ? t.m.TypeVec(t.t_u, 4) : t.t_v4;
  const u32 dims = is_3d ? 3u : 2u;  // of the Vulkan image (1D binds as 2D)
  const Id dims_f_ty = dims == 3 ? t.t_v3 : t.t_v2;

  if (op == 0x0e) {
    t.RequireImageQuery();
    const Id img = t.m.Emit(spv::Op::OpImage, img_ty, {si});
    const Id levels = t.m.Emit(spv::Op::OpImageQueryLevels, t.t_u, {img});
    const Id lod = t.UMin(addr_u(0), t.Sub(t.UMax(levels, t.U32(1)), t.U32(1)));
    const Id size_ty = t.m.TypeVec(t.t_u, coord_components);
    const Id size = t.m.Emit(spv::Op::OpImageQuerySizeLod, size_ty, {img, lod});
    const Id comps[4] = {
        t.m.CompositeExtract(t.t_u, size, 0),
        t.m.CompositeExtract(t.t_u, size, 1),
        coord_components == 3 ? t.m.CompositeExtract(t.t_u, size, 2) : t.U32(1),
        levels,
    };
    u32 out = 0;
    for (int i = 0; i < 4; i++)
      if (dmask & (1 << i))
        t.SetVg(vdata + out++, comps[i]);
    finish(out);
    return;
  }

  if (op <= 0x05) {
    // image_load, _mip, and their _pck / _pck_sgn forms.
    const bool mip_op = op == 0x01 || op == 0x04 || op == 0x05;
    const Id img = t.m.Emit(spv::Op::OpImage, img_ty, {si});
    Id lod = t.U32(0);
    if (mip_op) {
      t.RequireImageQuery();
      const Id levels = t.m.Emit(spv::Op::OpImageQueryLevels, t.t_u, {img});
      lod = t.UMin(addr_u(addr_components), t.Sub(levels, t.U32(1)));
    }
    const Id texel = t.m.Emit(
        spv::Op::OpImageFetch, texel_ty,
        {img, int_coord(), static_cast<u32>(spv::ImageOperandsMask::Lod), lod});
    u32 out = 0;
    for (u32 i = 0; i < 4; i++) {
      if (!(dmask & (1u << i)))
        continue;
      Id value = int_img ? t.m.CompositeExtract(t.t_u, texel, i)
                         : t.m.Bitcast(t.t_u, t.m.CompositeExtract(
                                                  t.t_f, texel, i));
      if (pck) {
        // The view applied the T#'s DST_SEL: undo the conversion of whichever
        // channel this component came from.
        const Id sel = t.And(t.Shr(dw3, t.U32(3 * i)), t.U32(7));
        const Id src = t.And(sel, t.U32(3));
        Id bits = ImageChannelBits(t, dfmt, i);
        Id color = t.m.ConstBool(i < 3);
        for (u32 c = 0; c < 4; c++) {
          const Id from_c = t.LAnd(t.Uge(sel, t.U32(4)), t.Eq(src, t.U32(c)));
          bits = t.SelectB(from_c, ImageChannelBits(t, dfmt, c), bits);
          color = t.m.Emit(spv::Op::OpSelect, t.t_bool,
                           {from_c, t.m.ConstBool(c < 3), color});
        }
        const bool sign = op == 0x03 || op == 0x05;
        value = t.SelectB(color,
                          ChannelToRaw(t, value, int_img, nfmt, bits, true, sign),
                          ChannelToRaw(t, value, int_img, nfmt, bits, false,
                                       sign));
        // Unconverted data selects the constants as integers.
        value = t.SelectB(t.Ult(sel, t.U32(4)),
                          t.SelectB(t.Eq(sel, t.U32(1)), t.U32(1), t.U32(0)),
                          value);
      }
      t.SetVg(vdata + out++, value);
    }
    finish(out);
    return;
  }

  if (!form.sample && !form.gather && !form.get_lod) {
    WarnUnsupported("mimg", op, w0, w1);
    return;
  }

  // [offset] [bias] [z-compare] [derivatives] coordinates [lod | clamp]
  u32 next = 0;
  const u32 offset_index = offset ? next++ : 0;
  const u32 bias_index = bias ? next++ : 0;
  const u32 dref_index = dref ? next++ : 0;
  // User derivatives: d/dx of each coordinate, then d/dy. A cube's are of its
  // face coordinates, two per direction.
  const u32 deriv_dims = is_1d ? 1u : (is_3d ? 3u : 2u);
  const u32 deriv_index = next;
  if (form.derivs)
    next += deriv_dims * 2;
  const u32 body_index = next;
  const u32 lod_index = body_index + addr_components;

  // The texture unit addresses with 0 where a coordinate is NaN.
  const auto not_nan = [&](Id v) {
    return t.SelectF(t.m.Emit(spv::Op::OpIsNan, t.t_bool, {v}), t.F32(0.f), v);
  };
  Id x = not_nan(addr_f(body_index));
  Id y = is_1d ? t.F32(0.5f) : not_nan(addr_f(body_index + 1));
  // A GCN cube is sampled as the 2D array of its faces: the shader's
  // coordinates are face coordinates + 1 and its slice is face + 8 * cube.
  // The T# names a cube even where the bind-time mask could not.
  Id cube = t.m.ConstBool(is_cube);
  if (!is_cube && arrayed && !t.rdna_sources)
    cube = t.Eq(t.Shr(dw3, t.U32(28)), t.U32(11));
  if (is_cube || (arrayed && !t.rdna_sources)) {
    x = t.SelectF(cube, t.FSub(x, t.F32(1.f)), x);
    y = t.SelectF(cube, t.FSub(y, t.F32(1.f)), y);
  }
  const Id dw2 = t.Sg(srsrc + 2);
  const Id base_level = t.And(t.Shr(dw3, t.U32(12)), t.U32(0xF));
  // The T#'s own extent of one axis at its base level.
  const auto tsharp_extent = [&](u32 shift) {
    const Id extent =
        t.Add(t.And(t.Shr(dw2, t.U32(shift)), t.U32(0x3FFF)), t.U32(1));
    return t.UMax(t.Shr(extent, base_level), t.U32(1));
  };
  if (unnormalized) {
    // UNORM addresses in texels of the T#'s base level.
    x = t.FDiv(x, t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {tsharp_extent(0)}));
    if (!is_1d)
      y = t.FDiv(y,
                 t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {tsharp_extent(14)}));
  }
  Id scale_x = 0, scale_y = 0;
  if (sc.gcn_tsharp && !is_3d) {
    // The bound view can be larger than the T# (a render target standing in
    // for a smaller texture): address within the T#'s part of it.
    t.RequireImageQuery();
    const Id image = t.m.Emit(spv::Op::OpImage, img_ty, {si});
    const Id size =
        t.m.Emit(spv::Op::OpImageQuerySizeLod,
                 t.m.TypeVec(t.t_u, coord_components), {image, t.U32(0)});
    const auto axis = [&](u32 shift, u32 comp) {
      const Id tex = tsharp_extent(shift);
      const Id img = t.m.CompositeExtract(t.t_u, size, comp);
      const Id ratio = t.FDiv(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {tex}),
                              t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {img}));
      return t.SelectF(t.m.Emit(spv::Op::OpULessThan, t.t_bool, {tex, img}),
                       ratio, t.F32(1.f));
    };
    scale_x = axis(0, 0);
    x = t.FMul(x, scale_x);
    if (!is_1d) {
      scale_y = axis(14, 1);
      y = t.FMul(y, scale_y);
    }
  }
  Id offset_xyz[3] = {};
  if (offset) {
    const Id packed = t.m.Bitcast(t.t_i, addr_u(offset_index));
    for (u32 i = 0; i < 3; i++)
      offset_xyz[i] = t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_i,
                               {packed, t.U32(8 * i), t.U32(6)});
    if (is_1d)
      offset_xyz[1] = t.m.Bitcast(t.t_i, t.U32(0));
  }
  // Level 0 forms take their offset as a coordinate shift; a gather that is
  // not at level 0 is assembled from texels below, which apply it there.
  const bool shift_offset = offset && form.lz;
  if (shift_offset) {
    t.RequireImageQuery();
    const Id image = t.m.Emit(spv::Op::OpImage, img_ty, {si});
    const Id size_ty = t.m.TypeVec(t.t_u, coord_components);
    const Id size =
        t.m.Emit(spv::Op::OpImageQuerySizeLod, size_ty, {image, t.U32(0)});
    const Id sx = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                           {t.m.CompositeExtract(t.t_u, size, 0)});
    const Id sy = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                           {t.m.CompositeExtract(t.t_u, size, 1)});
    x = t.FAdd(x, t.FDiv(t.m.Emit(spv::Op::OpConvertSToF, t.t_f,
                                  {offset_xyz[0]}),
                         sx));
    if (!is_1d)
      y = t.FAdd(y, t.FDiv(t.m.Emit(spv::Op::OpConvertSToF, t.t_f,
                                    {offset_xyz[1]}),
                           sy));
  }
  Id slice = coord_components == 3
                 ? not_nan(addr_f(body_index + (is_1d ? 1 : 2)))
                 : 0;
  if (slice && !is_3d && !t.rdna_sources) {
    const Id index = t.m.Emit(
        spv::Op::OpConvertFToU, t.t_u,
        {t.Ext1(GLSLstd450Floor,
                t.Ext2(GLSLstd450FMax, t.FAdd(slice, t.F32(.5f)), t.F32(0.f)))});
    const Id layer = t.Add(t.Mul(t.Shr(index, t.U32(3)), t.U32(6)),
                           t.And(index, t.U32(7)));
    slice = t.SelectF(cube, t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {layer}),
                      slice);
  }
  const auto coord_at = [&](Id cx, Id cy) {
    return coord_components == 3
               ? t.m.CompositeConstruct(t.t_v3, {cx, cy, slice})
               : t.m.CompositeConstruct(t.t_v2, {cx, cy});
  };
  const Id uv = coord_at(x, y);
  // The coordinates the level of detail derives from: no array layer.
  const Id lod_coord =
      dims == 3 ? t.m.CompositeConstruct(t.t_v3, {x, y, slice})
                : t.m.CompositeConstruct(t.t_v2, {x, y});
  const Id dref_value = dref ? addr_f(dref_index) : 0;
  const Id bias_value = bias ? addr_f(bias_index) : 0;
  const Id clamp_value = form.clamp ? addr_f(lod_index) : 0;

  const bool fragment = sc.is_ps;
  const bool compute = sc.is_cs;
  const auto image = [&] { return t.m.Emit(spv::Op::OpImage, img_ty, {si}); };
  const auto level0_size = [&](Id out[3]) {
    t.RequireImageQuery();
    const Id size = t.m.Emit(spv::Op::OpImageQuerySizeLod,
                             t.m.TypeVec(t.t_u, coord_components),
                             {image(), t.U32(0)});
    for (u32 i = 0; i < dims; i++)
      out[i] = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                        {t.m.CompositeExtract(t.t_u, size, i)});
  };
  const auto vec = [&](const Id* c) {
    return dims == 3 ? t.m.CompositeConstruct(t.t_v3, {c[0], c[1], c[2]})
                     : t.m.CompositeConstruct(t.t_v2, {c[0], c[1]});
  };
  // Gradients of the normalized coordinates: the user's (_d / _cd, scaled
  // like the coordinates), else outside a pixel shader the quad's.
  Id ddx[3] = {t.F32(0.f), t.F32(0.f), t.F32(0.f)};
  Id ddy[3] = {t.F32(0.f), t.F32(0.f), t.F32(0.f)};
  const bool have_grads = form.derivs || (compute && form.Implicit());
  if (form.derivs) {
    for (u32 i = 0; i < deriv_dims; i++) {
      const Id scale = i == 0 ? scale_x : i == 1 ? scale_y : 0;
      const auto scaled = [&](Id v) { return scale ? t.FMul(v, scale) : v; };
      ddx[i] = scaled(addr_f(deriv_index + i));
      ddy[i] = scaled(addr_f(deriv_index + deriv_dims + i));
    }
  } else if (have_grads) {
    const Id coords[3] = {x, is_1d ? t.F32(0.5f) : y, slice};
    for (u32 i = 0; i < dims; i++)
      QuadDerivatives(t, sc, coords[i], &ddx[i], &ddy[i]);
  }
  if (have_grads && bias) {
    // A bias of b is the LOD of a footprint 2^b times larger.
    const Id scale = t.Ext1(GLSLstd450Exp2, bias_value);
    for (u32 i = 0; i < dims; i++) {
      ddx[i] = t.FMul(ddx[i], scale);
      ddy[i] = t.FMul(ddy[i], scale);
    }
  }
  const auto grad_lod = [&] {
    Id size[3];
    level0_size(size);
    return LodFromGradients(t, ddx, ddy, size, dims);
  };
  // The LOD of an implicit form in a pixel shader, as the hardware derives it
  // (bias included).
  const auto query_lod = [&] {
    t.RequireImageQuery();
    const Id q = t.m.Emit(spv::Op::OpImageQueryLod, t.t_v2, {si, lod_coord});
    Id lod = t.m.CompositeExtract(t.t_f, q, 1);
    if (bias)
      lod = t.FAdd(lod, bias_value);
    return lod;
  };

  const u32 kBias = static_cast<u32>(spv::ImageOperandsMask::Bias);
  const u32 kLod = static_cast<u32>(spv::ImageOperandsMask::Lod);
  const u32 kGrad = static_cast<u32>(spv::ImageOperandsMask::Grad);
  const auto sample = [&](Id coord, u32 mask, base::Vector<Id> args) {
    base::Vector<Id> ops{si, coord};
    if (dref)
      ops.push_back(dref_value);
    if (mask) {
      ops.push_back(mask);
      ops.insert(ops.end(), args.begin(), args.end());
    }
    const bool explicit_lod = (mask & (kLod | kGrad)) != 0;
    const spv::Op opcode =
        dref ? (explicit_lod ? spv::Op::OpImageSampleDrefExplicitLod
                             : spv::Op::OpImageSampleDrefImplicitLod)
             : (explicit_lod ? spv::Op::OpImageSampleExplicitLod
                             : spv::Op::OpImageSampleImplicitLod);
    return t.m.Emit(opcode, dref ? t.t_f : texel_ty, ops);
  };
  const u32 texel_n = dref ? 1u : 4u;
  const Id texel_comp_ty = dref ? t.t_f : comp_ty;
  // The level the sampler reads for LOD `lambda` (relative to the view's
  // base level; unless `biased`, still without the sampler's LOD bias): the
  // S#'s bias and MIN/MAX_LOD applied, clamped to the view's levels.
  struct LevelPick {
    Id level, top, mip_filter, sampler_bias;
  };
  const auto pick_level = [&](Id lambda, bool biased) {
    t.RequireImageQuery();
    const u32 ssamp = ((w1 >> 21) & 0x1F) * 4;
    const Id s1 = t.Sg(ssamp + 1), s2 = t.Sg(ssamp + 2);
    const auto fixed8 = [&](Id v) {
      return t.FMul(t.m.Emit(spv::Op::OpConvertSToF, t.t_f, {v}),
                    t.F32(1.f / 256.f));
    };
    LevelPick p;
    p.sampler_bias = fixed8(t.m.Emit(
        spv::Op::OpShiftRightArithmetic, t.t_i,
        {t.m.Bitcast(t.t_i, t.Shl(s2, t.U32(18))), t.U32(18)}));
    const Id min_lod = fixed8(t.m.Bitcast(t.t_i, t.And(s1, t.U32(0xFFF))));
    const Id max_lod = t.Ext2(
        GLSLstd450FMax, min_lod,
        fixed8(t.m.Bitcast(t.t_i, t.And(t.Shr(s1, t.U32(12)), t.U32(0xFFF)))));
    p.mip_filter = t.And(t.Shr(s2, t.U32(26)), t.U32(3));
    Id level = biased ? lambda : t.FAdd(lambda, p.sampler_bias);
    level = t.m.ExtInst(t.t_f, GLSLstd450NClamp, {level, min_lod, max_lod});
    const Id levels = t.m.Emit(spv::Op::OpImageQueryLevels, t.t_u, {image()});
    p.top = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                     {t.Sub(t.UMax(levels, t.U32(1)), t.U32(1))});
    p.level = t.m.ExtInst(t.t_f, GLSLstd450NClamp, {level, t.F32(0.f), p.top});
    return p;
  };
  // Vulkan takes no run-time offset on a sample that is not a gather. Shift
  // the coordinates by the offset in texels of each level read instead: the
  // nearest level, or the two around it blended, per the S#'s mip filter.
  const auto offset_sample = [&](Id lambda, bool biased) {
    const LevelPick pick = pick_level(lambda, biased);
    const Id level = pick.level, top = pick.top;
    const Id mip_filter = pick.mip_filter, sampler_bias = pick.sampler_bias;
    const Id lower = t.Ext1(GLSLstd450Floor, level);
    const Id nearest = t.SelectF(t.IsZero(mip_filter), t.F32(0.f),
                                 t.Ext1(GLSLstd450Floor,
                                        t.FAdd(level, t.F32(.5f))));
    const auto at_level = [&](Id l) {
      const Id size = t.m.Emit(
          spv::Op::OpImageQuerySizeLod, t.m.TypeVec(t.t_u, coord_components),
          {image(), t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {l})});
      const auto shifted = [&](Id c, u32 axis) {
        const Id extent = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                                   {t.m.CompositeExtract(t.t_u, size, axis)});
        return t.FAdd(c, t.FDiv(t.m.Emit(spv::Op::OpConvertSToF, t.t_f,
                                         {offset_xyz[axis]}),
                                extent));
      };
      const Id sx = shifted(x, 0), sy = is_1d ? y : shifted(y, 1);
      const Id coord =
          is_3d ? t.m.CompositeConstruct(t.t_v3, {sx, sy, shifted(slice, 2)})
                : coord_at(sx, sy);
      // The sampler adds its bias to an explicit LOD too.
      return sample(coord, kLod, {t.FSub(l, sampler_bias)});
    };
    const Id point = at_level(nearest);
    if (int_img)
      return point;
    const Id below = at_level(lower);
    const Id above = at_level(t.Ext2(GLSLstd450FMin,
                                     t.FAdd(lower, t.F32(1.f)), top));
    const Id frac = t.FSub(level, lower);
    const Id weight = dref ? frac
                           : t.m.CompositeConstruct(t.t_v4,
                                                    {frac, frac, frac, frac});
    const Id blended = t.m.ExtInst(dref ? t.t_f : t.t_v4, GLSLstd450FMix,
                                   {below, above, weight});
    return SelectVec(t, t.Eq(mip_filter, t.U32(2)), blended, point,
                     texel_comp_ty, texel_n);
  };

  Id texel;
  if (form.get_lod) {
    // {LOD clamped to the view's levels, raw LOD}.
    Id lod_x = t.F32(0.f), lod_y = t.F32(0.f);
    if (fragment) {
      t.RequireImageQuery();
      const Id q = t.m.Emit(spv::Op::OpImageQueryLod, t.t_v2, {si, lod_coord});
      lod_x = t.m.CompositeExtract(t.t_f, q, 0);
      lod_y = t.m.CompositeExtract(t.t_f, q, 1);
    } else if (compute) {
      lod_y = grad_lod();
      const Id levels = t.m.Emit(spv::Op::OpImageQueryLevels, t.t_u, {image()});
      const Id top = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                              {t.Sub(t.UMax(levels, t.U32(1)), t.U32(1))});
      lod_x = t.m.ExtInst(t.t_f, GLSLstd450NClamp, {lod_y, t.F32(0.f), top});
    }
    // A vertex shader's lanes are no pixel quad: the hardware lands on 0.
    const Id comps[4] = {lod_x, lod_y, t.F32(0.f), t.F32(0.f)};
    u32 out = 0;
    for (u32 i = 0; i < 4; i++)
      if (dmask & (1u << i))
        t.SetVgF(vdata + out++, comps[i]);
    finish(out);
    return;
  } else if (gather && form.lz) {
    texel = dref ? t.m.Emit(spv::Op::OpImageDrefGather, t.t_v4,
                            {si, uv, dref_value})
                 : [&] {
                     u32 component = 0;
                     while (component < 3 && !(dmask & (1u << component)))
                       component++;
                     return t.m.Emit(spv::Op::OpImageGather, texel_ty,
                                     {si, uv, t.U32(component)});
                   }();
  } else if (gather) {
    // Vulkan gathers only from the base level. Elsewhere, gather the 2x2
    // footprint at the selected level from four point samples at its texel
    // centres, which return those texels exactly whatever the filter, with
    // the sampler's addressing.
    Id lambda = t.F32(0.f);
    bool biased = false;
    if (form.lod) {
      lambda = addr_f(lod_index);
    } else if (fragment) {
      lambda = query_lod();  // Vulkan's includes the sampler bias
      biased = true;
    } else if (compute) {
      lambda = grad_lod();
    }
    if (form.clamp)
      lambda = t.Ext2(GLSLstd450NMax, lambda, clamp_value);
    const LevelPick pick = pick_level(lambda, biased);
    // One level: the nearest, or the base one under mip filter NONE.
    const Id mip = t.SelectB(
        t.IsZero(pick.mip_filter), t.U32(0),
        t.m.Emit(spv::Op::OpConvertFToU, t.t_u,
                 {t.Ext1(GLSLstd450Floor, t.FAdd(pick.level, t.F32(.5f)))}));
    // The sampler adds its bias to an explicit LOD too.
    const Id mip_f = t.FSub(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {mip}),
                            pick.sampler_bias);
    const Id size = t.m.Emit(spv::Op::OpImageQuerySizeLod,
                             t.m.TypeVec(t.t_u, coord_components),
                             {image(), mip});
    const Id w = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                          {t.m.CompositeExtract(t.t_u, size, 0)});
    const Id h = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                          {t.m.CompositeExtract(t.t_u, size, 1)});
    Id i0 = t.Ext1(GLSLstd450Floor, t.FSub(t.FMul(x, w), t.F32(.5f)));
    Id j0 = t.Ext1(GLSLstd450Floor, t.FSub(t.FMul(y, h), t.F32(.5f)));
    if (offset) {
      i0 = t.FAdd(i0, t.m.Emit(spv::Op::OpConvertSToF, t.t_f, {offset_xyz[0]}));
      j0 = t.FAdd(j0, t.m.Emit(spv::Op::OpConvertSToF, t.t_f, {offset_xyz[1]}));
    }
    u32 component = 0;
    while (component < 3 && !(dmask & (1u << component)))
      component++;
    // Result order: (i0, j1), (i1, j1), (i1, j0), (i0, j0).
    static constexpr u32 kCorner[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
    Id parts[4];
    for (u32 k = 0; k < 4; k++) {
      const Id cx = t.FDiv(t.FAdd(i0, t.F32(kCorner[k][0] + .5f)), w);
      const Id cy = t.FDiv(t.FAdd(j0, t.F32(kCorner[k][1] + .5f)), h);
      const Id s = sample(coord_at(cx, cy), kLod, {mip_f});
      parts[k] = dref ? s : t.m.CompositeExtract(comp_ty, s, component);
    }
    texel = t.m.CompositeConstruct(dref ? t.t_v4 : texel_ty,
                                   {parts[0], parts[1], parts[2], parts[3]});
  } else if (offset && !form.lz) {
    Id lambda = t.F32(0.f);
    bool biased = false;
    if (form.lod) {
      lambda = addr_f(lod_index);
    } else if (have_grads) {
      lambda = grad_lod();
    } else if (fragment) {
      lambda = query_lod();  // Vulkan's includes the sampler bias
      biased = true;
    }
    if (form.clamp)
      lambda = t.Ext2(GLSLstd450NMax, lambda, clamp_value);
    texel = offset_sample(lambda, biased);
  } else if (form.lz) {
    texel = sample(uv, kLod, {t.F32(0.f)});
  } else if (form.lod) {
    texel = sample(uv, kLod, {addr_f(lod_index)});
  } else if (have_grads) {
    texel = sample(uv, kGrad, {vec(ddx), vec(ddy)});
    if (form.clamp)
      texel = SelectVec(t, t.FLt(grad_lod(), clamp_value),
                        sample(uv, kLod, {clamp_value}), texel,
                        texel_comp_ty, texel_n);
  } else if (fragment) {
    texel = bias ? sample(uv, kBias, {bias_value})
                 : sample(uv, 0, {});
    if (form.clamp)
      texel = SelectVec(t, t.FLt(query_lod(), clamp_value),
                        sample(uv, kLod, {clamp_value}), texel,
                        texel_comp_ty, texel_n);
  } else {
    // A vertex shader's lanes are no pixel quad: implicit forms sample
    // level 0, or the clamp above it.
    const Id lod = form.clamp ? t.Ext2(GLSLstd450FMax, clamp_value, t.F32(0.f))
                              : t.F32(0.f);
    texel = sample(uv, kLod, {lod});
  }

  if (!dref && !gather && (kGpuPstex == 0 || bind == (u32)(kGpuPstex - 1)) &&
      t.last_texel_var) {
    Id v = texel;
    if (int_img) {
      Id c[4];
      for (u32 i = 0; i < 4; i++)
        c[i] = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                        {t.m.CompositeExtract(t.t_u, texel, i)});
      v = t.m.CompositeConstruct(t.t_v4, {c[0], c[1], c[2], c[3]});
    }
    t.m.Store(t.last_texel_var, v);
    t.last_texel = t.last_texel_var;
  }

  if (kDebugUv != 0.f && !dref && !gather && !int_img)
    texel = t.m.CompositeConstruct(
        t.t_v4, {t.FMul(x, t.F32(kDebugUv)), t.FMul(y, t.F32(kDebugUv)),
                 t.F32(0.f), t.F32(1.f)});

  const bool int_texel = int_img && !dref;
  // Packs `values` into D16 registers, or writes them a dword each.
  const auto write_values = [&](const base::Vector<Id>& values) {
    if (!d16) {
      for (u32 k = 0; k < values.size(); k++)
        t.SetVg(vdata + k, values[k]);
      finish(static_cast<u32>(values.size()));
      return;
    }
    for (u32 k = 0; k < values.size(); k += 2)
      t.SetVg(vdata + k / 2,
              PackD16(t, values[k],
                      k + 1 < values.size() ? values[k + 1] : t.U32(0),
                      int_texel));
    finish(static_cast<u32>(values.size() + 1) / 2);
  };
  if (gather) {
    base::Vector<Id> values;
    for (int i = 0; i < 4; i++)
      values.push_back(
          int_texel ? t.m.CompositeExtract(t.t_u, texel, i)
                    : t.m.Bitcast(t.t_u, t.m.CompositeExtract(t.t_f, texel, i)));
    write_values(values);
    return;
  }
  if (dref) {
    // The compare result lands in every requested channel's slot.
    base::Vector<Id> values;
    for (u32 i = 0; i < 4; i++)
      if (dmask & (1u << i))
        values.push_back(t.m.Bitcast(t.t_u, texel));
    write_values(values);
    return;
  }
  base::Vector<Id> values;
  for (int i = 0; i < 4; i++)
    if (dmask & (1 << i))
      values.push_back(
          int_img ? t.m.CompositeExtract(t.t_u, texel, i)
                  : t.m.Bitcast(t.t_u, t.m.CompositeExtract(t.t_f, texel, i)));
  write_values(values);
}

namespace {

u32 GfxMubufLoadDwords(u32 op) {
  if (op <= 0x03)
    return op + 1;
  if (op >= 0x08 && op <= 0x0b)
    return 1;
  if (op == 0x0c)
    return 1;
  if (op == 0x0d)
    return 2;
  if (op == 0x0e)
    return 4;
  if (op == 0x0f)
    return 3;
  return 0;
}

u32 GfxMtbufLoadDwords(u32 opcode) {
  return opcode <= 0x03 ? opcode + 1 : 0;
}

// Stores (format, byte, short, dword..x4) and atomics.
bool GfxMubufWrites(u32 op) {
  AtomicOp kind;
  bool wide;
  return (op >= 0x04 && op <= 0x07) || op == 0x18 || op == 0x1a ||
         (op >= 0x1c && op <= 0x1f) || DecodeVmemAtomic(op, &kind, &wide);
}

bool GfxMtbufWrites(u32 opcode) {
  return opcode >= 0x04 && opcode <= 0x07;
}

}  // namespace

void PlanGfxBuffers(const Program& program,
                    u32 first_binding,
                    const base::HashSet<u32>* claimed,
                    base::Vector<ShaderBuffer>& buffers,
                    base::HashMap<u32, u32>& bindings,
                    const u8* reachable,
                    u32 binding_limit) {
  if (!binding_limit)
    binding_limit = MaxGfxBuffers();
  struct ScalarLoad {
    u32 sgpr;
    u32 dwords;
    u32 version;
  };
  base::Vector<ScalarLoad> loads;
  const auto descriptor_version = [&](u32 sgpr) {
    for (auto it = loads.rbegin(); it != loads.rend(); ++it)
      if (sgpr >= it->sgpr && sgpr + 4 <= it->sgpr + it->dwords)
        return it->version;
    return UINT32_MAX;
  };

  base::HashMap<u64, u32> binding_by_descriptor;
  u32 index = 0;
  for (const Inst& inst : program) {
    const u32 inst_idx = index++;
    if (reachable && !reachable[inst_idx])
      continue;
    const u32 w = inst.raw[0];
    if (inst.enc == Enc::kSmrd) {
      const u32 n = SmrdDwordCount(inst.opcode);
      if (!n)
        continue;
      const u32 sdst = (w >> 15) & 0x7F;
      loads.erase(base::RemoveIf(loads.begin(), loads.end(),
                                 [&](const ScalarLoad& ld) {
                                   return sdst < ld.sgpr + ld.dwords &&
                                          ld.sgpr < sdst + n;
                                 }),
                  loads.end());
      loads.push_back({sdst, n, inst_idx});
      continue;
    }
    if (inst.enc != Enc::kMubuf && inst.enc != Enc::kMtbuf)
      continue;
    const bool load = inst.enc == Enc::kMubuf
                          ? GfxMubufLoadDwords((w >> 18) & 0x7F) != 0
                          : GfxMtbufLoadDwords(inst.opcode) != 0;
    const bool write = inst.enc == Enc::kMubuf
                           ? GfxMubufWrites((w >> 18) & 0x7F)
                           : GfxMtbufWrites(inst.opcode);
    if (!load && !write)
      continue;
    if (claimed && claimed->count(inst.pc))
      continue;
    const u32 srsrc = ((inst.raw[1] >> 16) & 0x1F) * 4;
    const u64 key = static_cast<u64>(srsrc) |
                    (static_cast<u64>(descriptor_version(srsrc)) << 8);
    const auto found = binding_by_descriptor.find(key);
    if (found != binding_by_descriptor.end()) {
      bindings[inst.pc] = found->second;
      for (ShaderBuffer& buffer : buffers)
        if (buffer.binding == found->second)
          buffer.written |= write;
      continue;
    }
    const u32 binding = first_binding + static_cast<u32>(buffers.size());
    if (binding >= binding_limit) {
      WarnUnsupported("mubuf.binding-count", binding + 1);
      continue;
    }
    binding_by_descriptor[key] = binding;
    bindings[inst.pc] = binding;
    ShaderBuffer buffer{binding, srsrc, inst.pc};
    buffer.written = write;
    buffers.push_back(buffer);
  }
}

namespace {

template <typename Body>
void IfGfxWrite(Translator& t, Id cond, const Body& body) {
  const Id run = t.m.NewBlock(), done = t.m.NewBlock();
  t.m.SelectionMerge(done);
  t.m.BranchConditional(cond, run, done);
  t.m.OpenBlock(run);
  body();
  t.m.Branch(done);
  t.m.OpenBlock(done);
}

// A 64-bit view of a graphics buffer binding for the _x2 atomics.
Id GfxSsbo64Ptr(Translator& t, u32 binding, Id qword) {
  t.m.Capability(spv::Capability::Int64);
  const Id u64 = t.m.TypeInt(64, false);
  Id& var = t.gfx_buf64_vars[binding];
  if (!var) {
    const Id block = t.EnsureRawBlockType(64);
    var = t.m.Variable(t.m.TypePointer(spv::StorageClass::StorageBuffer, block),
                       spv::StorageClass::StorageBuffer);
    t.m.Decorate(var, spv::Decoration::DescriptorSet, {2});
    t.m.Decorate(var, spv::Decoration::Binding, {binding});
    t.m.Name(var, "rawbuf64_" + base::ToString(binding));
  }
  return t.m.AccessChain(t.m.TypePointer(spv::StorageClass::StorageBuffer, u64),
                         var, {t.U32(0), qword});
}

}  // namespace

// Buffer stores and atomics in a vertex or pixel shader. The binding is a
// writable copy of the guest bytes the renderer stages before the draw and
// publishes after it; an inactive lane does nothing and an access past the
// guest bytes is dropped (an atomic returns 0), as the hardware drops it.
// A helper invocation of a pixel quad: its stores are discarded and its
// atomics return undefined values, so a compare-exchange loop there would
// never finish. Helpers skip buffer writes altogether.
Id IsHelper(Translator& t, StageContext& sc) {
  if (!sc.is_ps)
    return t.m.ConstBool(false);
  if (!sc.helper_var) {
    sc.helper_var = t.m.Variable(
        t.m.TypePointer(spv::StorageClass::Input, t.t_bool),
        spv::StorageClass::Input);
    t.m.Decorate(sc.helper_var, spv::Decoration::BuiltIn,
                 {static_cast<u32>(spv::BuiltIn::HelperInvocation)});
    t.m.Name(sc.helper_var, "helper_invocation");
    sc.iface->push_back(sc.helper_var);
  }
  return t.m.Load(t.t_bool, sc.helper_var);
}

namespace {

void EmitGfxBufferWrite(Translator& t,
                        const Inst& inst,
                        StageContext& sc,
                        u32 binding) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const bool mtbuf = inst.enc == Enc::kMtbuf;
  const u32 op = mtbuf ? inst.opcode : (w >> 18) & 0x7F;
  const u32 inst_offset = w & 0xFFF;
  const bool offen = (w >> 12) & 1, idxen = (w >> 13) & 1;
  const u32 vaddr = w1 & 0xFF, vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4, soffset = (w1 >> 24) & 0xFF;
  const spv::StorageClass storage = spv::StorageClass::StorageBuffer;
  const Id var = t.EnsureGfxBuffer(binding);
  const Id dwords = GfxSsboDwords(t, var);
  const Id byte_off = BufferByteOffset(t, inst, inst_offset, idxen, offen,
                                       vaddr, srsrc, soffset);
  const Id dword_idx = t.Shr(byte_off, t.U32(2));
  const Id active =
      t.LAnd(t.LaneActive(t.Exec()),
             t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {IsHelper(t, sc)}));
  const Id p_u = t.m.TypePointer(storage, t.t_u);
  const auto ptr = [&](Id idx) {
    return t.m.AccessChain(p_u, var, {t.U32(0), idx});
  };
  const auto writable = [&](Id idx) {
    return t.LAnd(active, t.Ult(idx, dwords));
  };

  AtomicOp kind;
  bool wide = false;
  if (!mtbuf && DecodeVmemAtomic(op, &kind, &wide)) {
    const bool glc = (w >> 14) & 1;
    const bool cmp = kind == AtomicOp::kCmpSwap || kind == AtomicOp::kFCmpSwap;
    const AtomicPair a{t.Vg(vdata), wide ? t.Vg(vdata + 1) : t.U32(0)};
    AtomicPair b = a;
    if (cmp)
      b = wide ? AtomicPair{t.Vg(vdata + 2), t.Vg(vdata + 3)}
               : AtomicPair{t.Vg(vdata + 1), t.U32(0)};
    // The _x2 forms address the aligned qword.
    const Id first = wide ? t.And(dword_idx, t.U32(~1u)) : dword_idx;
    const Id ok = writable(wide ? t.Add(first, t.U32(1)) : first);
    // A lane that skips keeps its VGPRs when inactive, else reads 0.
    const AtomicPair skipped{t.SelectB(active, t.U32(0), a.lo),
                             wide ? t.SelectB(active, t.U32(0), a.hi)
                                  : t.U32(0)};
    const Id from = t.m.CurrentBlock(), run = t.m.NewBlock(),
             done = t.m.NewBlock();
    t.m.SelectionMerge(done);
    t.m.BranchConditional(ok, run, done);
    t.m.OpenBlock(run);
    AtomicPair old;
    if (!wide) {
      old.lo = EmitAtomic32(t, ptr(first), storage, spv::Scope::Device, kind,
                            a.lo, b.lo);
      old.hi = t.U32(0);
    } else if (HostInt64Atomics()) {
      old = EmitAtomic64(t, GfxSsbo64Ptr(t, binding, t.Shr(first, t.U32(1))),
                         storage, spv::Scope::Device, kind, a, b);
    } else {
      const Id slot =
          t.And(t.Shr(first, t.U32(1)), t.U32(kGfxWriteTailDwords - 1));
      const Id lock = ptr(t.Add(dwords, slot));
      old = EmitLockedRmw64(t, ptr(first), ptr(t.Add(first, t.U32(1))), lock,
                            storage, spv::Scope::Device, kind, a, b);
    }
    const Id end = t.m.CurrentBlock();
    t.m.Branch(done);
    t.m.OpenBlock(done);
    const Id lo =
        t.m.Emit(spv::Op::OpPhi, t.t_u, {old.lo, end, skipped.lo, from});
    const Id hi =
        t.m.Emit(spv::Op::OpPhi, t.t_u, {old.hi, end, skipped.hi, from});
    if (glc) {
      t.SetVg(vdata, lo);
      if (wide)
        t.SetVg(vdata + 1, hi);
    }
    return;
  }
  if (!mtbuf && op >= 0x1c && op <= 0x1f) {
    const u32 n = op == 0x1c ? 1 : op == 0x1d ? 2 : op == 0x1e ? 4 : 3;
    for (u32 i = 0; i < n; i++) {
      const Id idx = t.Add(dword_idx, t.U32(i));
      IfGfxWrite(t, writable(idx),
                 [&] { t.m.Store(ptr(idx), t.Vg(vdata + i)); });
    }
    return;
  }
  if (!mtbuf && (op == 0x18 || op == 0x1a)) {
    // Byte and short stores: only their bits of the dword, atomically
    // against the lanes writing its other bytes.
    const u32 bits = op == 0x18 ? 8 : 16;
    const Id shift =
        t.Shl(t.And(byte_off, t.U32(bits == 8 ? 3 : 2)), t.U32(3));
    const Id mask = t.Shl(t.U32((1u << bits) - 1), shift);
    IfGfxWrite(t, writable(dword_idx), [&] {
      EmitAtomic32(t, ptr(dword_idx), storage, spv::Scope::Device,
                   AtomicOp::kMskor, mask,
                   t.And(t.Shl(t.Vg(vdata), shift), mask));
    });
    return;
  }
  // buffer_store_format_* take the V#'s format, tbuffer_store_format_* the
  // instruction's.
  const u32 n = (op & 3) + 1;
  Id dfmt, nfmt;
  if (mtbuf) {
    dfmt = t.U32((w >> 19) & 0xF);
    nfmt = t.U32((w >> 23) & 0x7);
  } else {
    const Id w3 = t.Sg(srsrc + 3);
    dfmt = t.And(t.Shr(w3, t.U32(15)), t.U32(0xF));
    nfmt = t.And(t.Shr(w3, t.U32(12)), t.U32(0x7));
  }
  const BufferFormat f = DecodeBufferFormat(t, dfmt, nfmt);
  for (u32 i = 0; i < n; i++) {
    FormattedStore st = FormatStoreValue(t, f, byte_off, i, t.Vg(vdata + i));
    st.keep = t.LAnd(st.keep, writable(st.idx));
    WriteFormatted(t, st, storage, ptr,
                   [&](Id idx, Id raw) { t.m.Store(ptr(idx), raw); });
  }
}

}  // namespace

void EmitGfxMubuf(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 op = (w >> 18) & 0x7F, inst_offset = w & 0xFFF;
  const bool offen = (w >> 12) & 1, idxen = (w >> 13) & 1;
  const u32 vaddr = w1 & 0xFF, vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4, soffset = (w1 >> 24) & 0xFF;
  const u32 n = GfxMubufLoadDwords(op);
  const auto it = sc.gfx_buf_bind.find(inst.pc);
  if (GfxMubufWrites(op) && it != sc.gfx_buf_bind.end() &&
      t.gfx_buf_written.count(it->second)) {
    EmitGfxBufferWrite(t, inst, sc, it->second);
    return;
  }
  if (!n || it == sc.gfx_buf_bind.end()) {
    WarnUnsupported(sc.is_ps ? "mubuf.ps" : "mubuf.vs", op, w, w1);
    return;
  }
  const Id var = t.EnsureGfxBuffer(it->second);
  const Id byte_off = t.UMin(BufferByteOffset(t, inst, inst_offset, idxen,
                                              offen, vaddr, srsrc, soffset),
                             t.U32(kGfxBufferDwords * 4 - 4));
  const Id dword_idx = t.Shr(byte_off, t.U32(2));
  if (op >= 0x08 && op <= 0x0b) {
    const bool sign_extend = op == 0x09 || op == 0x0b;
    t.SetVg(vdata,
            LoadSubDword(t, var, byte_off, op <= 0x09 ? 8 : 16, sign_extend));
    return;
  }
  if (op <= 0x03) {
    const Id w3 = t.Sg(srsrc + 3);
    const Id dfmt = t.And(t.Shr(w3, t.U32(15)), t.U32(0xF));
    const Id nfmt = t.And(t.Shr(w3, t.U32(12)), t.U32(0x7));
    const BufferFormat format = DecodeBufferFormat(t, dfmt, nfmt);
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i, FormattedComponent(t, format, var, byte_off, i));
    return;
  }
  for (u32 i = 0; i < n; i++)
    t.SetVg(vdata + i, GfxSsboLoad(t, var,
                                   t.UMin(t.Add(dword_idx, t.U32(i)),
                                          t.U32(kGfxBufferDwords - 1))));
}

void EmitGfxMtbuf(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 inst_offset = w & 0xFFF;
  const bool offen = (w >> 12) & 1, idxen = (w >> 13) & 1;
  const u32 vaddr = w1 & 0xFF, vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4, soffset = (w1 >> 24) & 0xFF;
  const u32 n = GfxMtbufLoadDwords(inst.opcode);
  const auto it = sc.gfx_buf_bind.find(inst.pc);
  if (!n && it != sc.gfx_buf_bind.end() &&
      t.gfx_buf_written.count(it->second)) {
    EmitGfxBufferWrite(t, inst, sc, it->second);
    return;
  }
  if (!n || it == sc.gfx_buf_bind.end()) {
    WarnUnsupported(sc.is_ps ? "mtbuf.ps" : "mtbuf.vs", inst.opcode, w, w1);
    return;
  }
  const Id var = t.EnsureGfxBuffer(it->second);
  const Id byte_off = t.UMin(BufferByteOffset(t, inst, inst_offset, idxen,
                                              offen, vaddr, srsrc, soffset),
                             t.U32(kGfxBufferDwords * 4 - 4));
  const BufferFormat format = DecodeBufferFormat(
      t, t.U32((w >> 19) & 0xF), t.U32((w >> 23) & 0x7));
  base::Vector<Id> values;
  for (u32 i = 0; i < n; i++)
    values.push_back(FormattedComponent(t, format, var, byte_off, i));
  for (u32 i = 0; i < n; i++)
    t.SetVg(vdata + i, values[i]);
}

namespace {

// The SGPRs an instruction other than an SMRD load writes. A shader can
// rebuild a descriptor in place (s_getpc + s_add for a table in its own code,
// s_mov for the format words), and a use after that is a different resource.
bool ScalarWrites(const Inst& inst, u32& first, u32& count) {
  const u32 w = inst.raw[0], op = inst.opcode;
  count = 1;
  switch (inst.enc) {
    case Enc::kSop1:
      first = (w >> 16) & 0x7F;
      if (op == 0x30 || op == 0x31) {  // s_movreld: SGPR[sdst + M0]
        first = 0;
        count = 128;
        return true;
      }
      if (op == 0x04 || op == 0x06 || op == 0x08 || op == 0x0a || op == 0x0c ||
          op == 0x1f || op == 0x21 || (op >= 0x24 && op <= 0x2b) || op == 0x2d)
        count = 2;
      return true;
    case Enc::kSop2:
      first = (w >> 16) & 0x7F;
      if (op == 0x2b) {  // s_cbranch_g_fork pushes onto SGPR[CSP * 4]
        first = 0;
        count = 32;
        return true;
      }
      if ((op >= 0x0b && op <= 0x1f && (op & 1)) || op == 0x21 || op == 0x23 ||
          op == 0x25 || op == 0x29 || op == 0x2a)
        count = 2;
      return true;
    case Enc::kSopk:
      first = (w >> 16) & 0x7F;
      if (op == 0x11) {  // s_cbranch_i_fork pushes onto SGPR[CSP * 4]
        first = 0;
        count = 32;
        return true;
      }
      return op == 0x00 || op == 0x02 || op == 0x0f || op == 0x10 ||
             op == 0x12;
    case Enc::kVop1:
      first = (w >> 17) & 0xFF;
      return op == 0x02;
    case Enc::kVop2:
      first = (w >> 17) & 0xFF;
      return op == 0x01;
    case Enc::kVop3:
      if (op == 0x101 || op == 0x182) {
        first = w & 0xFF;
        return true;
      }
      count = 2;
      if (op < 0x100) {
        first = w & 0xFF;
        return true;
      }
      first = (w >> 8) & 0x7F;
      return (op >= 0x125 && op <= 0x12a) || op == 0x16d || op == 0x16e ||
             op == 0x176 || op == 0x177;
    default:
      return false;
  }
}

}  // namespace

bool PlanCsResources(const Program& program,
                     const u8* reachable,
                     u32 lds_dwords,
                     RecompiledCs& r,
                     base::HashMap<u32, u32>& bind) {
  struct ScalarLoad {
    u32 sgpr;
    u32 dwords;
    u32 version;
  };
  base::Vector<ScalarLoad> loads;
  const auto descriptor_version = [&](u32 sgpr, u32 dwords) {
    u32 version = UINT32_MAX;
    for (const ScalarLoad& ld : loads)
      if (sgpr < ld.sgpr + ld.dwords && ld.sgpr < sgpr + dwords)
        version = version == UINT32_MAX ? ld.version
                                        : base::Max(version, ld.version);
    return version;
  };
  base::HashMap<u64, u32> resource_by_version;
  const auto resource = [&](u32 pc, u32 base_sgpr, u32 dwords, u8 kind,
                            bool written, u32 min_bytes, bool read = true,
                            u32 store_extent = 0) {
    const u64 key =
        static_cast<u64>(kind) | (static_cast<u64>(base_sgpr) << 8) |
        (static_cast<u64>(descriptor_version(base_sgpr, dwords)) << 16);
    const auto it = resource_by_version.find(key);
    if (it != resource_by_version.end()) {
      CsResource& res = r.resources[it->second];
      res.written = res.written || written;
      res.read = res.read || read;
      if (min_bytes > res.min_bytes)
        res.min_bytes = min_bytes;
      res.store_extent = base::Max(res.store_extent, store_extent);
      bind[pc] = it->second;
      return true;
    }
    const u32 idx = static_cast<u32>(r.resources.size());
    if (idx >= kMaxCsResources) {
      WarnUnsupported("cs.resource-count", idx + 1);
      return false;
    }
    resource_by_version[key] = idx;
    bind[pc] = idx;
    r.resources.push_back({base_sgpr, pc, idx, kind, written, read, min_bytes});
    r.resources.back().store_extent = store_extent;
    return true;
  };
  const auto store_extent = [](u32 w, u32 w1, u32 bytes) {
    const bool offen = (w >> 12) & 1;
    const u32 soffset = (w1 >> 24) & 0xFF;
    return offen || soffset != 0x80 ? kUnknownStoreExtent : (w & 0xFFF) + bytes;
  };

  const auto overwrite = [&](u32 first, u32 n, u32 version) {
    loads.erase(base::RemoveIf(loads.begin(), loads.end(),
                               [&](const auto& ld) {
                                 return first < ld.sgpr + ld.dwords &&
                                        ld.sgpr < first + n;
                               }),
                loads.end());
    loads.push_back({first, n, version});
  };

  bool uses_gds = false;
  u32 idx = 0;
  for (const Inst& inst : program) {
    const u32 inst_idx = idx++;
    const auto reject = [&](const char* what) {
      WarnUnsupported(what, inst.opcode, inst.raw[0], inst.raw[1]);
      return false;
    };
    if (reachable && !reachable[inst_idx])
      continue;
    const u32 w = inst.raw[0], w1 = inst.raw[1];
    switch (inst.enc) {
      case Enc::kSmrd: {
        const u32 op = inst.opcode, sbase = (w >> 9) & 0x3F;
        if (op == 0x1e) {  // s_memtime: no resource, writes an SGPR pair
          overwrite((w >> 15) & 0x7F, 2, inst_idx);
          break;
        }
        if (op == 0x1d || op == 0x1f)  // s_dcache_inv(_vol)
          break;
        if (op > 0x0c)
          return reject("cs.plan.smrd");
        const u32 n = op < 0x08 ? (1u << op) : SmrdLoadCount(op);
        if (!n)
          return reject("cs.plan.smrd");
        const SmrdOffset so = DecodeSmrdOffset(inst);
        const u32 bytes = so.in_sgpr ? 0 : (so.dwords + n) * 4;
        const u32 base_sgpr = sbase * 2;
        const u8 kind = op < 0x08 ? 2 : 0;
        if (!resource(inst.pc, base_sgpr, kind == 2 ? 2 : 4, kind, false, bytes,
                      true))
          return false;
        overwrite((w >> 15) & 0x7F, n, inst_idx);
        break;
      }
      case Enc::kMubuf: {
        const u32 op = (w >> 18) & 0x7F;
        const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
        const bool load = op <= 0x03 || (op >= 0x08 && op <= 0x0f);
        const bool store = (op >= 0x04 && op <= 0x07) || op == 0x18 ||
                           op == 0x1a || (op >= 0x1c && op <= 0x1f);
        const bool atomic = MubufAtomic(op);
        if (MubufCacheOp(op))
          break;
        if (!load && !store && !atomic)
          return reject("cs.plan.mubuf");
        const u32 store_bytes = op >= 0x04 && op <= 0x07 ? (op - 3) * 4
                                : op == 0x18             ? 1
                                : op == 0x1a             ? 2
                                : op == 0x1c             ? 4
                                : op == 0x1d             ? 8
                                : op == 0x1e             ? 16
                                : op == 0x1f             ? 12
                                                         : 8;
        AtomicOp kind;
        bool wide = false;
        if (atomic && DecodeVmemAtomic(op, &kind, &wide) && wide &&
            !HostInt64Atomics())
          uses_gds = true;  // the 64-bit RMW lock lives in the GDS buffer
        if (!resource(inst.pc, srsrc, 4, 0, store || atomic, 0, load || atomic,
                      atomic  ? kUnknownStoreExtent
                      : store ? store_extent(w, w1, store_bytes)
                              : 0))
          return false;
        break;
      }
      case Enc::kMtbuf: {
        const u32 op = (w >> 16) & 0x7;
        const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
        static constexpr u8 kDfmtBytes[16] = {0, 1, 2, 2, 4, 4,  4,  4,
                                              4, 4, 4, 8, 8, 12, 16, 16};
        const u32 dfmt_bytes = kDfmtBytes[(w >> 19) & 0xF];
        const u32 store_bytes = base::Max(dfmt_bytes, ((op & 3) + 1) * 4);
        if (!resource(inst.pc, srsrc, 4, 0, op >= 4, 0, op < 4,
                      op >= 4 ? (dfmt_bytes ? store_extent(w, w1, store_bytes)
                                            : kUnknownStoreExtent)
                              : 0))
          return false;
        break;
      }
      case Enc::kMimg: {
        const u32 op = (w >> 18) & 0x7F;
        const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
        const u32 tsharp_dwords = (w & 0x8000) != 0 ? 4 : 8;  // R128
        // Size queries read only the descriptors.
        if (op == 0x0e || op == 0x60)
          break;
        const MimgForm form = DecodeMimgForm(op);
        const bool store = MimgIsStore(op);
        const bool atomic = MimgIsAtomic(op);
        const bool read = op <= 0x05 || form.sample || form.gather;
        if ((!store && !atomic && !read) || srsrc + tsharp_dwords > 136)
          return reject("cs.plan.mimg");
        if (!resource(inst.pc, srsrc, tsharp_dwords, 1, store || atomic, 0,
                      read || atomic))
          return false;
        break;
      }
      case Enc::kFlat: {
        AtomicOp kind;
        bool wide = false;
        if (DecodeVmemAtomic((w >> 18) & 0x7F, &kind, &wide) && wide &&
            !HostInt64Atomics())
          uses_gds = true;
        break;
      }
      case Enc::kDs:
        if (DsUsesGds(inst))
          uses_gds = true;
        if (!lds_dwords && DsNeedsLds(inst))
          return reject("cs.plan.ds-without-lds");
        break;
      default: {
        u32 first = 0, n = 0;
        if (ScalarWrites(inst, first, n))
          overwrite(first, n, inst_idx);
        break;
      }
    }
  }
  if (uses_gds)
    r.gds_binding = static_cast<int>(r.resources.size());
  return true;
}

bool EmitSmrdMisc(Translator& t, const Inst& inst) {
  switch (inst.opcode) {
    case 0x1e: {
      // s_memtime: a 64-bit count that only ever grows within an invocation,
      // stepping by a nominal 64 clocks per read. Real elapsed time would
      // need VK_KHR_shader_clock; the ordering and nonzero deltas titles use
      // it for (spin waits, timing differences) hold either way.
      const u32 sdst = (inst.raw[0] >> 15) & 0x7F;
      const Id lo_var = t.HwStateVar(t.clock_var[0], 0);
      const Id hi_var = t.HwStateVar(t.clock_var[1], 0);
      const Id lo = t.Add(t.m.Load(t.t_u, lo_var), t.U32(64));
      const Id hi = t.Add(t.m.Load(t.t_u, hi_var),
                          t.SelectB(t.Ult(lo, t.U32(64)), t.U32(1), t.U32(0)));
      t.StoreUncached(lo_var, lo);
      t.StoreUncached(hi_var, hi);
      t.SetSg(sdst, lo);
      t.SetSg(sdst + 1, hi);
      return true;
    }
    case 0x1d:
    case 0x1f:
      // There is no scalar data cache in front of guest memory here: every
      // scalar load reads the buffer, so invalidating it is a no-op.
      AuditInstTag("dcache-inv: no scalar cache to invalidate");
      return true;
    default:
      return false;
  }
}

void EmitCsSmrd(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], op = inst.opcode;
  const u32 sdst = (w >> 15) & 0x7F, sbase = (w >> 9) & 0x3F;
  const u32 base_sgpr = sbase * 2;
  const int b = CsBindingFor(sc, inst.pc);
  if (b < 0) {
    sc.cs_unsupported = true;
    return;
  }
  const u32 n = op < 0x08 ? (1u << op) : SmrdLoadCount(op);
  const SmrdOffset so = DecodeSmrdOffset(inst);
  const Id dword_off = so.in_sgpr
                           ? t.Shr(t.SrcRaw(so.sgpr, inst.literal), t.U32(2))
                           : t.U32(so.dwords);
  const base::Vector<Id> values =
      CsSsboLoads(t, sc, static_cast<u32>(b), dword_off, n);
  for (u32 i = 0; i < n; i++)
    t.SetSg(sdst + i, values[i]);
}

void EmitCsGlobal(Translator& t, const Inst& inst, StageContext& sc) {
  if (t.rdna_sources) {
    EmitGuestGlobal(t, inst, sc);
    return;
  }
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 op = (w >> 18) & 0x7F;
  const i32 inst_offset = static_cast<i32>((w & 0x1FFF) << 19) >> 19;
  const u32 vaddr = w1 & 0xFF;
  const u32 vdata = op < 0x18 ? (w1 >> 24) & 0xFF : (w1 >> 8) & 0xFF;
  const int b = CsBindingFor(sc, inst.pc);
  if (b < 0) {
    sc.cs_unsupported = true;
    return;
  }
  const u32 binding = static_cast<u32>(b);
  const Id byte_off = t.Add(t.Vg(vaddr), t.U32(static_cast<u32>(inst_offset)));
  const Id dword_idx = t.Shr(byte_off, t.U32(2));
  const auto sub_dword = [&](u32 bits, bool sign) {
    const Id word = CsSsboLoad(t, sc, binding, dword_idx);
    const Id shift =
        t.Mul(t.And(byte_off, t.U32(bits == 8 ? 3u : 2u)), t.U32(8));
    Id v = t.Shr(word, shift);
    const u32 mask = bits == 8 ? 0xFFu : 0xFFFFu;
    v = t.And(v, t.U32(mask));
    if (sign) {
      const u32 sh = 32u - bits;
      v = t.Sar(t.Shl(v, t.U32(sh)), t.U32(sh));
    }
    t.SetVg(vdata, v);
  };
  const auto load_dwords = [&](u32 n) {
    const base::Vector<Id> values = CsSsboLoads(t, sc, binding, dword_idx, n);
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i, values[i]);
  };
  const auto store_dwords = [&](u32 n) {
    for (u32 i = 0; i < n; i++)
      CsSsboStore(t, sc, binding, t.Add(dword_idx, t.U32(i)), t.Vg(vdata + i));
  };
  const auto store_sub_dword = [&](u32 bits) {
    const Id shift =
        t.Mul(t.And(byte_off, t.U32(bits == 8 ? 3u : 2u)), t.U32(8));
    const u32 mask = bits == 8 ? 0xFFu : 0xFFFFu;
    const Id keep = t.Not(t.Shl(t.U32(mask), shift));
    const Id old = CsSsboLoad(t, sc, binding, dword_idx);
    const Id ins = t.Shl(t.And(t.Vg(vdata), t.U32(mask)), shift);
    CsSsboStore(t, sc, binding, dword_idx, t.Or(t.And(old, keep), ins));
  };
  switch (op) {
    case 0x08:
      sub_dword(8, false);
      break;
    case 0x09:
      sub_dword(8, true);
      break;
    case 0x0a:
      sub_dword(16, false);
      break;
    case 0x0b:
      sub_dword(16, true);
      break;
    case 0x0c:
      load_dwords(1);
      break;
    case 0x0d:
      load_dwords(2);
      break;
    case 0x0e:
      load_dwords(4);
      break;
    case 0x0f:
      load_dwords(3);
      break;
    case 0x18:
      store_sub_dword(8);
      break;
    case 0x1a:
      store_sub_dword(16);
      break;
    case 0x1c:
      store_dwords(1);
      break;
    case 0x1d:
      store_dwords(2);
      break;
    case 0x1e:
      store_dwords(4);
      break;
    case 0x1f:
      store_dwords(3);
      break;
    default:
      WarnUnsupported("global.cs", op, w, w1);
      sc.cs_unsupported = true;
      break;
  }
}

// Hardware drops a buffer store outside the V#; the staged binding can be
// larger (a windowed or minimum-sized range), and an index clamped into it
// lands on whatever memory follows the buffer.
static Id BeginCsIndexedStore(Translator& t, const Inst& inst) {
  if (t.rdna_sources)
    return 0;
  const bool offen = (inst.raw[0] >> 12) & 1, idxen = (inst.raw[0] >> 13) & 1;
  const u32 srsrc = ((inst.raw[1] >> 16) & 0x1F) * 4;
  const u32 vaddr = inst.raw[1] & 0xFF;
  const Id stride = t.And(t.Shr(t.Sg(srsrc + 1), t.U32(16)), t.U32(0x3FFF));
  const Id records = t.Sg(srsrc + 2);
  Id valid = 0;
  if (idxen) {
    valid = t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                     {t.IsZero(stride), t.Ult(t.Vg(vaddr), records)});
  } else {
    // A raw buffer: the byte offset, without soffset, against num_records.
    Id offset = t.U32(inst.raw[0] & 0xFFF);
    if (offen)
      offset = t.Add(offset, t.Vg(vaddr));
    valid = t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                     {t.IsNonZero(stride), t.Ult(offset, records)});
  }
  const Id write = t.m.NewBlock(), merge = t.m.NewBlock();
  t.m.SelectionMerge(merge);
  t.m.BranchConditional(valid, write, merge);
  t.m.OpenBlock(write);
  return merge;
}

constexpr u32 kGfx10Formats = 128;
u8 Gfx10FormatPair(u32 gfmt) {
  struct Run {
    u8 first, count, dfmt;
    bool has_float;
  };
  static constexpr Run kRuns[] = {
      {1, 6, 1, false},   {7, 7, 2, true},   {14, 6, 3, false},
      {20, 3, 4, true},   {23, 7, 5, true},  {30, 7, 7, true},
      {37, 7, 6, true},   {44, 6, 8, false}, {50, 6, 9, false},
      {56, 6, 10, false}, {62, 3, 11, true}, {65, 7, 12, true},
      {72, 3, 13, true},  {75, 3, 14, true},
  };
  for (const Run& r : kRuns) {
    if (gfmt < r.first || gfmt >= r.first + r.count)
      continue;
    const u32 i = gfmt - r.first;
    const u32 nfmt = r.count == 3            ? (i == 0   ? 4u
                                                : i == 1 ? 5u
                                                         : 7u)
                     : r.has_float && i == 6 ? 7u
                                             : i;
    return static_cast<u8>(r.dfmt | nfmt << 4);
  }
  return 0;
}

BufferFormat DecodeBufferDescriptor(Translator& t, StageContext& sc, Id w3) {
  if (!t.rdna_sources)
    return DecodeBufferFormat(t, t.And(t.Shr(w3, t.U32(15)), t.U32(0xF)),
                              t.And(t.Shr(w3, t.U32(12)), t.U32(0x7)));
  Id dfmt, nfmt;
  if (!sc.direct_formats) {
    base::Vector<Id> words;
    for (u32 i = 0; i < kGfx10Formats / 4; i++) {
      u32 packed = 0;
      for (u32 k = 0; k < 4; k++)
        packed |= u32{Gfx10FormatPair(i * 4 + k)} << (k * 8);
      words.push_back(t.U32(packed));
    }
    const Id array = t.m.TypeArray(t.t_u, kGfx10Formats / 4);
    sc.direct_formats = t.m.Variable(
        t.m.TypePointer(spv::StorageClass::Private, array),
        spv::StorageClass::Private, t.m.ConstComposite(array, words));
  }
  const Id gfmt = t.And(t.Shr(w3, t.U32(12)), t.U32(0x7F));
  const Id packed = t.m.Load(
      t.t_u, t.m.AccessChain(t.m.TypePointer(spv::StorageClass::Private, t.t_u),
                             sc.direct_formats, {t.Shr(gfmt, t.U32(2))}));
  const Id pair_bits =
      t.And(t.Shr(packed, t.Shl(t.And(gfmt, t.U32(3)), t.U32(3))), t.U32(0xFF));
  dfmt = t.And(pair_bits, t.U32(0xF));
  nfmt = t.Shr(pair_bits, t.U32(4));
  return DecodeBufferFormat(t, dfmt, nfmt);
}

bool EmitDirectLoad(Translator& t, const Inst& inst, StageContext& sc) {
  const Id wide = t.m.TypeInt(64, false);
  const auto to64 = [&](Id v) {
    return t.m.Emit(spv::Op::OpUConvert, wide, {v});
  };
  const auto pair = [&](Id lo, Id hi) {
    return t.m.Emit(spv::Op::OpBitwiseOr, wide,
                    {to64(lo), t.m.Emit(spv::Op::OpShiftLeftLogical, wide,
                                        {to64(hi), t.U32(32)})});
  };
  const auto add64 = [&](Id a, Id b) {
    return t.m.Emit(spv::Op::OpIAdd, wide, {a, b});
  };
  const Id null64 = to64(t.U32(0));
  const Id dummy = pair(t.U32(static_cast<u32>(g_direct_table)),
                        t.U32(static_cast<u32>(g_direct_table >> 32)));
  const Id u32_ptr =
      t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, t.t_u);
  const auto translate = [&](Id address, Id bytes) {
    return CsGuestAddress(t, sc, address, bytes);
  };
  const auto load = [&](Id ptr, Id valid, Id byte) {
    const Id at = t.m.Emit(spv::Op::OpSelect, wide,
                           {valid, add64(ptr, to64(byte)), dummy});
    const Id v =
        t.m.Emit(spv::Op::OpLoad, t.t_u,
                 {t.m.Emit(spv::Op::OpConvertUToPtr, u32_ptr, {at}),
                  static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
    return t.SelectB(valid, v, t.U32(0));
  };
  const auto base_of = [&](u32 sgpr) {
    return pair(t.Sg(sgpr), t.And(t.Sg(sgpr + 1), t.U32(0xFFFF)));
  };
  const u32 w = inst.raw[0], w1 = inst.raw[1];

  if (inst.enc == Enc::kSmrd) {
    const u32 n =
        inst.opcode <= 0x04 ? 1u << inst.opcode : SmrdLoadCount(inst.opcode);
    if (!n)
      return false;
    u32 sbase, sdst;
    Id byte_off;
    if (t.rdna_sources) {
      sbase = (w & 0x3F) * 2;
      sdst = (w >> 6) & 0x7F;
      const u32 soffset = (w1 >> 25) & 0x7F;
      const i32 imm = static_cast<i32>(w1 << 11) >> 11;
      byte_off = t.U32(static_cast<u32>(imm));
      if (soffset != 125)
        byte_off = t.Add(t.SrcRaw(soffset, 0), byte_off);
    } else {
      sbase = ((w >> 9) & 0x3F) * 2;
      sdst = (w >> 15) & 0x7F;
      const SmrdOffset offset = DecodeSmrdOffset(inst);
      byte_off = offset.in_sgpr ? t.SrcRaw(offset.sgpr, inst.literal)
                                : t.U32(offset.dwords * 4);
    }
    byte_off = t.And(byte_off, t.U32(~3u));
    const Id ptr =
        translate(add64(base_of(sbase), to64(byte_off)), t.U32(n * 4));
    const Id held = t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {ptr, null64});
    Id limit = 0;
    if (inst.opcode >= 0x08) {
      const Id stride = t.And(t.Shr(t.Sg(sbase + 1), t.U32(16)), t.U32(0x3FFF));
      limit = t.m.Emit(spv::Op::OpIMul, wide,
                       {to64(t.UMax(stride, t.U32(1))), to64(t.Sg(sbase + 2))});
    }
    base::Vector<Id> values;
    for (u32 k = 0; k < n; k++) {
      Id valid = held;
      if (limit)
        valid = t.LAnd(valid,
                       t.m.Emit(spv::Op::OpULessThan, t.t_bool,
                                {to64(t.Add(byte_off, t.U32(k * 4))), limit}));
      values.push_back(load(ptr, valid, t.U32(k * 4)));
    }
    for (u32 k = 0; k < n; k++)
      t.SetSdst(sdst, k, values[k]);
    return true;
  }
  if (inst.enc != Enc::kMubuf && inst.enc != Enc::kMtbuf)
    return false;
  const bool typed = inst.enc == Enc::kMtbuf;
  const u32 op = typed ? (w >> 16) & 0x7 : (w >> 18) & 0x7F;
  const bool format = typed ? op < 4 : op <= 0x03;
  const bool subword = !typed && op >= 0x08 && op <= 0x0B;
  const bool dwords = !typed && op >= 0x0C && op <= 0x0F;
  if (!format && !subword && !dwords)
    return true;
  const bool offen = (w >> 12) & 1, idxen = (w >> 13) & 1;
  const u32 vaddr = w1 & 0xFF, vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4, soffset = (w1 >> 24) & 0xFF;
  Id byte_off;
  if (idxen && sc.direct_vertex_fetch.count(inst.pc)) {
    const Id stride = t.And(t.Shr(t.Sg(srsrc + 1), t.U32(16)), t.U32(0x3FFF));
    byte_off = t.Add(t.Add(t.SrcRaw(soffset, inst.literal), t.U32(w & 0xFFF)),
                     t.Mul(sc.direct_vertex_index, stride));
    if (offen)
      byte_off = t.Add(byte_off, t.Vg(vaddr + 1));
  } else {
    byte_off = BufferByteOffset(t, inst, w & 0xFFF, idxen, offen, vaddr, srsrc,
                                soffset);
  }
  const u32 n = typed ? op + 1 : GfxMubufLoadDwords(op);
  BufferFormat f;
  Id read_bytes = t.U32(n * 4);
  if (format) {
    if (typed) {
      if (t.rdna_sources) {
        const u8 fmt = Gfx10FormatPair((w >> 19) & 0x7F);
        f = DecodeBufferFormat(t, t.U32(fmt & 0xF), t.U32(fmt >> 4));
      } else {
        f = DecodeBufferFormat(t, t.U32((w >> 19) & 0xF),
                               t.U32((w >> 23) & 0x7));
      }
    } else {
      f = DecodeBufferDescriptor(t, sc, t.Sg(srsrc + 3));
    }
    const Id components =
        t.SelectB(f.dfmt_known, t.UMin(t.U32(n), f.ncomp), t.U32(n));
    const Id within = t.SelectB(f.is32, t.U32(0), t.And(byte_off, t.U32(3)));
    read_bytes = t.And(
        t.Add(t.Add(within, t.Mul(f.bytes, components)), t.U32(3)), t.U32(~3u));
  }
  const Id aligned = t.And(byte_off, t.U32(~3u));
  const Id ptr = translate(add64(base_of(srsrc), to64(aligned)), read_bytes);
  const Id stride = t.And(t.Shr(t.Sg(srsrc + 1), t.U32(16)), t.U32(0x3FFF));
  const Id limit =
      t.m.Emit(spv::Op::OpIMul, wide,
               {to64(t.UMax(stride, t.U32(1))), to64(t.Sg(srsrc + 2))});
  const Id held =
      t.LAnd(t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {ptr, null64}),
             t.m.Emit(spv::Op::OpULessThan, t.t_bool, {to64(byte_off), limit}));
  const auto word_at = [&](Id dword_idx) {
    const Id offset = t.Sub(t.Shl(dword_idx, t.U32(2)), aligned);
    return load(ptr, t.LAnd(held, t.Ult(offset, read_bytes)), offset);
  };
  const Id first = t.Shr(byte_off, t.U32(2));
  if (dwords) {
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i, word_at(t.Add(first, t.U32(i))));
    return true;
  }
  if (subword) {
    const u32 bits = op <= 0x09 ? 8 : 16;
    const bool sign = op & 1;
    const Id shift = t.Shl(t.And(byte_off, t.U32(3)), t.U32(3));
    Id value = t.And(t.Shr(word_at(first), shift), t.U32((1u << bits) - 1));
    if (sign)
      value = t.Sar(t.Shl(value, t.U32(32 - bits)), t.U32(32 - bits));
    t.SetVg(vdata, value);
    return true;
  }
  for (u32 i = 0; i < n; i++)
    t.SetVg(vdata + i, FormattedComponentWith(t, f, word_at, byte_off, i));
  return true;
}

void EmitCsMubuf(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 op = inst.opcode, inst_offset = w & 0xFFF;
  if (MubufCacheOp(op)) {
    EmitBufferCacheInvalidate(t);
    return;
  }
  const bool offen = (w >> 12) & 1, idxen = (w >> 13) & 1;
  const u32 vaddr = w1 & 0xFF, vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4, soffset = (w1 >> 24) & 0xFF;
  const int b = CsBindingFor(sc, inst.pc);
  if (b < 0) {
    sc.cs_unsupported = true;
    return;
  }
  const u32 binding = static_cast<u32>(b);
  const Id byte_off = BufferByteOffset(t, inst, inst_offset, idxen, offen,
                                       vaddr, srsrc, soffset);
  const Id dword_idx = t.Shr(byte_off, t.U32(2));

  const auto load_dwords = [&](u32 n) {
    const base::Vector<Id> values = CsSsboLoads(t, sc, binding, dword_idx, n);
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i, values[i]);
  };
  const auto store_dwords = [&](u32 n) {
    for (u32 i = 0; i < n; i++)
      CsSsboStore(t, sc, binding, t.Add(dword_idx, t.U32(i)), t.Vg(vdata + i));
  };

  const auto load_subword = [&](u32 bits, bool sign) {
    const Id word = sc.cs_runtime_resources.count(binding)
                        ? CsGuestLoad(t, sc, binding, dword_idx,
                                      t.Add(byte_off, t.U32(bits / 8)))
                        : CsSsboLoad(t, sc, binding, dword_idx);
    const Id shift = t.Shl(t.And(byte_off, t.U32(3)), t.U32(3));
    Id value = t.And(t.Shr(word, shift), t.U32((1u << bits) - 1));
    if (sign)
      value = t.Sar(t.Shl(value, t.U32(32 - bits)), t.U32(32 - bits));
    return value;
  };
  AtomicOp kind;
  bool wide;
  if (DecodeVmemAtomic(op, &kind, &wide)) {
    const bool glc = (w >> 14) & 1;
    const bool cmp = kind == AtomicOp::kCmpSwap || kind == AtomicOp::kFCmpSwap;
    const AtomicPair a{t.Vg(vdata), wide ? t.Vg(vdata + 1) : 0};
    AtomicPair b{a.lo, a.hi};
    if (cmp)
      b = wide ? AtomicPair{t.Vg(vdata + 2), t.Vg(vdata + 3)}
               : AtomicPair{t.Vg(vdata + 1), 0};
    // A dropped (out of range) atomic returns 0.
    if (glc) {
      t.SetVg(vdata, t.U32(0));
      if (wide)
        t.SetVg(vdata + 1, t.U32(0));
    }
    const Id done = BeginCsIndexedStore(t, inst);
    AtomicPair old;
    if (sc.cs_runtime_resources.count(binding)) {
      const Id u64 = t.m.TypeInt(64, false);
      const Id address = t.m.Emit(
          spv::Op::OpIAdd, u64,
          {CsGuestBase(t, sc, binding),
           t.m.Emit(spv::Op::OpUConvert, u64, {t.And(byte_off, t.U32(~3u))})});
      old = EmitGuestAtomic(t, sc, address, kind, wide, a, b);
    } else if (!wide) {
      old.lo = EmitAtomic32(t, CsSsboPtr(t, sc, binding, dword_idx),
                            spv::StorageClass::StorageBuffer,
                            spv::Scope::Device, kind, a.lo, b.lo);
    } else if (!HostInt64Atomics()) {
      const Id even = t.And(dword_idx, t.U32(~1u));
      old = EmitLockedRmw64(
          t, CsSsboPtr(t, sc, binding, even),
          CsSsboPtr(t, sc, binding, t.Add(even, t.U32(1))),
          GdsLock(t, sc, t.Add(t.Shr(even, t.U32(1)), t.U32(binding * 7))),
          spv::StorageClass::StorageBuffer, spv::Scope::Device, kind, a, b);
    } else {
      old = EmitAtomic64(t, CsSsbo64Ptr(t, sc, binding, dword_idx),
                         spv::StorageClass::StorageBuffer, spv::Scope::Device,
                         kind, a, b);
    }
    if (!sc.cs_runtime_resources.count(binding)) {
      // A compare-swap writes only when it matched.
      Id wrote = 0;
      if (kind == AtomicOp::kCmpSwap) {
        wrote = t.Eq(old.lo, b.lo);
        if (wide)
          wrote = t.m.Emit(spv::Op::OpLogicalAnd, t.t_bool,
                           {wrote, t.Eq(old.hi, b.hi)});
      } else if (kind == AtomicOp::kFCmpSwap) {
        wrote = wide ? FloatCasMatched64(t, old, b)
                     : FloatCasMatched32(t, old.lo, b.lo);
      }
      if (!wide) {
        CsMarkWritten(t, sc, binding, dword_idx, 0, wrote);
      } else if (!HostInt64Atomics()) {
        const Id even = t.And(dword_idx, t.U32(~1u));
        CsMarkWritten(t, sc, binding, even, 0, wrote);
        CsMarkWritten(t, sc, binding, t.Add(even, t.U32(1)), 0, wrote);
      } else {
        CsMarkWrittenPair(t, sc, binding, dword_idx, wrote);
      }
    }
    if (glc) {
      t.SetVg(vdata, old.lo);
      if (wide)
        t.SetVg(vdata + 1, old.hi);
    }
    if (done) {
      t.m.Branch(done);
      t.m.OpenBlock(done);
    }
    return;
  }

  const bool store = (op >= 0x04 && op <= 0x07) || op == 0x18 || op == 0x1a ||
                     (op >= 0x1c && op <= 0x1f) ||
                     (t.rdna_sources && (op == 0x27 || (op >= 0x84 && op <= 0x87)));
  const Id store_done = store ? BeginCsIndexedStore(t, inst) : 0;
  // RDNA d16 format ops: components travel as packed 16-bit halves.
  const bool d16_format =
      t.rdna_sources && (op == 0x26 || op == 0x27 || (op >= 0x80 && op <= 0x87));
  if (d16_format) {
    const BufferFormat f = DecodeBufferDescriptor(t, sc, t.Sg(srsrc + 3));
    const bool high = op == 0x26 || op == 0x27;
    const u32 count = high ? 1 : (op & 3) + 1;
    const auto to_half = [&](Id v) {
      const Id h = t.m.ExtInst(
          t.t_u, GLSLstd450PackHalf2x16,
          {t.m.CompositeConstruct(t.t_v2, {t.m.Bitcast(t.t_f, v), t.F32(0)})});
      return t.And(t.SelectB(f.integer, v, h), t.U32(0xffff));
    };
    const auto from_half = [&](Id h) {
      const Id fv = t.m.CompositeExtract(
          t.t_f, t.m.ExtInst(t.t_v2, GLSLstd450UnpackHalf2x16, {h}), 0);
      return t.SelectB(f.integer, t.And(h, t.U32(0xffff)),
                       t.m.Bitcast(t.t_u, fv));
    };
    if (op == 0x26 || (op >= 0x80 && op <= 0x83)) {
      const auto load_half = [&](u32 i) {
        const auto load_word = [&](Id idx) {
          if (sc.cs_runtime_resources.count(binding))
            return CsGuestLoad(t, sc, binding, idx,
                               FormattedEnd(t, f, byte_off, i));
          return CsSsboLoad(t, sc, binding, idx);
        };
        return to_half(FormattedComponentWith(t, f, load_word, byte_off, i));
      };
      for (u32 i = 0; i < count; i += 2) {
        Id packed = load_half(i);
        if (i + 1 < count)
          packed = t.Or(packed, t.Shl(load_half(i + 1), t.U32(16)));
        else if (high)
          packed = t.Or(t.And(t.Vg(vdata), t.U32(0xffff)),
                        t.Shl(packed, t.U32(16)));
        else
          packed = t.Or(t.And(t.Vg(vdata + i / 2), t.U32(0xffff0000)), packed);
        t.SetVg(vdata + i / 2, packed);
      }
    } else {
      for (u32 i = 0; i < count; i++) {
        Id half = t.Vg(vdata + i / 2);
        if (high || (i & 1))
          half = t.Shr(half, t.U32(16));
        StoreFormattedComponent(t, sc, binding, f, byte_off, i,
                                from_half(half));
      }
    }
    if (store_done) {
      t.m.Branch(store_done);
      t.m.OpenBlock(store_done);
    }
    return;
  }
  switch (op) {
    case 0x00:
    case 0x01:
    case 0x02:
    case 0x03:
    case 0x04:
    case 0x05:
    case 0x06:
    case 0x07: {
      if (sc.cs_runtime_resources.count(binding)) {
        if (op <= 0x03)
          load_dwords(op + 1);
        else
          store_dwords(op - 3);
        break;
      }
      const Id w3 = t.Sg(srsrc + 3);
      const BufferFormat f = DecodeBufferDescriptor(t, sc, w3);
      if (op <= 0x03) {
        const auto load_word = [&](Id idx) {
          return CsSsboLoad(t, sc, binding, idx);
        };
        for (u32 i = 0; i <= op; i++)
          t.SetVg(vdata + i,
                  FormattedComponentWith(t, f, load_word, byte_off, i));
      } else {
        for (u32 i = 0; i < op - 3; i++)
          StoreFormattedComponent(t, sc, binding, f, byte_off, i,
                                  t.Vg(vdata + i));
      }
      break;
    }
    case 0x08:
      t.SetVg(vdata, load_subword(8, false));
      break;
    case 0x09:
      t.SetVg(vdata, load_subword(8, true));
      break;
    case 0x0a:
      t.SetVg(vdata, load_subword(16, false));
      break;
    case 0x0b:
      t.SetVg(vdata, load_subword(16, true));
      break;
    case 0x0c:
      load_dwords(1);
      break;
    case 0x0d:
      load_dwords(2);
      break;
    case 0x0e:
      load_dwords(4);
      break;
    case 0x0f:
      load_dwords(3);
      break;
    case 0x18:
      StoreSubDword(t, sc, binding, byte_off, 8, t.Vg(vdata));
      break;
    case 0x1a:
      StoreSubDword(t, sc, binding, byte_off, 16, t.Vg(vdata));
      break;
    case 0x1c:
      store_dwords(1);
      break;
    case 0x1d:
      store_dwords(2);
      break;
    case 0x1e:
      store_dwords(4);
      break;
    case 0x1f:
      store_dwords(3);
      break;
    default:
      WarnUnsupported("mubuf", op, w, w1);
      sc.cs_unsupported = true;
      break;
  }
  if (store_done) {
    t.m.Branch(store_done);
    t.m.OpenBlock(store_done);
  }
}

void EmitCsMtbuf(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 op = (w >> 16) & 0x7, inst_offset = w & 0xFFF;
  const bool offen = (w >> 12) & 1, idxen = (w >> 13) & 1;
  const u32 vaddr = w1 & 0xFF, vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4, soffset = (w1 >> 24) & 0xFF;
  const int b = CsBindingFor(sc, inst.pc);
  if (b < 0) {
    sc.cs_unsupported = true;
    return;
  }
  const u32 n = (op & 3) + 1;
  const u32 binding = static_cast<u32>(b);
  const Id byte_off = BufferByteOffset(t, inst, inst_offset, idxen, offen,
                                       vaddr, srsrc, soffset);
  // The instruction names the format (dfmt [22:19], nfmt [25:23]); the
  // conversion is the one buffer_load/store_format apply with the V#'s.
  const BufferFormat f = DecodeBufferFormat(t, t.U32((w >> 19) & 0xF),
                                            t.U32((w >> 23) & 0x7));
  if (op < 4) {
    const auto load_word = [&](Id idx) {
      return CsSsboLoad(t, sc, binding, idx);
    };
    base::Vector<Id> values;
    for (u32 i = 0; i < n; i++)
      values.push_back(FormattedComponentWith(t, f, load_word, byte_off, i));
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i, values[i]);
    return;
  }
  const Id store_done = BeginCsIndexedStore(t, inst);
  if (MtbufIsRawDwords(inst, n)) {
    const Id dword_idx = t.Shr(byte_off, t.U32(2));
    for (u32 i = 0; i < n; i++)
      CsSsboStore(t, sc, binding, t.Add(dword_idx, t.U32(i)), t.Vg(vdata + i));
  } else {
    for (u32 i = 0; i < n; i++)
      StoreFormattedComponent(t, sc, binding, f, byte_off, i, t.Vg(vdata + i));
  }
  if (store_done) {
    t.m.Branch(store_done);
    t.m.OpenBlock(store_done);
  }
}

static void EmitCsMimgStaged(Translator& t,
                             const Inst& inst,
                             StageContext& sc,
                             const Id* address) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 op = (w >> 18) & 0x7F, dmask = (w >> 8) & 0xF;
  const u32 vaddr = w1 & 0xFF, vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
  const MimgForm form = DecodeMimgForm(op);
  const bool mip_op = op == 0x01 || op == 0x04 || op == 0x05 || op == 0x09 ||
                      op == 0x0b;
  const bool store = MimgIsStore(op);
  const bool load = op <= 0x05;
  // _pck: the format's raw channel bits, no conversion.
  const bool pck = (op >= 0x02 && op <= 0x05) || op == 0x0a || op == 0x0b;
  const bool pck_sign = op == 0x03 || op == 0x05;
  const bool offset = form.offset;
  const bool gradients = form.derivs;
  const bool compare = form.compare;
  const bool gather = form.gather;
  const bool sample = form.sample;
  const bool resinfo = op == 0x0e;
  const bool atomic = MimgIsAtomic(op);
  if ((!store && !load && !sample && !gather && !resinfo && !atomic &&
       !form.get_lod) ||
      (pck && t.rdna_sources)) {
    WarnUnsupported("mimg.cs", op, w, w1);
    sc.cs_unsupported = true;
    return;
  }
  if (atomic && dmask == ((op == 0x10 || op == 0x1d) ? 0xFu : 0x3u)) {
    // A 64-bit atomic: no GFX7 image format holds one.
    WarnUnsupported("mimg.atomic64", op, w, w1);
    sc.cs_unsupported = true;
    return;
  }
  const bool da = (w & 0x4000) != 0;
  const u32 dim = (w >> 3) & 7;
  // An R128 T# is the first four dwords; the rest read as zero.
  const bool r128 = !t.rdna_sources && ((w >> 15) & 1);

  const auto field = [&](u32 dword, u32 shift, u32 mask) {
    if (r128 && dword >= 4)
      return t.U32(0);
    return t.And(t.Shr(t.Sg(srsrc + dword), t.U32(shift)), t.U32(mask));
  };
  const Id base_width =
      t.rdna_sources
          ? t.Add(t.Or(field(1, 30, 0x3), t.Shl(field(2, 0, 0xFFF), t.U32(2))),
                  t.U32(1))
          : t.Add(field(2, 0, 0x3FFF), t.U32(1));
  const Id base_height = t.Add(field(2, 14, 0x3FFF), t.U32(1));
  const Id base_mip = field(3, 12, 0xF);
  const Id last_mip = field(3, 16, 0xF);
  const Id safe_last_mip = t.UMax(base_mip, last_mip);
  const auto logical_or = [&](Id a, Id b) {
    return t.m.Emit(spv::Op::OpLogicalOr, t.t_bool, {a, b});
  };
  const Id image_type = field(3, 28, 0xF);
  const Id is_1d_img =
      logical_or(t.Eq(image_type, t.U32(8)), t.Eq(image_type, t.U32(12)));
  const Id is_array = logical_or(
      logical_or(t.Eq(image_type, t.U32(13)), t.Eq(image_type, t.U32(12))),
      t.Eq(image_type, t.U32(11)));
  const Id is_3d_img = t.Eq(image_type, t.U32(10));
  const Id has_slices = logical_or(is_array, is_3d_img);
  const Id is_cube = t.Eq(image_type, t.U32(11));
  const Id is_rdna_cube = t.rdna_sources ? is_cube : t.m.ConstBool(false);
  const Id is_gcn_cube = t.rdna_sources ? t.m.ConstBool(false) : is_cube;
  const Id raw_layers = t.Add(field(4, 0, 0x1FFF), t.U32(1));
  // A GCN cube counts cubes, six faces each.
  const Id descriptor_layers = t.SelectB(
      is_rdna_cube, t.UMax(raw_layers, t.U32(6)),
      t.SelectB(is_gcn_cube, t.Mul(raw_layers, t.U32(6)), raw_layers));

  // [offset] [bias] [z-compare] [derivatives] coordinates [lod | clamp]
  const u32 offset_at = 0;
  const u32 bias_at = offset ? 1u : 0u;
  const u32 compare_at = bias_at + (form.bias ? 1u : 0u);
  const u32 pre = compare_at + (compare ? 1u : 0u);
  const auto addr_raw = [&](u32 i) {
    return address ? address[i] : t.Vg(vaddr + i);
  };
  // GFX7 sizes the derivatives by the T#'s type (one per direction for 1D,
  // three for 3D, else two); RDNA by the instruction's DIM.
  const u32 rdna_derivative_dims =
      dim == 0 || dim == 4 ? 1u : dim == 2 ? 3u : 2u;
  const auto addr_vg = [&](u32 i) {
    if (!gradients)
      return addr_raw(pre + i);
    if (t.rdna_sources)
      return addr_raw(pre + rdna_derivative_dims * 2 + i);
    return t.SelectB(is_1d_img, addr_raw(pre + 2 + i),
                     t.SelectB(is_3d_img, addr_raw(pre + 6 + i),
                               addr_raw(pre + 4 + i)));
  };
  // The texture unit addresses with 0 where a coordinate is NaN.
  const auto not_nan = [&](Id v) {
    return t.SelectF(t.m.Emit(spv::Op::OpIsNan, t.t_bool, {v}), t.F32(0.f), v);
  };
  const auto addr_vgf = [&](u32 i) {
    return not_nan(t.m.Bitcast(t.t_f, addr_vg(i)));
  };
  // The address after the coordinates: an LOD, a clamp, or a mip level.
  const Id coords_have_slice = da ? t.m.ConstBool(true)
                                  : logical_or(is_3d_img, is_cube);
  const auto after_coords = [&] {
    return t.SelectB(is_1d_img, addr_vg(da ? 2 : 1),
                     t.SelectB(coords_have_slice, addr_vg(3), addr_vg(2)));
  };

  if (resinfo) {
    const Id mip = t.UMin(addr_vg(0), t.Sub(safe_last_mip, base_mip));
    const Id physical = t.Add(base_mip, mip);
    const Id comps[4] = {
        Max1(t, t.Shr(base_width, physical)),
        Max1(t, t.Shr(base_height, physical)),
        t.SelectB(has_slices, descriptor_layers, t.U32(1)),
        t.Add(t.Sub(safe_last_mip, base_mip), t.U32(1)),
    };
    u32 out = 0;
    for (int i = 0; i < 4; i++)
      if (dmask & (1 << i))
        t.SetVg(vdata + out++, comps[i]);
    return;
  }

  // The sampler's level-of-detail controls (S# dwords 1 and 2): MIN_LOD and
  // MAX_LOD are unsigned 4.8 fixed point, LOD_BIAS signed 6.8.
  const u32 ssamp = ((w1 >> 21) & 0x1F) * 4;
  const auto samp_field = [&](u32 dword, u32 shift, u32 mask) {
    return t.And(t.Shr(t.Sg(ssamp + dword), t.U32(shift)), t.U32(mask));
  };
  const auto fixed8 = [&](Id v) {
    return t.FMul(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {v}),
                  t.F32(1.f / 256.f));
  };
  const Id levels_f = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                               {t.Sub(safe_last_mip, base_mip)});
  // The level of detail relative to the view's base level: user-given, or
  // from the user's or the quad's derivatives, plus biases.
  Id raw_lod = t.F32(0.f), lod = t.F32(0.f);
  if (sample || gather || form.get_lod) {
    if (form.lod) {
      raw_lod = t.m.Bitcast(t.t_f, after_coords());
    } else if (!form.lz) {
      Id ddx[3], ddy[3];
      if (gradients) {
        const auto d = [&](u32 i) {
          return t.m.Bitcast(t.t_f, addr_raw(pre + i));
        };
        const Id zero = t.F32(0.f);
        if (t.rdna_sources) {
          const u32 n = rdna_derivative_dims;
          for (u32 c = 0; c < 3; c++) {
            ddx[c] = c < n ? d(c) : zero;
            ddy[c] = c < n ? d(n + c) : zero;
          }
        } else {
          for (u32 c = 0; c < 3; c++) {
            const Id x3 = d(c), y3 = d(3 + c);
            const Id x2 = c < 2 ? d(c) : zero, y2 = c < 2 ? d(2 + c) : zero;
            const Id x1 = c == 0 ? d(0) : zero, y1 = c == 0 ? d(1) : zero;
            ddx[c] = t.SelectF(is_1d_img, x1, t.SelectF(is_3d_img, x3, x2));
            ddy[c] = t.SelectF(is_1d_img, y1, t.SelectF(is_3d_img, y3, y2));
          }
        }
      } else {
        // No user derivatives: the quad's, as the hardware computes them.
        for (u32 c = 0; c < 3; c++) {
          Id v = addr_vgf(c);
          if (c == 1)
            v = t.SelectF(is_1d_img, t.F32(0.f), v);
          if (c == 2)
            v = t.SelectF(is_3d_img, v, t.F32(0.f));
          QuadDerivatives(t, sc, v, &ddx[c], &ddy[c]);
        }
      }
      Id size[3];
      const Id extents[3] = {base_width, base_height, descriptor_layers};
      for (u32 c = 0; c < 3; c++)
        size[c] = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                           {Max1(t, t.Shr(extents[c], base_mip))});
      raw_lod = LodFromGradients(t, ddx, ddy, size, 3);
      if (form.bias)
        raw_lod = t.FAdd(raw_lod, t.m.Bitcast(t.t_f, addr_raw(bias_at)));
    }
    lod = raw_lod;
    if (!t.rdna_sources) {
      if (!form.lz) {
        const Id bias = t.m.Bitcast(
            t.t_i, t.Shl(samp_field(2, 0, 0x3FFF), t.U32(18)));
        lod = t.FAdd(
            lod, t.FMul(t.m.Emit(spv::Op::OpConvertSToF, t.t_f,
                                 {t.m.Emit(spv::Op::OpShiftRightArithmetic,
                                           t.t_i, {bias, t.U32(18)})}),
                        t.F32(1.f / 256.f)));
      }
      lod = t.m.ExtInst(t.t_f, GLSLstd450NClamp,
                        {lod, fixed8(samp_field(1, 0, 0xFFF)),
                         fixed8(samp_field(1, 12, 0xFFF))});
    }
    if (form.clamp)
      lod = t.Ext2(GLSLstd450NMax, lod,
                   t.m.Bitcast(t.t_f, after_coords()));
  }
  if (form.get_lod) {
    // {LOD clamped to the view's levels, raw LOD}.
    const Id comps[4] = {
        t.m.ExtInst(t.t_f, GLSLstd450NClamp, {lod, t.F32(0.f), levels_f}),
        raw_lod, t.F32(0.f), t.F32(0.f)};
    u32 out = 0;
    for (u32 i = 0; i < 4; i++)
      if (dmask & (1u << i))
        t.SetVgF(vdata + out++, comps[i]);
    return;
  }

  const int b = CsBindingFor(sc, inst.pc);
  if (b < 0) {
    sc.cs_unsupported = true;
    return;
  }
  const u32 binding = static_cast<u32>(b);

  const Id base_pitch =
      t.rdna_sources ? base_width : t.Add(field(4, 13, 0x3FFF), t.U32(1));
  const auto pinned = sc.staged_formats.find(binding);
  const bool known = pinned != sc.staged_formats.end();
  // An 11_11_10 image too large to widen is staged one host R11G11B10 word
  // per texel.
  const bool packed11 = known && (pinned->second & kStagedPacked11);
  const Id gfmt = known ? t.U32(pinned->second & 0x1FF) : field(1, 20, 0x1FF);
  const Id dfmt = known ? t.U32(pinned->second & 0x3F) : field(1, 20, 0x3F);
  const Id nfmt = known ? t.U32((pinned->second >> 6) & 0xF) : field(1, 26, 0xF);
  const auto is_gfmt = [&](std::initializer_list<u32> values) {
    Id any = t.m.ConstBool(false);
    for (u32 v : values)
      any = logical_or(any, t.Eq(gfmt, t.U32(v)));
    return any;
  };
  const Id is_unorm =
      t.rdna_sources
          ? is_gfmt({1, 7, 14, 23, 56, 65, 169, 171, 173, 175, 177, 181})
          : t.IsZero(nfmt);
  const Id is_signed8 =
      t.rdna_sources ? is_gfmt({61})
                     : t.LAnd(t.Eq(dfmt, t.U32(10)), t.Eq(nfmt, t.U32(5)));
  const Id is_srgb =
      t.rdna_sources ? is_gfmt({130, 170, 172, 174, 182})
                     : t.Eq(nfmt, t.U32(9));
  const Id is_snorm8 =
      t.rdna_sources
          ? t.m.ConstBool(false)
          : t.LAnd(logical_or(logical_or(t.Eq(dfmt, t.U32(10)),
                                         t.Eq(dfmt, t.U32(1))),
                              t.Eq(dfmt, t.U32(3))),
                   t.Eq(nfmt, t.U32(1)));
  const auto snorm8 = [&](Id byte) {
    const Id sext = t.Sar(t.Shl(byte, t.U32(24)), t.U32(24));
    return t.Ext2(GLSLstd450FMax,
                  t.FMul(t.m.Emit(spv::Op::OpConvertSToF, t.t_f, {sext}),
                         t.F32(1.0f / 127.0f)),
                  t.F32(-1.f));
  };
  const auto srgb_decode = [&](Id value) {
    const Id linear = t.FMul(value, t.F32(1.f / 12.92f));
    const Id curved =
        t.m.ExtInst(t.t_f, GLSLstd450Pow,
                    {t.FMul(t.FAdd(value, t.F32(.055f)), t.F32(1.f / 1.055f)),
                     t.F32(2.4f)});
    return t.SelectF(t.m.Emit(spv::Op::OpFOrdLessThanEqual, t.t_bool,
                              {value, t.F32(.04045f)}),
                     linear, curved);
  };
  const Id is_rgba8 =
      t.rdna_sources
          ? is_gfmt({56, 60, 61, 130, 1, 5, 169, 170, 171, 172, 173, 174,
                     175, 177, 181, 182})
          : t.LAnd(logical_or(t.Eq(dfmt, t.U32(10)), t.Eq(dfmt, t.U32(1))),
                   logical_or(logical_or(logical_or(is_unorm, is_signed8),
                                         t.Eq(nfmt, t.U32(4))),
                              logical_or(is_snorm8, is_srgb)));
  const Id is_r32 = t.rdna_sources
                        ? is_gfmt({20, 21, 22})
                        : t.LAnd(t.Eq(dfmt, t.U32(4)),
                                 logical_or(t.Eq(nfmt, t.U32(4)),
                                            logical_or(t.Eq(nfmt, t.U32(5)),
                                                       t.Eq(nfmt, t.U32(7)))));
  const Id is_rg16_unorm = t.rdna_sources
                               ? is_gfmt({23})
                               : t.LAnd(t.Eq(dfmt, t.U32(5)), is_unorm);
  // 16_16 UNORM shares the half path: unpack16 / pack16 pick UNORM for it.
  const Id is_rg16f = logical_or(
      is_rg16_unorm, t.rdna_sources
                         ? is_gfmt({29})
                         : t.LAnd(t.Eq(dfmt, t.U32(5)), t.Eq(nfmt, t.U32(7))));
  const Id is_rg16_signed =
      t.rdna_sources ? is_gfmt({28})
                     : t.LAnd(t.Eq(dfmt, t.U32(5)), t.Eq(nfmt, t.U32(5)));
  const Id is_rg16i =
      t.rdna_sources ? is_gfmt({27, 28})
                     : logical_or(is_rg16_signed, t.LAnd(t.Eq(dfmt, t.U32(5)),
                                                         t.Eq(nfmt, t.U32(4))));
  const Id is_r16_unorm =
      t.rdna_sources ? is_gfmt({7}) : t.LAnd(t.Eq(dfmt, t.U32(2)), is_unorm);
  const Id is_r16 = logical_or(
      is_r16_unorm, t.rdna_sources
                        ? is_gfmt({13})
                        : t.LAnd(t.Eq(dfmt, t.U32(2)), t.Eq(nfmt, t.U32(7))));
  const Id is_rg8 =
      t.rdna_sources
          ? is_gfmt({14, 18})
          : t.LAnd(t.Eq(dfmt, t.U32(3)),
                   logical_or(logical_or(is_unorm, t.Eq(nfmt, t.U32(4))),
                              is_snorm8));
  const Id is_rgba16_unorm =
      t.rdna_sources ? is_gfmt({65}) : t.LAnd(t.Eq(dfmt, t.U32(12)), is_unorm);
  const Id is_rgba16 = logical_or(
      is_rgba16_unorm,
      t.rdna_sources ? is_gfmt({71})
                     : t.LAnd(t.Eq(dfmt, t.U32(12)), t.Eq(nfmt, t.U32(7))));
  const Id is_unorm16 = logical_or(logical_or(is_r16_unorm, is_rgba16_unorm),
                                   is_rg16_unorm);
  const auto unpack16 = [&](Id word) {
    const Id half = t.m.ExtInst(t.t_v2, GLSLstd450UnpackHalf2x16, {word});
    const Id unorm = t.m.ExtInst(t.t_v2, GLSLstd450UnpackUnorm2x16, {word});
    return t.m.CompositeConstruct(
        t.t_v2, {t.SelectF(is_unorm16, t.m.CompositeExtract(t.t_f, unorm, 0),
                           t.m.CompositeExtract(t.t_f, half, 0)),
                 t.SelectF(is_unorm16, t.m.CompositeExtract(t.t_f, unorm, 1),
                           t.m.CompositeExtract(t.t_f, half, 1))});
  };
  const auto pack16 = [&](Id pair) {
    return t.SelectB(is_unorm16,
                     t.m.ExtInst(t.t_u, GLSLstd450PackUnorm2x16, {pair}),
                     t.m.ExtInst(t.t_u, GLSLstd450PackHalf2x16, {pair}));
  };
  const Id is_r11g11b10f =
      t.rdna_sources
          ? is_gfmt({36})
          : t.LAnd(logical_or(t.Eq(dfmt, t.U32(6)), t.Eq(dfmt, t.U32(7))),
                   t.Eq(nfmt, t.U32(7)));
  const Id f11_wide = packed11 ? t.m.ConstBool(false) : is_r11g11b10f;
  const Id is_rgb9e5 = t.rdna_sources ? is_gfmt({132}) : t.m.ConstBool(false);
  const Id is_rgb5a1 = t.rdna_sources ? is_gfmt({134}) : t.m.ConstBool(false);
  const Id is_rgb10a2 = t.rdna_sources
                            ? is_gfmt({50})
                            : t.LAnd(t.Eq(dfmt, t.U32(9)), is_unorm);
  const auto unpack_unorm = [&](Id word, u32 channel, u32 rgb_bits) {
    const u32 bits = channel < 3 ? rgb_bits : (rgb_bits == 10 ? 2 : 1);
    const Id field_value =
        t.And(t.Shr(word, t.U32(channel * rgb_bits)), t.U32((1u << bits) - 1));
    return t.FMul(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {field_value}),
                  t.F32(1.0f / float((1u << bits) - 1)));
  };
  const auto unpack_rgb = [&](Id word, u32 channel, Id fallback) {
    Id v = t.SelectF(is_rgb10a2, unpack_unorm(word, channel, 10), fallback);
    if (!t.rdna_sources)
      return v;
    if (!known || (pinned->second & 511) == 134)
      v = t.SelectF(is_rgb5a1, unpack_unorm(word, channel, 5), v);
    if (store || (known && (pinned->second & 511) != 132))
      return v;
    Id rgb9 = t.F32(1.f);
    if (channel < 3) {
      // The three unsigned mantissas share a scale of 2^(E - 15 - 9).
      const Id expo = t.Add(t.Shr(word, t.U32(27)), t.U32(127 - 24));
      const Id scale = t.m.Bitcast(t.t_f, t.Shl(expo, t.U32(23)));
      const Id mant = t.And(t.Shr(word, t.U32(channel * 9)), t.U32(511));
      rgb9 = t.FMul(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {mant}), scale);
    }
    return t.SelectF(is_rgb9e5, rgb9, v);
  };
  const auto pack_unorm = [&](const Id comp[4], u32 rgb_bits) {
    Id word = t.U32(0);
    for (int i = 0; i < 4; i++) {
      const u32 max = (1u << (i < 3 ? rgb_bits : (rgb_bits == 10 ? 2 : 1))) - 1;
      const Id clamped = t.Ext2(GLSLstd450FMin,
                                t.Ext2(GLSLstd450FMax, comp[i], t.F32(0.f)),
                                t.F32(1.f));
      const Id scaled = t.m.ExtInst(t.t_f, GLSLstd450RoundEven,
                                    {t.FMul(clamped, t.F32(float(max)))});
      word = t.Or(word, t.Shl(t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {scaled}),
                              t.U32(i * rgb_bits)));
    }
    return word;
  };
  // Unsigned small floats: 5 exponent bits over `m` mantissa bits.
  const auto uf_unpack = [&](Id word, u32 shift, u32 m) {
    const Id v = t.Shr(word, t.U32(shift));
    const Id mant = t.And(v, t.U32((1u << m) - 1));
    const Id expo = t.And(t.Shr(v, t.U32(m)), t.U32(31));
    const Id normal = t.m.Bitcast(
        t.t_f, t.Or(t.Shl(t.Add(expo, t.U32(112)), t.U32(23)),
                    t.Shl(mant, t.U32(23 - m))));
    const Id denormal =
        t.FMul(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {mant}),
               t.m.Bitcast(t.t_f, t.U32((127u - 14u - m) << 23)));
    const Id special = t.SelectF(t.IsZero(mant),
                                 t.m.Bitcast(t.t_f, t.U32(0x7F800000)),
                                 t.m.Bitcast(t.t_f, t.U32(0x7FC00000)));
    return t.SelectF(t.Eq(expo, t.U32(0)), denormal,
                     t.SelectF(t.Eq(expo, t.U32(31)), special, normal));
  };
  const auto uf_pack = [&](Id f, u32 m) {
    const Id bits = t.m.Bitcast(t.t_u, f);
    const Id e32 = t.And(t.Shr(bits, t.U32(23)), t.U32(0xFF));
    const Id normal = t.Or(t.Shl(t.Sub(e32, t.U32(112)), t.U32(m)),
                           t.Shr(t.And(bits, t.U32(0x7FFFFF)), t.U32(23 - m)));
    const Id denormal = t.m.Emit(
        spv::Op::OpConvertFToU, t.t_u,
        {t.FMul(f, t.m.Bitcast(t.t_f, t.U32((127u + 14u + m) << 23)))});
    const Id largest = t.U32((30u << m) | ((1u << m) - 1));
    const Id value = t.SelectB(t.Ult(e32, t.U32(113)), denormal,
                               t.SelectB(t.Ult(t.U32(142), e32), largest,
                                         normal));
    return t.SelectB(t.FLt(t.F32(0.f), f), value, t.U32(0));
  };
  const auto unpack11 = [&](Id word, int channel) {
    return channel == 0   ? uf_unpack(word, 0, 6)
           : channel == 1 ? uf_unpack(word, 11, 6)
           : channel == 2 ? uf_unpack(word, 22, 5)
                          : t.F32(1.f);
  };
  const Id is_int =
      t.rdna_sources ? is_gfmt({5, 11, 12, 18, 20, 21, 27, 28, 60, 61, 62, 63,
                                69, 70, 75, 76})
                     : logical_or(t.Eq(nfmt, t.U32(4)), t.Eq(nfmt, t.U32(5)));
  // 16 UINT / SINT, staged one dword per texel.
  const Id is_r16i =
      t.rdna_sources ? is_gfmt({11, 12}) : t.LAnd(t.Eq(dfmt, t.U32(2)), is_int);
  const Id is_r16_signed =
      t.rdna_sources ? is_gfmt({12}) : t.Eq(nfmt, t.U32(5));
  const Id is_rgba16u = t.rdna_sources ? is_gfmt({69, 70})
                                       : t.LAnd(t.Eq(dfmt, t.U32(12)), is_int);
  const Id is_signed16 = t.rdna_sources ? is_gfmt({70}) : t.Eq(nfmt, t.U32(5));
  const Id is_int_or_float = logical_or(is_int, t.Eq(nfmt, t.U32(7)));
  const Id is_rg32_raw =
      t.rdna_sources ? is_gfmt({62, 63, 64})
                     : t.LAnd(t.Eq(dfmt, t.U32(11)), is_int_or_float);
  const Id is_rgba32_raw =
      t.rdna_sources ? is_gfmt({75, 76, 77, 179, 180})
                     : t.LAnd(t.Eq(dfmt, t.U32(14)), is_int_or_float);
  const Id is_block2 = logical_or(is_rgba16u, is_rg32_raw);
  const Id is_raw_block = logical_or(is_block2, is_rgba32_raw);
  Id supported_format = logical_or(is_rgba8, is_r32);
  supported_format = logical_or(supported_format, is_rg16f);
  if (load || store) {
    supported_format = logical_or(supported_format, is_rg16i);
    supported_format = logical_or(supported_format, is_r16i);
  }
  supported_format = logical_or(supported_format, is_r16);
  supported_format = logical_or(supported_format, is_rg8);
  supported_format = logical_or(supported_format, is_rgba16);
  supported_format = logical_or(supported_format, is_r11g11b10f);
  supported_format = logical_or(supported_format, is_rgb10a2);
  if (!store)
    supported_format = logical_or(supported_format, is_rgb9e5);
  supported_format = logical_or(supported_format, is_rgb5a1);
  supported_format = logical_or(supported_format, is_raw_block);
  const Id supported_type = logical_or(
      logical_or(t.Eq(image_type, t.U32(9)), t.Eq(image_type, t.U32(8))),
      has_slices);
  Id requested_mip = mip_op ? after_coords() : t.U32(0);
  if ((sample || gather) && !form.lz) {
    // The nearest level; mip filter NONE keeps the base one. (LINEAR's blend
    // of the two nearest levels is not modelled.)
    const Id nearest = t.m.Emit(
        spv::Op::OpConvertFToU, t.t_u,
        {t.Ext1(GLSLstd450Floor,
                t.FAdd(t.Ext2(GLSLstd450NMax, lod, t.F32(0.f)), t.F32(.5f)))});
    requested_mip =
        t.rdna_sources
            ? nearest
            : t.SelectB(t.IsZero(samp_field(2, 26, 3)), t.U32(0), nearest);
  }
  const Id view_mip = t.UMin(requested_mip, t.Sub(safe_last_mip, base_mip));
  const Id physical_mip = t.Add(base_mip, view_mip);
  const Id width = Max1(t, t.Shr(base_width, physical_mip));
  const Id height = Max1(t, t.Shr(base_height, physical_mip));
  Id x = addr_vg(0);
  Id y = t.SelectB(is_1d_img, t.U32(0), addr_vg(1));
  Id x1 = 0, y1 = 0, wx = 0, wy = 0;
  Id is_point = t.m.ConstBool(false);
  // Texel addressing per the sampler's CLAMP_X/Y/Z: wrap, mirror, or clamp.
  const auto texel_address = [&](Id i, Id size, u32 axis) {
    const Id mode = t.And(t.Shr(t.Sg(ssamp), t.U32(axis * 3)), t.U32(7));
    const Id si = t.m.Bitcast(t.t_i, i);
    const Id ssize = t.m.Bitcast(t.t_i, size);
    const Id wrapped = t.m.Emit(spv::Op::OpSMod, t.t_i, {si, ssize});
    const Id two = t.m.Bitcast(t.t_i, t.Shl(size, t.U32(1)));
    const Id m = t.m.Bitcast(t.t_u, t.m.Emit(spv::Op::OpSMod, t.t_i, {si, two}));
    const Id mirrored =
        t.SelectB(t.Ult(m, size), m, t.Sub(t.Sub(t.Shl(size, t.U32(1)), m),
                                           t.U32(1)));
    const Id clamped = t.m.Bitcast(
        t.t_u, t.m.ExtInst(t.t_i, GLSLstd450SClamp,
                           {si, t.m.Bitcast(t.t_i, t.U32(0)),
                            t.m.Bitcast(t.t_i, t.Sub(size, t.U32(1)))}));
    const Id plain = t.LAnd(t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {is_cube}),
                            t.Eq(mode, t.U32(0)));
    const Id mirror = t.LAnd(t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {is_cube}),
                             t.Eq(mode, t.U32(1)));
    return t.SelectB(plain, t.m.Bitcast(t.t_u, wrapped),
                     t.SelectB(mirror, mirrored, clamped));
  };
  if (sample || gather) {
    const Id width_f = t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {width});
    const Id height_f = t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {height});
    const Id cube_bias = t.SelectF(is_cube, t.F32(1.f), t.F32(0.f));
    // UNORM addresses in texels rather than normalized coordinates.
    const bool unnormalized = !t.rdna_sources && ((w >> 12) & 1);
    const Id scale_x = unnormalized ? t.F32(1.f) : width_f;
    const Id scale_y = unnormalized ? t.F32(1.f) : height_f;
    Id sample_fx = t.FSub(t.FMul(t.FSub(addr_vgf(0), cube_bias), scale_x),
                          t.F32(0.5f));
    Id sample_fy = t.FSub(t.FMul(t.FSub(addr_vgf(1), cube_bias), scale_y),
                          t.F32(0.5f));
    if (sample) {
      // Point filtering (the magnification filter up close, else the
      // minification one) takes the texel under the coordinate.
      Id point = is_int;
      if (!t.rdna_sources) {
        const Id magnified = t.m.Emit(spv::Op::OpFOrdLessThanEqual, t.t_bool,
                                      {lod, t.F32(0.f)});
        const Id filter = t.SelectB(magnified, samp_field(2, 20, 3),
                                    samp_field(2, 22, 3));
        point = logical_or(point, t.IsZero(filter));
      }
      sample_fx = t.SelectF(point, t.FAdd(sample_fx, t.F32(.5f)), sample_fx);
      sample_fy = t.SelectF(point, t.FAdd(sample_fy, t.F32(.5f)), sample_fy);
      is_point = point;
    }
    const Id fx0 = t.Ext1(GLSLstd450Floor, sample_fx);
    const Id fy0 = t.Ext1(GLSLstd450Floor, sample_fy);
    wx = t.FSub(sample_fx, fx0);
    wy = t.FSub(sample_fy, fy0);
    Id ix = t.m.Bitcast(t.t_u, t.m.Emit(spv::Op::OpConvertFToS, t.t_i, {fx0}));
    Id iy = t.m.Bitcast(t.t_u, t.m.Emit(spv::Op::OpConvertFToS, t.t_i, {fy0}));
    if (offset) {
      const Id packed = address ? address[0] : t.Vg(vaddr);
      const auto signed_offset = [&](u32 bit) {
        const Id raw = t.And(t.Shr(packed, t.U32(bit)), t.U32(0x3F));
        return t.Sub(t.Xor(raw, t.U32(0x20)), t.U32(0x20));
      };
      ix = t.Add(ix, signed_offset(0));
      iy = t.Add(iy, signed_offset(8));
    }
    x = texel_address(ix, width, 0);
    x1 = texel_address(t.Add(ix, t.U32(1)), width, 0);
    y = t.SelectB(is_1d_img, t.U32(0), texel_address(iy, height, 1));
    y1 = t.SelectB(is_1d_img, t.U32(0), texel_address(t.Add(iy, t.U32(1)), height, 1));
  }
  const Id linear_general = t.rdna_sources
                                ? t.m.ConstBool(false)
                                : t.Eq(field(3, 20, 0x1F), t.U32(31));
  const Id pow2_pad =
      t.rdna_sources ? t.m.ConstBool(false) : t.IsNonZero(field(3, 25, 1));
  const Id stored_height = t.SelectB(pow2_pad, BitCeil(t, height), height);
  const Id pitch = LinearMipPitch(t, base_pitch, stored_height, physical_mip,
                                  linear_general, pow2_pad);
  const Id raw_base_array =
      t.rdna_sources ? field(4, 16, 0x1FFF) : field(5, 0, 0x1FFF);
  const Id raw_last_array = t.rdna_sources
                                ? t.Add(descriptor_layers, t.U32(~0u))
                                : field(5, 13, 0x1FFF);
  const Id base_array = t.SelectB(is_3d_img, t.U32(0), raw_base_array);
  const Id last_array = t.SelectB(
      is_3d_img, t.Add(descriptor_layers, t.U32(~0u)), raw_last_array);
  Id addr_slice = t.SelectB(is_1d_img, addr_vg(1), addr_vg(2));
  if (sample || gather) {
    // Sampled slices are floats: a 3D image's is normalized, an array's
    // rounds to the nearest layer, and a GCN cube's is face + 8 * cube.
    const Id raw_f = t.m.Bitcast(t.t_f, addr_slice);
    const Id f = t.SelectF(t.m.Emit(spv::Op::OpIsNan, t.t_bool, {raw_f}),
                           t.F32(0.f), raw_f);
    const auto to_u = [&](Id v) {
      return t.m.Emit(spv::Op::OpConvertFToU, t.t_u,
                      {t.Ext2(GLSLstd450FMax, v, t.F32(0.f))});
    };
    const Id rounded = to_u(t.Ext1(GLSLstd450Floor, t.FAdd(f, t.F32(.5f))));
    const Id depth_f =
        t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {descriptor_layers});
    Id depth_texel = t.m.Bitcast(
        t.t_u, t.m.Emit(spv::Op::OpConvertFToS, t.t_i,
                        {t.Ext1(GLSLstd450Floor, t.FMul(f, depth_f))}));
    if (offset) {
      const Id oz = t.And(t.Shr(addr_raw(offset_at), t.U32(16)), t.U32(0x3F));
      depth_texel =
          t.Add(depth_texel, t.Sub(t.Xor(oz, t.U32(0x20)), t.U32(0x20)));
    }
    const Id depth_slice = texel_address(depth_texel, descriptor_layers, 2);
    const Id gcn_face = t.Add(t.Mul(t.Shr(rounded, t.U32(3)), t.U32(6)),
                              t.And(rounded, t.U32(7)));
    addr_slice = t.SelectB(
        is_3d_img, depth_slice,
        t.SelectB(is_rdna_cube,
                  t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {f}),
                  t.SelectB(is_gcn_cube, gcn_face, rounded)));
  }
  const Id view_layer =
      da ? addr_slice : t.SelectB(is_3d_img, addr_slice, t.U32(0));
  const Id physical_layer = t.Add(base_array, view_layer);
  const Id padded_layers =
      t.SelectB(pow2_pad, BitCeil(t, descriptor_layers), descriptor_layers);
  const Id layers = t.SelectB(has_slices, padded_layers, t.U32(1));
  Id array_ok =
      t.LAnd(t.Ult(base_array, layers), t.Uge(last_array, base_array));
  array_ok = t.LAnd(array_ok, t.Ule(view_layer, t.Sub(last_array, base_array)));
  array_ok = t.LAnd(array_ok, t.Ult(physical_layer, layers));
  const Id layer_ok = t.m.Emit(spv::Op::OpSelect, t.t_bool,
                               {has_slices, array_ok, t.m.ConstBool(true)});
  Id valid = t.LAnd(t.Ult(x, width), t.Ult(y, height));
  valid = t.LAnd(valid, layer_ok);
  valid = t.LAnd(valid, t.Uge(last_mip, base_mip));
  valid = t.LAnd(valid, supported_type);
  valid = t.LAnd(valid, supported_format);
  if (load || sample || gather) {
    if (gather) {
      for (u32 i = 0; i < 4; i++)
        t.SetVg(vdata + i, t.U32(0));
    } else {
      u32 out = 0;
      for (int i = 0; i < 4; i++)
        if (dmask & (1 << i))
          t.SetVg(vdata + out++, t.U32(0));
    }
  }

  const Id access_blk = t.m.NewBlock(), merge_blk = t.m.NewBlock();
  t.m.SelectionMerge(merge_blk);
  t.m.BranchConditional(valid, access_blk, merge_blk);
  t.m.OpenBlock(access_blk);

  const Id layer = t.SelectB(has_slices, physical_layer, t.U32(0));
  const Id mip_off = MipChainOffset(t, base_pitch, base_height, layers,
                                    physical_mip, linear_general, pow2_pad);
  const Id layer_off = t.Mul(layer, t.Mul(pitch, stored_height));
  const Id texel_idx =
      t.Add(mip_off, t.Add(layer_off, t.Add(t.Mul(y, pitch), x)));
  Id dword_idx = t.SelectB(is_rgba16, t.Mul(texel_idx, t.U32(2)), texel_idx);
  dword_idx = t.SelectB(f11_wide, t.Mul(texel_idx, t.U32(4)), dword_idx);
  dword_idx = t.SelectB(is_block2, t.Mul(texel_idx, t.U32(2)), dword_idx);
  dword_idx = t.SelectB(is_rgba32_raw, t.Mul(texel_idx, t.U32(4)), dword_idx);
  const Id wide2 = logical_or(logical_or(is_rgba16, f11_wide),
                              logical_or(is_block2, is_rgba32_raw));
  const Id wide4 = logical_or(f11_wide, is_rgba32_raw);

  // A read-only single-mip linear 8/16-bit image is bound as the guest bytes
  // instead of a copy widened to one dword per texel.
  const bool may_pack = !t.rdna_sources && !sc.cs_written.count(binding);
  Id packed = 0, packed_bytes = 0;
  if (may_pack) {
    const Id tiling = field(3, 20, 0x1F);
    const Id narrow = logical_or(t.Eq(dfmt, t.U32(1)),
                                 logical_or(t.Eq(dfmt, t.U32(2)),
                                            t.Eq(dfmt, t.U32(3))));
    packed = t.LAnd(
        t.LAnd(logical_or(t.Eq(tiling, t.U32(8)), t.Eq(tiling, t.U32(31))),
               t.IsZero(last_mip)),
        narrow);
    packed_bytes = t.SelectB(t.Eq(dfmt, t.U32(1)), t.U32(1), t.U32(2));
  }
  const auto packed_word = [&](Id texel, Id word) {
    return may_pack ? t.SelectB(packed,
                                t.Shr(t.Mul(texel, packed_bytes), t.U32(2)),
                                word)
                    : word;
  };
  const auto packed_value = [&](Id texel, Id raw) {
    if (!may_pack)
      return raw;
    const Id shift =
        t.Shl(t.And(t.Mul(texel, packed_bytes), t.U32(3)), t.U32(3));
    const Id mask = t.SelectB(t.Eq(packed_bytes, t.U32(1)), t.U32(0xFF),
                              t.U32(0xFFFF));
    return t.SelectB(packed, t.And(t.Shr(raw, shift), mask), raw);
  };
  dword_idx = packed_word(texel_idx, dword_idx);

  const auto swizzle = [&](const Id values[4], u32 component) {
    const Id selector = field(3, component * 3, 7);
    // Unconverted (_pck) data selects the constants as integers.
    const Id one =
        pck ? t.U32(1) : t.SelectB(is_int, t.U32(1), t.U32(0x3f800000));
    const Id vector = t.m.CompositeConstruct(
        t.m.TypeVec(t.t_u, 4), {values[0], values[1], values[2], values[3]});
    const Id value = t.m.Emit(spv::Op::OpVectorExtractDynamic, t.t_u,
                              {vector, t.And(selector, t.U32(3))});
    return t.SelectB(t.Uge(selector, t.U32(4)), value,
                     t.SelectB(t.Eq(selector, t.U32(1)), one, t.U32(0)));
  };

  if (load) {
    const Id raw =
        packed_value(texel_idx, CsSsboLoad(t, sc, binding, dword_idx));
    const Id has_second = wide2;
    const Id raw_hi = CsSsboLoad(
        t, sc, binding,
        t.SelectB(has_second, t.Add(dword_idx, t.U32(1)), dword_idx));
    const Id raw_2 =
        CsSsboLoad(t, sc, binding,
                   t.SelectB(wide4, t.Add(dword_idx, t.U32(2)), dword_idx));
    const Id raw_3 =
        CsSsboLoad(t, sc, binding,
                   t.SelectB(wide4, t.Add(dword_idx, t.U32(3)), dword_idx));
    const Id halfs = unpack16(raw);
    const Id halfs_hi = unpack16(raw_hi);
    const Id float_component[4] = {raw, raw_hi, raw_2, raw_3};
    Id values[4];
    for (int i = 0; i < 4; i++) {
      const Id byte = t.And(t.Shr(raw, t.U32(i * 8u)), t.U32(0xFF));
      Id normalized = t.FMul(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {byte}),
                             t.F32(1.0f / 255.0f));
      if (i < 3)
        normalized = t.SelectF(is_srgb, srgb_decode(normalized), normalized);
      Id value = t.SelectB(logical_or(is_unorm, is_srgb),
                           t.m.Bitcast(t.t_u, normalized), byte);
      value = t.SelectB(is_signed8, t.Sar(t.Shl(byte, t.U32(24)), t.U32(24)),
                        value);
      value = t.SelectB(is_snorm8, t.m.Bitcast(t.t_u, snorm8(byte)), value);
      const Id half =
          i < 2 ? t.m.Bitcast(t.t_u, t.m.CompositeExtract(t.t_f, halfs, i))
                : t.U32(0);
      value = t.SelectB(is_rg16f, half, value);
      Id integer_half =
          i < 2 ? t.And(t.Shr(raw, t.U32(i * 16)), t.U32(0xffff)) : t.U32(0);
      integer_half = t.SelectB(is_rg16_signed,
                               t.Sar(t.Shl(integer_half, t.U32(16)), t.U32(16)),
                               integer_half);
      value = t.SelectB(is_rg16i, integer_half, value);
      value = t.SelectB(is_r16, i == 0 ? half : t.U32(0), value);
      if (i == 0) {
        const Id low = t.And(raw, t.U32(0xffff));
        value = t.SelectB(
            is_r16i,
            t.SelectB(is_r16_signed, t.Sar(t.Shl(low, t.U32(16)), t.U32(16)),
                      low),
            value);
      } else {
        value = t.SelectB(is_r16i, t.U32(0), value);
      }
      value = t.SelectB(is_rg8, i < 2 ? value : t.U32(0), value);
      const Id wide_half = t.m.Bitcast(
          t.t_u, t.m.CompositeExtract(t.t_f, i < 2 ? halfs : halfs_hi,
                                      i < 2 ? i : i - 2));
      value = t.SelectB(is_rgba16, wide_half, value);
      value = t.SelectB(
          is_r11g11b10f,
          packed11 ? t.m.Bitcast(t.t_u, unpack11(raw, i)) : float_component[i],
          value);
      value = t.SelectB(is_r32, i == 0 ? raw : t.U32(0), value);
      Id raw_half = t.And(t.Shr(i < 2 ? raw : raw_hi, t.U32((i & 1) * 16u)),
                          t.U32(0xFFFF));
      raw_half = t.SelectB(
          is_signed16, t.Sar(t.Shl(raw_half, t.U32(16)), t.U32(16)), raw_half);
      value = t.SelectB(is_rgba16u, raw_half, value);
      value = t.SelectB(is_rg32_raw,
                        i == 0 ? raw : (i == 1 ? raw_hi : t.U32(0)), value);
      value = t.SelectB(is_rgba32_raw, float_component[i], value);
      values[i] =
          t.m.Bitcast(t.t_u, unpack_rgb(raw, i, t.m.Bitcast(t.t_f, value)));
    }
    if (pck) {
      // The channels' stored bits instead, before any conversion. A widened
      // 11/10-bit float channel is staged as a float: re-encode it.
      const Id words[4] = {raw, raw_hi, raw_2, raw_3};
      for (u32 c = 0; c < 4; c++) {
        const Id bits = ImageChannelBits(t, dfmt, c);
        Id dword, shift;
        ImageChannelPlace(t, dfmt, c, &dword, &shift);
        Id word = words[3];
        for (u32 d = 3; d-- > 0;)
          word = t.SelectB(t.Eq(dword, t.U32(d)), words[d], word);
        Id v = t.Shr(word, shift);
        if (c < 3) {
          const Id f = t.m.Bitcast(t.t_f, float_component[c]);
          v = t.SelectB(f11_wide,
                        t.SelectB(t.Eq(bits, t.U32(11)), F32ToUfloat(t, f, 6),
                                  F32ToUfloat(t, f, 5)),
                        v);
        }
        values[c] = ExtendBits(t, v, bits, pck_sign);
      }
    }
    u32 out = 0;
    for (u32 i = 0; i < 4; i++)
      if (dmask & (1u << i))
        t.SetVg(vdata + out++, swizzle(values, i));
  } else if (sample || gather) {
    const Id has_second = wide2;
    const auto texel_at = [&](Id xx, Id yy) {
      return t.Add(mip_off, t.Add(layer_off, t.Add(t.Mul(yy, pitch), xx)));
    };
    const auto decode = [&](Id texel, Id out[4]) {
      Id idx = t.SelectB(is_rgba16, t.Mul(texel, t.U32(2)), texel);
      idx = t.SelectB(f11_wide, t.Mul(texel, t.U32(4)), idx);
      idx = t.SelectB(is_block2, t.Mul(texel, t.U32(2)), idx);
      idx = t.SelectB(is_rgba32_raw, t.Mul(texel, t.U32(4)), idx);
      idx = packed_word(texel, idx);
      const Id raw = packed_value(texel, CsSsboLoad(t, sc, binding, idx));
      const Id raw_hi = CsSsboLoad(
          t, sc, binding, t.SelectB(has_second, t.Add(idx, t.U32(1)), idx));
      const Id raw_2 = CsSsboLoad(t, sc, binding,
                                  t.SelectB(wide4, t.Add(idx, t.U32(2)), idx));
      const Id raw_3 = CsSsboLoad(t, sc, binding,
                                  t.SelectB(wide4, t.Add(idx, t.U32(3)), idx));
      const Id halfs = unpack16(raw);
      const Id halfs_hi = unpack16(raw_hi);
      const Id fcomp[4] = {raw, raw_hi, raw_2, raw_3};
      for (int i = 0; i < 4; i++) {
        const Id byte = t.And(t.Shr(raw, t.U32(i * 8u)), t.U32(0xFF));
        const Id byte_f =
            t.FMul(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {byte}),
                   t.F32(1.0f / 255.0f));
        Id v = byte_f;
        if (i < 3)
          v = t.SelectF(is_srgb, srgb_decode(byte_f), v);
        v = t.SelectF(is_r32, i == 0 ? t.m.Bitcast(t.t_f, raw) : t.F32(0.f), v);
        const Id half =
            i < 2 ? t.m.CompositeExtract(t.t_f, halfs, i) : t.F32(0.f);
        v = t.SelectF(is_rg16f, half, v);
        v = t.SelectF(
            is_r16, i == 0 ? t.m.CompositeExtract(t.t_f, halfs, 0) : t.F32(0.f),
            v);
        v = t.SelectF(is_rg8, i < 2 ? byte_f : t.F32(0.f), v);
        v = t.SelectF(t.LAnd(is_int, logical_or(is_rgba8, is_rg8)),
                      t.m.Bitcast(t.t_f, byte), v);
        v = t.SelectF(is_snorm8, snorm8(byte), v);
        const Id wide = t.m.CompositeExtract(t.t_f, i < 2 ? halfs : halfs_hi,
                                             i < 2 ? i : i - 2);
        v = t.SelectF(is_rgba16, wide, v);
        v = t.SelectF(
            is_r11g11b10f,
            packed11 ? unpack11(raw, i) : t.m.Bitcast(t.t_f, fcomp[i]), v);
        v = t.SelectF(is_rg32_raw,
                      i < 2 ? t.m.Bitcast(t.t_f, fcomp[i]) : t.F32(0.f), v);
        v = t.SelectF(is_rgba32_raw, t.m.Bitcast(t.t_f, fcomp[i]), v);
        out[i] = unpack_rgb(raw, i, v);
      }
      Id values[4];
      for (u32 i = 0; i < 4; i++)
        values[i] = t.m.Bitcast(t.t_u, out[i]);
      for (u32 i = 0; i < 4; i++)
        out[i] = t.m.Bitcast(t.t_f, swizzle(values, i));
    };
    Id c00[4], c10[4], c01[4], c11[4];
    decode(texel_at(x, y), c00);
    decode(texel_at(x1, y), c10);
    decode(texel_at(x, y1), c01);
    decode(texel_at(x1, y1), c11);
    if (compare) {
      // Percentage-closer: each texel passes `ref FUNC texel`, then filters.
      const Id ref = t.m.Bitcast(t.t_f, addr_raw(compare_at));
      const Id func = t.And(t.Shr(t.Sg(ssamp), t.U32(12)), t.U32(7));
      const auto passes = [&](Id texel) {
        const Id lt =
            t.m.Emit(spv::Op::OpFOrdLessThan, t.t_bool, {ref, texel});
        const Id eq = t.m.Emit(spv::Op::OpFOrdEqual, t.t_bool, {ref, texel});
        const Id gt =
            t.m.Emit(spv::Op::OpFOrdGreaterThan, t.t_bool, {ref, texel});
        const Id by_func[8] = {
            t.m.ConstBool(false),
            lt,
            eq,
            logical_or(lt, eq),
            gt,
            t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {eq}),
            logical_or(gt, eq),
            t.m.ConstBool(true),
        };
        Id pass = by_func[0];
        for (u32 f = 1; f < 8; f++)
          pass = t.m.Emit(spv::Op::OpSelect, t.t_bool,
                          {t.Eq(func, t.U32(f)), by_func[f], pass});
        return t.SelectF(pass, t.F32(1.f), t.F32(0.f));
      };
      Id* corners[4] = {c00, c10, c01, c11};
      for (Id* c : corners) {
        c[0] = passes(c[0]);
        for (u32 i = 1; i < 4; i++)
          c[i] = c[0];
      }
    }
    if (gather) {
      u32 comp = 0;
      for (u32 i = 0; i < 4; i++)
        if (dmask & (1u << i)) {
          comp = i;
          break;
        }
      t.SetVgF(vdata + 0, c01[comp]);
      t.SetVgF(vdata + 1, c11[comp]);
      t.SetVgF(vdata + 2, c10[comp]);
      t.SetVgF(vdata + 3, c00[comp]);
    } else {
      const auto mix = [&](Id a, Id b, Id w) {
        return t.FAdd(a, t.FMul(t.FSub(b, a), w));
      };
      u32 out = 0;
      for (int i = 0; i < 4; i++) {
        if (!(dmask & (1 << i)))
          continue;
        const Id top = mix(c00[i], c10[i], wx);
        const Id bot = mix(c01[i], c11[i], wx);
        t.SetVg(vdata + out++,
                t.SelectB(is_point, t.m.Bitcast(t.t_u, c00[i]),
                          t.m.Bitcast(t.t_u, mix(top, bot, wy))));
      }
    }
  } else if (atomic) {
    const bool glc = (w >> 13) & 1;
    const Id ptr = CsSsboPtr(t, sc, binding, dword_idx);
    const bool swap2 = op == 0x10 || op == 0x1d;
    const Id cmp = swap2 ? t.Vg(vdata + 1) : t.U32(0);
    const Id old_value = ImageAtomicOp(t, op, ptr, t.Vg(vdata), cmp);
    if (old_value)
      CsMarkWritten(t, sc, binding, dword_idx, 0,
                    op == 0x10   ? t.Eq(old_value, cmp)
                    : op == 0x1d ? FloatCasMatched32(t, old_value, cmp)
                                 : 0);
    if (glc && old_value)
      t.SetVg(vdata, old_value);
  } else if (pck) {
    // Raw channel bits into their fields of the staged texel; a widened
    // 11/10-bit float channel is staged as a float.
    Id words[4] = {CsSsboLoad(t, sc, binding, dword_idx), 0, 0, 0};
    for (u32 d = 1; d < 4; d++)
      words[d] = CsSsboLoad(
          t, sc, binding,
          t.SelectB(d == 1 ? wide2 : wide4, t.Add(dword_idx, t.U32(d)),
                    dword_idx));
    u32 reg = 0;
    for (u32 c = 0; c < 4; c++) {
      if (!(dmask & (1u << c)))
        continue;
      const Id v = t.Vg(vdata + reg++);
      const Id bits = ImageChannelBits(t, dfmt, c);
      Id dword, shift;
      ImageChannelPlace(t, dfmt, c, &dword, &shift);
      for (u32 d = 0; d < 4; d++)
        words[d] = t.SelectB(
            t.Eq(dword, t.U32(d)),
            t.m.Emit(spv::Op::OpBitFieldInsert, t.t_u,
                     {words[d], v, shift, bits}),
            words[d]);
      if (c < 3) {
        const Id field_bits = ExtendBits(t, v, bits, false);
        const Id f = t.SelectF(t.Eq(bits, t.U32(11)),
                               UfloatToF32(t, field_bits, 6),
                               UfloatToF32(t, field_bits, 5));
        words[c] = t.SelectB(f11_wide, t.m.Bitcast(t.t_u, f), words[c]);
      }
    }
    CsSsboStore(t, sc, binding, dword_idx, words[0]);
    const Id second = t.m.NewBlock(), second_done = t.m.NewBlock();
    t.m.SelectionMerge(second_done);
    t.m.BranchConditional(wide2, second, second_done);
    t.m.OpenBlock(second);
    CsSsboStore(t, sc, binding, t.Add(dword_idx, t.U32(1)), words[1]);
    t.m.Branch(second_done);
    t.m.OpenBlock(second_done);
    const Id rest = t.m.NewBlock(), rest_done = t.m.NewBlock();
    t.m.SelectionMerge(rest_done);
    t.m.BranchConditional(wide4, rest, rest_done);
    t.m.OpenBlock(rest);
    for (u32 d = 2; d < 4; d++)
      CsSsboStore(t, sc, binding, t.Add(dword_idx, t.U32(d)), words[d]);
    t.m.Branch(rest_done);
    t.m.OpenBlock(rest_done);
  } else {
    const auto store_byte = [&](u32 reg, u32 channel) {
      const Id value = t.Vg(reg);
      const Id f = t.m.Bitcast(t.t_f, value);
      Id normalized = t.FClamp01(f);
      const Id curved = t.FSub(
          t.FMul(t.m.ExtInst(t.t_f, GLSLstd450Pow,
                             {normalized, t.F32(1.f / 2.4f)}),
                 t.F32(1.055f)),
          t.F32(.055f));
      const Id encoded = t.SelectF(
          t.m.Emit(spv::Op::OpFOrdLessThanEqual, t.t_bool,
                   {normalized, t.F32(.0031308f)}),
          t.FMul(normalized, t.F32(12.92f)), curved);
      if (channel < 3)
        normalized = t.SelectF(is_srgb, encoded, normalized);
      normalized = t.m.ExtInst(t.t_f, GLSLstd450RoundEven,
                               {t.FMul(normalized, t.F32(255.0f))});
      const Id unorm = t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {normalized});
      const Id snorm = t.m.Emit(
          spv::Op::OpConvertFToS, t.t_u,
          {t.m.ExtInst(t.t_f, GLSLstd450RoundEven,
                       {t.FMul(t.Ext2(GLSLstd450FMax,
                                      t.Ext2(GLSLstd450FMin, f, t.F32(1.f)),
                                      t.F32(-1.f)),
                               t.F32(127.0f))})});
      return t.And(
          t.SelectB(is_snorm8, snorm,
                    t.SelectB(logical_or(is_unorm, is_srgb), unorm, value)),
          t.U32(0xFF));
    };
    const Id old_raw = CsSsboLoad(t, sc, binding, dword_idx);
    const Id has_second = wide2;
    const Id old_raw_hi = CsSsboLoad(
        t, sc, binding,
        t.SelectB(has_second, t.Add(dword_idx, t.U32(1)), dword_idx));
    const Id old_raw_2 =
        CsSsboLoad(t, sc, binding,
                   t.SelectB(wide4, t.Add(dword_idx, t.U32(2)), dword_idx));
    const Id old_raw_3 =
        CsSsboLoad(t, sc, binding,
                   t.SelectB(wide4, t.Add(dword_idx, t.U32(3)), dword_idx));
    Id packed;
    if (dmask == 0xF) {
      packed = store_byte(vdata, 0);
      packed = t.Or(packed, t.Shl(store_byte(vdata + 1, 1), t.U32(8)));
      packed = t.Or(packed, t.Shl(store_byte(vdata + 2, 2), t.U32(16)));
      packed = t.Or(packed, t.Shl(store_byte(vdata + 3, 3), t.U32(24)));
    } else {
      packed = old_raw;
      u32 comp = 0;
      for (int i = 0; i < 4; i++) {
        if (!(dmask & (1 << i)))
          continue;
        const Id keep = t.And(packed, t.U32(~(0xFFu << (i * 8))));
        packed =
            t.Or(keep, t.Shl(store_byte(vdata + comp++, i), t.U32(i * 8u)));
      }
    }
    const Id old_halfs = unpack16(old_raw);
    Id half[2] = {t.m.CompositeExtract(t.t_f, old_halfs, 0),
                  t.m.CompositeExtract(t.t_f, old_halfs, 1)};
    u32 half_reg = 0;
    for (u32 i = 0; i < 2; i++)
      if (dmask & (1u << i))
        half[i] = t.m.Bitcast(t.t_f, t.Vg(vdata + half_reg++));
    const Id packed_rg16f =
        pack16(t.m.CompositeConstruct(t.t_v2, {half[0], half[1]}));
    Id packed_rg16i = old_raw;
    u32 integer_half_reg = 0;
    for (u32 i = 0; i < 2; ++i) {
      if (!(dmask & (1u << i)))
        continue;
      const Id value = t.Vg(vdata + integer_half_reg++);
      const Id keep = t.And(packed_rg16i, t.U32(~(0xffffu << (16 * i))));
      packed_rg16i =
          t.Or(keep, t.Shl(t.And(value, t.U32(0xffff)), t.U32(16 * i)));
    }
    Id r16 = t.m.CompositeExtract(t.t_f, old_halfs, 0);
    if (dmask & 1)
      r16 = t.m.Bitcast(t.t_f, t.Vg(vdata));
    const Id packed_r16 =
        pack16(t.m.CompositeConstruct(t.t_v2, {r16, t.F32(0.f)}));
    const Id old_halfs_hi = unpack16(old_raw_hi);
    Id wide_half[4] = {
        t.m.CompositeExtract(t.t_f, old_halfs, 0),
        t.m.CompositeExtract(t.t_f, old_halfs, 1),
        t.m.CompositeExtract(t.t_f, old_halfs_hi, 0),
        t.m.CompositeExtract(t.t_f, old_halfs_hi, 1),
    };
    u32 wide_reg = 0;
    for (u32 i = 0; i < 4; i++)
      if (dmask & (1u << i))
        wide_half[i] = t.m.Bitcast(t.t_f, t.Vg(vdata + wide_reg++));
    const Id packed_rgba16_lo =
        pack16(t.m.CompositeConstruct(t.t_v2, {wide_half[0], wide_half[1]}));
    const Id packed_rgba16_hi =
        pack16(t.m.CompositeConstruct(t.t_v2, {wide_half[2], wide_half[3]}));
    Id packed_float[4] = {old_raw, old_raw_hi, old_raw_2, old_raw_3};
    u32 packed_float_reg = 0;
    for (u32 i = 0; i < 4; i++) {
      if (!(dmask & (1u << i)))
        continue;
      packed_float[i] = t.Vg(vdata + packed_float_reg);
      packed_float_reg++;
    }
    Id packed_rg8 = old_raw;
    u32 rg8_reg = 0;
    for (u32 i = 0; i < 4; i++) {
      if (!(dmask & (1u << i)))
        continue;
      if (i < 2) {
        const Id keep = t.And(packed_rg8, t.U32(~(0xFFu << (i * 8))));
        packed_rg8 =
            t.Or(keep, t.Shl(store_byte(vdata + rg8_reg, i), t.U32(i * 8)));
      }
      rg8_reg++;
    }
    Id blk[4] = {old_raw, old_raw_hi, old_raw_2, old_raw_3};
    {
      Id comp[4] = {old_raw, old_raw_hi, old_raw_2, old_raw_3};
      for (u32 i = 0; i < 4; i++) {
        const Id word = i < 2 ? old_raw : old_raw_hi;
        const Id half = t.And(t.Shr(word, t.U32((i & 1) * 16)), t.U32(0xFFFF));
        comp[i] = t.SelectB(is_rgba16u, half, comp[i]);
      }
      u32 reg = 0;
      for (u32 i = 0; i < 4; i++)
        if (dmask & (1u << i))
          comp[i] = t.Vg(vdata + reg++);
      const Id lo16 = t.Or(t.And(comp[0], t.U32(0xFFFF)),
                           t.Shl(t.And(comp[1], t.U32(0xFFFF)), t.U32(16)));
      const Id hi16 = t.Or(t.And(comp[2], t.U32(0xFFFF)),
                           t.Shl(t.And(comp[3], t.U32(0xFFFF)), t.U32(16)));
      blk[0] = t.SelectB(is_rgba16u, lo16, comp[0]);
      blk[1] = t.SelectB(is_rgba16u, hi16, comp[1]);
      blk[2] = comp[2];
      blk[3] = comp[3];
    }
    packed = t.SelectB(is_rg16f, packed_rg16f, packed);
    packed = t.SelectB(is_rg16i, packed_rg16i, packed);
    packed = t.SelectB(is_r16, packed_r16, packed);
    packed = t.SelectB(is_r16i,
                       (dmask & 1) ? t.And(t.Vg(vdata), t.U32(0xffff))
                                   : old_raw,
                       packed);
    packed = t.SelectB(is_rg8, packed_rg8, packed);
    packed = t.SelectB(is_rgba16, packed_rgba16_lo, packed);
    Id packed11_word = packed_float[0];
    if (packed11) {
      Id comp[3] = {unpack11(old_raw, 0), unpack11(old_raw, 1),
                    unpack11(old_raw, 2)};
      u32 reg = 0;
      for (u32 i = 0; i < 3; i++)
        if (dmask & (1u << i))
          comp[i] = t.VgF(vdata + reg++);
      packed11_word = t.Or(t.Or(uf_pack(comp[0], 6),
                                t.Shl(uf_pack(comp[1], 6), t.U32(11))),
                           t.Shl(uf_pack(comp[2], 5), t.U32(22)));
    }
    packed = t.SelectB(is_r11g11b10f, packed11_word, packed);
    {
      Id comp[4];
      for (int i = 0; i < 4; i++)
        comp[i] = unpack_rgb(old_raw, i, t.F32(0.f));
      u32 reg = 0;
      for (u32 i = 0; i < 4; i++)
        if (dmask & (1u << i))
          comp[i] = t.VgF(vdata + reg++);
      packed = t.SelectB(is_rgb10a2, pack_unorm(comp, 10), packed);
      if (t.rdna_sources && (!known || (pinned->second & 511) == 134))
        packed = t.SelectB(is_rgb5a1, pack_unorm(comp, 5), packed);
    }
    packed = t.SelectB(is_raw_block, blk[0], packed);
    CsSsboStore(t, sc, binding, dword_idx,
                t.SelectB(is_r32, t.Vg(vdata), packed));
    const Id store_second = logical_or(is_rgba16, is_block2);
    const Id wide_store = t.m.NewBlock(), store_done = t.m.NewBlock();
    t.m.SelectionMerge(store_done);
    t.m.BranchConditional(store_second, wide_store, store_done);
    t.m.OpenBlock(wide_store);
    CsSsboStore(t, sc, binding, t.Add(dword_idx, t.U32(1)),
                t.SelectB(is_rgba16, packed_rgba16_hi, blk[1]));
    t.m.Branch(store_done);
    t.m.OpenBlock(store_done);
    const Id packed_store = t.m.NewBlock(), packed_done = t.m.NewBlock();
    t.m.SelectionMerge(packed_done);
    t.m.BranchConditional(wide4, packed_store, packed_done);
    t.m.OpenBlock(packed_store);
    for (u32 i = 1; i < 4; i++)
      CsSsboStore(t, sc, binding, t.Add(dword_idx, t.U32(i)),
                  t.SelectB(is_r11g11b10f, packed_float[i], blk[i]));
    t.m.Branch(packed_done);
    t.m.OpenBlock(packed_done);
  }
  t.m.Branch(merge_blk);
  t.m.OpenBlock(merge_blk);
}

void EmitCsMimg(Translator& t,
                const Inst& inst,
                StageContext& sc,
                const Id* address) {
  const int binding = CsBindingFor(sc, inst.pc);
  if (binding >= 0 &&
      (sc.cs_native.count(binding) || sc.cs_bindless.count(binding))) {
    EmitMimg(t, inst, sc, address);
    return;
  }
  if (!t.rdna_sources || binding < 0 || !sc.cs_runtime_images.count(binding)) {
    EmitCsMimgStaged(t, inst, sc, address);
    // TFE / LWE append a status dword to returned data: 0, every texel
    // resident.
    const u32 w = inst.raw[0], op = inst.opcode;
    const bool returns = op <= 0x05 || op == 0x0e || op >= 0x20 ||
                         (MimgIsAtomic(op) && ((w >> 13) & 1));
    if (!t.rdna_sources && ((w >> 16) & 3) && returns) {
      const u32 n = DecodeMimgForm(op).gather ? 4u
                    : MimgIsAtomic(op)        ? 1u
                                              : __builtin_popcount((w >> 8) & 0xF);
      t.SetVg(((inst.raw[1] >> 8) & 0xFF) + n, t.U32(0));
    }
    return;
  }
  const Id eligible = CsLinearImageEligible(t, inst);
  const Id native = t.m.NewBlock(), staged = t.m.NewBlock(),
           done = t.m.NewBlock();
  t.m.SelectionMerge(done);
  t.m.BranchConditional(eligible, native, staged);
  t.m.OpenBlock(native);
  EmitCsLinearImage(t, inst, sc, address);
  t.m.Branch(done);
  t.m.OpenBlock(staged);
  EmitCsMimgStaged(t, inst, sc, address);
  t.m.Branch(done);
  t.m.OpenBlock(done);
}

// What a graphics stage can run on its LDS: everything but the wave-level
// ops (append/consume/ordered_count/GWS) and the GDS. With the per-invocation
// private LDS every RMW is a plain load-modify-store, exact for the per-lane
// addressing a graphics stage can express.
bool DsGraphicsSupported(u32 op) {
  if (op == 0x14 || op == 0x35 || DsIsWaveLevel(op))
    return false;
  switch (op) {
    case 13:
    case 14:
    case 15:
    case 54:
    case 55:
    case 56:
    case 77:
    case 78:
    case 79:
    case 118:
    case 119:
    case 120:
    case 176:
    case 177:
    case 222:
    case 223:
    case 254:
    case 255:
      return true;
    default:
      break;
  }
  if (op <= 0x13 || (op >= 0x1e && op <= 0x34) || (op >= 0x39 && op <= 0x3c))
    return true;
  if ((op >= 0x40 && op <= 0x53) || (op >= 0x60 && op <= 0x73) || op == 0x7e)
    return true;
  const u32 low = op & 0x3f;
  return op == 0xfd ||
         (op >= 0x80 && op < 0xe0 && (low <= 0x0c || low == 0x12 || low == 0x13));
}

bool DsMark() {
  static const bool kOn = std::getenv("DELTA_GPU_DSMARK") != nullptr;
  return kOn;
}

u32 GraphicsLdsDwords(const Program& program, const u8* reachable) {
  u32 max_bytes = 0;
  bool any = false;
  for (size_t i = 0; i < program.size(); i++) {
    const Inst& inst = program[i];
    if (inst.enc != Enc::kDs || (reachable && !reachable[i]))
      continue;
    if (!DsGraphicsSupported(inst.opcode))
      continue;
    any = true;
    const u32 w = inst.raw[0];
    u32 reach = 0;
    switch (inst.opcode) {
      case 176:
      case 177:
        // Based at M0, unknown here.
        return kGraphicsLdsDwords;
      case 14:
      case 55:
      case 78:
      case 119:
      case 0x2e:
      case 0x6e:
        reach = base::Max(w & 0xFF, (w >> 8) & 0xFF) * 8u;
        break;
      case 15:
      case 56:
      case 79:
      case 120:
      case 0x2f:
      case 0x6f:
        reach = base::Max(w & 0xFF, (w >> 8) & 0xFF) * 8u * 64u;
        break;
      default:
        // src2 forms read a second address up to 32K dwords away.
        if (inst.opcode >= 0x80 && inst.opcode != 0xfd &&
            inst.opcode < 0xde)
          return kGraphicsLdsDwords;
        reach = (w & 0xFFFF) + 16u;
        break;
    }
    max_bytes = base::Max(max_bytes, reach);
  }
  if (!any)
    return 0;
  u32 dwords = 1;
  while (dwords < (max_bytes + 64u * 4u + 8u) / 4u &&
         dwords < kGraphicsLdsDwords)
    dwords <<= 1;
  return dwords;
}

}  // namespace gpu::gcn

