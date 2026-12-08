/*
 * PS4Delta : PS4 emulation and research project
 */

#ifdef DELTA_HAVE_SPIRV_BACKEND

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
#include "gpu/gcn/gcn_audit.h"
#include "gpu/gcn/spirv/translator.h"
#include "options/options.h"

namespace {
DELTA_OPTION(float, kDebugUv, "DELTA_GPU_DEBUGUV", 0.f);
}  // namespace

namespace {
DELTA_OPTION(int, kPsTexBind, "DELTA_GPU_PSTEX", 0);
DELTA_OPTION(int, kIdxStride, "DELTA_GPU_IDXSTRIDE", 0);
DELTA_OPTION(bool, kAtomic64, "DELTA_GPU_RDNA_ATOMIC64", true);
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
Id GfxSsboLoad(Translator& t, Id var, Id dword_idx) {
  const Id count = t.m.Emit(spv::Op::OpArrayLength, t.t_u, {var, 0});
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
  if (binding >= 48 || !sc.cs_bounds_var)
    return t.m.Emit(spv::Op::OpArrayLength, t.t_u, {sc.cs_ssbo[binding], 0});
  return t.And(CsSsboBoundWord(t, sc, binding),
               t.U32((1u << kBoundBiasShift) - 1));
}

Id CsSsboPtr(Translator& t, StageContext& sc, u32 binding, Id dword_idx) {
  if (!CsBindingValid(sc, binding))
    return t.U32(0);
  if (sc.cs_bounds_var && binding < 48) {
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
  return SsboPtr(t, sc.cs_ssbo[binding], dword_idx);
}
bool MubufAtomic(u32 op) {
  return (op >= 0x30 && op <= 0x40) || (op >= 0x50 && op <= 0x5f);
}

Id CsSsboLoad(Translator& t, StageContext& sc, u32 binding, Id dword_idx) {
  if (sc.cs_runtime_resources.count(binding))
    return CsGuestLoad(t, sc, binding, dword_idx);
  if (!CsBindingValid(sc, binding))
    return t.U32(0);
  return t.m.Load(t.t_u, CsSsboPtr(t, sc, binding, dword_idx));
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
  t.m.Store(CsSsboPtr(t, sc, binding, dword_idx), value);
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
                                        {10, 1},
                                        {11, 3},
                                        {12, 2},
                                        {13, 3},
                                        {14, 3}});
constexpr u32 kFormatComps =
    FormatLut({{3, 1}, {5, 1}, {10, 3}, {11, 1}, {12, 3}, {13, 2}, {14, 3}});

BufferFormat DecodeBufferFormat(Translator& t, Id dfmt, Id nfmt) {
  BufferFormat f;
  const Id shift = t.Shl(dfmt, t.U32(1));
  const Id width = t.And(t.Shr(t.U32(kFormatWidth), shift), t.U32(3));
  f.dfmt_known = t.IsNonZero(width);
  f.nfmt = nfmt;
  f.bytes = t.SelectB(f.dfmt_known, t.Shr(t.Shl(t.U32(1), width), t.U32(1)),
                      t.U32(4));
  f.bits = t.Shl(f.bytes, t.U32(3));
  f.is32 = t.Eq(f.bytes, t.U32(4));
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

template <typename LoadWord>
Id FormattedComponentWith(Translator& t,
                          const BufferFormat& f,
                          const LoadWord& load_word,
                          Id byte_off,
                          u32 i) {
  const auto fbits = [&](Id v) { return t.m.Bitcast(t.t_u, v); };
  const Id at = t.Add(byte_off, t.Mul(f.bytes, t.U32(i)));
  const Id word = load_word(t.Shr(at, t.U32(2)));
  const Id shift =
      t.SelectB(f.is32, t.U32(0), t.Shl(t.And(at, t.U32(3)), t.U32(3)));
  const Id raw =
      t.m.Emit(spv::Op::OpBitFieldUExtract, t.t_u, {word, shift, f.bits});
  const Id sraw =
      t.m.Bitcast(t.t_u, t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_i,
                                  {t.m.Bitcast(t.t_i, word), shift, f.bits}));
  const Id uf = t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {raw});
  const Id sf =
      t.m.Emit(spv::Op::OpConvertSToF, t.t_f, {t.m.Bitcast(t.t_i, sraw)});
  const Id half = fbits(t.m.CompositeExtract(
      t.t_f, t.m.ExtInst(t.t_v2, GLSLstd450UnpackHalf2x16, {raw}), 0));
  const auto is = [&](u32 k) { return t.Eq(f.nfmt, t.U32(k)); };
  Id v = fbits(t.FDiv(uf, f.umax));
  v = t.SelectB(
      is(1), fbits(t.Ext2(GLSLstd450FMax, t.FDiv(sf, f.smax), t.F32(-1.f))), v);
  v = t.SelectB(is(2), fbits(uf), v);
  v = t.SelectB(is(3), fbits(sf), v);
  v = t.SelectB(is(4), raw, v);
  v = t.SelectB(is(5), sraw, v);
  v = t.SelectB(is(7), half, v);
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

void StoreFormattedComponent(Translator& t,
                             StageContext& sc,
                             u32 binding,
                             const BufferFormat& f,
                             Id byte_off,
                             u32 i,
                             Id value) {
  const Id at = t.Add(byte_off, t.Mul(f.bytes, t.U32(i)));
  const Id idx = t.Shr(at, t.U32(2));
  const Id fv = t.m.Bitcast(t.t_f, value);
  const auto is = [&](u32 k) { return t.Eq(f.nfmt, t.U32(k)); };
  const Id to_u = [&](Id x) {
    return t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {x});
  }(t.Ext1(GLSLstd450RoundEven, t.FMul(t.FClamp01(fv), f.umax)));
  const Id to_s = t.m.Bitcast(
      t.t_u, t.m.Emit(spv::Op::OpConvertFToS, t.t_i,
                      {t.Ext1(GLSLstd450RoundEven,
                              t.FMul(t.m.ExtInst(t.t_f, GLSLstd450FClamp,
                                                 {fv, t.F32(-1.f), t.F32(1.f)}),
                                     f.smax))}));
  const Id uscaled = t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {fv});
  const Id sscaled =
      t.m.Bitcast(t.t_u, t.m.Emit(spv::Op::OpConvertFToS, t.t_i, {fv}));
  const Id half =
      t.m.ExtInst(t.t_u, GLSLstd450PackHalf2x16,
                  {t.m.CompositeConstruct(t.t_v2, {fv, t.F32(0.f)})});
  Id raw = to_u;
  raw = t.SelectB(is(1), to_s, raw);
  raw = t.SelectB(is(2), uscaled, raw);
  raw = t.SelectB(is(3), sscaled, raw);
  raw = t.SelectB(t.m.Emit(spv::Op::OpLogicalOr, t.t_bool, {is(4), is(5)}),
                  value, raw);
  raw = t.SelectB(is(7), half, raw);
  raw = t.SelectB(f.is32, value, raw);
  const Id keep = t.Ult(t.U32(i), t.SelectB(f.dfmt_known, f.ncomp, t.U32(4)));
  const Id write = t.m.NewBlock(), done = t.m.NewBlock();
  t.m.SelectionMerge(done);
  t.m.BranchConditional(keep, write, done);
  t.m.OpenBlock(write);
  const Id full = t.m.NewBlock(), packed = t.m.NewBlock();
  const Id merged = t.m.NewBlock();
  t.m.SelectionMerge(merged);
  t.m.BranchConditional(f.is32, full, packed);
  t.m.OpenBlock(full);
  CsSsboStore(t, sc, binding, idx, raw);
  t.m.Branch(merged);
  t.m.OpenBlock(packed);
  const Id shift = t.Shl(t.And(at, t.U32(3)), t.U32(3));
  const Id mask = t.Shl(t.Sub(t.Shl(t.U32(1), f.bits), t.U32(1)), shift);
  const Id ptr = CsSsboPtr(t, sc, binding, idx);
  const Id scope = t.U32(static_cast<u32>(spv::Scope::Device));
  const Id relaxed = t.U32(0);
  t.m.Emit(spv::Op::OpAtomicAnd, t.t_u,
           {ptr, scope, relaxed, t.Xor(mask, t.U32(~0u))});
  t.m.Emit(spv::Op::OpAtomicOr, t.t_u,
           {ptr, scope, relaxed, t.And(t.Shl(raw, shift), mask)});
  t.m.Branch(merged);
  t.m.OpenBlock(merged);
  t.m.Branch(done);
  t.m.OpenBlock(done);
}

void StoreSubDword(Translator& t,
                   StageContext& sc,
                   u32 binding,
                   Id byte_off,
                   u32 bits,
                   Id value) {
  if (sc.cs_runtime_resources.count(binding)) {
    WarnUnsupported("mubuf.runtime-subword-store", bits);
    sc.cs_unsupported = true;
    return;
  }
  const Id idx = t.Shr(byte_off, t.U32(2));
  const Id shift = t.Shl(t.And(byte_off, t.U32(3)), t.U32(3));
  const Id old = CsSsboLoad(t, sc, binding, idx);
  const Id inserted = t.m.Emit(spv::Op::OpBitFieldInsert, t.t_u,
                               {old, value, shift, t.U32(bits)});
  CsSsboStore(t, sc, binding, idx, inserted);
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
    t.m.Decorate(var, spv::Decoration::DescriptorSet, {0});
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
  fn = t.m.BeginFunction(t.t_u, t.m.TypeFunction(t.t_u, params), params,
                         &args);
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
    t.m.Decorate(images, spv::Decoration::DescriptorSet, {0});
    t.m.Decorate(images, spv::Decoration::Binding, {kind});
    t.m.Name(images, "bindless_images" + base::ToString(kind));
  }
  if (!sc.bindless_samplers) {
    sc.bindless_samplers = t.m.Variable(
        t.m.TypePointer(spv::StorageClass::UniformConstant,
                        t.m.TypeRuntimeArray(t.m.TypeSampler())),
        spv::StorageClass::UniformConstant);
    t.m.Decorate(sc.bindless_samplers, spv::Decoration::DescriptorSet, {0});
    t.m.Decorate(sc.bindless_samplers, spv::Decoration::Binding,
                 {kBindlessSamplerBinding});
    t.m.Name(sc.bindless_samplers, "bindless_samplers");
  }
  base::Vector<Id> targs{t.U32(kind)};
  for (u32 i = 0; i < kBindlessKeyWords[0]; i++)
    targs.push_back(t.Sg(srsrc + i));
  base::Vector<Id> sargs{t.U32(dref ? 1u : 0u)};
  for (u32 i = 0; i < kBindlessKeyWords[1]; i++)
    sargs.push_back(t.Sg(ssamp + i));
  const Id tfn = BindlessLookup(t, sc, 0), sfn = BindlessLookup(t, sc, 1);
  base::Vector<Id> tcall{tfn};
  tcall.insert(tcall.end(), targs.begin(), targs.end());
  base::Vector<Id> scall{sfn};
  scall.insert(scall.end(), sargs.begin(), sargs.end());
  const Id ti = t.m.Emit(spv::Op::OpFunctionCall, t.t_u, tcall);
  const Id si = t.m.Emit(spv::Op::OpFunctionCall, t.t_u, scall);
  t.m.Decorate(ti, spv::Decoration::NonUniform);
  t.m.Decorate(si, spv::Decoration::NonUniform);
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

bool MimgNamesItsLod(u32 op) {
  if (op == 0x00 || op == 0x01)
    return true;
  const u32 lod_mode = op & 0x7;
  if (op >= 0x40 && op <= 0x5f)
    return lod_mode == 7;
  return op >= 0x20 && op <= 0x3f && (lod_mode == 4 || lod_mode == 7);
}

// Packs two 32-bit channel values (float bits, or integers) into one D16
// register.
Id PackD16(Translator& t, Id lo, Id hi, bool integer) {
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
  const bool d16 = t.rdna_sources && ((w1 >> 31) & 1);
  const u32 dmask = (w0 >> 8) & 0xF, vaddr = w1 & 0xFF;
  const u32 vdata = (w1 >> 8) & 0xFF;
  const bool gather = op >= 0x40 && op <= 0x5f && (op & 0x7) == 7;
  const bool dref = op == 0x28 || op == 0x2f || (gather && (op & 0x08));
  const bool offset = op == 0x37 || (gather && (op & 0x10));
  const bool bias = op == 0x25 || op == 0x26;
  const auto addr_u = [&](u32 index) {
    return address ? address[index] : t.Vg(vaddr + index);
  };
  const auto addr_f = [&](u32 index) {
    return t.m.Bitcast(t.t_f, addr_u(index));
  };

  u32 bind = StageContext::kMaxPsSamplers;
  if (sc.mimg_plan) {
    const auto plan_it = sc.mimg_plan->binding_by_pc.find(inst.pc);
    if (plan_it != sc.mimg_plan->binding_by_pc.end())
      bind = plan_it->second;
  }
  if (bind >= StageContext::kMaxPsSamplers) {
    WarnUnsupported("mimg.unplanned", op, w0, w1);
    return;
  }

  const bool is_3d = ((sc.tex_3d_mask >> bind) & 1u) != 0;
  const bool is_cube = ((t.tex_cube_mask >> bind) & 1u) != 0 && !is_3d;
  const bool arrayed = ((w0 & 0x4000) != 0 || is_cube) && !is_3d;
  const u32 coord_components = arrayed || is_3d ? 3u : 2u;
  const bool is_1d = ((sc.tex_1d_mask >> bind) & 1u) != 0 && !is_3d;
  const u32 addr_components = is_1d ? (arrayed ? 2u : 1u) : coord_components;
  if (is_3d && (dref || gather)) {
    NoteApproximated("mimg.3d-dref-gather", op);
    const u32 n = gather ? 4u : (dmask ? 1u : 0u);
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i, t.U32(0));
    return;
  }

  if (op == 0x08 || op == 0x09) {
    const u32 type_idx = arrayed ? 1u : 0u;
    if (!t.storage_img_types[type_idx]) {
      t.m.Capability(spv::Capability::StorageImageWriteWithoutFormat);
      t.storage_img_types[type_idx] =
          t.m.TypeImage(t.t_f, spv::Dim::Dim2D, 0, arrayed ? 1 : 0, 0, 2,
                        spv::ImageFormat::Unknown);
      t.storage_img_ptrs[type_idx] = t.m.TypePointer(
          spv::StorageClass::UniformConstant, t.storage_img_types[type_idx]);
    }
    if (!sc.tex_vars[bind]) {
      const Id var = t.m.Variable(t.storage_img_ptrs[type_idx],
                                  spv::StorageClass::UniformConstant);
      t.m.Decorate(var, spv::Decoration::DescriptorSet, {0});
      t.m.Decorate(var, spv::Decoration::Binding, {bind});
      t.m.Name(var, "img" + base::ToString(bind));
      sc.tex_vars[bind] = var;
      sc.tex_types[bind] = type_idx;
    }
    const Id ix = t.m.Bitcast(t.t_i, addr_u(0));
    const Id iy =
        is_1d ? t.m.Bitcast(t.t_i, t.U32(0)) : t.m.Bitcast(t.t_i, addr_u(1));
    const Id coord =
        arrayed ? t.m.CompositeConstruct(
                      t.m.TypeVec(t.t_i, 3),
                      {ix, iy, t.m.Bitcast(t.t_i, addr_u(is_1d ? 1 : 2))})
                : t.m.CompositeConstruct(t.m.TypeVec(t.t_i, 2), {ix, iy});
    Id components[4] = {t.F32(0.f), t.F32(0.f), t.F32(0.f), t.F32(1.f)};
    u32 source = 0;
    for (u32 channel = 0; channel < 4; channel++)
      if (dmask & (1u << channel)) {
        if (d16) {
          const Id pair = t.m.ExtInst(t.t_v2, GLSLstd450UnpackHalf2x16,
                                      {t.Vg(vdata + source / 2)});
          components[channel] = t.m.CompositeExtract(t.t_f, pair, source & 1);
          source++;
        } else {
          components[channel] = t.VgF(vdata + source++);
        }
      }
    const Id texel = t.m.CompositeConstruct(
        t.t_v4, {components[0], components[1], components[2], components[3]});
    const Id image = t.m.Load(t.storage_img_types[type_idx], sc.tex_vars[bind]);
    if (!t.predicate_vector) {
      t.m.EmitVoid(spv::Op::OpImageWrite, {image, coord, texel});
      return;
    }
    const Id live = t.LaneActive(t.Exec());
    const Id write = t.m.NewBlock(), merge = t.m.NewBlock();
    t.m.SelectionMerge(merge);
    t.m.BranchConditional(live, write, merge);
    t.m.OpenBlock(write);
    t.m.EmitVoid(spv::Op::OpImageWrite, {image, coord, texel});
    t.m.Branch(merge);
    t.m.OpenBlock(merge);
    return;
  }

  if (!sc.tex_vars[bind] && !(sc.bindless && sc.tex_types[bind])) {
    const bool int_img = !dref && ((sc.tex_uint_mask >> bind) & 1u) != 0;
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
    if (!sc.bindless) {
      const Id var = t.m.Variable(t.sampled_ptrs[type_idx],
                                  spv::StorageClass::UniformConstant);
      t.m.Decorate(var, spv::Decoration::DescriptorSet, {0});
      t.m.Decorate(var, spv::Decoration::Binding,
                   {bind + sc.tex_binding_base});
      t.m.Name(var, "tex" + base::ToString(bind + sc.tex_binding_base));
      sc.tex_vars[bind] = var;
    }
    sc.tex_types[bind] = type_idx | 0x100u;
  }
  const u32 type_idx = sc.tex_types[bind] & 0xFFu;
  const Id img_ty = t.img_types[type_idx];
  const Id si =
      sc.bindless
          ? BindlessSampledImage(t, sc, type_idx, ((w1 >> 16) & 0x1F) * 4,
                                 ((w1 >> 21) & 0x1F) * 4, dref)
          : t.m.Load(t.sampled_types[type_idx], sc.tex_vars[bind]);
  const bool int_img = (type_idx & 8u) != 0;
  const Id texel_ty = int_img ? t.m.TypeVec(t.t_u, 4) : t.t_v4;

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
    return;
  }

  const u32 bias_index = offset ? 1u : 0u;
  const u32 dref_index = bias_index + (bias ? 1u : 0u);
  const bool derivs = op == 0x22 || op == 0x2a || op == 0x68 || op == 0x6a;
  const u32 deriv_dims = is_1d ? 1u : (is_3d ? 3u : 2u);
  const u32 deriv_words = derivs ? deriv_dims * 2u : 0u;
  const u32 deriv_index = dref_index + (dref ? 1u : 0u);
  const u32 body_addr = vaddr + deriv_index + deriv_words;
  const u32 body_index = body_addr - vaddr;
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
  if (!is_cube && arrayed && !t.rdna_sources) {
    const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
    cube = t.Eq(t.Shr(t.Sg(srsrc + 3), t.U32(28)), t.U32(11));
  }
  if (is_cube || (arrayed && !t.rdna_sources)) {
    x = t.SelectF(cube, t.FSub(x, t.F32(1.f)), x);
    y = t.SelectF(cube, t.FSub(y, t.F32(1.f)), y);
  }
  Id scale_x = 0, scale_y = 0;
  if (sc.gcn_tsharp && !is_3d && op != 0x00 && op != 0x01) {
    t.RequireImageQuery();
    const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
    const Id dw2 = t.Sg(srsrc + 2);
    const Id base_level = t.And(t.Shr(t.Sg(srsrc + 3), t.U32(12)), t.U32(0xF));
    const Id image = t.m.Emit(spv::Op::OpImage, img_ty, {si});
    const Id size =
        t.m.Emit(spv::Op::OpImageQuerySizeLod,
                 t.m.TypeVec(t.t_u, coord_components), {image, t.U32(0)});
    const auto axis = [&](u32 shift, u32 comp) {
      const Id extent =
          t.Add(t.And(t.Shr(dw2, t.U32(shift)), t.U32(0x3FFF)), t.U32(1));
      const Id tex = t.UMax(t.Shr(extent, base_level), t.U32(1));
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
  if (offset) {
    t.RequireImageQuery();
    const Id packed = t.m.Bitcast(t.t_i, addr_u(0));
    const Id ox = t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_i,
                           {packed, t.U32(0), t.U32(6)});
    const Id oy = t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_i,
                           {packed, t.U32(8), t.U32(6)});
    const Id image = t.m.Emit(spv::Op::OpImage, img_ty, {si});
    const Id size_ty = t.m.TypeVec(t.t_u, coord_components);
    const Id size =
        t.m.Emit(spv::Op::OpImageQuerySizeLod, size_ty, {image, t.U32(0)});
    const Id sx = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                           {t.m.CompositeExtract(t.t_u, size, 0)});
    const Id sy = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                           {t.m.CompositeExtract(t.t_u, size, 1)});
    x = t.FAdd(x, t.FDiv(t.m.Emit(spv::Op::OpConvertSToF, t.t_f, {ox}), sx));
    if (!is_1d)
      y = t.FAdd(y, t.FDiv(t.m.Emit(spv::Op::OpConvertSToF, t.t_f, {oy}), sy));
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
  const Id uv = coord_components == 3
                    ? t.m.CompositeConstruct(t.t_v3, {x, y, slice})
                    : t.m.CompositeConstruct(t.t_v2, {x, y});
  const u32 lod_operand = static_cast<u32>(spv::ImageOperandsMask::Lod);
  const bool query_lod = t.rdna_sources && op == 0x60 && sc.is_ps && !int_img;
  const bool known = op == 0x00 || op == 0x01 || op == 0x20 || op == 0x21 ||
                     op == 0x24 || bias || op == 0x27 || op == 0x28 ||
                     op == 0x2f || op == 0x37 || gather || derivs || query_lod;
  if (!known)
    WarnUnsupported("mimg", op, w0, w1);
  const u32 grad_operand = static_cast<u32>(spv::ImageOperandsMask::Grad);
  const auto deriv_vec = [&](u32 first) {
    const auto scaled = [&](u32 i) {
      const Id v = addr_f(deriv_index + first + i);
      const Id scale = i == 0 ? scale_x : i == 1 ? scale_y : 0;
      return scale ? t.FMul(v, scale) : v;
    };
    if (deriv_dims == 1)
      return scaled(0);
    Id c[3];
    for (u32 i = 0; i < deriv_dims; i++)
      c[i] = scaled(i);
    return t.m.CompositeConstruct(t.m.TypeVec(t.t_f, deriv_dims),
                                  deriv_dims == 2
                                      ? base::Vector<Id>{c[0], c[1]}
                                      : base::Vector<Id>{c[0], c[1], c[2]});
  };

  Id texel;
  if (query_lod) {
    t.RequireImageQuery();
    const Id lod = t.m.Emit(spv::Op::OpImageQueryLod, t.t_v2, {si, uv});
    texel = t.m.CompositeConstruct(
        t.t_v4, {t.m.CompositeExtract(t.t_f, lod, 0),
                 t.m.CompositeExtract(t.t_f, lod, 1), t.F32(0.f), t.F32(0.f)});
  } else if (op == 0x00 || op == 0x01) {
    const Id ix = t.m.Bitcast(t.t_i, addr_u(0));
    const Id iy =
        is_1d ? t.m.Bitcast(t.t_i, t.U32(0)) : t.m.Bitcast(t.t_i, addr_u(1));
    const Id ic = coord_components == 3
                      ? t.m.CompositeConstruct(
                            t.m.TypeVec(t.t_i, 3),
                            {ix, iy, t.m.Bitcast(t.t_i, addr_u(is_1d ? 1 : 2))})
                      : t.m.CompositeConstruct(t.m.TypeVec(t.t_i, 2), {ix, iy});
    const Id img = t.m.Emit(spv::Op::OpImage, img_ty, {si});
    Id lod = t.U32(0);
    if (op == 0x01) {
      t.RequireImageQuery();
      const Id levels = t.m.Emit(spv::Op::OpImageQueryLevels, t.t_u, {img});
      lod = t.UMin(addr_u(addr_components), t.Sub(levels, t.U32(1)));
    }
    texel =
        t.m.Emit(spv::Op::OpImageFetch, texel_ty, {img, ic, lod_operand, lod});
  } else if (op == 0x24) {
    texel =
        t.m.Emit(spv::Op::OpImageSampleExplicitLod, texel_ty,
                 {si, uv, lod_operand, addr_f(body_index + addr_components)});
  } else if (derivs && dref) {
    texel = t.m.Emit(spv::Op::OpImageSampleDrefExplicitLod, t.t_f,
                     {si, uv, addr_f(dref_index), grad_operand, deriv_vec(0),
                      deriv_vec(deriv_dims)});
  } else if (derivs) {
    texel =
        t.m.Emit(spv::Op::OpImageSampleExplicitLod, texel_ty,
                 {si, uv, grad_operand, deriv_vec(0), deriv_vec(deriv_dims)});
  } else if (op == 0x28) {
    texel = t.m.Emit(spv::Op::OpImageSampleDrefImplicitLod, t.t_f,
                     {si, uv, addr_f(dref_index)});
  } else if (op == 0x2f) {
    texel = t.m.Emit(spv::Op::OpImageSampleDrefExplicitLod, t.t_f,
                     {si, uv, addr_f(dref_index), lod_operand, t.F32(0.0f)});
  } else if (op == 0x27 || op == 0x37) {
    texel = t.m.Emit(spv::Op::OpImageSampleExplicitLod, texel_ty,
                     {si, uv, lod_operand, t.F32(0.0f)});
  } else if (gather && dref) {
    texel = t.m.Emit(spv::Op::OpImageDrefGather, t.t_v4,
                     {si, uv, addr_f(dref_index)});
  } else if (gather) {
    u32 component = 0;
    while (component < 3 && !(dmask & (1u << component)))
      component++;
    texel =
        t.m.Emit(spv::Op::OpImageGather, texel_ty, {si, uv, t.U32(component)});
  } else if (bias) {
    texel = t.m.Emit(spv::Op::OpImageSampleImplicitLod, texel_ty,
                     {si, uv, static_cast<u32>(spv::ImageOperandsMask::Bias),
                      addr_f(bias_index)});
  } else {
    texel = t.m.Emit(spv::Op::OpImageSampleImplicitLod, texel_ty, {si, uv});
  }

  if (!dref && !gather && (kPsTexBind == 0 || bind == (u32)(kPsTexBind - 1)) &&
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

  if (gather) {
    Id g[4];
    for (int i = 0; i < 4; i++)
      g[i] = int_img ? t.m.CompositeExtract(t.t_u, texel, i)
                     : t.m.Bitcast(t.t_u, t.m.CompositeExtract(t.t_f, texel, i));
    if (d16) {
      t.SetVg(vdata, PackD16(t, g[0], g[1], int_img));
      t.SetVg(vdata + 1, PackD16(t, g[2], g[3], int_img));
      return;
    }
    for (int i = 0; i < 4; i++)
      t.SetVg(vdata + i, g[i]);
    return;
  }
  if (dref) {
    if (dmask)
      t.SetVgF(vdata, texel);
    if (dmask && d16)
      t.SetVg(vdata, PackD16(t, t.Vg(vdata), t.U32(0), false));
    return;
  }
  base::Vector<Id> values;
  for (int i = 0; i < 4; i++)
    if (dmask & (1 << i))
      values.push_back(int_img ? t.m.CompositeExtract(t.t_u, texel, i)
                               : t.m.Bitcast(t.t_u, t.m.CompositeExtract(
                                                        t.t_f, texel, i)));
  if (d16) {
    // D16 results pack two 16-bit channels per register.
    for (u32 k = 0; k < values.size(); k += 2)
      t.SetVg(vdata + k / 2,
              PackD16(t, values[k],
                      k + 1 < values.size() ? values[k + 1] : t.U32(0),
                      int_img));
    return;
  }
  for (u32 k = 0; k < values.size(); k++)
    t.SetVg(vdata + k, values[k]);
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

}  // namespace

void PlanGfxBuffers(const Program& program,
                    u32 first_binding,
                    const base::HashSet<u32>* claimed,
                    base::Vector<ShaderBuffer>& buffers,
                    base::HashMap<u32, u32>& bindings,
                    const u8* reachable) {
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
    if (!load)
      continue;
    if (claimed && claimed->count(inst.pc))
      continue;
    const u32 srsrc = ((inst.raw[1] >> 16) & 0x1F) * 4;
    const u64 key = static_cast<u64>(srsrc) |
                    (static_cast<u64>(descriptor_version(srsrc)) << 8);
    const auto found = binding_by_descriptor.find(key);
    if (found != binding_by_descriptor.end()) {
      bindings[inst.pc] = found->second;
      continue;
    }
    const u32 binding = first_binding + static_cast<u32>(buffers.size());
    if (binding >= MaxGfxBuffers()) {
      WarnUnsupported("mubuf.binding-count", binding + 1);
      continue;
    }
    binding_by_descriptor[key] = binding;
    bindings[inst.pc] = binding;
    buffers.push_back({binding, srsrc, inst.pc});
  }
}

void EmitGfxMubuf(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 op = (w >> 18) & 0x7F, inst_offset = w & 0xFFF;
  const bool offen = (w >> 12) & 1, idxen = (w >> 13) & 1;
  const u32 vaddr = w1 & 0xFF, vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4, soffset = (w1 >> 24) & 0xFF;
  const u32 n = GfxMubufLoadDwords(op);
  const auto it = sc.gfx_buf_bind.find(inst.pc);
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
  if (!n) {
    AuditNote("mtbuf.store.gfx", inst.opcode);
    return;
  }
  const auto it = sc.gfx_buf_bind.find(inst.pc);
  if (it == sc.gfx_buf_bind.end()) {
    WarnUnsupported(sc.is_ps ? "mtbuf.ps" : "mtbuf.vs", inst.opcode, w, w1);
    return;
  }
  if (!MtbufIsRawDwords(inst, n))
    WarnUnsupported("mtbuf.raw-format", inst.opcode, w, w1);
  const Id var = t.EnsureGfxBuffer(it->second);
  const Id byte_off = t.UMin(BufferByteOffset(t, inst, inst_offset, idxen,
                                              offen, vaddr, srsrc, soffset),
                             t.U32(kGfxBufferDwords * 4 - 4));
  const Id dword_idx = t.Shr(byte_off, t.U32(2));
  for (u32 i = 0; i < n; i++)
    t.SetVg(vdata + i, GfxSsboLoad(t, var,
                                   t.UMin(t.Add(dword_idx, t.U32(i)),
                                          t.U32(kGfxBufferDwords - 1))));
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
      if (op == 0x04 || op == 0x06 || op == 0x08 || op == 0x0a || op == 0x0c ||
          op == 0x1f || op == 0x21 || (op >= 0x24 && op <= 0x2b) || op == 0x2d)
        count = 2;
      return true;
    case Enc::kSop2:
      first = (w >> 16) & 0x7F;
      if ((op >= 0x0b && op <= 0x1f && (op & 1)) || op == 0x21 || op == 0x23 ||
          op == 0x25 || op == 0x29 || op == 0x2a)
        count = 2;
      return true;
    case Enc::kSopk:
      first = (w >> 16) & 0x7F;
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
        const bool r128 = (w & 0x8000) != 0;
        if (op == 0x0e)
          break;
        const bool store = op == 0x08 || op == 0x09;
        const bool load = op == 0x00 || op == 0x01;
        const bool sample = op >= 0x20 && MimgNamesItsLod(op);
        if ((!store && !load && !sample) || r128 || srsrc + 7 >= 136)
          return reject("cs.plan.mimg");
        if (!resource(inst.pc, srsrc, 8, 1, store, 0, load || sample))
          return false;
        break;
      }
      case Enc::kDs:
        if ((w >> 17) & 1) {
          if (inst.opcode != 0x3d && inst.opcode != 0x3e)
            return reject("cs.plan.gds");
          uses_gds = true;
          break;
        }
        if (!lds_dwords && inst.opcode != 0x35)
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
  for (u32 i = 0; i < n; i++)
    t.SetSg(sdst + i,
            CsSsboLoad(t, sc, static_cast<u32>(b), t.Add(dword_off, t.U32(i))));
}

void EmitGdsCounter(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 op = (w >> 18) & 0xFF;
  const u32 offset = w & 0xFFFF;
  const u32 vdst = (w1 >> 24) & 0xFF;
  if (!sc.gds_var)
    return;
  const Id p_u = t.m.TypePointer(spv::StorageClass::StorageBuffer, t.t_u);
  const Id address = t.Add(t.Shr(t.Sg(124), t.U32(16)), t.U32(offset));
  const Id index = t.UMin(t.Shr(address, t.U32(2)), t.U32(16383));
  const Id ptr = t.m.AccessChain(p_u, sc.gds_var, {t.U32(0), index});
  const Id scope = t.U32(static_cast<u32>(spv::Scope::Device));
  const Id relaxed = t.U32(0);
  if (t.CanExchange() && (t.wave_masks || t.lane_masks || t.full_wave_masks)) {
    t.WavePublish(t.SelectB(t.LaneActive(t.Exec()), t.U32(1), t.U32(0)));
    t.Barrier();
    const Id leader = t.m.NewBlock(), merge = t.m.NewBlock();
    const Id is_leader = t.Eq(t.WaveLane(), t.U32(0));
    t.m.SelectionMerge(merge);
    t.m.BranchConditional(is_leader, leader, merge);
    t.m.OpenBlock(leader);
    Id count = t.U32(0);
    for (u32 lane = 0; lane < base::Min(t.xchg_lanes, t.wave_size); ++lane) {
      const Id at = t.Add(t.wave_base, t.U32(lane));
      const Id safe_at = t.UMin(at, t.U32(t.xchg_lanes - 1));
      const Id active = t.m.Load(t.t_u, t.XchgAt(safe_at));
      count = t.Add(
          count, t.SelectB(t.Ult(at, t.U32(t.xchg_lanes)), active, t.U32(0)));
    }
    const Id old =
        t.m.Emit(op == 0x3e ? spv::Op::OpAtomicIAdd : spv::Op::OpAtomicISub,
                 t.t_u, {ptr, scope, relaxed, count});
    t.WavePublish(old, 1);
    t.m.Branch(merge);
    t.m.OpenBlock(merge);
    t.Barrier();
    const Id result = t.WaveFetch(t.U32(0), 1);
    t.Barrier();
    t.SetVg(vdst, result);
    return;
  }
  const Id step = t.SelectB(t.LaneActive(t.Exec()), t.U32(1), t.U32(0));
  t.SetVg(vdst,
          t.m.Emit(op == 0x3e ? spv::Op::OpAtomicIAdd : spv::Op::OpAtomicISub,
                   t.t_u, {ptr, scope, relaxed, step}));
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
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i,
              CsSsboLoad(t, sc, binding, t.Add(dword_idx, t.U32(i))));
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
  const u32 op = (w >> 18) & 0x7F, inst_offset = w & 0xFFF;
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
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i,
              CsSsboLoad(t, sc, binding, t.Add(dword_idx, t.U32(i))));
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
  if (MubufAtomic(op)) {
    const bool glc = (w >> 14) & 1;
    // A runtime-addressed buffer is reached through its guest address; an
    // unmapped one (address 0) skips the atomic and returns 0.
    const bool runtime = sc.cs_runtime_resources.count(binding) != 0;
    Id ptr, ptr_hi = 0, result_var = 0, merge = 0;
    const bool wide_op = kAtomic64 && t.rdna_sources &&
                         (op == 0x50 || (op >= 0x59 && op <= 0x5b));
    if (runtime) {
      const Id wide = t.m.TypeInt(64, false);
      const Id offset =
          t.m.Emit(spv::Op::OpShiftLeftLogical, wide,
                   {t.m.Emit(spv::Op::OpUConvert, wide, {dword_idx}), t.U32(2)});
      const Id address = CsGuestAddress(
          t, sc,
          t.m.Emit(spv::Op::OpIAdd, wide, {CsGuestBase(t, sc, binding), offset}),
          t.U32(4), true);
      const Id valid = t.m.Emit(spv::Op::OpINotEqual, t.t_bool,
                                {address, t.m.ConstNull(wide)});
      result_var = t.m.Variable(t.p_priv_u, spv::StorageClass::Private,
                                t.m.ConstNull(t.t_u));
      t.m.Store(result_var, t.U32(0));
      const Id body = t.m.NewBlock();
      merge = t.m.NewBlock();
      t.m.SelectionMerge(merge);
      t.m.BranchConditional(valid, body, merge);
      t.m.OpenBlock(body);
      ptr = t.m.Emit(
          spv::Op::OpConvertUToPtr,
          t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, t.t_u),
          {address});
      if (wide_op)
        ptr_hi = t.m.Emit(
            spv::Op::OpConvertUToPtr,
            t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, t.t_u),
            {t.m.Emit(spv::Op::OpIAdd, wide,
                      {address, t.m.Emit(spv::Op::OpUConvert, wide,
                                         {t.U32(4)})})});
    } else {
      ptr = CsSsboPtr(t, sc, binding, dword_idx);
      if (wide_op)
        ptr_hi = CsSsboPtr(t, sc, binding, t.Add(dword_idx, t.U32(1)));
    }
    const Id scope = t.U32(static_cast<u32>(spv::Scope::Device));
    const Id relaxed = t.U32(0);
    const Id src = t.Vg(vdata);
    Id old_value = 0;
    const auto rmw = [&](spv::Op a) {
      old_value = t.m.Emit(a, t.t_u, {ptr, scope, relaxed, src});
    };
    switch (op) {
      case 0x30:
        rmw(spv::Op::OpAtomicExchange);
        break;
      case 0x31: {
        old_value =
            t.m.Emit(spv::Op::OpAtomicCompareExchange, t.t_u,
                     {ptr, scope, relaxed, relaxed, src, t.Vg(vdata + 1)});
        break;
      }
      case 0x32:
        rmw(spv::Op::OpAtomicIAdd);
        break;
      case 0x33:
        rmw(spv::Op::OpAtomicISub);
        break;
      case 0x35:
        rmw(spv::Op::OpAtomicSMin);
        break;
      case 0x36:
        rmw(spv::Op::OpAtomicUMin);
        break;
      case 0x37:
        rmw(spv::Op::OpAtomicSMax);
        break;
      case 0x38:
        rmw(spv::Op::OpAtomicUMax);
        break;
      case 0x39:
        rmw(spv::Op::OpAtomicAnd);
        break;
      case 0x3a:
        rmw(spv::Op::OpAtomicOr);
        break;
      case 0x3b:
        rmw(spv::Op::OpAtomicXor);
        break;
      case 0x50:
      case 0x59:
      case 0x5a:
      case 0x5b: {
        if (!wide_op) {
          WarnUnsupported("mubuf.atomic", op, w, w1);
          sc.cs_unsupported = true;
          return;
        }
        // 64-bit swap and bitwise ops as two dword atomics: exact for the
        // bitwise ops, a swap can tear between its halves.
        const spv::Op a = op == 0x50   ? spv::Op::OpAtomicExchange
                          : op == 0x59 ? spv::Op::OpAtomicAnd
                          : op == 0x5a ? spv::Op::OpAtomicOr
                                       : spv::Op::OpAtomicXor;
        old_value = t.m.Emit(a, t.t_u, {ptr, scope, relaxed, src});
        const Id old_hi = t.m.Emit(a, t.t_u,
                                   {ptr_hi, scope, relaxed, t.Vg(vdata + 1)});
        if (glc)
          t.SetVg(vdata + 1, old_hi);
        break;
      }
      case 0x3f:
      case 0x40: {
        // Float min/max as integer atomics: non-negative floats order like
        // signed ints, negative ones in reverse unsigned order.
        const bool max = op == 0x40;
        const Id negative = t.IsNonZero(t.And(src, t.U32(0x80000000u)));
        const Id var = t.m.Variable(t.p_priv_u, spv::StorageClass::Private,
                                    t.m.ConstNull(t.t_u));
        const Id neg = t.m.NewBlock(), pos = t.m.NewBlock(),
                 done = t.m.NewBlock();
        t.m.SelectionMerge(done);
        t.m.BranchConditional(negative, neg, pos);
        t.m.OpenBlock(neg);
        rmw(max ? spv::Op::OpAtomicUMin : spv::Op::OpAtomicUMax);
        t.m.Store(var, old_value);
        t.m.Branch(done);
        t.m.OpenBlock(pos);
        rmw(max ? spv::Op::OpAtomicSMax : spv::Op::OpAtomicSMin);
        t.m.Store(var, old_value);
        t.m.Branch(done);
        t.m.OpenBlock(done);
        old_value = t.m.Load(t.t_u, var);
        break;
      }
      default:
        WarnUnsupported("mubuf.atomic", op, w, w1);
        sc.cs_unsupported = true;
        return;
    }
    if (runtime) {
      if (old_value)
        t.m.Store(result_var, old_value);
      t.m.Branch(merge);
      t.m.OpenBlock(merge);
      old_value = t.m.Load(t.t_u, result_var);
    }
    if (glc && old_value)
      t.SetVg(vdata, old_value);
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
    if (store && sc.cs_runtime_resources.count(binding)) {
      WarnUnsupported("mubuf.runtime-d16", op, w, w1);
      sc.cs_unsupported = true;
      return;
    }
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
      const auto load_word = [&](Id idx) {
        return CsSsboLoad(t, sc, binding, idx);
      };
      for (u32 i = 0; i < count; i += 2) {
        Id packed =
            to_half(FormattedComponentWith(t, f, load_word, byte_off, i));
        if (i + 1 < count)
          packed = t.Or(packed,
                        t.Shl(to_half(FormattedComponentWith(
                                  t, f, load_word, byte_off, i + 1)),
                              t.U32(16)));
        if (high)
          packed = t.Or(t.And(t.Vg(vdata), t.U32(0xffff)),
                        t.Shl(packed, t.U32(16)));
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
  const Id dword_idx = t.Shr(byte_off, t.U32(2));
  if (!MtbufIsRawDwords(inst, n)) {
    const u32 dfmt = (w >> 19) & 0xF, nfmt = (w >> 23) & 0x7;
    if (!((kFormatWidth >> (dfmt * 2)) & 3)) {
      WarnUnsupported("mtbuf.raw-format", op, w, w1);
      return;
    }
    const BufferFormat f = DecodeBufferFormat(t, t.U32(dfmt), t.U32(nfmt));
    if (op < 4) {
      for (u32 i = 0; i < n; i++)
        t.SetVg(vdata + i,
                FormattedComponentWith(
                    t, f,
                    [&](Id idx) { return CsSsboLoad(t, sc, binding, idx); },
                    byte_off, i));
      return;
    }
    const Id store_done = BeginCsIndexedStore(t, inst);
    for (u32 i = 0; i < n; i++)
      StoreFormattedComponent(t, sc, binding, f, byte_off, i, t.Vg(vdata + i));
    if (store_done) {
      t.m.Branch(store_done);
      t.m.OpenBlock(store_done);
    }
    return;
  }
  if (op < 4) {
    for (u32 i = 0; i < n; i++)
      t.SetVg(vdata + i,
              CsSsboLoad(t, sc, binding, t.Add(dword_idx, t.U32(i))));
  } else {
    const Id store_done = BeginCsIndexedStore(t, inst);
    for (u32 i = 0; i < n; i++)
      CsSsboStore(t, sc, binding, t.Add(dword_idx, t.U32(i)), t.Vg(vdata + i));
    if (store_done) {
      t.m.Branch(store_done);
      t.m.OpenBlock(store_done);
    }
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
  const bool mip_op = op == 0x01 || op == 0x09;
  const bool store = op == 0x08 || op == 0x09;
  const bool load = op == 0x00 || op == 0x01;
  const bool offset = op == 0x37 || op == 0x5f;
  const bool gradients = op == 0x22;
  const bool compare = op == 0x2f || op == 0x5f;
  const bool gather = op == 0x47 || op == 0x5f;
  const bool sample = !gather && (op == 0x24 || op == 0x27 || offset ||
                                  gradients || compare);
  const bool resinfo = op == 0x0e;
  const bool atomic = op >= 0x0f && op <= 0x1a;
  if (!store && !load && !sample && !gather && !resinfo && !atomic) {
    WarnUnsupported("mimg.cs", op, w, w1);
    sc.cs_unsupported = true;
    return;
  }
  const bool da = (w & 0x4000) != 0;
  const u32 dim = (w >> 3) & 7;
  const u32 derivative_dims = dim == 0 || dim == 4 ? 1u : dim == 2 ? 3u : 2u;
  // The offset, then the depth reference, precede the coordinates.
  const u32 addr_shift = gradients ? derivative_dims * 2
                                   : (offset ? 1u : 0u) + (compare ? 1u : 0u);
  const auto addr_vg = [&](u32 i) {
    return address ? address[i + addr_shift] : t.Vg(vaddr + i + addr_shift);
  };
  // The texture unit addresses with 0 where a coordinate is NaN.
  const auto addr_vgf = [&](u32 i) {
    const Id v = t.m.Bitcast(t.t_f, addr_vg(i));
    return t.SelectF(t.m.Emit(spv::Op::OpIsNan, t.t_bool, {v}), t.F32(0.f), v);
  };

  const auto field = [&](u32 dword, u32 shift, u32 mask) {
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
      t.rdna_sources ? is_gfmt({1, 7, 14, 23, 56, 65, 169}) : t.IsZero(nfmt);
  const Id is_signed8 =
      t.rdna_sources ? is_gfmt({61})
                     : t.LAnd(t.Eq(dfmt, t.U32(10)), t.Eq(nfmt, t.U32(5)));
  const Id is_srgb =
      t.rdna_sources ? is_gfmt({130, 170}) : t.Eq(nfmt, t.U32(9));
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
          ? is_gfmt({56, 60, 61, 130, 1, 5, 169, 170})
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
  const Id is_rg16f = t.rdna_sources
                          ? is_gfmt({29})
                          : t.LAnd(t.Eq(dfmt, t.U32(5)), t.Eq(nfmt, t.U32(7)));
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
  const Id is_unorm16 = logical_or(is_r16_unorm, is_rgba16_unorm);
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
  // 2_10_10_10 UNORM: R in the low ten bits, alpha in the top two.
  const Id is_rgb10a2 = t.rdna_sources
                            ? t.m.ConstBool(false)
                            : t.LAnd(t.Eq(dfmt, t.U32(9)), is_unorm);
  const auto unpack10 = [&](Id word, int channel) {
    const u32 bits = channel < 3 ? 10 : 2;
    const Id field_value =
        t.And(t.Shr(word, t.U32(channel * 10u)), t.U32((1u << bits) - 1));
    return t.FMul(t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {field_value}),
                  t.F32(1.0f / float((1u << bits) - 1)));
  };
  const auto pack10 = [&](const Id comp[4]) {
    Id word = t.U32(0);
    for (int i = 0; i < 4; i++) {
      const u32 max = i < 3 ? 1023 : 3;
      const Id clamped = t.Ext2(GLSLstd450FMin,
                                t.Ext2(GLSLstd450FMax, comp[i], t.F32(0.f)),
                                t.F32(1.f));
      const Id scaled = t.m.ExtInst(t.t_f, GLSLstd450RoundEven,
                                    {t.FMul(clamped, t.F32(float(max)))});
      word = t.Or(word,
                  t.Shl(t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {scaled}),
                        t.U32(i * 10u)));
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
      t.rdna_sources
          ? is_gfmt({5, 18, 20, 21, 27, 28, 60, 61, 62, 63, 69, 70, 75, 76})
          : logical_or(t.Eq(nfmt, t.U32(4)), t.Eq(nfmt, t.U32(5)));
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
  if (load || store)
    supported_format = logical_or(supported_format, is_rg16i);
  supported_format = logical_or(supported_format, is_r16);
  supported_format = logical_or(supported_format, is_rg8);
  supported_format = logical_or(supported_format, is_rgba16);
  supported_format = logical_or(supported_format, is_r11g11b10f);
  supported_format = logical_or(supported_format, is_rgb10a2);
  supported_format = logical_or(supported_format, is_raw_block);
  const Id supported_type = logical_or(
      logical_or(t.Eq(image_type, t.U32(9)), t.Eq(image_type, t.U32(8))),
      has_slices);
  Id requested_mip =
      mip_op ? t.SelectB(is_1d_img, addr_vg(da ? 2 : 1), addr_vg(da ? 3 : 2))
             : t.U32(0);
  if (op == 0x24) {
    const Id lod_addr =
        t.SelectF(is_1d_img, addr_vgf(da ? 2 : 1), addr_vgf(da ? 3 : 2));
    const Id lod = t.m.ExtInst(t.t_f, GLSLstd450FMax, {lod_addr, t.F32(0.f)});
    requested_mip = t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {lod});
  }
  if (gradients) {
    Id footprint = t.F32(1.f);
    for (u32 axis = 0; axis < 2; ++axis) {
      Id length = t.F32(0.f);
      for (u32 component = 0; component < derivative_dims; ++component) {
        const Id extent = component == 0   ? base_width
                          : component == 1 ? base_height
                                           : descriptor_layers;
        const Id size = t.m.Emit(spv::Op::OpConvertUToF, t.t_f,
                                 {Max1(t, t.Shr(extent, base_mip))});
        const u32 index = axis * derivative_dims + component;
        const Id raw = address ? address[index] : t.Vg(vaddr + index);
        const Id derivative = t.FMul(t.m.Bitcast(t.t_f, raw), size);
        length = t.FAdd(length, t.FMul(derivative, derivative));
      }
      footprint = t.Ext2(GLSLstd450FMax, footprint, length);
    }
    const Id lod = t.FMul(t.Ext1(GLSLstd450Log2, footprint), t.F32(.5f));
    requested_mip = t.m.Emit(spv::Op::OpConvertFToU, t.t_u, {lod});
  }
  const Id view_mip = t.UMin(requested_mip, t.Sub(safe_last_mip, base_mip));
  const Id physical_mip = t.Add(base_mip, view_mip);
  const Id width = Max1(t, t.Shr(base_width, physical_mip));
  const Id height = Max1(t, t.Shr(base_height, physical_mip));
  Id x = addr_vg(0);
  Id y = t.SelectB(is_1d_img, t.U32(0), addr_vg(1));
  Id x1 = 0, y1 = 0, wx = 0, wy = 0;
  // Texel addressing per the sampler's CLAMP_X/Y/Z: wrap, mirror, or clamp.
  const u32 ssamp = ((w1 >> 21) & 0x1F) * 4;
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
    Id sample_fx = t.FSub(t.FMul(t.FSub(addr_vgf(0), cube_bias), width_f),
                          t.F32(0.5f));
    Id sample_fy = t.FSub(t.FMul(t.FSub(addr_vgf(1), cube_bias), height_f),
                          t.F32(0.5f));
    if (sample) {
      sample_fx = t.SelectF(is_int, t.FAdd(sample_fx, t.F32(.5f)), sample_fx);
      sample_fy = t.SelectF(is_int, t.FAdd(sample_fy, t.F32(.5f)), sample_fy);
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
    const Id depth_slice = texel_address(
        t.m.Bitcast(t.t_u,
                    t.m.Emit(spv::Op::OpConvertFToS, t.t_i,
                             {t.Ext1(GLSLstd450Floor, t.FMul(f, depth_f))})),
        descriptor_layers, 2);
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
    const Id one = t.SelectB(is_int, t.U32(1), t.U32(0x3f800000));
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
      value = t.SelectB(is_rgb10a2, t.m.Bitcast(t.t_u, unpack10(raw, i)),
                        value);
      Id raw_half = t.And(t.Shr(i < 2 ? raw : raw_hi, t.U32((i & 1) * 16u)),
                          t.U32(0xFFFF));
      raw_half = t.SelectB(
          is_signed16, t.Sar(t.Shl(raw_half, t.U32(16)), t.U32(16)), raw_half);
      value = t.SelectB(is_rgba16u, raw_half, value);
      value = t.SelectB(is_rg32_raw,
                        i == 0 ? raw : (i == 1 ? raw_hi : t.U32(0)), value);
      value = t.SelectB(is_rgba32_raw, float_component[i], value);
      values[i] = value;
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
        v = t.SelectF(is_rgb10a2, unpack10(raw, i), v);
        out[i] = v;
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
      const u32 ref_at = offset ? 1 : 0;
      const Id ref = t.m.Bitcast(
          t.t_f, address ? address[ref_at] : t.Vg(vaddr + ref_at));
      const u32 ssamp = ((w1 >> 21) & 0x1F) * 4;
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
                t.SelectB(is_int, t.m.Bitcast(t.t_u, c00[i]),
                          t.m.Bitcast(t.t_u, mix(top, bot, wy))));
      }
    }
  } else if (atomic) {
    const bool glc = (w >> 13) & 1;
    const Id ptr = CsSsboPtr(t, sc, binding, dword_idx);
    const Id scope = t.U32(static_cast<u32>(spv::Scope::Device));
    const Id relaxed = t.U32(0);
    const Id src = t.Vg(vdata);
    Id old_value = 0;
    const auto rmw = [&](spv::Op a) {
      old_value = t.m.Emit(a, t.t_u, {ptr, scope, relaxed, src});
    };
    switch (op) {
      case 0x0f:
        rmw(spv::Op::OpAtomicExchange);
        break;
      case 0x10:
        old_value =
            t.m.Emit(spv::Op::OpAtomicCompareExchange, t.t_u,
                     {ptr, scope, relaxed, relaxed, src, t.Vg(vdata + 1)});
        break;
      case 0x11:
        rmw(spv::Op::OpAtomicIAdd);
        break;
      case 0x12:
        rmw(spv::Op::OpAtomicISub);
        break;
      case 0x14:
        rmw(spv::Op::OpAtomicSMin);
        break;
      case 0x15:
        rmw(spv::Op::OpAtomicUMin);
        break;
      case 0x16:
        rmw(spv::Op::OpAtomicSMax);
        break;
      case 0x17:
        rmw(spv::Op::OpAtomicUMax);
        break;
      case 0x18:
        rmw(spv::Op::OpAtomicAnd);
        break;
      case 0x19:
        rmw(spv::Op::OpAtomicOr);
        break;
      case 0x1a:
        rmw(spv::Op::OpAtomicXor);
        break;
      default:
        WarnUnsupported("mimg.atomic", op, w, w1);
        sc.cs_unsupported = true;
        break;
    }
    if (glc && old_value)
      t.SetVg(vdata, old_value);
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
        t.m.ExtInst(t.t_u, GLSLstd450PackHalf2x16,
                    {t.m.CompositeConstruct(t.t_v2, {half[0], half[1]})});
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
        comp[i] = unpack10(old_raw, i);
      u32 reg = 0;
      for (u32 i = 0; i < 4; i++)
        if (dmask & (1u << i))
          comp[i] = t.VgF(vdata + reg++);
      packed = t.SelectB(is_rgb10a2, pack10(comp), packed);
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
  if (binding >= 0 && sc.cs_native.count(binding)) {
    EmitMimg(t, inst, sc, address);
    return;
  }
  if (!t.rdna_sources || binding < 0 || !sc.cs_runtime_images.count(binding)) {
    EmitCsMimgStaged(t, inst, sc, address);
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

bool DsGraphicsSupported(u32 op) {
  switch (op) {
    case 13:
    case 14:
    case 15:
    case 54:
    case 55:
    case 56:
    case 77:
    case 78:
    case 118:
    case 119:
    case 176:
    case 177:
    case 222:
    case 223:
    case 254:
    case 255:
      return true;
    default:
      return false;
  }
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
        return 4096;
      case 14:
      case 55:
      case 78:
      case 119:
        reach = base::Max(w & 0xFF, (w >> 8) & 0xFF) * 8u;
        break;
      case 15:
      case 56:
        reach = base::Max(w & 0xFF, (w >> 8) & 0xFF) * 8u * 64u;
        break;
      default:
        reach = w & 0xFFFF;
        break;
    }
    max_bytes = base::Max(max_bytes, reach);
  }
  if (!any)
    return 0;
  const u32 dwords = (max_bytes + 64u * 4u + 8u) / 4u;
  return base::Min(dwords, 4096u);
}

void EmitDs(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1], op = inst.opcode;
  if (op != 0x35 && op != 0xb3 &&
      ((!sc.lds_var && !sc.lds_wave_base) || !sc.lds_dwords)) {
    sc.cs_unsupported = true;
    return;
  }
  const u32 offset0 = w & 0xFF, offset1 = (w >> 8) & 0xFF;
  const u32 offset16 = w & 0xFFFF;
  const u32 addr_reg = w1 & 0xFF, data0 = (w1 >> 8) & 0xFF;
  const u32 data1 = (w1 >> 16) & 0xFF, vdst = (w1 >> 24) & 0xFF;

  if ((w >> 17) & 1) {
    WarnUnsupported("ds.gds", op, w, w1);
    return;
  }
  const Id p_lds = t.m.TypePointer(sc.lds_storage, t.t_u);
  const auto lds_at = [&](Id byte_addr, bool store = false) {
    const Id idx = t.UMin(t.Shr(byte_addr, t.U32(2)), t.U32(sc.lds_dwords - 1));
    if (sc.lds_wave_base) {
      Id abs = t.Add(sc.lds_wave_base, idx);
      if (store && t.wave_masks)
        abs = t.SelectB(t.LaneActive(t.Exec()), abs, t.U32(kLdsTrashDword));
      return t.m.AccessChain(p_lds, t.lds_buf_var, {t.U32(0), abs});
    }
    return t.m.AccessChain(p_lds, sc.lds_var, {idx});
  };
  const Id addr = t.Vg(addr_reg);
  if (DsMark() && sc.lds_wave_base) {
    const Id p = t.m.TypePointer(spv::StorageClass::StorageBuffer, t.t_u);
    const u32 slot = kLdsTraceBase + (inst.pc & 0x1FF) * 2;
    t.m.Store(t.m.AccessChain(p, t.lds_buf_var, {t.U32(0), t.U32(slot)}),
              t.U32(0xD5000000u | (inst.pc & 0xFFFF)));
    t.m.Store(t.m.AccessChain(p, t.lds_buf_var, {t.U32(0), t.U32(slot + 1)}),
              t.Sg(106));
  }
  const auto single_addr = [&] { return t.Add(addr, t.U32(offset16)); };
  const auto pair_addr = [&](u32 which, u32 elem_bytes, bool st64) {
    const u32 off =
        (which == 0 ? offset0 : offset1) * elem_bytes * (st64 ? 64u : 1u);
    return t.Add(addr, t.U32(off));
  };

  const auto lds_atomic = [&](spv::Op atomic) {
    const Id old = t.m.Emit(
        atomic, t.t_u,
        {lds_at(single_addr()), t.U32(static_cast<u32>(spv::Scope::Workgroup)),
         t.U32(static_cast<u32>(spv::MemorySemanticsMask::AcquireRelease) |
               static_cast<u32>(spv::MemorySemanticsMask::WorkgroupMemory)),
         t.Vg(data0)});
    if (op >= 32)
      t.SetVg(vdst, old);
  };
  switch (op) {
    case 0:
    case 32:
      lds_atomic(spv::Op::OpAtomicIAdd);
      break;
    case 1:
    case 33:
      lds_atomic(spv::Op::OpAtomicISub);
      break;
    case 5:
    case 37:
      lds_atomic(spv::Op::OpAtomicSMin);
      break;
    case 6:
    case 38:
      lds_atomic(spv::Op::OpAtomicSMax);
      break;
    case 7:
    case 39:
      lds_atomic(spv::Op::OpAtomicUMin);
      break;
    case 8:
    case 40:
      lds_atomic(spv::Op::OpAtomicUMax);
      break;
    case 9:
    case 41:
      lds_atomic(spv::Op::OpAtomicAnd);
      break;
    case 10:
    case 42:
      lds_atomic(spv::Op::OpAtomicOr);
      break;
    case 11:
    case 43:
      lds_atomic(spv::Op::OpAtomicXor);
      break;
    case 53: {
      if (!sc.subgroup_local_id) {
        if (sc.is_cs)
          sc.cs_unsupported = true;
        break;
      }
      const Id lane = t.CanExchange() ? t.WaveLane()
                                      : t.m.Load(t.t_u, sc.subgroup_local_id);
      Id source_lane;
      if (offset16 & 0x8000) {
        const Id quad_lane = t.And(lane, t.U32(3));
        const Id selector =
            t.And(t.Shr(t.U32(offset16), t.Mul(quad_lane, t.U32(2))), t.U32(3));
        source_lane = t.Or(t.And(lane, t.U32(~3u)), selector);
      } else {
        const u32 and_mask = offset16 & 0x1f;
        const u32 or_mask = (offset16 >> 5) & 0x1f;
        const u32 xor_mask = (offset16 >> 10) & 0x1f;
        Id low = t.And(lane, t.U32(and_mask));
        low = t.Or(low, t.U32(or_mask));
        low = t.Xor(low, t.U32(xor_mask));
        source_lane = t.Or(t.And(lane, t.U32(~31u)), low);
      }
      const Id scope = t.U32(static_cast<u32>(spv::Scope::Subgroup));
      const Id own_exec = t.SelectB(t.LaneActive(t.Exec()), t.U32(1), t.U32(0));
      Id value, source_exec;
      if (t.CanExchange()) {
        t.WavePublish(t.Vg(addr_reg), 0);
        t.WavePublish(own_exec, 1);
        t.Barrier();
        value = t.WaveFetch(source_lane, 0);
        source_exec = t.WaveFetch(source_lane, 1);
        t.Barrier();
      } else {
        value = t.m.Emit(spv::Op::OpGroupNonUniformShuffle, t.t_u,
                         {scope, t.Vg(addr_reg), source_lane});
        source_exec = t.m.Emit(spv::Op::OpGroupNonUniformShuffle, t.t_u,
                               {scope, own_exec, source_lane});
      }
      t.SetVg(vdst, t.SelectB(t.IsNonZero(source_exec), value, t.U32(0)));
      break;
    }
    case 179: {
      if (!sc.subgroup_local_id) {
        if (sc.is_cs)
          sc.cs_unsupported = true;
        break;
      }
      const Id source_lane =
          t.And(t.Shr(t.Add(addr, t.U32(offset16)), t.U32(2)), t.U32(63));
      const Id own_exec = t.SelectB(t.LaneActive(t.Exec()), t.U32(1), t.U32(0));
      Id value, source_exec;
      if (t.CanExchange()) {
        t.WavePublish(t.Vg(data0), 0);
        t.WavePublish(own_exec, 1);
        t.Barrier();
        value = t.WaveFetch(source_lane, 0);
        source_exec = t.WaveFetch(source_lane, 1);
        t.Barrier();
      } else {
        value = t.SubgroupShuffle(t.Vg(data0), source_lane);
        source_exec = t.SubgroupShuffle(own_exec, source_lane);
      }
      t.SetVg(vdst, t.SelectB(t.IsNonZero(source_exec), value, t.U32(0)));
      break;
    }
    case 45: {
      const Id old_value =
          t.m.Emit(spv::Op::OpAtomicExchange, t.t_u,
                   {lds_at(single_addr(), true),
                    t.U32(static_cast<u32>(spv::Scope::Workgroup)), t.U32(0),
                    t.Vg(data0)});
      t.SetVg(vdst, old_value);
      break;
    }
    case 16:
    case 48: {
      // DS_CMPST: data0 is the comparator, data1 the value stored on a match.
      const Id sem =
          t.U32(static_cast<u32>(spv::MemorySemanticsMask::AcquireRelease) |
                static_cast<u32>(spv::MemorySemanticsMask::WorkgroupMemory));
      const Id old = t.m.Emit(
          spv::Op::OpAtomicCompareExchange, t.t_u,
          {lds_at(single_addr(), true),
           t.U32(static_cast<u32>(spv::Scope::Workgroup)), sem,
           t.U32(static_cast<u32>(spv::MemorySemanticsMask::WorkgroupMemory)),
           t.Vg(data1), t.Vg(data0)});
      if (op == 48)
        t.SetVg(vdst, old);
      break;
    }
    case 13:
      t.m.Store(lds_at(single_addr(), true), t.Vg(data0));
      break;
    case 14:
    case 15: {
      const bool st64 = op == 15;
      t.m.Store(lds_at(pair_addr(0, 4, st64), true), t.Vg(data0));
      t.m.Store(lds_at(pair_addr(1, 4, st64), true), t.Vg(data1));
      break;
    }
    case 54:
      t.SetVg(vdst, t.m.Load(t.t_u, lds_at(single_addr())));
      break;
    case 55:
    case 56: {
      const bool st64 = op == 56;
      t.SetVg(vdst, t.m.Load(t.t_u, lds_at(pair_addr(0, 4, st64))));
      t.SetVg(vdst + 1, t.m.Load(t.t_u, lds_at(pair_addr(1, 4, st64))));
      break;
    }
    case 77: {
      const Id a = single_addr();
      t.m.Store(lds_at(a, true), t.Vg(data0));
      t.m.Store(lds_at(t.Add(a, t.U32(4)), true), t.Vg(data0 + 1));
      break;
    }
    case 222:
    case 223: {
      const u32 n = op == 222 ? 3u : 4u;
      const Id a = single_addr();
      for (u32 i = 0; i < n; i++)
        t.m.Store(lds_at(t.Add(a, t.U32(i * 4)), true), t.Vg(data0 + i));
      break;
    }
    case 254:
    case 255: {
      const u32 n = op == 254 ? 3u : 4u;
      const Id a = single_addr();
      for (u32 i = 0; i < n; i++)
        t.SetVg(vdst + i, t.m.Load(t.t_u, lds_at(t.Add(a, t.U32(i * 4)))));
      break;
    }
    case 118: {
      const Id a = single_addr();
      t.SetVg(vdst, t.m.Load(t.t_u, lds_at(a)));
      t.SetVg(vdst + 1, t.m.Load(t.t_u, lds_at(t.Add(a, t.U32(4)))));
      break;
    }
    case 78:
    case 79: {
      const u32 src[2] = {data0, data1};
      for (u32 i = 0; i < 2; i++) {
        const Id a = t.And(pair_addr(i, 8, op == 79), t.U32(~7u));
        t.m.Store(lds_at(a, true), t.Vg(src[i]));
        t.m.Store(lds_at(t.Add(a, t.U32(4)), true), t.Vg(src[i] + 1));
      }
      break;
    }
    case 119:
    case 120: {
      for (u32 i = 0; i < 2; i++) {
        const Id a = t.And(pair_addr(i, 8, op == 120), t.U32(~7u));
        t.SetVg(vdst + i * 2, t.m.Load(t.t_u, lds_at(a)));
        t.SetVg(vdst + i * 2 + 1, t.m.Load(t.t_u, lds_at(t.Add(a, t.U32(4)))));
      }
      break;
    }
    case 176:
    case 177: {
      const Id a = t.Add(t.And(t.Sg(124), t.U32(0xffff)),
                         t.Add(t.U32(offset16), t.Mul(t.WaveLane(), t.U32(4))));
      if (op == 176)
        t.m.Store(lds_at(a, true), t.Vg(data0));
      else
        t.SetVg(vdst, t.m.Load(t.t_u, lds_at(a)));
      break;
    }
    case 18:
    case 19:
    case 50:
    case 51: {
      // Float min/max as integer atomics: non-negative floats order like
      // signed ints, negative ones in reverse unsigned order.
      const bool max = op == 19 || op == 51;
      const Id negative =
          t.IsNonZero(t.And(t.Vg(data0), t.U32(0x80000000u)));
      const Id var = t.m.Variable(t.p_priv_u, spv::StorageClass::Private,
                                  t.m.ConstNull(t.t_u));
      const Id neg = t.m.NewBlock(), pos = t.m.NewBlock(),
               done = t.m.NewBlock();
      const auto apply = [&](spv::Op atomic) {
        const Id old = t.m.Emit(
            atomic, t.t_u,
            {lds_at(single_addr(), true),
             t.U32(static_cast<u32>(spv::Scope::Workgroup)),
             t.U32(static_cast<u32>(spv::MemorySemanticsMask::AcquireRelease) |
                   static_cast<u32>(spv::MemorySemanticsMask::WorkgroupMemory)),
             t.Vg(data0)});
        t.m.Store(var, old);
      };
      t.m.SelectionMerge(done);
      t.m.BranchConditional(negative, neg, pos);
      t.m.OpenBlock(neg);
      apply(max ? spv::Op::OpAtomicUMin : spv::Op::OpAtomicUMax);
      t.m.Branch(done);
      t.m.OpenBlock(pos);
      apply(max ? spv::Op::OpAtomicSMax : spv::Op::OpAtomicSMin);
      t.m.Branch(done);
      t.m.OpenBlock(done);
      if (op >= 32)
        t.SetVg(vdst, t.m.Load(t.t_u, var));
      break;
    }
    case 30:
    case 31:
    case 160:
    case 161: {
      // Sub-dword stores clear then set their bytes atomically, so lanes
      // writing neighbouring bytes of one dword do not lose each other.
      const u32 bits = op == 30 || op == 160 ? 8 : 16;
      const u32 mask = bits == 8 ? 0xffu : 0xffffu;
      const Id a = single_addr();
      const Id shift = t.Mul(t.And(a, t.U32(bits == 8 ? 3u : 2u)), t.U32(8));
      Id value = t.Vg(data0);
      if (op >= 160)
        value = t.Shr(value, t.U32(16));
      value = t.Shl(t.And(value, t.U32(mask)), shift);
      const Id ptr = lds_at(a, true);
      const Id scope = t.U32(static_cast<u32>(spv::Scope::Workgroup));
      const Id sem =
          t.U32(static_cast<u32>(spv::MemorySemanticsMask::AcquireRelease) |
                static_cast<u32>(spv::MemorySemanticsMask::WorkgroupMemory));
      t.m.Emit(spv::Op::OpAtomicAnd, t.t_u,
               {ptr, scope, sem, t.Not(t.Shl(t.U32(mask), shift))});
      t.m.Emit(spv::Op::OpAtomicOr, t.t_u, {ptr, scope, sem, value});
      break;
    }
    case 57:
    case 58:
    case 59:
    case 60:
    case 162:
    case 163:
    case 164:
    case 165:
    case 166:
    case 167: {
      const bool byte = op == 57 || op == 58 || (op >= 162 && op <= 165);
      const bool sign = op == 57 || op == 59 || op == 164 || op == 165;
      const Id a = single_addr();
      const Id shift = t.Mul(t.And(a, t.U32(byte ? 3u : 2u)), t.U32(8));
      Id v = t.And(t.Shr(t.m.Load(t.t_u, lds_at(a)), shift),
                   t.U32(byte ? 0xffu : 0xffffu));
      if (sign)
        v = t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_u,
                     {v, t.U32(0), t.U32(byte ? 8 : 16)});
      if (op < 162) {
        t.SetVg(vdst, v);
        break;
      }
      const bool high = op == 163 || op == 165 || op == 167;
      v = t.And(v, t.U32(0xffff));
      const Id keep = t.And(t.Vg(vdst), t.U32(high ? 0xffffu : 0xffff0000u));
      t.SetVg(vdst, t.Or(keep, high ? t.Shl(v, t.U32(16)) : v));
      break;
    }
    default:
      WarnUnsupported("ds", op, w, w1);
      sc.cs_unsupported = true;
      break;
  }
}

}  // namespace gpu::gcn

#endif
