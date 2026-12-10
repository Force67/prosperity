/* PS4Delta: stage skeletons shared by the GCN and RDNA translators. Each
 * helper emits in a fixed order, so both translators keep producing the same
 * modules. */
#include "base/strings/to_string.h"
#include "gpu/gcn/gcn_abi.h"
#include "gpu/gcn/spirv/translator.h"
#include "gpu/gcn/translate_options.h"

namespace gpu::gcn {

Id DeclareUserData(Translator& t, u32 slot) {
  const Id words = t.m.TypeArray(t.t_u, kPushUserDataWords);
  t.m.Decorate(words, spv::Decoration::ArrayStride, {4});
  const bool code_base = PushCodeBase();
  Id block;
  if (code_base) {
    block = t.m.TypeStruct({words, t.t_u, t.t_u});
    const u32 base = kPcBaseOffset + slot * kPcBaseStride;
    t.m.MemberDecorate(block, 1, spv::Decoration::Offset, {base});
    t.m.MemberDecorate(block, 2, spv::Decoration::Offset, {base + 4});
  } else {
    block = t.m.TypeStruct({words});
  }
  t.m.Decorate(block, spv::Decoration::Block);
  t.m.MemberDecorate(block, 0, spv::Decoration::Offset,
                     {slot * kPushUserDataBytes});
  const Id v =
      t.m.Variable(t.m.TypePointer(spv::StorageClass::PushConstant, block),
                   spv::StorageClass::PushConstant);
  t.m.Name(v, "user_data");
  if (code_base) {
    t.pc_base_var = v;
    t.pc_base_member = 1;
  }
  return v;
}

bool TranslateDepthOnlyPs(Translator& t) {
  const Id main_fn = t.m.BeginFunction(t.t_void, t.t_fn);
  t.m.ReturnVoid();
  t.m.EndFunction();
  t.m.EntryPoint(spv::ExecutionModel::Fragment, main_fn, "main", {});
  t.m.ExecMode(main_fn, spv::ExecutionMode::OriginUpperLeft);
  return true;
}

void DeclareCsBuffers(Translator& t, StageContext& sc, RecompiledCs& r) {
  const Id t_run = t.m.TypeRuntimeArray(t.t_u);
  t.m.Decorate(t_run, spv::Decoration::ArrayStride, {4});
  const Id t_buf = t.m.TypeStruct({t_run});
  t.m.Decorate(t_buf, spv::Decoration::Block);
  t.m.MemberDecorate(t_buf, 0, spv::Decoration::Offset, {0});
  const Id p_buf = t.m.TypePointer(spv::StorageClass::StorageBuffer, t_buf);
  const auto declare = [&](u32 binding, const base::String& name) {
    const Id v = t.m.Variable(p_buf, spv::StorageClass::StorageBuffer);
    t.m.Decorate(v, spv::Decoration::DescriptorSet, {0});
    t.m.Decorate(v, spv::Decoration::Binding, {binding});
    t.m.Name(v, name);
    return v;
  };
  sc.cs_ssbo.resize(r.resources.size());
  sc.cs_shadow.assign(r.resources.size(), 0);
  r.shadows.clear();
  for (const CsResource& res : r.resources) {
    sc.cs_ssbo[res.binding] =
        declare(res.binding, "buf" + base::ToString(res.binding));
    if (kCsWriteMask && res.written && !res.runtime_address &&
        !res.runtime_image) {
      sc.cs_shadow[res.binding] =
          declare(kCsShadowBindingBase + res.binding,
                  "shadow" + base::ToString(res.binding));
      r.shadows.push_back(static_cast<int>(kCsShadowBindingBase + res.binding));
    }
  }
  if (r.gds_binding >= 0)
    sc.gds_var = declare(static_cast<u32>(r.gds_binding), "gds");
}

void DeclareCsLds(Translator& t, StageContext& sc) {
  if (!sc.lds_dwords)
    return;
  // Undecorated: a same-length push-constant array carries an ArrayStride,
  // which Workgroup storage must not.
  const Id lds_arr = t.m.TypeArrayUndecorated(t.t_u, sc.lds_dwords);
  sc.lds_var =
      t.m.Variable(t.m.TypePointer(spv::StorageClass::Workgroup, lds_arr),
                   spv::StorageClass::Workgroup);
  t.m.Name(sc.lds_var, "lds");
}

Id DeclareCsPushBlock(Translator& t, StageContext& sc) {
  const Id t_arr16 = t.m.TypeArray(t.t_u, kPushUserDataWords);
  t.m.Decorate(t_arr16, spv::Decoration::ArrayStride, {4});
  const Id t_bounds = t.m.TypeArray(t.t_u, kCsBoundWords);
  t.m.Decorate(t_bounds, spv::Decoration::ArrayStride, {4});
  const Id t_pc = t.m.TypeStruct({t_arr16, t_bounds});
  t.m.Decorate(t_pc, spv::Decoration::Block);
  t.m.MemberDecorate(t_pc, 0, spv::Decoration::Offset, {0});
  t.m.MemberDecorate(t_pc, 1, spv::Decoration::Offset, {kPushUserDataBytes});
  const Id pc_var =
      t.m.Variable(t.m.TypePointer(spv::StorageClass::PushConstant, t_pc),
                   spv::StorageClass::PushConstant);
  t.m.Name(pc_var, "user_data");
  sc.cs_bounds_var = pc_var;
  return pc_var;
}

CsBuiltins DeclareCsBuiltins(Translator& t) {
  const Id t_uv3 = t.m.TypeVec(t.t_u, 3);
  const Id p_in_v3 = t.m.TypePointer(spv::StorageClass::Input, t_uv3);
  CsBuiltins b;
  b.local_id = t.m.Variable(p_in_v3, spv::StorageClass::Input);
  t.m.Decorate(b.local_id, spv::Decoration::BuiltIn,
               {static_cast<u32>(spv::BuiltIn::LocalInvocationId)});
  b.group_id = t.m.Variable(p_in_v3, spv::StorageClass::Input);
  t.m.Decorate(b.group_id, spv::Decoration::BuiltIn,
               {static_cast<u32>(spv::BuiltIn::WorkgroupId)});
  return b;
}

void SeedCsUserData(Translator& t,
                    Id pc_var,
                    Id group_id,
                    u32 user_sgpr,
                    u32 tgid_enable) {
  const Id p_pc_u = t.m.TypePointer(spv::StorageClass::PushConstant, t.t_u);
  for (u32 i = 0; i < kPushUserDataWords; i++)
    t.SetSg(i, t.m.Load(t.t_u,
                        t.m.AccessChain(p_pc_u, pc_var, {t.U32(0), t.U32(i)})));
  const Id p_in_u = t.m.TypePointer(spv::StorageClass::Input, t.t_u);
  u32 sg = user_sgpr;
  for (u32 c = 0; c < 3; c++) {
    if (!((tgid_enable >> c) & 1) || sg >= 106)
      continue;
    const Id id =
        t.m.Load(t.t_u, t.m.AccessChain(p_in_u, group_id, {t.U32(c)}));
    t.SetSg(sg++, id);
  }
}

void FinishCs(Translator& t,
              Id main_fn,
              const base::Vector<Id>& iface,
              u32 num_thread_x,
              u32 num_thread_y,
              u32 num_thread_z,
              RecompiledCs& r) {
  t.m.ReturnVoid();
  t.m.EndFunction();
  t.m.EntryPoint(spv::ExecutionModel::GLCompute, main_fn, "main", iface);
  r.local_size[0] = num_thread_x ? num_thread_x : 1;
  r.local_size[1] = num_thread_y ? num_thread_y : 1;
  r.local_size[2] = num_thread_z ? num_thread_z : 1;
  t.m.ExecMode(main_fn, spv::ExecutionMode::LocalSize,
               {r.local_size[0], r.local_size[1], r.local_size[2]});
}

u64 DropUnsampledResources(const RecompiledCs& r, u64 candidates) {
  for (const CsResource& res : r.resources)
    if (res.binding < 64 && (res.kind != 1 || res.written ||
                             res.runtime_image || res.runtime_address))
      candidates &= ~(1ull << res.binding);
  return candidates;
}

}  // namespace gpu::gcn
