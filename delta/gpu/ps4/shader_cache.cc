/*
 * PS4Delta : PS4 emulation and research project
 */

#include "gpu/ps4/shader_cache.h"
#include "base/arch.h"
#include "guest/session.h"

#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/set.h"
#include "base/containers/vector.h"
#include "base/hashing/hash.h"
#include "gpu/gcn/gcn_decode.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/spirv/spv_post.h"
#include "gpu/ps4/cmd_trace.h"
#include "gpu/render/renderer.h"
#include "hash/fnv.h"

namespace gpu::ps4 {
namespace {

constexpr u64 kGoldenRatio64 = 0x9e3779b97f4a7c15ull;

void MixHash(u64& hash, u64 value) {
  hash ^= value + kGoldenRatio64 + (hash << 6) + (hash >> 2);
}

struct GraphicsKey {
  u64 vs = 0, ps = 0, fetch = 0, direct_table = 0;
  u32 ps_input_ena = 0;
  u32 ps_in_cntl_hash = 0;
  u32 tex_3d_mask = 0;
  u32 tex_1d_mask = 0;
  u32 tex_cube_mask = 0;
  u32 tex_uint_mask = 0;
  u32 mrt_uint_mask = 0;
  u32 mrt_bound_mask = 0xFF;
  bool gl_clip = false;
  bool neo = false;
  u64 es = 0, gs = 0, gs_shape = 0;
  u64 int_attr_mask = 0;
  u32 col_format = 0;

  bool operator==(const GraphicsKey& other) const = default;
};

struct GraphicsKeyHash {
  size_t operator()(const GraphicsKey& k) const {
    u64 h = k.vs ^ (k.ps + kGoldenRatio64 + (k.vs << 6) + (k.vs >> 2));
    MixHash(h, k.fetch);
    MixHash(h, k.direct_table);
    MixHash(h, k.ps_input_ena);
    MixHash(h, k.ps_in_cntl_hash);
    MixHash(h, k.tex_3d_mask);
    MixHash(h, k.tex_1d_mask);
    MixHash(h, k.tex_cube_mask);
    MixHash(h, k.tex_uint_mask);
    MixHash(h, k.mrt_uint_mask);
    MixHash(h, k.mrt_bound_mask);
    h ^= k.gl_clip ? kGoldenRatio64 : 0ull;
    h ^= static_cast<u64>(k.neo) << 63;
    MixHash(h, k.es);
    MixHash(h, k.gs);
    MixHash(h, k.gs_shape);
    MixHash(h, k.int_attr_mask);
    MixHash(h, k.col_format);
    return static_cast<size_t>(h);
  }
};

struct ComputeKey {
  u64 address = 0;
  u32 thread_x = 0, thread_y = 0, thread_z = 0;
  u32 user_sgpr = 0, tgid_enable = 0, lds_dwords = 0;
  bool neo = false;
  u64 native_mask = 0, uint_mask = 0, shared_mask = 0, cube_mask = 0;
  base::Vector<u32> formats;

  bool operator==(const ComputeKey& other) const = default;
};

struct ComputeKeyHash {
  size_t operator()(const ComputeKey& key) const {
    u64 h = base::Hash<u64>{}(key.address);
    MixHash(h, key.thread_x);
    MixHash(h, key.thread_y);
    MixHash(h, key.thread_z);
    MixHash(h, key.user_sgpr);
    MixHash(h, key.tgid_enable);
    MixHash(h, key.lds_dwords);
    MixHash(h, key.neo);
    MixHash(h, key.native_mask);
    MixHash(h, key.uint_mask);
    MixHash(h, key.shared_mask);
    MixHash(h, key.cube_mask);
    for (u32 f : key.formats)
      MixHash(h, f);
    return static_cast<size_t>(h);
  }
};

bool UsesGetPc(const gcn::Program& program) {
  for (const gcn::Inst& inst : program)
    if (inst.enc == gcn::Enc::kSop1 && inst.opcode == 0x1f)
      return true;
  return false;
}

// Memoized by code hash and ISA mode (which decides the decode): the scan
// otherwise runs on every draw.
bool UsesGetPc(u64 code_hash, u64 addr) {
  static base::HashMap<u64, bool> memo;
  static const guest::SessionReset reset_memo(
      [] { guest::ResetResource(memo); });
  if (memo.size() > 16384)
    memo.clear();
  const bool neo = gcn::DefaultIsaMode() == gcn::IsaMode::kNeo;
  auto [it, inserted] = memo.try_emplace(hash::Fnv1a64Mix(code_hash, neo), false);
  if (inserted)
    it->second = UsesGetPc(*gcn::CachedProgram(addr, 4096));
  return it->second;
}

// The bits the translator reads: the attribute offset and default (0x3F) and
// FLAT_SHADE (0x400), which switches the interpolation to passthrough.
u32 PsInputCntlHash(const u32* ps_in_cntl, u32 num_interp) {
  u32 hash = 2166136261u;
  for (u32 i = 0; i < 32; i++)
    hash = (hash ^ (ps_in_cntl[i] & 0x43F)) * 16777619u;
  return (hash ^ (num_interp & 0x3F)) * 16777619u;
}

GraphicsKey GraphicsKeyOf(const GraphicsShaderState& state) {
  GraphicsKey key;
  key.direct_table = gcn::DirectGcnEnabled() ? gcn::g_direct_table : 0;
  key.vs = gcn::CachedCodeHash(state.vs_addr, 4096);
  key.ps = state.ps_addr ? gcn::CachedCodeHash(state.ps_addr, 4096) : 0;
  if (!gcn::PushCodeBase() &&
      (UsesGetPc(key.vs, state.vs_addr) ||
       (state.ps_addr && UsesGetPc(key.ps, state.ps_addr)))) {
    key.vs = state.vs_addr;
    key.ps = state.ps_addr;
  }
  key.fetch = gcn::CachedCodeHash(state.fetch_addr, 64);
  key.ps_input_ena = state.ps_input_ena;
  key.ps_in_cntl_hash = PsInputCntlHash(state.ps_in_cntl, state.ps_num_interp);
  key.tex_3d_mask = state.tex_3d_mask;
  key.tex_1d_mask = state.tex_1d_mask;
  key.tex_cube_mask = state.tex_cube_mask;
  key.tex_uint_mask = state.tex_uint_mask;
  key.mrt_uint_mask = state.mrt_uint_mask;
  key.mrt_bound_mask = state.mrt_bound_mask;
  key.gl_clip = state.gl_clip;
  key.neo = gcn::DefaultIsaMode() == gcn::IsaMode::kNeo;
  key.int_attr_mask = state.int_attr_mask;
  key.col_format = state.col_format;
  if (const gcn::GsPipeline* gs = state.gs) {
    key.es = gcn::CachedCodeHash(reinterpret_cast<u64>(gs->es_code), 4096);
    key.gs = gcn::CachedCodeHash(reinterpret_cast<u64>(gs->gs_code), 4096);
    for (u32 v :
         {gs->es_user_sgprs, gs->gs_user_sgprs, gs->input_prim, gs->out_prim,
          gs->max_vert_out, gs->esgs_dwords, gs->gsvs_dwords, gs->instances})
      MixHash(key.gs_shape, v);
  }
  return key;
}

base::HashMap<GraphicsKey, gcn::Recompiled, GraphicsKeyHash>& GraphicsCache() {
  static base::HashMap<GraphicsKey, gcn::Recompiled, GraphicsKeyHash> cache;
  static const guest::SessionReset reset_cache(
      [] { guest::ResetResource(cache); });
  return cache;
}

gcn::Recompiled RecompileGraphics(const Regs& regs,
                                  const GraphicsShaderState& state) {
  return gcn::Recompile(
      {.vs_code = reinterpret_cast<const u32*>(state.vs_addr),
       .ps_code = reinterpret_cast<const u32*>(state.ps_addr),
       .vs_user_data = regs.At(mmSPI_SHADER_USER_DATA_VS_0),
       .ps_user_data = regs.At(mmSPI_SHADER_USER_DATA_PS_0),
       .ps_input_ena = state.ps_input_ena,
       .ps_in_cntl = state.honour_ps_in_cntl ? state.ps_in_cntl : nullptr,
       .ps_num_interp = state.ps_num_interp,
       .tex_3d_mask = state.tex_3d_mask,
       .tex_1d_mask = state.tex_1d_mask,
       .tex_uint_mask = state.tex_uint_mask,
       .mrt_uint_mask = state.mrt_uint_mask,
       .mrt_bound_mask = state.mrt_bound_mask,
       .gl_clip_space = state.gl_clip,
       .gs = state.gs,
       .int_attr_mask = state.int_attr_mask,
       .col_format = state.col_format,
       .tex_cube_mask = state.tex_cube_mask});
}

}  // namespace

const gcn::Recompiled& GetGraphicsShader(const Regs& regs,
                                         const GraphicsShaderState& state) {
  auto& cache = GraphicsCache();
  const GraphicsKey key = GraphicsKeyOf(state);
  auto it = cache.find(key);
  if (it != cache.end())
    return it->second;

  TraceShaderCacheMiss(
      state.vs_addr, state.ps_addr, gcn::CachedCodeHash(state.vs_addr, 4096),
      state.ps_addr ? gcn::CachedCodeHash(state.ps_addr, 4096) : 0, key.fetch,
      state.ps_input_ena, state.tex_3d_mask, state.tex_1d_mask);
  return cache.emplace(key, RecompileGraphics(regs, state)).first->second;
}

void PrefetchGraphicsShader(const Regs& regs,
                            const GraphicsShaderState& state) {
  static base::HashSet<GraphicsKey, GraphicsKeyHash> started;
  static const guest::SessionReset reset_started(
      [] { guest::ResetResource(started); });
  const GraphicsKey key = GraphicsKeyOf(state);
  if (GraphicsCache().count(key) || !started.insert(key).second)
    return;
  gcn::spirv::PrefetchScope prefetch;
  RecompileGraphics(regs, state);
}

namespace {
ComputeKey ComputeKeyOf(const ComputeShaderState& state) {
  return {state.cs_addr,     state.thread_x,
          state.thread_y,    state.thread_z,
          state.user_sgpr,   state.tgid_enable,
          state.lds_dwords,  gcn::DefaultIsaMode() == gcn::IsaMode::kNeo,
          state.native_mask, state.uint_mask, state.shared_mask,
          state.cube_mask,   state.formats};
}

base::HashMap<ComputeKey, gcn::RecompiledCs, ComputeKeyHash>& ComputeCache() {
  static base::HashMap<ComputeKey, gcn::RecompiledCs, ComputeKeyHash> cache;
  static const guest::SessionReset reset_cache(
      [] { guest::ResetResource(cache); });
  return cache;
}

gcn::RecompiledCs RecompileCompute(const ComputeShaderState& state) {
  return gcn::RecompileCompute(
      {.cs_code = reinterpret_cast<const u32*>(state.cs_addr),
       .num_thread_x = state.thread_x,
       .num_thread_y = state.thread_y,
       .num_thread_z = state.thread_z,
       .user_sgpr = state.user_sgpr,
       .tgid_enable = state.tgid_enable,
       .lds_dwords = state.lds_dwords,
       .native_mask = state.native_mask,
       .uint_mask = state.uint_mask,
       .shared_mask = state.shared_mask,
       .cube_mask = state.cube_mask,
       .formats = state.formats});
}
}  // namespace

const gcn::RecompiledCs& GetComputeShader(const ComputeShaderState& state) {
  auto& cache = ComputeCache();
  const ComputeKey key = ComputeKeyOf(state);
  auto it = cache.find(key);
  if (it != cache.end())
    return it->second;
  return cache.emplace(key, RecompileCompute(state)).first->second;
}

void PrefetchComputeShader(
    const ComputeShaderState& state,
    base::Function<ComputeShaderState(const gcn::RecompiledCs&)> variant) {
  // Each dispatch picks its own variant from the shader's plan; only the
  // variant is deduplicated, so a later dispatch needing another one still
  // gets it built ahead.
  static base::HashSet<ComputeKey, ComputeKeyHash> started;
  static base::HashMap<ComputeKey, gcn::RecompiledCs, ComputeKeyHash> plans;
  static const guest::SessionReset reset_started([] {
    guest::ResetResource(started);
    guest::ResetResource(plans);
  });
  const ComputeKey key = ComputeKeyOf(state);
  auto it = plans.find(key);
  if (it == plans.end()) {
    gcn::spirv::PrefetchScope prefetch;
    it = plans.emplace(key, RecompileCompute(state)).first;
  }
  if (!it->second.ok)
    return;
  const ComputeShaderState chosen = variant(it->second);
  const ComputeKey chosen_key = ComputeKeyOf(chosen);
  if (ComputeCache().count(chosen_key) || !started.insert(chosen_key).second)
    return;
  gcn::RecompiledCs rc;
  if (chosen_key == key) {
    rc = it->second;
  } else {
    gcn::spirv::PrefetchScope prefetch;
    rc = RecompileCompute(chosen);
  }
  if (rc.ok)
    gcn::spirv::PrefetchThen(
        rc.spirv,
        [n = static_cast<u32>(rc.resources.size()),
         guest = rc.guest_memory_binding,
         textures = rc.textures,
         shadows = rc.shadows](const base::Vector<u32>& spv) {
          render::PrebuildComputePipeline(spv, n, guest, textures, shadows);
        });
}

}  // namespace gpu::ps4
