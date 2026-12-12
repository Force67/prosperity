/*
 * PS4Delta : PS4/PS5 emulation and research project
 *
 * Which recompiled module a given piece of guest state needs. See
 * shader_cache.h.
 */

#include "gpu/ps5/shader_cache.h"
#include "base/arch.h"
#include "guest/session.h"
#include "ui/shader_activity.h"

#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/spirv/spv_post.h"
#include "gpu/gcn/spirv/translator.h"
#include "gpu/gpu_perf.h"
#include "gpu/ps5/cmd_trace.h"
#include "gpu/ps5/rdna/rdna_compute.h"
#include "gpu/ps5/rdna/rdna_decode.h"
#include "gpu/ps5/rdna/rdna_inline.h"
#include "gpu/ps5/rdna/rdna_translate.h"
#include "gpu/render/renderer.h"

#include "base/containers/array.h"
#include "base/containers/hash_map.h"
#include "base/containers/set.h"
#include "base/containers/map.h"
#include "base/hashing/hash.h"
#include "base/logging.h"
#include "base/strings/xstring.h"
#include "options/options.h"

namespace gpu::ps5 {
namespace {

constexpr u64 kGoldenRatio64 = 0x9e3779b97f4a7c15ull;

void MixHash(u64& hash, u64 value) {
  hash ^= value + kGoldenRatio64 + (hash << 6) + (hash >> 2);
}

struct GraphicsKey {
  u64 vs = 0, ps = 0, fetch = 0;
  u32 vs_user_sgprs = 0;
  u32 ps_user_sgprs = 0;
  u32 ps_input_ena = 0;
  u32 ps_num_interp = 0;
  base::Array<u16, 32> ps_param_slot{};
  bool gl_clip = false;
  u64 gs = 0;
  base::Array<u32, 6> ngg{};
  u64 direct_table = 0;
  u64 code_base = 0;
  u64 baked = 0;

  bool operator==(const GraphicsKey& other) const = default;
};

struct GraphicsKeyHash {
  size_t operator()(const GraphicsKey& k) const {
    u64 h = k.vs ^ (k.ps + kGoldenRatio64 + (k.vs << 6) + (k.vs >> 2));
    MixHash(h, k.fetch);
    MixHash(h, k.gs);
    MixHash(h, k.direct_table);
    MixHash(h, k.code_base);
    MixHash(h, k.baked);
    for (u32 value : k.ngg)
      MixHash(h, value);
    MixHash(h, k.vs_user_sgprs);
    MixHash(h, k.ps_user_sgprs);
    MixHash(h, k.ps_input_ena);
    MixHash(h, k.ps_num_interp);
    for (u16 slot : k.ps_param_slot)
      MixHash(h, slot);
    h ^= k.gl_clip ? kGoldenRatio64 : 0ull;
    return static_cast<size_t>(h);
  }
};

struct ComputeKey {
  u64 code = 0;
  u32 thread_x = 0, thread_y = 0, thread_z = 0;
  u32 user_sgpr = 0, tgid_enable = 0, lds_dwords = 0;
  bool trap_present = false;
  bool wave32 = false;
  u64 native_mask = 0, uint_mask = 0, runtime_mask = 0;
  bool plan_only = false;
  base::Vector<u32> formats;
  u64 calls = 0;
  u32 scratch_lane_bytes = 0;
  u32 vgprs = 256;

  bool operator==(const ComputeKey& other) const = default;
};

struct ComputeKeyHash {
  size_t operator()(const ComputeKey& key) const {
    u64 h = base::Hash<u64>{}(key.code);
    MixHash(h, key.thread_x);
    MixHash(h, key.thread_y);
    MixHash(h, key.thread_z);
    MixHash(h, key.user_sgpr);
    MixHash(h, key.tgid_enable);
    MixHash(h, key.lds_dwords);
    MixHash(h, key.trap_present);
    MixHash(h, key.wave32);
    MixHash(h, key.native_mask);
    MixHash(h, key.uint_mask);
    MixHash(h, key.runtime_mask);
    MixHash(h, key.plan_only);
    for (u32 f : key.formats)
      MixHash(h, f);
    MixHash(h, key.calls);
    MixHash(h, key.scratch_lane_bytes);
    MixHash(h, key.vgprs);
    return static_cast<size_t>(h);
  }
};

struct RecompTimer {
  ui::ShaderCompilation compilation;
  u64 t0 = NowNs();
  ~RecompTimer() {
    g_stats.ns_recomp += NowNs() - t0;
    g_stats.recomp_n++;
  }
};

u64 CodeHash(u64 addr, u32 max_dwords) {
  return rdna::CachedCodeHash(reinterpret_cast<const u32*>(addr), max_dwords);
}

DELTA_OPTION(bool, kShMiss, "DELTA_GPU_SHMISS", false);

void ReportMiss(const GraphicsKey& key,
                const GraphicsShaderState& state,
                size_t cache_size) {
  if (!kShMiss)
    return;
  static u32 n = 0;
  if (n++ >= 64)
    return;
  u64 slots = 0;
  for (u16 s : key.ps_param_slot)
    MixHash(slots, s);
  BASE_LOGI("shmiss",
            "n={} cache={} vs={:#x}@{:#x} ps={:#x}@{:#x} fetch={:#x}@{:#x} "
            "vsUd={} psUd={} ena={:#x} interp={} slots={:#x} clip={}",
            n, cache_size, key.vs, state.vs_addr, key.ps, state.ps_addr,
            key.fetch, state.fetch_addr, key.vs_user_sgprs, key.ps_user_sgprs,
            key.ps_input_ena, key.ps_num_interp, slots, (int)key.gl_clip);
  if (state.ps_in_cntl)
    for (u32 i = 0; i < state.ps_num_interp && i < 32; ++i)
      BASE_LOGI("shmiss", "  input[{}]={:#x}", i, state.ps_in_cntl[i]);
}

DELTA_OPTION(bool, kCsMiss, "DELTA_GPU_CSMISS", false);

// Which key fields set a compute miss apart from cached modules of the same
// code.
template <typename Cache>
void ReportComputeMiss(const ComputeKey& key,
                       const ComputeShaderState& state,
                       const Cache& cache) {
  if (!kCsMiss)
    return;
  static u32 n = 0;
  if (n++ >= 400)
    return;
  u32 same_code = 0;
  base::String diffs;
  for (const auto& entry : cache) {
    const ComputeKey& other = entry.first;
    if (other.code != key.code)
      continue;
    same_code++;
    if (same_code > 4)
      continue;
    base::FormatTo(diffs, " [{}{}{}{}{}{}{}]",
                   other.plan_only != key.plan_only ? "plan " : "",
                   other.formats != key.formats ? "formats " : "",
                   other.native_mask != key.native_mask ? "native " : "",
                   other.uint_mask != key.uint_mask ? "uint " : "",
                   other.calls != key.calls ? "calls " : "",
                   other.user_sgpr != key.user_sgpr ? "sgpr " : "",
                   other.scratch_lane_bytes != key.scratch_lane_bytes ||
                           other.thread_x != key.thread_x ||
                           other.lds_dwords != key.lds_dwords
                       ? "other"
                       : "");
  }
  BASE_LOGI("csmiss",
            "n={} cache={} cs={:#x} code={:#x} plan={:d} formats={} "
            "native={:#x} calls={:#x} same_code={}{}",
            n, cache.size(), state.cs_addr, key.code, key.plan_only,
            key.formats.size(), key.native_mask, key.calls, same_code,
            diffs.c_str());
}

}  // namespace

const gcn::Recompiled& GetGraphicsShader(const GraphicsShaderState& state) {
  static base::HashMap<GraphicsKey, gcn::Recompiled, GraphicsKeyHash> cache;
  static const guest::SessionReset reset_cache(
      [] { guest::ResetResource(cache); });
  GraphicsKey key{CodeHash(state.vs_addr, 4096),
                  CodeHash(state.ps_addr, 4096),
                  rdna::FetchPlanHash(state.fetch_addr),
                  state.vs_user_sgprs,
                  state.ps_user_sgprs,
                  state.ps_input_ena,
                  state.ps_num_interp};
  key.gl_clip = state.gl_clip;
  key.direct_table = gcn::g_direct_table;
  key.baked = state.baked_variant;
  if (state.ngg.gs_code) {
    // Mesh probes select the shader by its guest address.
    key.code_base = state.vs_addr ^ (reinterpret_cast<u64>(state.ngg.gs_code)
                                     << 1);
    key.gs = CodeHash(reinterpret_cast<u64>(state.ngg.gs_code), 4096);
    key.ngg = {state.ngg.threads,      state.ngg.input_primitives,
               state.ngg.max_vertices, state.ngg.max_primitives,
               state.ngg.lds_dwords,   state.ngg.separate_es};
  }
  if (state.ps_in_cntl)
    for (u32 i = 0; i < state.ps_num_interp && i < 32; i++)
      key.ps_param_slot[i] = static_cast<u16>(state.ps_in_cntl[i] & 0x43F);
  auto it = cache.find(key);
  if (it != cache.end())
    return it->second;

  TraceRecompile(state.vs_addr, state.ps_addr, state.ps_input_ena);
  ReportMiss(key, state, cache.size());
  const RecompTimer timer;
  const gcn::Recompiled& rc =
      cache
          .emplace(key,
                   rdna::Recompile(
                       {.vs_code = reinterpret_cast<const u32*>(state.vs_addr),
                        .ps_code = state.ps_addr ? reinterpret_cast<const u32*>(
                                                       state.ps_addr)
                                                 : nullptr,
                        .vs_user_data = state.vs_user_data,
                        .ps_user_data = state.ps_user_data,
                        .ps_input_ena = state.ps_input_ena,
                        .gl_clip_space = state.gl_clip,
                        .vs_user_sgprs = state.vs_user_sgprs,
                        .ps_user_sgprs = state.ps_user_sgprs,
                        .ps_in_cntl = state.ps_in_cntl,
                        .ps_num_interp = state.ps_num_interp,
                        .ngg = state.ngg.gs_code ? &state.ngg : nullptr}))
          .first->second;
  TraceRecompileDone(rc.ok);
  if (!rc.ok)
    TraceRecompileFailed(state.vs_addr, state.ps_addr,
                         gcn::UnsupportedOps().c_str());
  return rc;
}

namespace {

ComputeKey ComputeKeyOf(const ComputeShaderState& state,
                        u64 native_mask,
                        u64 uint_mask,
                        bool plan_only,
                        const base::Vector<u32>& formats,
                        u64 runtime_mask) {
  const auto* code = reinterpret_cast<const u32*>(state.cs_addr);
  const u32 code_dwords =
      state.code_dwords ? state.code_dwords : rdna::ComputeCodeDwords(code);
  u64 calls = 0;
  if (state.user_data)
    rdna::CachedInlinedProgram(code, code_dwords, state.user_data,
                               base::Min(state.user_sgpr, 16u), 0, &calls);
  return {CodeHash(state.cs_addr, code_dwords),
          state.thread_x,
          state.thread_y,
          state.thread_z,
          state.user_sgpr,
          state.tgid_enable,
          state.lds_dwords,
          state.trap_present,
          state.wave32,
          native_mask,
          uint_mask,
          runtime_mask,
          plan_only,
          formats,
          calls,
          state.scratch_lane_bytes,
          state.vgprs};
}

gcn::RecompiledCs RecompileComputeState(const ComputeShaderState& state,
                                        u64 native_mask,
                                        u64 uint_mask,
                                        bool plan_only,
                                        const base::Vector<u32>& formats,
                                        u64 runtime_mask) {
  return rdna::RecompileCompute(
      {.cs_code = reinterpret_cast<const u32*>(state.cs_addr),
       .num_thread_x = state.thread_x,
       .num_thread_y = state.thread_y,
       .num_thread_z = state.thread_z,
       .user_sgpr = state.user_sgpr,
       .tgid_enable = state.tgid_enable,
       .lds_dwords = state.lds_dwords,
       .trap_present = state.trap_present,
       .wave32 = state.wave32,
       .native_mask = native_mask,
       .uint_mask = uint_mask,
       .runtime_mask = runtime_mask,
       .plan_only = plan_only,
       .formats = formats,
       .user_data = state.user_data,
       .scratch_lane_bytes = state.scratch_lane_bytes,
       .vgprs = state.vgprs});
}

base::HashMap<ComputeKey, gcn::RecompiledCs, ComputeKeyHash>& ComputeCache() {
  static base::HashMap<ComputeKey, gcn::RecompiledCs, ComputeKeyHash> cache;
  static const guest::SessionReset reset_cache(
      [] { guest::ResetResource(cache); });
  return cache;
}

}  // namespace

const gcn::RecompiledCs& GetComputeShader(const ComputeShaderState& state,
                                          u64 native_mask,
                                          u64 uint_mask,
                                          bool plan_only,
                                          const base::Vector<u32>& formats,
                                          u64 runtime_mask) {
  auto& cache = ComputeCache();
  const ComputeKey key = ComputeKeyOf(state, native_mask, uint_mask, plan_only,
                                      formats, runtime_mask);
  auto it = cache.find(key);
  if (it != cache.end())
    return it->second;
  ReportComputeMiss(key, state, cache);
  const RecompTimer timer;
  return cache
      .emplace(key, RecompileComputeState(state, native_mask, uint_mask,
                                          plan_only, formats, runtime_mask))
      .first->second;
}

void PrefetchComputeShader(const ComputeShaderState& state,
                           u64 native_mask,
                           u64 uint_mask,
                           const base::Vector<u32>& formats,
                           u64 runtime_mask) {
  static base::HashSet<ComputeKey, ComputeKeyHash> started;
  static const guest::SessionReset reset_started(
      [] { guest::ResetResource(started); });
  const ComputeKey key = ComputeKeyOf(state, native_mask, uint_mask, false,
                                      formats, runtime_mask);
  if (ComputeCache().count(key) || !started.insert(key).second)
    return;
  gcn::RecompiledCs rc;
  {
    gcn::spirv::PrefetchScope prefetch;
    rc = RecompileComputeState(state, native_mask, uint_mask, false, formats,
                               runtime_mask);
  }
  if (!rc.ok || rc.no_op || rc.gds_binding >= 0)
    return;
  gcn::spirv::PrefetchThen(
      rc.spirv, [n = static_cast<u32>(rc.resources.size()),
                 guest = rc.guest_memory_binding,
                 textures = rc.textures,
                 shadows = rc.shadows,
                 bindless = rc.bindless](const base::Vector<u32>& spv) {
        render::PrebuildComputePipeline(spv, n, guest, textures, shadows,
                                        bindless);
      });
}

}  // namespace gpu::ps5
