/*
 * PS4Delta : PS4 emulation and research project
 */

#include "gpu/gcn/gcn_translate.h"
#include "base/arch.h"
#include "memory_debug/memory_debug.h"

#include "gpu/gcn/gcn_decode.h"
#include "gpu/gcn/gcn_disasm.h"
#include "gpu/gcn/spirv/gcn_spirv.h"
#include "gpu/gpu_perf.h"
#include "ui/shader_activity.h"

#include <cstdlib>
#include "base/algorithm.h"
#include "base/containers/hash_map.h"
#include "base/threading/lock_guard.h"
#include "base/threading/mutex.h"
#include "gpu/guest_memory.h"
#include "base/time/time.h"
#include "options/options.h"
#include "profile/profile.h"

namespace gpu::gcn {

namespace {
DELTA_OPTION(bool, kDirectGcn, "DELTA_GPU_DIRECT_GCN", false);
// DELTA_GPU_GCN_VSVGPR_VS=<vs address>: probe this vertex shader; see
// ProbeVsCapture in gcn_spirv.cc.
DELTA_OPTION(u64, kVsProbeVs, "DELTA_GPU_GCN_VSVGPR_VS", 0);
// The same as a string: u64 options saturate at 0x7fffffffffffffff, and a
// code hash often has the top bit set.
DELTA_OPTION(const char*, kVsProbeVsHash, "DELTA_GPU_GCN_VSVGPR_VS_HASH", nullptr);
u64 ProbeKey() {
  static const u64 kKey = [] {
    const char* s = kVsProbeVsHash;
    return s && *s ? std::strtoull(s, nullptr, 0) : u64(kVsProbeVs.get());
  }();
  return kKey;
}
DELTA_OPTION(u32, kVsProbeVbits, "DELTA_GPU_GCN_VSVGPR_VBITS", 16);

u64 NowNs() {
  return (base::TickClock::NowNs());
}
u32 g_max_gfx_buffers = kMinGfxBuffers;

u32 g_push_budget = 128;

u32 g_host_subgroup = kGcnWave;
bool g_host_float64 = false;

}  // namespace

bool DirectGcnEnabled() {
  return kDirectGcn;
}

u64 VsProbeShader() {
  return ProbeKey();
}

bool IsVsProbeShader(u64 addr) {
  const u64 key = ProbeKey();
  if (!key || !addr)
    return false;
  if (addr == key)
    return true;
  // Or the guest code hash the capture records (FNV-1a over dwords up to
  // s_endpgm): streamed shaders load at a different address every run.
  static base::HashMap<u64, u64> hashes;
  static base::Mutex lock;
  base::LockGuard<base::Mutex> hold(lock);
  u64& h = hashes[addr];
  if (!h) {
    h = 1469598103934665603ull;
    for (u32 i = 0; i < 8192 && gpu::IsReadableRange(addr + i * 4ull, 4); i++) {
      const u32 w = reinterpret_cast<const u32*>(addr)[i];
      h = (h ^ w) * 1099511628211ull;
      if (w == 0xBF810000u)
        break;
    }
    h |= 1;
  }
  return h == (key | 1);
}

u32 VsProbeVertexBits() {
  return base::Min<u32>(kVsProbeVbits, 19);
}

u32 MaxGfxBuffers() {
  return g_max_gfx_buffers;
}

void SetMaxGfxBuffers(u32 n) {
  g_max_gfx_buffers = base::Clamp(n, kMinGfxBuffers, kMaxGfxBuffers);
}

bool PushCodeBase() {
  return g_push_budget >= 144;
}

void SetPushBudget(u32 bytes) {
  g_push_budget = bytes;
}

u32 HostSubgroupSize() {
  return g_host_subgroup;
}

void SetHostSubgroupSize(u32 lanes) {
  g_host_subgroup = lanes ? lanes : kGcnWave;
}

bool HostFloat64() {
  return g_host_float64;
}

void SetHostFloat64(bool supported) {
  g_host_float64 = supported;
}

namespace {
bool g_host_int64_atomics = true;
}  // namespace

bool HostInt64Atomics() {
  return g_host_int64_atomics;
}

void SetHostInt64Atomics(bool supported) {
  g_host_int64_atomics = supported;
}

Recompiled Recompile(const u32* vs_code,
                     const u32* ps_code,
                     const u32* vs_user_data,
                     const u32* ps_user_data,
                     u32 ps_input_ena,
                     const u32* ps_in_cntl,
                     u32 ps_num_interp,
                     u32 tex_3d_mask,
                     u32 tex_1d_mask,
                     u32 tex_uint_mask,
                     u32 mrt_uint_mask,
                     u32 mrt_bound_mask,
                     bool gl_clip_space,
                     const GsPipeline* gs,
                     u64 int_attr_mask,
                     u32 col_format,
                     u32 tex_cube_mask) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kShaderCache);
  DELTA_ZONE("gcn.recompile");
  const ui::ShaderCompilation compilation;
  Recompiled r;
  if (!vs_code || !vs_user_data || !ps_user_data)
    return r;
  const u64 t0 = NowNs();
  RecompileSpirv(vs_code, ps_code, vs_user_data, ps_user_data, ps_input_ena,
                 ps_in_cntl, ps_num_interp, tex_3d_mask, tex_1d_mask,
                 tex_uint_mask, mrt_uint_mask, mrt_bound_mask, gl_clip_space,
                 gs, int_attr_mask, col_format, tex_cube_mask, r);
  g_stats.ns_recomp += NowNs() - t0;
  g_stats.recomp_n++;
  return r;
}

RecompiledCs RecompileCompute(const u32* cs_code,
                              u32 num_thread_x,
                              u32 num_thread_y,
                              u32 num_thread_z,
                              u32 user_sgpr,
                              u32 tgid_enable,
                              u32 lds_dwords,
                              u64 native_mask,
                              u64 uint_mask,
                              u64 shared_mask,
                              u64 cube_mask,
                              const base::Vector<u32>& formats) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kShaderCache);
  DELTA_ZONE("gcn.recompile_cs");
  const ui::ShaderCompilation compilation;
  RecompiledCs r;
  if (!cs_code)
    return r;
  const u64 t0 = NowNs();
  RecompileComputeSpirv(cs_code, num_thread_x, num_thread_y, num_thread_z,
                        user_sgpr, tgid_enable, lds_dwords, native_mask,
                        uint_mask, shared_mask, cube_mask, formats, r);
  g_stats.ns_recomp += NowNs() - t0;
  g_stats.recomp_n++;
  return r;
}

void DisassembleAt(u64 code_address, const char* tag) {
  if (!code_address)
    return;
  const auto* code = reinterpret_cast<const u32*>(code_address);
  const u32 words = CodeLength(code, 4096);
  Disassemble(code, words ? words : 512, tag);
}

base::String ListingAt(u64 code_address, u32 max_dwords) {
  base::String out;
  const auto* code = reinterpret_cast<const u32*>(code_address);
  for (const Inst& inst : DecodeShader(code, max_dwords)) {
    out += DisasmLine(inst);
    out += '\n';
  }
  return out;
}

}  // namespace gpu::gcn
