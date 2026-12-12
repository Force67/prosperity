/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "gpu/render/compute/internal.h"

#include <sys/mman.h>
#include <cstdio>
#include <cstring>

#include "base/algorithm.h"
#include "base/logging.h"
#include "base/math/value_bounds.h"
#include "base/memory/move.h"
#include "base/threading/lock_guard.h"
#include "gpu/gcn/gcn_abi.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/gpu_check.h"
#include "gpu/guest_memory.h"
#include "gpu/guest_page_table.h"
#include "gpu/render/frame.h"
#include "gpu/render/image/bindless.h"
#include "gpu/write_tracker.h"
#include "guest/session.h"
#include "hash/fnv.h"
#include "host_memory/host_memory.h"

namespace gpu::render::cs {

DELTA_OPTION(bool, kCsList, "DELTA_GPU_CSLIST", false);
DELTA_OPTION(int, kCsHist, "DELTA_GPU_CSHIST", 0);
DELTA_OPTION(bool, kCsRtTrace, "DELTA_GPU_CSRT", false);
DELTA_OPTION(bool, kCsRename, "DELTA_GPU_CSRENAME", false);
DELTA_OPTION(bool, kCsSubset, "DELTA_GPU_CS_SUBSET", true);
DELTA_OPTION(bool, kCsSkipUpload, "DELTA_GPU_CS_SKIP_UPLOAD", false);
u64 g_cs_skip_n = 0;
DELTA_OPTION(bool, kCsVram, "DELTA_GPU_CSVRAM", true);
DELTA_OPTION(bool, kCsTexBridge, "DELTA_GPU_CS_TEX_BRIDGE", true);
bool g_cs_in_frame = false;
DELTA_OPTION(bool, kCsImageLazyWb, "DELTA_GPU_CS_IMAGE_LAZY_WB", true);
DELTA_OPTION(bool, kCsTruth, "DELTA_GPU_CS_TRUTH", true);
DELTA_OPTION(u32, kCsBatchCap, "DELTA_GPU_CS_BATCH_CAP", 8);
DELTA_OPTION(bool, kCsTexBridgeTrace, "DELTA_GPU_CS_TEXBRIDGE_TRACE", false);
DELTA_OPTION(u64, kCsFlushTrace, "DELTA_GPU_CSFLUSHTRACE", 0);
DELTA_OPTION(int, kCsOverlapTrace, "DELTA_GPU_CSOVERLAP", 0);
DELTA_OPTION(bool, kCsSyncReport, "DELTA_GPU_CSSYNC", false);
DELTA_OPTION(int, kCsSyncFrom, "DELTA_GPU_CSSYNC_FROM", 0);
DELTA_OPTION(int, kCsFlushFrom, "DELTA_GPU_CSFLUSH_FROM", 0);
DELTA_OPTION(bool, kCsTrack, "DELTA_GPU_CS_TRACK", false);
DELTA_OPTION(bool, kCsAged, "DELTA_GPU_CS_AGED", false);
DELTA_OPTION(bool,
             kAsyncCs,
             "DELTA_GPU_ASYNC_CS",
             false,
             "Compile compute pipelines on the shader worker and skip their "
             "dispatches until ready, as draws already are");
bool CsSyncReporting() {
  return kCsSyncReport && gpu::render::g_frame.num >= kCsSyncFrom;
}

u64 g_predicate_offset = 0;
base::Atomic<u64> g_mirror_resolves{0};
DELTA_OPTION(bool, kMirror, "DELTA_GPU_MIRROR", true);
DELTA_OPTION(bool, kCsListProf, "DELTA_GPU_LISTPROF", false);

static_assert(ComputeInfo::kMaxResources == gcn::kMaxCsResources);

CsStats g_cs_stats;
ComputeState g_cs;

rhi::Buffer* CreateCsBuffer(u64 size,
                            u32 usage,
                            rhi::MemoryKind memory,
                            Pool pool) {
  rhi::BufferDesc desc;
  desc.size = size;
  desc.usage = usage;
  desc.memory = memory;
  return CreateBuffer(pool, desc);
}

rhi::BindGroupLayout* CsSetLayout(u32 num_res,
                                  int gds_binding,
                                  int guest_memory_binding,
                                  const base::Vector<int>& textures,
                                  const base::Vector<int>& shadows) {
  rhi::BindGroupLayoutDesc desc;
  for (int binding : textures)
    if (binding >= 0)
      desc.bindings.push_back({static_cast<u32>(binding),
                               rhi::BindingType::kSampledTexture,
                               rhi::kStageCompute});
  for (u32 i = 0; i < num_res; i++)
    desc.bindings.push_back(
        {i, rhi::BindingType::kStorageBuffer, rhi::kStageCompute});
  for (int binding : shadows)
    desc.bindings.push_back({static_cast<u32>(binding),
                             rhi::BindingType::kStorageBuffer,
                             rhi::kStageCompute});
  if (gds_binding >= 0)
    desc.bindings.push_back({static_cast<u32>(gds_binding),
                             rhi::BindingType::kStorageBuffer,
                             rhi::kStageCompute});
  if (guest_memory_binding >= 0)
    desc.bindings.push_back({static_cast<u32>(guest_memory_binding),
                             rhi::BindingType::kStorageBuffer,
                             rhi::kStageCompute});
  return Device().CreateBindGroupLayout(desc);
}

rhi::PipelineLayout* CsPipelineLayout(rhi::BindGroupLayout* set_layout,
                                      bool use_bindless) {
  rhi::PipelineLayoutDesc desc;
  desc.groups = {set_layout};
  if (use_bindless) {
    auto* layout = bindless::Layout();
    if (!layout)
      return nullptr;
    desc.groups.push_back(layout);
  }
  desc.push_constant_bytes = gcn::kCsPushBytes;
  desc.push_constant_stages = rhi::kStageCompute;
  return Device().CreatePipelineLayout(desc);
}

rhi::Pipeline* CreateCsPipeline(rhi::PipelineLayout* layout,
                                const base::Vector<u32>& spirv,
                                bool dispatch_base) {
  rhi::ComputePipelineDesc desc;
  desc.layout = layout;
  desc.code = rhi::Code(spirv);
  desc.dispatch_base = dispatch_base;
  return Device().CreateComputePipeline(desc);
}

base::Mutex g_prebuilt_mutex;

namespace {
struct PendingCs {
  base::Vector<u32> spirv;
  rhi::PipelineLayout* layout = nullptr;
  rhi::BindGroupLayout* set_layout = nullptr;
  rhi::Pipeline* pipe = nullptr;
  base::Atomic<bool> done{false};
};
base::HashMap<u64, base::SharedPointer<PendingCs>> g_pending_cs;

// Null until the worker has built the pipeline; the dispatch is skipped
// meanwhile instead of stalling every queue behind a driver compile.
bool TakeAsyncCsPipe(const ComputeInfo& ci, u64 key, CsPipe& cp) {
  const auto found = g_pending_cs.find(key);
  if (found == g_pending_cs.end()) {
    auto pending = base::MakeShared<PendingCs>();
    pending->set_layout =
        CsSetLayout(ci.num_res, ci.gds_binding,
                    ci.recomp->guest_memory_binding, ci.recomp->textures,
                    ci.recomp->shadows);
    if (!pending->set_layout)
      return false;
    pending->layout = CsPipelineLayout(pending->set_layout, ci.recomp->bindless);
    if (!pending->layout) {
      Device().Destroy(pending->set_layout);
      return false;
    }
    pending->spirv = ci.recomp->spirv;
    g_pending_cs[key] = pending;
    gcn::PostShaderWork([pending] {
      pending->pipe = CreateCsPipeline(pending->layout, pending->spirv);
      pending->spirv = {};
      pending->done.store(true, base::memory_order_release);
    });
    return false;
  }
  const base::SharedPointer<PendingCs> pending = found->second;
  if (!pending->done.load(base::memory_order_acquire))
    return false;
  g_pending_cs.erase(found);
  cp.set_layout = pending->set_layout;
  cp.layout = pending->layout;
  cp.pipe = pending->pipe;
  return true;
}
}  // namespace

u64 PrebuiltKey(const base::Vector<u32>& spirv,
                u32 num_res,
                int guest_memory_binding,
                bool bindless) {
  u64 h = 1469598103934665603ull;
  for (u32 w : spirv)
    h = hash::Fnv1a64Mix(h, w);
  h = hash::Fnv1a64Mix(h, bindless);
  return hash::Fnv1a64Mix(hash::Fnv1a64Mix(h, num_res),
                          static_cast<u32>(guest_memory_binding));
}

CsPipe* GetCsPipe(const ComputeInfo& ci) {
  const u64 key = reinterpret_cast<uintptr_t>(ci.recomp);
  auto it = g_cs.pipes.find(key);
  if (it != g_cs.pipes.end())
    return it->second.num_res == ci.num_res ? &it->second : nullptr;
  CsPipe cp;
  cp.num_res = ci.num_res;
  cp.gds_binding = ci.gds_binding;
  if (ci.gds_binding < 0) {
    base::SharedPointer<PrebuiltSlot> slot;
    const u64 prebuilt_key = PrebuiltKey(ci.recomp->spirv, ci.num_res,
                                         ci.recomp->guest_memory_binding,
                                         ci.recomp->bindless);
    {
      base::LockGuard<base::Mutex> lock(g_prebuilt_mutex);
      const auto found = g_cs.prebuilt.find(prebuilt_key);
      if (found != g_cs.prebuilt.end()) {
        slot = found->second;
        g_cs.prebuilt.erase(found);
      }
    }
    PrebuiltCs prebuilt;
    if (slot) {
      base::UniqueLock<base::Mutex> lock(slot->mutex);
      slot->built.Wait(lock, [&] { return slot->ready; });
      prebuilt = slot->value;
    }
    if (prebuilt.pipe) {
      const u64 started = NowNs();
      cp.set_layout = prebuilt.set_layout;
      cp.layout = prebuilt.layout;
      cp.pipe = prebuilt.pipe;
      g_stats.ns_pipe_build += NowNs() - started;
      g_stats.pipe_build_n++;
      g_cs.pipes[key] = cp;
      return &g_cs.pipes[key];
    }
  }
  if (kAsyncCs) {
    if (!TakeAsyncCsPipe(ci, key, cp))
      return nullptr;
  } else {
    cp.set_layout =
        CsSetLayout(ci.num_res, ci.gds_binding,
                    ci.recomp->guest_memory_binding, ci.recomp->textures,
                    ci.recomp->shadows);
    if (!cp.set_layout)
      return nullptr;
    cp.layout = CsPipelineLayout(cp.set_layout, ci.recomp->bindless);
    if (!cp.layout) {
      Device().Destroy(cp.set_layout);
      return nullptr;
    }
    if (CsSyncReporting())
      BASE_LOGI("cspipe", "compile cs={:#x} words={}", ci.cs_addr,
                ci.recomp->spirv.size());
    const u64 started = NowNs();
    cp.pipe = CreateCsPipeline(cp.layout, ci.recomp->spirv);
    g_stats.ns_pipe_build += NowNs() - started;
    if (CsSyncReporting())
      BASE_LOGI("cspipe", "compiled cs={:#x} ms={:.3f}", ci.cs_addr,
                double(NowNs() - started) / 1e6);
  }

  g_stats.pipe_build_n++;
  if (!cp.pipe) {
    BASE_LOGI("gpuvk", "compute pipeline failed");
    Device().Destroy(cp.layout);
    Device().Destroy(cp.set_layout);
    return nullptr;
  }
  if (Device().caps().debug_labels) {
    char name[32];
    std::snprintf(name, sizeof(name), "cs %#llx",
                  (unsigned long long)ci.cs_addr);
    Device().SetName(cp.pipe, name);
  }
  g_cs.pipes[key] = cp;
  return &g_cs.pipes[key];
}




bool CsFrameReferenced(const CsRange& e) {
  return e.frame_ref >= 0 && e.frame_ref + 2 > g_frame.num;
}


bool EnsureGdsBuffer() {
  if (g_cs.gds.buf)
    return true;
  // Shader atomics on GDS stay on the card; host memory would make each one
  // a PCIe round trip on a discrete GPU.
  const bool vram = kCsVram && SplitsMemory();
  g_cs.gds.buf = CreateCsBuffer(
      GdsBuffer::kAllocBytes,
      rhi::kBufferStorage | rhi::kBufferCopyDst | rhi::kBufferCopySrc,
      vram ? Place(Traffic::kGpuAtomics) : rhi::MemoryKind::kReadback);
  if (g_cs.gds.buf && vram)
    g_cs.gds.readback = CreateCsBuffer(
        GdsBuffer::kBytes, rhi::kBufferCopyDst, rhi::MemoryKind::kReadback);
  g_cs.gds.map = g_cs.gds.buf ? g_cs.gds.buf->mapped() : nullptr;
  if (!g_cs.gds.map ||
      (vram && (!g_cs.gds.readback || !g_cs.gds.readback->mapped()))) {
    if (g_cs.gds.buf)
      Device().Destroy(g_cs.gds.buf);
    if (g_cs.gds.readback)
      Device().Destroy(g_cs.gds.readback);
    g_cs.gds = {};
    return false;
  }
  std::memset(g_cs.gds.map, 0, GdsBuffer::kAllocBytes);
  return true;
}

void CsRangeDestroy(CsRange& e);

base::HashMap<u64, CsRange>::iterator EraseCsRange(
    base::HashMap<u64, CsRange>::iterator it) {
  if (it == g_cs.evict_next)
    ++g_cs.evict_next;
  UnindexCsRange(it->first, it->second.guest_bytes);
  CsRangeDestroy(it->second);
  return g_cs.ranges.erase(it);
}

bool CsReleaseMemory(const CsRange& keep) {
  const auto drop_free_list = [] {
    const bool any = !g_cs.free_list.empty();
    for (const CsFreeBuffer& f : g_cs.free_list)
      Device().Destroy(f.buf);
    g_cs.free_list.clear();
    g_cs.free_bytes = 0;
    return any;
  };
  const bool released = drop_free_list();
  u64 evicted = 0;
  for (auto it = g_cs.ranges.begin(); it != g_cs.ranges.end();) {
    CsRange& r = it->second;
    if (&r == &keep || r.gpu_dirty || r.pending_batch || CsFrameReferenced(r) ||
        r.last_used_frame + 2 >= g_frame.num) {
      ++it;
      continue;
    }
    evicted += r.cap;
    it = EraseCsRange(it);
  }
  drop_free_list();
  static int logged = 0;
  if (logged++ < 16)
    BASE_LOGI("csgpu", "device memory full: evicted {} MB of idle ranges",
              evicted >> 20);
  return released || evicted;
}

bool CsRangeEnsureBuffer(CsRange& e, u64 size) {
  if (e.buf && e.cap >= size)
    return true;
  ReportGpuMemory();
  if (CsFrameReferenced(e) || e.pending_batch) {
    g_cs.frame_retired.push_back(e.buf);
    e.frame_ref = -1;
    e.pending_batch = false;
  } else {
    Device().Destroy(e.buf);
  }
  e.buf = nullptr;
  e.device_local = false;
  e.imported = false;
  if (!e.imported)
    g_cs.range_bytes -= e.cap;
  e.cap = 0;
  u64 cap = (size + 0xFFFF) & ~u64(0xFFFF);
  for (size_t i = g_cs.free_list.size(); i-- > 0;) {
    const CsFreeBuffer& f = g_cs.free_list[i];
    if (f.cap != cap || f.device_local != static_cast<bool>(kCsVram))
      continue;
    // A buffer the budget left in system RAM: with VRAM free again, a new one
    // goes there instead.
    if (!f.buf->in_vram() && TakePromotion(cap))
      continue;
    e.buf = f.buf;
    e.device_local = f.device_local;
    e.cap = cap;
    g_cs.free_bytes -= cap;
    g_cs.free_list.erase(g_cs.free_list.begin() + i);
    g_cs.range_bytes += cap;
    g_cs_stats.recycled_n++;
    return true;
  }
  u32 usage = rhi::kBufferStorage | rhi::kBufferUniform | rhi::kBufferCopyDst |
              rhi::kBufferVertex | rhi::kBufferIndirect | rhi::kBufferIndex;
  if (Device().caps().buffer_address)
    usage |= rhi::kBufferAddress;
  usage |= rhi::kBufferCopySrc;
  bool split = kCsVram && SplitsMemory();
  const rhi::MemoryKind memory =
      split ? Place(Traffic::kGpuWorkingSet) : rhi::MemoryKind::kReadback;
  e.buf = CreateCsBuffer(cap, usage, memory);
  if (!e.buf && CsReleaseMemory(e))
    e.buf = CreateCsBuffer(cap, usage, memory);
  // VRAM full: system memory is slower but keeps the dispatch.
  if (!e.buf && split) {
    e.buf = CreateCsBuffer(cap, usage, rhi::MemoryKind::kReadback);
    split = false;
  }
  if (!e.buf)
    return false;
  e.device_local = split;
  e.cap = cap;
  g_cs.range_bytes += cap;
  return true;
}

bool CsRangeRename(CsRange& e, u64 size) {
  if (e.buf)
    g_cs.frame_retired.push_back(e.buf);
  e.shadow_stamp = 0;
  e.frame_ref = -1;
  e.pending_batch = false;
  g_cs.range_bytes -= e.cap;
  e.buf = nullptr;
  e.device_local = false;
  e.cap = 0;
  return CsRangeEnsureBuffer(e, size);
}

void CsRangeDestroy(CsRange& e) {
  base::EraseIf(g_cs.pending, [&e](CsRange* r) { return r == &e; });
  if (e.mirror)
    g_cs.frame_retired.push_back(e.mirror);
  if (e.shadow)
    g_cs.frame_retired.push_back(e.shadow);
  if (!e.imported && !CsFrameReferenced(e) && !e.pending_batch && e.buf &&
      e.cap && g_cs.free_bytes + e.cap <= (256ull << 20)) {
    g_cs.free_list.push_back({e.buf, e.cap, e.device_local});
    g_cs.free_bytes += e.cap;
    g_cs.range_bytes -= e.cap;
    e = CsRange{};
    return;
  }
  if (CsFrameReferenced(e) || e.pending_batch)
    g_cs.frame_retired.push_back(e.buf);
  else
    Device().Destroy(e.buf);
  g_cs.range_bytes -= e.cap;
  e = CsRange{};
}

bool CsEnsureStage(u32 i, u64 size) {
  GPU_BUGCHECK(i < ComputeInfo::kMaxResources, "stage index %u out of bounds",
               i);
  CsStage& s = g_cs.stage[i];
  if (s.buf && s.cap >= size)
    return true;
  s.map = nullptr;
  if (s.buf)
    g_cs.frame_retired.push_back(s.buf);
  s.buf = nullptr;
  const u64 cap = (size + 0xFFFFF) & ~u64(0xFFFFF);
  const bool vram = kCsVram && SplitsMemory();
  s.buf = CreateCsBuffer(
      cap, rhi::kBufferStorage | rhi::kBufferCopyDst | rhi::kBufferCopySrc,
      vram ? Place(Traffic::kGpuWorkingSet) : rhi::MemoryKind::kReadback);
  if (!s.buf)
    return false;
  if (!vram)
    s.map = s.buf->mapped();
  s.cap = cap;
  return true;
}

}  // namespace gpu::render::cs

namespace gpu::render {

void ReleaseRetiredCsBuffers() {
  static base::Vector<rhi::Buffer*> aged;
  static const guest::SessionReset reset_aged(
      [] { guest::ResetResource(aged); });
  for (rhi::Buffer* buf : aged)
    Device().Destroy(buf);
  aged = base::move(g_cs.frame_retired);
  g_cs.frame_retired.clear();
}

namespace {

// Recycled buffers no range holds; nothing in flight uses them. The oldest
// go first.
u64 TrimCsFreeList(const TrimRequest& request) {
  u64 released = 0;
  size_t kept = 0;
  for (size_t i = 0; i < g_cs.free_list.size(); i++) {
    const CsFreeBuffer& f = g_cs.free_list[i];
    if (released < request.bytes && f.buf->in_vram() != request.spilled) {
      Device().Destroy(f.buf);
      released += f.cap;
    } else {
      g_cs.free_list[kept++] = f;
    }
  }
  g_cs.free_list.erase(g_cs.free_list.begin() + kept, g_cs.free_list.end());
  g_cs.free_bytes -= released;
  return released;
}

// Ranges whose bytes guest memory still holds: the GPU wrote nothing that
// was not written back, and no dispatch used them for the requested frames
// (three at least).
u64 TrimCleanCsRanges(const TrimRequest& request) {
  const int idle_frames =
      static_cast<int>(base::Max<u32>(request.min_idle_frames, 3));
  base::Vector<base::Pair<int, u64>> idle;
  for (const auto& [base, r] : g_cs.ranges)
    if (r.buf && r.buf->in_vram() != request.spilled && !r.gpu_dirty &&
        !r.truth && !r.rt_sourced && !r.pending_batch && !r.imported &&
        !CsFrameReferenced(r) && r.last_used_frame + idle_frames <= g_frame.num)
      idle.push_back({r.last_used_frame, base});
  base::Sort(idle.begin(), idle.end(),
             [](const auto& a, const auto& b) { return a.first < b.first; });
  u64 released = 0;
  for (const auto& [frame, base] : idle) {
    if (released >= request.bytes)
      break;
    auto it = g_cs.ranges.find(base);
    released += it->second.cap;
    EraseCsRange(it);
  }
  // Erased ranges park their buffers on the free list; release those too.
  TrimRequest parked = request;
  parked.bytes = g_cs.free_bytes;
  TrimCsFreeList(parked);
  return released;
}

// Write-back snapshots of ranges that match guest memory: the next dispatch
// that writes such a range takes a fresh one first, so an idle range does not
// need to hold a second copy of itself.
u64 TrimIdleShadows(const TrimRequest& request) {
  const int idle_frames =
      static_cast<int>(base::Max<u32>(request.min_idle_frames, 3));
  base::Vector<base::Pair<int, u64>> idle;
  for (const auto& [base, r] : g_cs.ranges)
    if (r.shadow && r.shadow->in_vram() != request.spilled && !r.gpu_dirty &&
        !r.truth && !r.image_staging && !r.rt_sourced && !r.pending_batch &&
        !CsFrameReferenced(r) && r.last_used_frame + idle_frames <= g_frame.num)
      idle.push_back({r.last_used_frame, base});
  base::Sort(idle.begin(), idle.end(),
             [](const auto& a, const auto& b) { return a.first < b.first; });
  u64 released = 0;
  for (const auto& [frame, base] : idle) {
    if (released >= request.bytes)
      break;
    CsRange& r = g_cs.ranges.find(base)->second;
    released += r.shadow->desc().size;
    g_cs.frame_retired.push_back(r.shadow);
    r.shadow = nullptr;
    r.shadow_bytes = r.shadow_stamp = 0;
  }
  return released;
}

const VramTrimmer g_trim_free_list(Pool::kCompute, 0, TrimCsFreeList);
const VramTrimmer g_trim_idle_shadows(Pool::kMirror, 30, TrimIdleShadows);
const VramTrimmer g_trim_clean_ranges(Pool::kCompute, 40, TrimCleanCsRanges);

}  // namespace

}  // namespace gpu::render

namespace gpu::render::cs {

const guest::SessionReset g_session_reset([] {
  host_memory::SetWriteFaultHandler(nullptr);
  host_memory::SetHostWriteHook(nullptr);
  if (g_cs.own)
    munmap(g_cs.own, kOwnBlocks * sizeof(OwnBlock));
  guest::ResetResource(g_cs);
  guest::ResetResource(g_cs_stats);
  guest::ResetResource(g_pending_cs);
});

}  // namespace gpu::render::cs
