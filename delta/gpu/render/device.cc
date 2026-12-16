/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "base/atomic.h"
#include "io/path.h"
#include "gpu/render/device.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/render/memory/placement.h"

#include <sys/stat.h>

#include <cstdlib>
#include <cstring>
#include <new>
#include "base/threading/thread.h"

#include "base/logging.h"
#include "options/options.h"

#include "base/strings/xstring.h"
#include "gpu/render/backend.h"
#include "gpu/render/frame.h"
#include "gpu/render/debug/labels.h"
#include "gpu/render/renderer.h"
#include "gpu/render/renderer_state.h"
#include "gpu/render/debug/trace.h"
#include "gpu/render/memory/upload_ring.h"

namespace {
DELTA_OPTION(const char*, kBackend, "DELTA_GPU_BACKEND", "vulkan");
DELTA_OPTION(const char*, kVkGpu, "DELTA_VK_GPU", nullptr);
DELTA_OPTION(u32,
             kCheckpoints,
             "DELTA_GPU_CHECKPOINTS",
             0,
             "NVIDIA checkpoints for naming what a hung queue ran: 1 around "
             "every draw and dispatch, 2 only where command lists begin and "
             "end (serialises far less)");
DELTA_OPTION(bool, kShaderCacheOn, "DELTA_GPU_SHADER_CACHE", true);
DELTA_OPTION(const char*,
             kShaderCacheDirOpt,
             "DELTA_GPU_SHADER_CACHE_DIR",
             nullptr);
}  // namespace

namespace gpu::render {

namespace {

base::String PipelineCacheDir() {
  if (!kShaderCacheOn)
    return base::String();
  base::String d;
  if (kShaderCacheDirOpt && *kShaderCacheDirOpt)
    d = kShaderCacheDirOpt;
  else if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg)
    d = base::String(xdg) + "/ps4delta";
  else if (const char* home = std::getenv("HOME"); home && *home)
    d = base::String(home) + "/.cache/ps4delta";
  else
    return base::String();
  for (size_t i = 1; i <= d.size(); i++)
    if (i == d.size() || d[i] == '/')
      io::MakeDirectory(d.substr(0, i).c_str(), 0755);
  return d;
}

bool ParseBackend(const char* name, rhi::Backend& out) {
  for (rhi::Backend b : render::CompiledBackends())
    if (name && !std::strcmp(name, rhi::BackendName(b))) {
      out = b;
      return true;
    }
  return false;
}

}  // namespace

bool CreateDevice() {
  rhi::Backend backend = rhi::Backend::kVulkan;
  if (!ParseBackend(kBackend, backend))
    BASE_LOGI("gpu", "backend '{}' is not compiled in; using vulkan",
              kBackend ? kBackend : "");
  render::BackendOptions options;
  options.gpu_filter = kVkGpu;
  options.debug_labels = WantDebugUtils() || trace::WantValidation();
  options.validation = trace::WantValidation();
  options.sync_validation = trace::WantSyncValidation();
  options.checkpoints = kCheckpoints != 0;
  options.checkpoint_lists = kCheckpoints == 2;
  options.on_message = trace::OnDeviceMessage;
  const base::String cache_dir = PipelineCacheDir();
  options.cache_dir = cache_dir.empty() ? nullptr : cache_dir.c_str();
  auto owned = render::CreateBackendDevice(backend, options);
  rhi::Device* device = owned.Get_UseOnlyIfYouKnowWhatYouareDoing();
  owned.ResetUnchecked_UseOnlyIfYouKnowWhatYouareDoing();
  if (!device)
    return false;
  g_backend.device = device;
  BASE_LOGI("gpu", "backend: {} on {}", rhi::BackendName(device->backend()),
            device->caps().device_name);
  ApplyMemoryLimits();
  return CreateFrameSlots() && CreateUploadRings();
}

namespace {
// The shaders behind recent draw checkpoints, so a hang names them.
struct DrawMarker {
  u64 marker = 0, vs = 0, ps = 0, gs = 0, list = 0;
};
DrawMarker g_draw_markers[4096];
base::Atomic<u32> g_draw_marker_next{0};
}  // namespace

void DescribeCheckpoint(u64 marker) {
  if (marker >> 62 == 1) {
    const u64 list = (marker & ((1ull << 62) - 1)) >> 1;
    u32 n = 0;
    for (const DrawMarker& m : g_draw_markers) {
      if (m.list != list || !m.marker)
        continue;
      if (n++ < 48)
        BASE_LOGI("gpuvk", "    list {} {} {:#x} vs={:#x} gs={:#x} ps={:#x}",
                  (unsigned long long)list, m.vs ? "draw" : "dispatch",
                  (unsigned long long)m.marker, (unsigned long long)m.vs,
                  (unsigned long long)m.gs, (unsigned long long)m.ps);
    }
    BASE_LOGI("gpuvk", "    list {} recorded {} draws and dispatches",
              (unsigned long long)list, n);
    return;
  }
  for (const DrawMarker& m : g_draw_markers)
    if (m.marker == (marker & ~1ull))
      BASE_LOGI("gpuvk", "    = draw vs={:#x} gs={:#x} ps={:#x}",
                (unsigned long long)m.vs, (unsigned long long)m.gs,
                (unsigned long long)m.ps);
}

void DrawCheckpoint(rhi::CommandList* list,
                    u32 frame,
                    u32 draw,
                    bool after,
                    u64 vs,
                    u64 gs,
                    u64 ps) {
  if (!kCheckpoints)
    return;
  const u64 marker = ((u64(frame) + 1) << 32) | (u64(draw) << 1);
  if (!after) {
    DrawMarker& m = g_draw_markers[g_draw_marker_next.fetch_add(1) %
                                   (sizeof(g_draw_markers) /
                                    sizeof(g_draw_markers[0]))];
    m = {marker, vs, ps, gs, list->Serial()};
  }
  if (kCheckpoints == 1)
    list->Checkpoint(marker | u32(after));
}

void DispatchCheckpoint(rhi::CommandList* list, u64 cs_addr, bool after) {
  if (!kCheckpoints)
    return;
  if (kCheckpoints == 2) {
    if (!after) {
      DrawMarker& m = g_draw_markers[g_draw_marker_next.fetch_add(1) %
                                     (sizeof(g_draw_markers) /
                                      sizeof(g_draw_markers[0]))];
      m = {cs_addr, 0, cs_addr, 0, list->Serial()};
    }
    return;
  }
  list->Checkpoint((1ull << 63) | ((cs_addr << 1) & ~(1ull << 63)) |
                   u32(after));
}

}  // namespace gpu::render

namespace gpu::render {

bool Init(Renderer& renderer) {
  if (renderer.available())
    return true;
  if (g_backend.device) {
    if (!CreateFrameSlots() || !CreateUploadRings())
      return false;
    renderer.state = &g_backend;
    return true;
  }
  // The NVIDIA ICD fails silently on a FEX guest thread.
  bool ok = false;
  base::Thread init_thread("gpu-init", [&ok] { ok = CreateDevice(); }, true);
  init_thread.Join();
  if (!ok) {
    BASE_LOGI("gpu", "no usable graphics device; gpu disabled");
    return false;
  }
  std::atexit([] { g_backend.presenter.Stop(); });
  renderer.state = &g_backend;
  return true;
}

void StopPresentation(bool interrupt_present) {
  g_backend.presenter.Stop(interrupt_present);
}

void ResetSession(Renderer& renderer) {
  gcn::ResetShaderWork();
  auto* device = g_backend.device;
  if (device) {
    device->ReleaseSessionObjects();
    BASE_LOGI("gpu", "session stopped: {} GPU objects", device->LiveObjects());
  }
  g_backend.~BackendState();
  new (&g_backend) BackendState;
  delete device;
  renderer.state = nullptr;
}

}  // namespace gpu::render
