/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#include "gpu/render/memory/placement.h"

#include <cstdio>

#include "base/logging.h"
#include "gpu/render/frame.h"
#include "options/options.h"

namespace gpu::render {
namespace {

DELTA_OPTION(const char*,
             kMemoryModel,
             "DELTA_GPU_MEMORY_MODEL",
             nullptr,
             "Override the host memory model (unified, rebar, discrete). "
             "Use it to exercise the discrete-GPU paths on unified hardware");
DELTA_OPTION(u32,
             kVramBudgetMb,
             "DELTA_GPU_VRAM_BUDGET_MB",
             0,
             "The most VRAM the renderer's own resources may hold; past it "
             "buffers and images go to system memory. 0 for no cap");
DELTA_OPTION(u32,
             kVramHeadroomMb,
             "DELTA_GPU_VRAM_HEADROOM_MB",
             5120,
             "VRAM left free for the driver and other processes; past it "
             "buffers and images go to system memory");

constexpr double kMiB = 1024.0 * 1024.0;

}  // namespace

const char* PoolName(Pool pool) {
  switch (pool) {
    case Pool::kOther:
      return "other";
    case Pool::kTextures:
      return "tex";
    case Pool::kRenderTargets:
      return "rt";
    case Pool::kCompute:
      return "cs";
    case Pool::kComputeScratch:
      return "scratch";
    case Pool::kMirror:
      return "mirror";
    case Pool::kStreaming:
      return "rings";
    case Pool::kBufferCache:
      return "bufcache";
    case Pool::kGuestDirect:
      return "direct";
    case Pool::kCount:
      break;
  }
  return "?";
}

rhi::Buffer* CreateBuffer(Pool pool, rhi::BufferDesc desc) {
  desc.pool = static_cast<u8>(pool);
  return Device().CreateBuffer(desc);
}

rhi::Texture* CreateTexture(Pool pool, rhi::TextureDesc desc) {
  desc.pool = static_cast<u8>(pool);
  return Device().CreateTexture(desc);
}

rhi::MemoryLimits MemoryLimitsFor(const rhi::Caps& caps,
                                  u64 budget_mb,
                                  u64 headroom_mb) {
  rhi::MemoryLimits limits;
  limits.vram_cap = budget_mb << 20;
  limits.vram_headroom = headroom_mb << 20;
  // CPU-writable VRAM serves the rings; a sixteenth of the heap keeps them
  // from pushing the title's own resources out of VRAM.
  limits.rebar_cap = caps.vram_bytes / 16;
  return limits;
}

void ApplyMemoryLimits() {
  rhi::Device& device = Device();
  const rhi::MemoryLimits limits =
      MemoryLimitsFor(device.caps(), kVramBudgetMb, kVramHeadroomMb);
  device.SetMemoryLimits(limits);
  MemoryModel();
  BASE_LOGI("gpumem",
            "VRAM limits: cap {} MiB (0: none), headroom {} MiB, "
            "CPU-writable {} MiB",
            limits.vram_cap >> 20, limits.vram_headroom >> 20,
            limits.rebar_cap >> 20);
}

void ReportPoolMemory(u64 frame) {
  const rhi::Device& device = Device();
  char line[512];
  int at = 0;
  u64 vram = 0, system = 0;
  for (u32 i = 0; i < static_cast<u32>(Pool::kCount); i++) {
    const rhi::MemoryUsage usage = device.PoolUsage(i);
    vram += usage.vram;
    system += usage.system;
    if ((usage.vram || usage.system) && at < int(sizeof(line)))
      at += std::snprintf(line + at, sizeof(line) - at, " %s %.0f/%.0f",
                          PoolName(static_cast<Pool>(i)), usage.vram / kMiB,
                          usage.system / kMiB);
  }
  line[at < int(sizeof(line)) ? at : sizeof(line) - 1] = 0;
  u64 used = 0, budget = 0;
  device.QueryMemoryBudget(&used, &budget);
  BASE_LOGI("memstat",
            "f{} pools vram/system MB:{} | total {:.0f}/{:.0f} | driver "
            "{:.0f} of {:.0f}",
            frame, line, vram / kMiB, system / kMiB, used / kMiB,
            budget / kMiB);
}

HostMemoryModel ClassifyHostMemory(const rhi::Caps& caps) {
  if (caps.unified_memory)
    return HostMemoryModel::kUnified;
  return caps.rebar ? HostMemoryModel::kDiscreteRebar
                    : HostMemoryModel::kDiscrete;
}

bool ParseHostMemoryModel(std::string_view text, HostMemoryModel& model) {
  if (text == "unified")
    model = HostMemoryModel::kUnified;
  else if (text == "rebar")
    model = HostMemoryModel::kDiscreteRebar;
  else if (text == "discrete")
    model = HostMemoryModel::kDiscrete;
  else
    return false;
  return true;
}

const char* HostMemoryModelName(HostMemoryModel model) {
  switch (model) {
    case HostMemoryModel::kUnified:
      return "unified";
    case HostMemoryModel::kDiscreteRebar:
      return "discrete with resizable BAR";
    case HostMemoryModel::kDiscrete:
      return "discrete";
  }
  return "?";
}

HostMemoryModel MemoryModel() {
  static const HostMemoryModel model = [] {
    const HostMemoryModel detected = ClassifyHostMemory(Device().caps());
    HostMemoryModel chosen = detected;
    const char* forced = kMemoryModel;
    if (forced && *forced && !ParseHostMemoryModel(forced, chosen))
      BASE_LOGW("gpumem",
                "DELTA_GPU_MEMORY_MODEL={} is not unified, rebar "
                "or discrete; ignored",
                forced);
    u64 used = 0, budget = 0;
    Device().QueryMemoryBudget(&used, &budget);
    BASE_LOGI("gpumem", "host memory: {}{}{}, VRAM {} of {} MiB in use",
              HostMemoryModelName(chosen),
              chosen != detected ? ", detected " : "",
              chosen != detected ? HostMemoryModelName(detected) : "",
              used >> 20, budget >> 20);
    return chosen;
  }();
  return model;
}

bool SplitsMemory() {
  return MemoryModel() != HostMemoryModel::kUnified;
}

rhi::MemoryKind PlaceFor(HostMemoryModel model, Traffic traffic) {
  const bool unified = model == HostMemoryModel::kUnified;
  switch (traffic) {
    case Traffic::kGpuWorkingSet:
      // Unified: one cached buffer the CPU reads in place. Discrete: VRAM,
      // and the CPU reads a copy, because CPU reads across PCIe are ~100x
      // slower than reads from a host-cached copy.
      return unified ? rhi::MemoryKind::kReadback : rhi::MemoryKind::kDevice;
    case Traffic::kGpuAtomics:
      // Atomics in system RAM would each make a PCIe round trip.
      return unified ? rhi::MemoryKind::kReadback
                     : rhi::MemoryKind::kUploadDevice;
    case Traffic::kCpuWrite:
      // The backend puts it in VRAM through the BAR while its cap allows.
      return rhi::MemoryKind::kUploadDevice;
    case Traffic::kCpuRead:
      return rhi::MemoryKind::kReadback;
  }
  return rhi::MemoryKind::kDevice;
}

rhi::MemoryKind Place(Traffic traffic) {
  return PlaceFor(MemoryModel(), traffic);
}

u64 DefaultPoolBytes(HostMemoryModel model, Pool pool) {
  // VRAM on a discrete GPU is smaller than system RAM, so caches start smaller.
  const bool unified = model == HostMemoryModel::kUnified;
  switch (pool) {
    case Pool::kTextures:
      return (unified ? 4096ull : 1024ull) << 20;
    case Pool::kComputeScratch:
      return (unified ? 2048ull : 512ull) << 20;
    default:
      return 0;
  }
}

u64 DefaultPoolBytes(Pool pool) {
  return DefaultPoolBytes(MemoryModel(), pool);
}

}  // namespace gpu::render
