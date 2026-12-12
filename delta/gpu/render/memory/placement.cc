/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#include "gpu/render/memory/placement.h"

#include <cstdio>

#include "base/algorithm.h"
#include "base/atomic.h"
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
             0,
             "VRAM left free for the driver and other processes; past it "
             "buffers and images go to system memory. 0 for an eighth of "
             "VRAM, 1 to 5 GiB");

DELTA_OPTION(u32,
             kVramDeviceCapMb,
             "DELTA_GPU_VRAM_DEVICE_CAP_MB",
             0,
             "The most VRAM all processes on the GPU may hold together, as "
             "nvidia-smi counts it; the budget shrinks by what other "
             "processes hold. 0 for no cap");
DELTA_OPTION(u32,
             kSpillCapMb,
             "DELTA_GPU_SPILL_CAP_MB",
             8192,
             "The most system RAM resources meant for VRAM may hold; past it "
             "the ones idle a few frames are released. 0 for no cap");

constexpr double kMiB = 1024.0 * 1024.0;

struct Trimmer {
  Pool pool = Pool::kOther;
  u32 cost = 0;
  TrimFn trim = nullptr;
};

// Filled by other units' static initialisers, so it is a function-local
// static of fixed size.
struct TrimmerList {
  Trimmer list[16];
  u32 count = 0;
};
TrimmerList& Trimmers() {
  static TrimmerList trimmers;
  return trimmers;
}

// Trimmed memory is freed once the frames using it retire. A trim counts as
// pending for this many TrimToBudget calls, so the next frames do not trim the
// same bytes again.
constexpr u32 kTrimWindow = 4;
u64 g_trimmed[kTrimWindow];
u32 g_trim_tick = 0;
// VRAM allocations placed in system RAM since the last trim.
base::Atomic<u64> g_spilled{0};
// TrimToBudget calls left to skip after a trim released nothing.
u32 g_trim_backoff = 0;
// What may move back into VRAM this frame: the room below the budget, and
// what is left of the per-frame allowance.
base::Atomic<u64> g_promote_room{0};
base::Atomic<i64> g_promote_left{0};
// Bytes moved back since the last TrimToBudget, for the log.
base::Atomic<u64> g_promoted{0};
// Frames left without promotion after a spill: VRAM had no room then.
u32 g_promote_quiet = 0;
// How often the caches drop idle copies left in system RAM.
constexpr u32 kPromoteScanFrames = 60;

bool WantsVram(const rhi::BufferDesc& desc) {
  return desc.memory == rhi::MemoryKind::kDevice && !desc.host_pointer &&
         !desc.sparse;
}

void NoteSpill(Pool pool, bool in_vram, u64 bytes, const char* name) {
  if (in_vram || !Device().caps().memory_accounting ||
      MemoryModel() == HostMemoryModel::kUnified)
    return;
  g_spilled.fetch_add(bytes);
  static base::Atomic<u32> logged{0};
  if (logged.fetch_add(1) < 8)
    BASE_LOGI("gpumem",
              "{} ({} KiB, {}) placed in system RAM: VRAM budget "
              "spent",
              name ? name : "resource", bytes >> 10, PoolName(pool));
}

}  // namespace

VramTrimmer::VramTrimmer(Pool pool, u32 cost, TrimFn trim) {
  TrimmerList& trimmers = Trimmers();
  if (trimmers.count == sizeof(trimmers.list) / sizeof(trimmers.list[0]))
    return;
  u32 at = trimmers.count++;
  for (; at > 0 && trimmers.list[at - 1].cost > cost; at--)
    trimmers.list[at] = trimmers.list[at - 1];
  trimmers.list[at] = {pool, cost, trim};
}

u64 TrimBytes(const rhi::MemoryLimits& limits,
              u64 driver_used,
              u64 driver_budget,
              u64 held) {
  const auto over = [](u64 used, u64 allowed) -> u64 {
    if (used <= allowed - allowed / 16)
      return 0;
    const u64 target = allowed - allowed / 8;
    return used - target;
  };
  u64 need = 0;
  if (driver_budget) {
    const u64 allowed = driver_budget > limits.vram_headroom
                            ? driver_budget - limits.vram_headroom
                            : 0;
    need = over(driver_used, allowed);
  }
  if (limits.vram_cap)
    need = base::Max(need, over(held, limits.vram_cap));
  return need;
}

namespace {

// What the limits allow in VRAM: the driver's budget less the headroom, and
// the cap; ~0 when neither applies.
u64 Allowed(const rhi::MemoryLimits& limits, u64 driver_budget) {
  u64 allowed = ~0ull;
  if (driver_budget)
    allowed = driver_budget > limits.vram_headroom
                  ? driver_budget - limits.vram_headroom
                  : 0;
  if (limits.vram_cap)
    allowed = base::Min(allowed, limits.vram_cap);
  return allowed;
}

// What a soft trim may release in one frame: a sixty-fourth of the budget,
// 32 to 256 MiB.
u64 SoftStep(u64 allowed) {
  return base::Min<u64>(
      base::Max<u64>(allowed == ~0ull ? 0 : allowed / 64, 32ull << 20),
      256ull << 20);
}

}  // namespace

TrimRequest PlanTrim(const rhi::MemoryLimits& limits,
                     u64 driver_used,
                     u64 driver_budget,
                     u64 held,
                     u64 spilled,
                     u64 pending) {
  bool past = false;
  if (driver_budget)
    past = driver_used > Allowed({.vram_headroom = limits.vram_headroom},
                                 driver_budget);
  if (limits.vram_cap)
    past = past || held > limits.vram_cap;
  const u64 want =
      base::Max(TrimBytes(limits, driver_used, driver_budget, held), spilled);
  if (want <= pending)
    return {};
  TrimRequest request;
  request.hard = past || spilled;
  request.bytes = want - pending;
  request.min_idle_frames = request.hard ? kHardIdleFrames : kSoftIdleFrames;
  if (!request.hard)
    request.bytes =
        base::Min(request.bytes, SoftStep(Allowed(limits, driver_budget)));
  return request;
}

u64 SwapBytes(const rhi::MemoryLimits& limits,
              u64 driver_used,
              u64 driver_budget,
              u64 held,
              u64 spilled_held) {
  const auto above = [](u64 used, u64 allowed) -> u64 {
    const u64 limit = allowed - allowed / 16 * 3;
    return used > limit ? used - limit : 0;
  };
  u64 over = 0;
  if (driver_budget)
    over = above(driver_used,
                 Allowed({.vram_headroom = limits.vram_headroom},
                         driver_budget));
  if (limits.vram_cap)
    over = base::Max(over, above(held, limits.vram_cap));
  if (!over)
    return 0;
  return base::Min(base::Min(over, spilled_held),
                   SoftStep(Allowed(limits, driver_budget)));
}

u64 PromotionRoom(const rhi::MemoryLimits& limits,
                  u64 driver_used,
                  u64 driver_budget,
                  u64 held) {
  // Up to 13/16 of the allowance, well below where trims start (15/16), so
  // what moves back does not push the next frame into a trim.
  const auto below = [](u64 used, u64 allowed) -> u64 {
    const u64 limit = allowed - allowed / 16 * 3;
    return used < limit ? limit - used : 0;
  };
  u64 room = ~0ull;
  if (driver_budget) {
    const u64 allowed = driver_budget > limits.vram_headroom
                            ? driver_budget - limits.vram_headroom
                            : 0;
    room = below(driver_used, allowed);
  }
  if (limits.vram_cap)
    room = base::Min(room, below(held, limits.vram_cap));
  return room;
}

bool TakePromotion(u64 bytes) {
  if (g_promote_room.load() < bytes || g_promote_left.load() <= 0)
    return false;
  g_promote_room.fetch_sub(bytes);
  g_promote_left.fetch_sub(static_cast<i64>(bytes));
  g_promoted.fetch_add(bytes);
  return true;
}

namespace {

// The driver enforces no budget on system RAM, so spilled resources can grow
// until the host runs out. Past the cap the idle ones go.
void TrimSpilledToCap(rhi::Device& device) {
  static u64 trimmed[kTrimWindow];
  static u32 tick = 0;
  const u32 slot = tick++ % kTrimWindow;
  trimmed[slot] = 0;
  u64 held = 0;
  for (u32 i = 0; i < static_cast<u32>(Pool::kCount); i++)
    held += device.SpilledHeld(i);
  for (u64 bytes : trimmed)
    held -= base::Min(held, bytes);
  const u64 cap = u64(kSpillCapMb) << 20;
  if (!cap || held <= cap)
    return;
  TrimRequest request;
  request.min_idle_frames = 3;
  request.hard = true;
  request.spilled = true;
  const u64 need = held - cap;
  const TrimmerList& trimmers = Trimmers();
  u64 released = 0;
  for (u32 i = 0; i < trimmers.count && released < need; i++) {
    request.bytes = need - released;
    released += trimmers.list[i].trim(request);
  }
  trimmed[slot] = released;
  static u32 logged = 0;
  if (logged++ < 32 || logged % 256 == 0)
    BASE_LOGI("gpumem",
              "{:.0f} MiB in system RAM past the {} MiB cap: released "
              "{:.0f} MiB idle 3+ frames",
              need / kMiB, u32(kSpillCapMb), released / kMiB);
}

}  // namespace

void TrimToBudget() {
  rhi::Device& device = Device();
  g_promote_room.store(0);
  g_promote_left.store(0);
  if (!device.caps().memory_accounting)
    return;
  TrimSpilledToCap(device);
  const u32 slot = g_trim_tick++ % kTrimWindow;
  g_trimmed[slot] = 0;
  u64 pending = 0;
  for (u64 bytes : g_trimmed)
    pending += bytes;
  const u64 promoted = g_promoted.exchange(0);
  static u32 promote_logged = 0;
  if (promoted && (promote_logged++ < 32 || promote_logged % 256 == 0))
    BASE_LOGI("gpumem", "moved {:.0f} MiB back to VRAM last frame",
              promoted / kMiB);
  if (g_promote_quiet)
    g_promote_quiet--;
  if (g_trim_backoff && !g_spilled.load()) {
    g_trim_backoff--;
    return;
  }
  g_trim_backoff = 0;
  const rhi::MemoryLimits& limits = device.memory_limits();
  u64 used = 0, budget = 0;
  // Emulating a split, the driver's figures are for the whole shared heap.
  if (!limits.emulate_split)
    device.QueryMemoryBudget(&used, &budget);
  const u64 held = device.VramHeld();
  const u64 spilled = g_spilled.exchange(0);
  if (spilled)
    g_promote_quiet = kTrimBackoffFrames;
  TrimRequest request =
      PlanTrim(limits, used, budget, held, spilled, pending);
  // Past the whole budget with nothing idle for the usual frames: at a few
  // frames a minute the next allocation would push the GPU over, so what has
  // been idle two frames goes.
  static bool starved = false;
  if (request.hard && starved && budget && used > budget)
    request.min_idle_frames = 2;
  bool swap = false;
  if (!request.bytes) {
    if (!SplitsMemory() || g_promote_quiet || pending)
      return;
    u64 spilled_held = 0;
    // Pools whose spilled resources move back on their next use.
    for (Pool pool : {Pool::kTextures, Pool::kComputeScratch})
      spilled_held += device.SpilledHeld(static_cast<u32>(pool));
    // Between 13/16 and 15/16 nothing moves back; with data spilled, what
    // has been idle a long while makes room for it.
    request.bytes = SwapBytes(limits, used, budget, held, spilled_held);
    request.min_idle_frames = kSoftIdleFrames;
    swap = request.bytes != 0;
  }
  if (!request.bytes) {
    const u64 room = PromotionRoom(limits, used, budget, held);
    if (!room)
      return;
    g_promote_room.store(room);
    g_promote_left.store(static_cast<i64>(kPromoteBytesPerFrame));
    // Spilled copies nothing has used for a while go, so their next use
    // builds them in VRAM.
    if (g_trim_tick % kPromoteScanFrames == 0) {
      TrimRequest scan;
      scan.bytes = kPromoteBytesPerFrame * 4;
      scan.min_idle_frames = kSoftIdleFrames;
      scan.spilled = true;
      const TrimmerList& trimmers = Trimmers();
      u64 dropped = 0;
      for (u32 i = 0; i < trimmers.count && dropped < scan.bytes; i++) {
        TrimRequest left = scan;
        left.bytes = scan.bytes - dropped;
        dropped += trimmers.list[i].trim(left);
      }
      if (dropped && (promote_logged++ < 32 || promote_logged % 256 == 0))
        BASE_LOGI("gpumem",
                  "dropped {:.0f} MiB of idle copies in system RAM to "
                  "rebuild in VRAM",
                  dropped / kMiB);
    }
    return;
  }
  const u64 need = request.bytes;
  const TrimmerList& trimmers = Trimmers();
  char line[256];
  int at = 0;
  u64 released = 0;
  for (u32 i = 0; i < trimmers.count && released < need; i++) {
    request.bytes = need - released;
    const u64 bytes = trimmers.list[i].trim(request);
    released += bytes;
    if (bytes && at < int(sizeof(line)))
      at += std::snprintf(line + at, sizeof(line) - at, " %s %.0f",
                          PoolName(trimmers.list[i].pool), bytes / kMiB);
  }
  line[at < int(sizeof(line)) ? at : sizeof(line) - 1] = 0;
  g_trimmed[slot] = released;
  starved = request.hard && !released;
  if (!released)
    g_trim_backoff = kTrimBackoffFrames;
  static u32 logged = 0;
  if (logged++ < 32 || logged % 256 == 0)
    BASE_LOGI("gpumem",
              "{} trim, {:.0f} MiB spilled: asked {:.0f} MiB idle {}+ "
              "frames, released {:.0f} MiB:{}",
              request.hard ? "hard"
              : swap       ? "swap"
                           : "soft",
              spilled / kMiB, need / kMiB,
              request.min_idle_frames, released / kMiB, line);
}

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
  rhi::Buffer* buffer = Device().CreateBuffer(desc);
  if (buffer && WantsVram(desc))
    NoteSpill(pool, buffer->in_vram(), desc.size, desc.name);
  return buffer;
}

rhi::Texture* CreateTexture(Pool pool, rhi::TextureDesc desc) {
  desc.pool = static_cast<u8>(pool);
  const u64 before = Device().PoolUsage(desc.pool).system;
  rhi::Texture* texture = Device().CreateTexture(desc);
  if (texture)
    NoteSpill(pool, texture->in_vram(),
              Device().PoolUsage(desc.pool).system - before, desc.name);
  return texture;
}

rhi::MemoryLimits MemoryLimitsFor(const rhi::Caps& caps,
                                  u64 budget_mb,
                                  u64 headroom_mb) {
  rhi::MemoryLimits limits;
  limits.vram_cap = budget_mb << 20;
  // An eighth of VRAM, at least 1 GiB for the driver and compositor, at most
  // 5 GiB so large cards keep most of their memory.
  limits.vram_headroom =
      headroom_mb ? headroom_mb << 20
                  : base::Min<u64>(base::Max<u64>(caps.vram_bytes / 8,
                                                  1ull << 30),
                                   5ull << 30);
  // CPU-writable VRAM serves the rings; a sixteenth of the heap keeps them
  // from pushing the title's own resources out of VRAM.
  limits.rebar_cap = caps.vram_bytes / 16;
  return limits;
}

void ApplyMemoryLimits() {
  rhi::Device& device = Device();
  rhi::MemoryLimits limits =
      MemoryLimitsFor(device.caps(), kVramBudgetMb, kVramHeadroomMb);
  limits.emulate_split = device.caps().unified_memory && SplitsMemory();
  limits.device_cap = u64(u32(kVramDeviceCapMb)) << 20;
  device.SetMemoryLimits(limits);
  BASE_LOGI("gpumem",
            "VRAM limits: cap {} MiB (0: none), device cap {} MiB, headroom "
            "{} MiB, CPU-writable {} MiB{}",
            limits.vram_cap >> 20, limits.device_cap >> 20,
            limits.vram_headroom >> 20,
            limits.rebar_cap >> 20,
            limits.emulate_split ? ", split emulated on unified memory" : "");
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
    case Traffic::kGpuOnly:
      return rhi::MemoryKind::kDevice;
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
