/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

#include <string_view>
#include "base/arch.h"
#include "gpu/rhi/types.h"

namespace gpu::render {

// The consoles have one memory pool that the CPU and GPU share. A host has
// either one pool too (an APU, GB10, a phone) or two pools joined by PCIe:
// system RAM for the CPU and VRAM for a discrete GPU. This unit decides on
// which side of that bus each kind of GPU data lives, so one policy emulates
// the console's single pool instead of a guess in each cache.
enum class HostMemoryModel : u8 {
  // One pool: the CPU maps GPU buffers cached, so a GPU working set needs no
  // second copy for the CPU to read.
  kUnified,
  // A discrete GPU whose whole VRAM the CPU can write through a resizable
  // BAR. CPU writes reach VRAM directly; CPU reads of VRAM stay very slow.
  kDiscreteRebar,
  // A discrete GPU behind a small BAR. CPU-written data stays in system RAM
  // or gets to VRAM through a copy.
  kDiscrete,
};

// Who reads and writes a buffer. Placement depends on this, not on the cache
// that owns the buffer.
enum class Traffic : u8 {
  // Only copies and shaders touch it, never the CPU (mirror shadows, tables).
  kGpuOnly,
  // The GPU reads and writes it. The CPU reads it only when the guest needs
  // the bytes back (compute output, scratch, tiled mirrors).
  kGpuWorkingSet,
  // GPU atomics that the CPU also initialises and reads (GDS).
  kGpuAtomics,
  // The CPU writes it once per use and the GPU reads it (rings, tables). The
  // CPU must write it front to back in full cache lines and never read it.
  kCpuWrite,
  // The GPU writes it and the CPU reads it (readback, captures).
  kCpuRead,
};

// What a resource is for. Every buffer and texture the renderer creates is
// counted against one pool, so the VRAM budget can be read per pool.
enum class Pool : u8 {
  kOther,
  // Sampled guest textures and their staging.
  kTextures,
  // Color and depth targets and the frame's output images.
  kRenderTargets,
  // Compute buffers holding guest memory a dispatch reads or writes.
  kCompute,
  // Compute scratch for detiling and image bridges.
  kComputeScratch,
  // GPU-owned mirror blocks of guest memory, their shadows and imports.
  kMirror,
  // Per-frame rings: constants, vertices, indices, draw arguments.
  kStreaming,
  // Cached copies of guest buffers.
  kBufferCache,
  // Guest-direct tables and slabs.
  kGuestDirect,
  kCount,
};
static_assert(static_cast<u32>(Pool::kCount) <= rhi::kMemoryPools);

const char* PoolName(Pool pool);

// Create a resource counted against `pool`. Renderer code allocates through
// these, never through the device directly.
rhi::Buffer* CreateBuffer(Pool pool, rhi::BufferDesc desc);
rhi::Texture* CreateTexture(Pool pool, rhi::TextureDesc desc);

// The VRAM budget: DELTA_GPU_VRAM_BUDGET_MB caps the renderer's own VRAM,
// DELTA_GPU_VRAM_HEADROOM_MB keeps room below the driver's budget (0 for an
// eighth of VRAM, 1 to 5 GiB), and CPU-writable VRAM gets a sixteenth of the
// heap.
rhi::MemoryLimits MemoryLimitsFor(const rhi::Caps& caps,
                                  u64 budget_mb,
                                  u64 headroom_mb);
// Hands the limits to the device. Call once, right after it is created.
void ApplyMemoryLimits();

// Bytes to release so the device holds at most 7/8 of what the limits allow,
// or 0 while it holds at most 15/16 of it. `driver_used` and `driver_budget`
// come from the driver (0 when it reports none); `held` is the device's own
// VRAM.
u64 TrimBytes(const rhi::MemoryLimits& limits,
              u64 driver_used,
              u64 driver_budget,
              u64 held);

// What the budget asks the caches to release this frame. Eviction must not
// hitch: an evicted resource that comes back is rebuilt within one frame, and
// destroying many at once costs driver time. So under soft pressure (nearing
// the budget) caches release only what has been idle a while, a bounded
// amount per frame; under hard pressure (past the budget, or an allocation
// spilled to system RAM) whatever the last eight frames did not use, so
// resources a title skips for a frame or two are not rebuilt.
struct TrimRequest {
  u64 bytes = 0;
  // Release only what no frame used in the last `min_idle_frames` frames.
  u32 min_idle_frames = 0;
  bool hard = false;
  // Release only resources the budget placed in system RAM, so that their
  // next use builds them in VRAM; otherwise only resources in VRAM.
  bool spilled = false;
};

constexpr u32 kSoftIdleFrames = 60;
constexpr u32 kHardIdleFrames = 8;

// The request for this frame. `spilled` is what VRAM allocations placed in
// system RAM since the last trim; `pending` what earlier trims released that
// is not freed yet.
TrimRequest PlanTrim(const rhi::MemoryLimits& limits,
                     u64 driver_used,
                     u64 driver_budget,
                     u64 held,
                     u64 spilled,
                     u64 pending);

// A cache that guest memory can rebuild. The budget asks it to release up to
// `request.bytes` of what has been idle `request.min_idle_frames`; it returns
// how many it released, freed now or once the frames still using them retire.
using TrimFn = u64 (*)(const TrimRequest& request);
// Registers a cache, typically as a namespace-scope object. Caches are asked
// in ascending `cost`: the cheapest to rebuild give memory back first.
struct VramTrimmer {
  VramTrimmer(Pool pool, u32 cost, TrimFn trim);
};

// Once per frame, before retired resources are released: trims caches while
// VRAM use is above the budget, or after an allocation spilled to system RAM.
// A trim that releases nothing waits kTrimBackoffFrames before the next, unless
// an allocation spills: what is over the budget then is memory no cache can
// give back, such as the rings, and scanning every frame would cost CPU time.
//
// With VRAM below 13/16 of the budget, spilled resources move back: a cache
// that meets one in system RAM asks TakePromotion, and on a yes rebuilds it,
// which now places it in VRAM. Each frame moves at most kPromoteBytesPerFrame,
// so the rebuilds do not hitch; none move for kTrimBackoffFrames after a spill.
void TrimToBudget();
constexpr u32 kTrimBackoffFrames = 60;
constexpr u64 kPromoteBytesPerFrame = 16ull << 20;

// What to release so spilled resources can move back: the bytes above 13/16
// of the budget, at most `spilled_held` and one soft step a frame. 0 below.
u64 SwapBytes(const rhi::MemoryLimits& limits,
              u64 driver_used,
              u64 driver_budget,
              u64 held,
              u64 spilled_held);

// Room to move spilled resources back into VRAM, below 13/16 of the budget.
// ~0 when neither the driver nor a cap limits VRAM.
u64 PromotionRoom(const rhi::MemoryLimits& limits,
                  u64 driver_used,
                  u64 driver_budget,
                  u64 held);
// Whether a spilled resource of `bytes` may be rebuilt in VRAM this frame;
// a yes counts it against this frame's room and allowance.
bool TakePromotion(u64 bytes);

// One log line of VRAM and system memory per pool.
void ReportPoolMemory(u64 frame);

HostMemoryModel ClassifyHostMemory(const rhi::Caps& caps);
bool ParseHostMemoryModel(std::string_view text, HostMemoryModel& model);
const char* HostMemoryModelName(HostMemoryModel model);

// The model of the current device, or the DELTA_GPU_MEMORY_MODEL override.
HostMemoryModel MemoryModel();

// True when GPU working sets live apart from the CPU's copy of guest memory,
// so the CPU sees GPU output only after a copy.
bool SplitsMemory();

rhi::MemoryKind PlaceFor(HostMemoryModel model, Traffic traffic);
rhi::MemoryKind Place(Traffic traffic);

// The default cap of a pool's own cache, or 0 when the pool has none.
u64 DefaultPoolBytes(HostMemoryModel model, Pool pool);
u64 DefaultPoolBytes(Pool pool);

}  // namespace gpu::render
