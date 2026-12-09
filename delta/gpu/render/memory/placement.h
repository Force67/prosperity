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
// DELTA_GPU_VRAM_HEADROOM_MB keeps room below the driver's budget, and
// CPU-writable VRAM gets a sixteenth of the heap.
rhi::MemoryLimits MemoryLimitsFor(const rhi::Caps& caps,
                                  u64 budget_mb,
                                  u64 headroom_mb);
// Hands the limits to the device. Call once, right after it is created.
void ApplyMemoryLimits();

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
