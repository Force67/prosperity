// Guest direct memory in CPU-writable VRAM (DELTA_GPU_GUEST_VRAM): a range
// that is the only mapping of its direct memory gets device memory mapped at
// its address, so the guest's CPU writes land in VRAM and the GPU reads them
// there, as on the console's unified memory. Buffers that import host
// pointers inside the range bind that memory (see rhi::BufferDesc::place_at).
//
// Off by default: CPU reads of the range cross PCIe uncached, and the command
// processor and shader translation read guest memory with the CPU.
#include "gpu/render/memory/guest_vram.h"

#include <sys/mman.h>
#include <unistd.h>

#include "base/containers/map.h"
#include "base/containers/vector.h"
#include "base/logging.h"
#include "base/threading/lock_guard.h"
#include "base/threading/mutex.h"
#include "gpu/render/frame.h"
#include "gpu/render/memory/placement.h"
#include "gpu/render/renderer.h"
#include "guest/session.h"
#include "options/options.h"

namespace gpu::render {
namespace {
// 0: off. 1: write-combined garlic memory, which the guest keeps for the GPU.
// 2: any direct memory.
DELTA_OPTION(u32, kGuestVram, "DELTA_GPU_GUEST_VRAM", 0);
DELTA_OPTION(u64, kGuestVramMb, "DELTA_GPU_GUEST_VRAM_MB", 2048);

constexpr int kWcGarlic = 3;
// Smaller ranges are not worth a device allocation each.
constexpr u64 kMinBytes = 1ull << 20;

struct Placed {
  u64 end;
  rhi::Buffer* buffer;
};
struct GuestVramState {
  base::Mutex lock;
  base::Map<u64, Placed> placed;
  // Owners whose address was lost, for the render thread to destroy.
  base::Vector<rhi::Buffer*> lost;
  u64 bytes = 0;
};
GuestVramState g_vram;
// Set while this thread reports its own placement as a remap.
thread_local bool t_placing = false;

// Takes the placed ranges overlapping [base, end) out of the map. Lock held.
base::Vector<rhi::Buffer*> TakeOverlapping(u64 base, u64 end) {
  base::Vector<rhi::Buffer*> taken;
  auto it = g_vram.placed.upper_bound(base);
  if (it != g_vram.placed.begin())
    --it;
  while (it != g_vram.placed.end() && it->first < end) {
    if (it->second.end <= base) {
      ++it;
      continue;
    }
    taken.push_back(it->second.buffer);
    g_vram.bytes -= it->second.end - it->first;
    it = g_vram.placed.erase(it);
  }
  return taken;
}
}  // namespace

bool GuestVramEnabled() {
  return kGuestVram != 0;
}

void PlaceGuestDirectMemory(u64 base, u64 bytes, u64, int memory_type) {
  if (!kGuestVram || (kGuestVram == 1 && memory_type != kWcGarlic) ||
      bytes < kMinBytes || !HasDevice())
    return;
  rhi::Device& device = Device();
  const u64 align = device.caps().placed_alignment;
  if (!device.caps().placed_buffer || !align || ((base | bytes) & (align - 1)))
    return;
  {
    base::LockGuard lock(g_vram.lock);
    if (g_vram.bytes + bytes > (kGuestVramMb << 20))
      return;
    g_vram.bytes += bytes;
  }
  rhi::BufferDesc desc;
  desc.size = bytes;
  desc.usage = rhi::kBufferStorage | rhi::kBufferAddress | rhi::kBufferCopySrc |
               rhi::kBufferCopyDst;
  desc.memory = rhi::MemoryKind::kUploadDevice;
  desc.place_at = reinterpret_cast<void*>(base);
  desc.name = "guest VRAM";
  desc.pool = static_cast<u8>(Pool::kGuestDirect);
  rhi::Buffer* buffer = device.CreateBuffer(desc);
  {
    base::LockGuard lock(g_vram.lock);
    if (!buffer) {
      g_vram.bytes -= bytes;
      return;
    }
    g_vram.placed[base] = Placed{base + bytes, buffer};
  }
  BASE_LOGI("gpu", "guest memory {:#x}+{:#x} placed in {}", base, bytes,
            buffer->in_vram() ? "VRAM" : "system memory");
  // The host mapping changed under the renderer's view of guest memory.
  t_placing = true;
  NoteGuestRemap(base, bytes);
  t_placing = false;
}

void NoteGuestVramRemap(u64 base, u64 bytes) {
  if (!kGuestVram || !bytes || t_placing)
    return;
  base::LockGuard lock(g_vram.lock);
  if (g_vram.placed.empty())
    return;
  for (rhi::Buffer* buffer : TakeOverlapping(base, base + bytes)) {
    Device().PlacedAddressLost(buffer);
    g_vram.lost.push_back(buffer);
  }
}

void GuestDirectMemoryShared(u64 base, u64 bytes, int backing_fd, u64 phys) {
  if (!kGuestVram)
    return;
  base::Vector<rhi::Buffer*> taken;
  {
    base::LockGuard lock(g_vram.lock);
    if (g_vram.placed.empty())
      return;
    taken = TakeOverlapping(base, base + bytes);
  }
  for (rhi::Buffer* buffer : taken) {
    u8* const at = buffer->mapped();
    const u64 size = buffer->desc().size;
    const u64 at_phys = phys + (reinterpret_cast<u64>(at) - base);
    // The other mapping reads the backing: write the bytes back to it and map
    // it here again. The guest syncs its own GPU work on the memory.
    bool restored = false;
    if (backing_fd >= 0 &&
        pwrite(backing_fd, at, size, static_cast<off_t>(at_phys)) ==
            static_cast<ssize_t>(size))
      restored = mmap(at, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                      backing_fd, static_cast<off_t>(at_phys)) != MAP_FAILED;
    if (!restored)
      BASE_LOGI("gpu", "guest memory at {:p} lost its contents on sharing",
                static_cast<void*>(at));
    Device().PlacedAddressLost(buffer);
    {
      base::LockGuard lock(g_vram.lock);
      g_vram.lost.push_back(buffer);
    }
    NoteGuestRemap(reinterpret_cast<u64>(at), size);
  }
}

void ReleaseLostGuestVram() {
  base::Vector<rhi::Buffer*> lost;
  {
    base::LockGuard lock(g_vram.lock);
    if (g_vram.lost.empty())
      return;
    lost.swap(g_vram.lost);
  }
  for (rhi::Buffer* buffer : lost)
    Device().Destroy(buffer);
}

namespace {
// The device releases the buffers with itself.
const guest::SessionReset g_session_reset([] {
  base::LockGuard lock(g_vram.lock);
  g_vram.placed.clear();
  g_vram.lost.clear();
  g_vram.bytes = 0;
});
}  // namespace

}  // namespace gpu::render
