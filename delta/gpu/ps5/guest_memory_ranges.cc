#include "gpu/ps5/guest_memory_ranges.h"
#include "base/containers/vector.h"
#include "base/threading/lock_guard.h"
#include "base/threading/mutex.h"
#include "gpu/ps5/guest_address.h"

namespace gpu::ps5 {

base::Vector<render::GuestMemoryRange> GuestMemoryRanges(
    const base::Vector<u64>& addresses) {
  base::Vector<render::GuestRegion> pools;
  {
    auto& noted = GpuPools();
    base::LockGuard<base::Mutex> lock(noted.lock);
    const u32 count = noted.count.load();
    for (u32 i = 0; i < count; i++)
      pools.push_back({noted.ranges[i].base, noted.ranges[i].end});
  }
  return render::GuestMemoryRanges(addresses, pools);
}

}  // namespace gpu::ps5
