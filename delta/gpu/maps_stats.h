#pragma once
#include "base/arch.h"
#include "base/logging.h"
#include "base/time/time.h"
#include "options/options.h"

namespace gpu {
DELTA_OPTION_INLINE(bool, kMapsStats, "DELTA_GPU_MAPS_STATS", false);

// /proc/self/maps reads by one reader, logged every 5 s.
struct MapsReadStats {
  const char* who;
  u64 window_ns = 0, ns = 0;
  u32 reads = 0;

  void Add(u64 start_ns, const char* detail = "") {
    const u64 now = base::TickClock::NowNs();
    ns += now - start_ns;
    reads++;
    if (!window_ns)
      window_ns = now;
    if (now - window_ns < 5'000'000'000ull)
      return;
    BASE_LOGI("maps", "{}: reads={} {:.1f} ms/s {}", who, reads,
              ns / 1e6 / ((now - window_ns) / 1e9), detail);
    window_ns = now;
    ns = 0;
    reads = 0;
  }
};
}  // namespace gpu
