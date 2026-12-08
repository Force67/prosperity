#include "gpu/rhi/write_journal.h"

#include <dlfcn.h>
#include <execinfo.h>
#include <cstdio>
#include <cstdlib>

#include "base/atomic.h"
#include "base/logging.h"
#include "gpu/rhi/device.h"
#include "options/options.h"

namespace gpu::rhi::write_journal {
namespace {

DELTA_OPTION(const char*,
             kWriteWatch,
             "DELTA_GPU_WRITE_WATCH",
             nullptr,
             "addr+bytes[,...] (hex, *addr reads the start from a pointer): "
             "log every GPU command that writes guest memory in these ranges, "
             "with the host stack that recorded it");

constexpr u32 kEntries = 1u << 16;
Entry g_ring[kEntries];
base::Atomic<u64> g_next{0};
u32 g_frame = 0;
u64 g_context = 0;

// One watched range; `indirect` reads its start from a pointer, so an object
// the guest allocates at run time can be named by the global holding it.
struct WatchRange {
  u64 at = 0, bytes = 8;
  bool indirect = false;
};

struct WatchList {
  WatchRange ranges[8];
  u32 count = 0;
  WatchList() {
    for (const char* spec = kWriteWatch; spec && *spec && count < 8;) {
      WatchRange& r = ranges[count++];
      r.indirect = *spec == '*';
      char* end = nullptr;
      r.at = std::strtoull(spec + r.indirect, &end, 16);
      if (*end == '+')
        r.bytes = std::strtoull(end + 1, &end, 16);
      spec = *end == ',' ? end + 1 : nullptr;
    }
  }
};

const WatchList& Watch() {
  static const WatchList watch;
  return watch;
}

void LogWatched(const Entry& e) {
  if (!Watched(e.first, e.end))
    return;
  void* frames[8];
  const int n = ::backtrace(frames, 8);
  char stack[256] = {};
  for (int i = 1, used = 0; i < n && used < 230; i++) {
    Dl_info info;
    const u64 at = reinterpret_cast<u64>(frames[i]);
    const u64 base = dladdr(frames[i], &info) && info.dli_fbase
                         ? reinterpret_cast<u64>(info.dli_fbase)
                         : 0;
    used += std::snprintf(stack + used, sizeof(stack) - used, " +%#llx",
                          (unsigned long long)(at - base));
  }
  BASE_LOGI("writewatch", "{} [{:#x},{:#x}) frame {} ctx {:#x} from{}", e.kind,
            e.first, e.end, e.frame, e.context, stack);
}

}  // namespace

void SetContext(u32 frame, u64 context) {
  g_frame = frame;
  g_context = context;
}

void Record(const Buffer* dst, u64 offset, u64 bytes, char kind) {
  if (!dst || !bytes)
    return;
  const auto host = reinterpret_cast<u64>(dst->desc().host_pointer);
  if (!host)
    return;
  Entry& e = g_ring[g_next.fetch_add(1, base::memory_order_relaxed) %
                    kEntries];
  e = {host + offset, host + offset + bytes, g_context, g_frame, kind};
  if (kWriteWatch)
    LogWatched(e);
}

bool Watched(u64 first, u64 end) {
  if (!kWriteWatch)
    return false;
  const WatchList& watch = Watch();
  for (u32 i = 0; i < watch.count; i++) {
    const WatchRange& r = watch.ranges[i];
    const u64 at = r.indirect ? *reinterpret_cast<const u64*>(r.at) : r.at;
    if (at && first < at + r.bytes && at < end)
      return true;
  }
  return false;
}

u32 Find(u64 address, u64 radius, Entry* out, u32 max) {
  const u64 next = g_next.load(base::memory_order_relaxed);
  const u64 count = next < kEntries ? next : kEntries;
  u32 found = 0;
  for (u64 i = 0; i < count && found < max; i++) {
    const Entry& e = g_ring[(next - 1 - i) % kEntries];
    if (e.first <= address + radius && address < e.end + radius)
      out[found++] = e;
  }
  return found;
}

}  // namespace gpu::rhi::write_journal
