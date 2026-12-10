#include "gpu/render/memory/host_mappings.h"
#include <charconv>
#include <cstdio>
#include <cstring>
#include "base/algorithm.h"
#include "base/atomic.h"
#include "base/containers/hash_map.h"
#include "base/containers/pair.h"
#include "base/containers/vector.h"
#include "base/logging.h"
#include "base/math/value_bounds.h"
#include "base/memory/move.h"
#include "base/time/time.h"
#include "gpu/guest_memory.h"
#include "gpu/maps_stats.h"
#include "guest/session.h"
#include "hash/fnv.h"
#include "host_memory/host_memory.h"
#include "options/options.h"

namespace gpu::render {
namespace {
base::Atomic<bool> g_mappings_stale{true};
base::Atomic<bool> g_mappings_forced{false};
base::Atomic<bool> g_remaps_reported{false};
u64 g_mappings_version = 0;
u64 g_file_mappings_version = 0;

struct MapsStats {
  u64 window_ns = 0, parse_ns = 0;
  u32 frame = 0, stale = 0, forced = 0, changed = 0, lines = 0, found = 0,
      skipped = 0;
};
MapsStats g_maps_stats;

void ReportMapsStats(u64 now) {
  MapsStats& s = g_maps_stats;
  if (!s.window_ns)
    s.window_ns = now;
  if (now - s.window_ns < 5'000'000'000ull)
    return;
  BASE_LOGI("maps",
            "parses frame={} stale={} forced={} changed={} found={} "
            "skipped={} lines={} parse={:.1f} ms/s",
            s.frame, s.stale, s.forced, s.changed, s.found, s.skipped, s.lines,
            s.parse_ns / 1e6 / ((now - s.window_ns) / 1e9));
  s = {};
  s.window_ns = now;
}
}  // namespace

bool ParseHostMapping(std::string_view line, HostMapping& mapping) {
  if (line.empty())
    return false;
  const char* cursor = line.data();
  const char* end = cursor + line.size();
  const auto skip_space = [&] {
    while (cursor != end && (*cursor == ' ' || *cursor == '\t'))
      ++cursor;
  };
  const auto number = [&](auto& value, int radix) {
    skip_space();
    const auto result = std::from_chars(cursor, end, value, radix);
    cursor = result.ptr;
    return result.ec == std::errc{};
  };
  const auto separator = [&](char expected) {
    if (cursor == end || *cursor != expected)
      return false;
    ++cursor;
    return true;
  };
  HostMapping parsed{};
  if (!number(parsed.begin, 16) || !separator('-') || !number(parsed.end, 16) ||
      !separator(' ') || parsed.begin >= parsed.end)
    return false;
  skip_space();
  if (end - cursor < 5 || cursor[4] != ' ' ||
      (cursor[0] != 'r' && cursor[0] != '-') ||
      (cursor[1] != 'w' && cursor[1] != '-') ||
      (cursor[2] != 'x' && cursor[2] != '-') ||
      (cursor[3] != 'p' && cursor[3] != 's'))
    return false;
  std::memcpy(parsed.perm, cursor, 4);
  cursor += 4;
  if (!number(parsed.offset, 16) || !separator(' ') ||
      !number(parsed.major, 16) || !separator(':') ||
      !number(parsed.minor, 16) || !separator(' ') ||
      !number(parsed.inode, 10) ||
      (cursor != end && *cursor != ' ' && *cursor != '\n'))
    return false;
  mapping = parsed;
  return true;
}

void ReportRemapsToHostMappings() {
  g_remaps_reported.store(true, base::memory_order_release);
}

u64 HostMappingsVersion() {
  return g_mappings_version;
}

u64 HostFileMappingsVersion() {
  return g_file_mappings_version;
}

void MarkHostMappingsStale() {
  g_mappings_stale.store(true, base::memory_order_release);
}

const base::Vector<HostMapping>& HostMappings() {
  static u64 generation = ~0ull;
  static base::Vector<HostMapping> mappings;
  static const guest::SessionReset reset_mappings(
      [] { guest::ResetResource(mappings); });
  static u64 parsed_generation = ~0ull;
  static u32 parsed_in_frame = 0;
  if (parsed_generation != gpu::MemoryGeneration()) {
    parsed_generation = gpu::MemoryGeneration();
    parsed_in_frame = 0;
  }
  const bool new_frame = generation != gpu::MemoryGeneration() &&
                         !g_remaps_reported.load(base::memory_order_acquire);
  const bool forced =
      g_mappings_forced.exchange(false, base::memory_order_acq_rel);
  if (!new_frame && !forced &&
      (parsed_in_frame >= 2 ||
       !g_mappings_stale.exchange(false, base::memory_order_acq_rel)))
    return mappings;
  g_mappings_stale.store(false, base::memory_order_release);
  const u64 parse_start = kMapsStats ? base::TickClock::NowNs() : 0;
  if (kMapsStats)
    (new_frame ? g_maps_stats.frame
               : forced ? g_maps_stats.forced
                        : g_maps_stats.stale)++;
  parsed_in_frame++;
  generation = gpu::MemoryGeneration();
  base::Vector<HostMapping> parsed;
  FILE* maps = std::fopen("/proc/self/maps", "r");
  if (maps) {
    char line[1024];
    while (std::fgets(line, sizeof(line), maps)) {
      HostMapping m{};
      if (ParseHostMapping(line, m) && m.perm[0] == 'r')
        parsed.push_back(m);
    }
    std::fclose(maps);
  }
  // Consumers key their derived state on the version; an identical parse
  // keeps it.
  const auto same = [](const HostMapping& a, const HostMapping& b) {
    return a.begin == b.begin && a.end == b.end && a.offset == b.offset &&
           a.inode == b.inode && a.major == b.major && a.minor == b.minor &&
           !std::memcmp(a.perm, b.perm, 4);
  };
  bool changed = !maps || parsed.size() != mappings.size();
  for (u32 i = 0; !changed && i < parsed.size(); i++)
    changed = !same(parsed[i], mappings[i]);
  if (changed) {
    u32 a = 0, b = 0;
    for (;; a++, b++) {
      while (a < parsed.size() && !parsed[a].inode)
        a++;
      while (b < mappings.size() && !mappings[b].inode)
        b++;
      if (a == parsed.size() || b == mappings.size() ||
          !same(parsed[a], mappings[b]))
        break;
    }
    if (a != parsed.size() || b != mappings.size())
      g_file_mappings_version++;
    g_mappings_version++;
    mappings.swap(parsed);
  }
  if (kMapsStats) {
    const u64 now = base::TickClock::NowNs();
    g_maps_stats.parse_ns += now - parse_start;
    g_maps_stats.lines = static_cast<u32>(mappings.size());
    g_maps_stats.changed += changed;
    ReportMapsStats(now);
  }
  return mappings;
}

bool IsGuestWritable(u64 base, u64 bytes) {
  u64 at = base;
  const u64 end = base + bytes;
  for (const HostMapping& m : HostMappings()) {
    if (m.end <= at || m.begin > at)
      continue;
    if (m.perm[1] != 'w' && !(m.inode && m.perm[3] == 's'))
      return false;
    at = m.end;
    if (at >= end)
      return true;
  }
  return at >= end;
}

u32 FindHostMapping(const base::Vector<HostMapping>& mappings, u64 address) {
  const HostMapping* above = base::UpperBound(
      mappings.data(), mappings.data() + mappings.size(), address,
      [](u64 v, const HostMapping& m) { return v < m.begin; });
  if (above != mappings.data() && address < (above - 1)->end)
    return static_cast<u32>(above - 1 - mappings.data());
  return static_cast<u32>(mappings.size());
}

base::Vector<GuestMemoryRange> GuestMemoryRanges(
    const base::Vector<u64>& addresses,
    base::Span<const GuestRegion> regions) {
  base::Vector<GuestMemoryRange> result;
#ifdef OS_LINUX
  const auto known = [](u64 address) {
    const base::Vector<HostMapping>& mappings = HostMappings();
    return FindHostMapping(mappings, address) < mappings.size();
  };
  static base::HashSet<u64> unmapped;
  static const guest::SessionReset reset_unmapped(
      [] { guest::ResetResource(unmapped); });
  static u64 unmapped_generation = ~0ull, unmapped_host_generation = ~0ull;
  if (unmapped_generation != gpu::MemoryGeneration() ||
      unmapped_host_generation != host_memory::MemoryMappingGeneration()) {
    unmapped.clear();
    unmapped_generation = gpu::MemoryGeneration();
    unmapped_host_generation = host_memory::MemoryMappingGeneration();
  }
  bool stale = false;
  for (u64 address : addresses) {
    const u64 page = address & ~u64(0xFFF);
    if (known(address) || !unmapped.insert(page).second)
      continue;
    // Nothing is mapped there at all, so a re-read can't find it; dispatches
    // name such non-addresses all the time.
    if (!host_memory::IsMemoryRangeMapped(reinterpret_cast<const void*>(page),
                                          1)) {
      if (kMapsStats)
        g_maps_stats.skipped++;
      continue;
    }
    if (kMapsStats && g_maps_stats.forced < 4)
      BASE_LOGI("maps", "unknown {:#x}", address);
    stale = true;
  }
  if (stale)
    g_mappings_forced.store(true, base::memory_order_release);
  const base::Vector<HostMapping>& mappings = HostMappings();
  const u32 count = static_cast<u32>(mappings.size());
  if (kMapsStats && stale)
    for (u64 address : addresses)
      if (FindHostMapping(mappings, address) < count &&
          unmapped.find(address & ~u64(0xFFF)) != unmapped.end())
        g_maps_stats.found++;

  // The answer depends only on the parsed mappings, the tracked host
  // mappings, the regions and which mappings hold an explicit address.
  struct Memo {
    u64 version = ~0ull, host_generation = 0, regions = 0;
    base::HashMap<u64, base::Pair<base::Vector<u32>,
                                  base::Vector<GuestMemoryRange>>>
        results;
  };
  static Memo memo;
  static const guest::SessionReset reset_memo(
      [] { guest::ResetResource(memo); });
  const u64 host_generation = host_memory::MemoryMappingGeneration();
  u64 regions_key = 1469598103934665603ull;
  for (const GuestRegion& region : regions)
    for (u64 word : {region.base, region.end})
      regions_key = hash::Fnv1a64Mix(regions_key, word);
  if (memo.version != HostMappingsVersion() ||
      memo.host_generation != host_generation || memo.regions != regions_key) {
    memo.version = HostMappingsVersion();
    memo.host_generation = host_generation;
    memo.regions = regions_key;
    memo.results.clear();
  }
  base::Vector<u32> explicit_maps;
  for (u64 address : addresses) {
    const u32 at = FindHostMapping(mappings, address);
    if (at < count)
      explicit_maps.push_back(at);
  }
  base::Sort(explicit_maps.begin(), explicit_maps.end());
  explicit_maps.erase(base::Unique(explicit_maps.begin(), explicit_maps.end()),
                      explicit_maps.end());
  u64 memo_key = 1469598103934665603ull;
  for (u32 i : explicit_maps)
    memo_key = hash::Fnv1a64Mix(memo_key, i);
  if (const auto it = memo.results.find(memo_key);
      it != memo.results.end() && it->second.first == explicit_maps)
    return it->second.second;

  // Mappings are in address order, so each region overlaps a run of them.
  base::Vector<u32> candidates = explicit_maps;
  for (const GuestRegion& region : regions) {
    const HostMapping* at = base::UpperBound(
        mappings.data(), mappings.data() + count, region.base,
        [](u64 v, const HostMapping& m) { return v < m.end; });
    for (; at != mappings.data() + count && at->begin < region.end; ++at)
      candidates.push_back(static_cast<u32>(at - mappings.data()));
  }
  base::Sort(candidates.begin(), candidates.end());
  candidates.erase(base::Unique(candidates.begin(), candidates.end()),
                   candidates.end());
  for (u32 index : candidates) {
    const HostMapping& m = mappings[index];
    const unsigned long long begin = m.begin, end = m.end, offset = m.offset,
                             inode = m.inode;
    const unsigned major = m.major, minor = m.minor;
    const char* perm = m.perm;
    const bool writable = perm[1] == 'w' || (inode && perm[3] == 's');
    u64 identity = inode;
    if (identity) {
      for (u64 word : {u64(major), u64(minor), u64(offset - begin)})
        identity = hash::Fnv1a64Mix(identity, word);
      if (!identity)
        identity = 1;
    }
    const u32* found = base::LowerBound(
        explicit_maps.data(), explicit_maps.data() + explicit_maps.size(),
        index);
    const bool explicit_address =
        found != explicit_maps.data() + explicit_maps.size() && *found == index;
    const auto add_range = [&](u64 lo, u64 hi) {
      const u64 backing = inode
                              ? identity
                              : host_memory::MemoryMappingIdentity(
                                    reinterpret_cast<const void*>(lo), hi - lo);
      const u64 key =
          backing ? (hash::Fnv1a64Mix(backing, inode ? 1ull : 2ull) ^
                     u64(writable))
                  : 0;
      result.push_back(
          {lo, hi - lo, key ? key : (backing ? 1ull : 0ull), writable});
    };
    if (explicit_address) {
      add_range(begin, end);
      continue;
    }
    for (const GuestRegion& region : regions) {
      const u64 lo = base::Max<u64>(begin, region.base),
                hi = base::Min<u64>(end, region.end);
      if (lo < hi)
        add_range(lo, hi);
    }
  }
  base::Sort(result.begin(), result.end(),
             [](auto& a, auto& b) { return a.base < b.base; });
  base::Vector<GuestMemoryRange> unique;
  for (auto range : result) {
    if (!unique.empty()) {
      const u64 prior_end = unique.back().base + unique.back().size;
      if (prior_end >= range.base && unique.back().identity == range.identity &&
          unique.back().writable == range.writable) {
        unique.back().size =
            base::Max(prior_end, range.base + range.size) - unique.back().base;
        continue;
      }
      if (prior_end >= range.base + range.size)
        continue;
      if (prior_end > range.base) {
        range.size -= prior_end - range.base;
        range.base = prior_end;
      }
    }
    unique.push_back(range);
  }
  if (memo.results.size() > 256)
    memo.results.clear();
  memo.results.insert_or_assign(
      memo_key, base::Pair<base::Vector<u32>, base::Vector<GuestMemoryRange>>{
                    base::move(explicit_maps), unique});
  return unique;
#else
  return result;
#endif
}

namespace {
const guest::SessionReset g_session_reset([] {
  g_mappings_stale.store(true);
  guest::ResetResource(g_mappings_forced);
  guest::ResetResource(g_remaps_reported);
  guest::ResetResource(g_mappings_version);
  guest::ResetResource(g_file_mappings_version);
});
}  // namespace

}  // namespace gpu::render
