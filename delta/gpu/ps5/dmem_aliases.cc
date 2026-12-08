#include "gpu/ps5/dmem_aliases.h"
#include "guest/session.h"

#include <cstring>

#include "base/algorithm.h"
#include "base/containers/pair.h"
#include "base/containers/vector.h"
#include "base/math/value_bounds.h"
#include "base/memory/move.h"
#include "gpu/ps5/guest_memory_ranges.h"
#include "gpu/render/memory/guest_direct.h"
#include "gpu/write_tracker.h"

namespace gpu::ps5 {
namespace {
using Range = base::Pair<u64, u64>;

base::Vector<Range> g_aliased;
u64 g_aliased_version = ~0ull;

struct Piece {
  u64 file, offset, offset_end, va;
};

base::Vector<Piece> FilePieces() {
  base::Vector<Piece> pieces;
  for (const HostMapping& m : HostMappings()) {
    if (!m.inode || render::InDirectAlias(m.begin))
      continue;
    const u64 file = (u64(m.major) << 40) ^ (u64(m.minor) << 32) ^ m.inode;
    const u64 bytes = m.end - m.begin;
    if (!pieces.empty()) {
      Piece& last = pieces.back();
      if (last.file == file &&
          last.va + (last.offset_end - last.offset) == m.begin &&
          last.offset_end == m.offset) {
        last.offset_end += bytes;
        continue;
      }
    }
    pieces.push_back({file, m.offset, m.offset + bytes, m.begin});
  }
  return pieces;
}

// Bottom-up merge sort by file, then offset. base::Sort goes quadratic on
// these lists, and FindAliased does not depend on the order of equal keys.
void SortPieces(base::Vector<Piece>& pieces) {
  const auto less = [](const Piece& a, const Piece& b) {
    return a.file != b.file ? a.file < b.file : a.offset < b.offset;
  };
  const size_t n = pieces.size();
  base::Vector<Piece> merged(n);
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = base::Min(lo + width, n);
      const size_t hi = base::Min(lo + 2 * width, n);
      size_t a = lo, b = mid, out = lo;
      while (a < mid && b < hi)
        merged[out++] = less(pieces[b], pieces[a]) ? pieces[b++] : pieces[a++];
      while (a < mid)
        merged[out++] = pieces[a++];
      while (b < hi)
        merged[out++] = pieces[b++];
    }
    pieces.swap(merged);
  }
}

base::Vector<Range> FindAliased(base::Vector<Piece> pieces) {
  SortPieces(pieces);
  base::Vector<Range> aliased;
  u64 previous_end = 0;
  for (size_t i = 0; i < pieces.size(); i++) {
    const Piece& p = pieces[i];
    if (!i || p.file != pieces[i - 1].file)
      previous_end = 0;
    u64 first = p.offset;
    u64 end = base::Min(p.offset_end, base::Max(first, previous_end));
    const auto emit = [&] {
      if (first < end)
        aliased.push_back({p.va + first - p.offset, p.va + end - p.offset});
    };
    for (size_t j = i + 1;
         j < pieces.size() && pieces[j].file == pieces[i].file &&
         pieces[j].offset < p.offset_end && end < p.offset_end;
         j++) {
      const u64 lo = pieces[j].offset;
      const u64 hi = base::Min(p.offset_end, pieces[j].offset_end);
      if (lo > end) {
        emit();
        first = lo;
      }
      end = base::Max(end, hi);
    }
    emit();
    previous_end = base::Max(previous_end, p.offset_end);
  }
  base::Sort(aliased.begin(), aliased.end(),
             [](const Range& a, const Range& b) { return a.first < b.first; });
  base::Vector<Range> merged;
  for (const Range& r : aliased) {
    if (!merged.empty() && r.first <= merged.back().second)
      merged.back().second = base::Max(merged.back().second, r.second);
    else
      merged.push_back(r);
  }
  return merged;
}

bool Overlaps(const base::Vector<Range>& set, u64 first, u64 end) {
  const Range* it =
      base::UpperBound(set.begin(), set.end(), first,
                       [](u64 v, const Range& r) { return v < r.first; });
  if (it != set.begin() && (it - 1)->second > first)
    return true;
  return it != set.end() && it->first < end;
}

void Refresh() {
  HostMappings();
  if (g_aliased_version == HostFileMappingsVersion())
    return;
  g_aliased_version = HostFileMappingsVersion();
  static base::Vector<Piece> files;
  static const guest::SessionReset reset_files(
      [] { guest::ResetResource(files); });
  base::Vector<Piece> now_files = FilePieces();
  if (now_files.size() == files.size() &&
      !std::memcmp(now_files.data(), files.data(),
                   files.size() * sizeof(Piece)))
    return;
  files = now_files;
  base::Vector<Range> now = FindAliased(base::move(now_files));
  for (const Range& r : now) {
    const Range* known =
        base::LowerBound(g_aliased.begin(), g_aliased.end(), r.first,
                         [](const Range& a, u64 v) { return a.first < v; });
    if (known == g_aliased.end() || known->first != r.first ||
        known->second != r.second)
      GuestWriteTracker().NoteWrite(r.first, r.second - r.first);
  }
  g_aliased = base::move(now);
}

bool ArmFilter(u64 first, u64 end) {
  Refresh();
  return !Overlaps(g_aliased, first, end);
}

void OnRemap(u64, u64) {
  MarkHostMappingsStale();
}
}  // namespace

void InstallWriteTrackerPolicy() {
  WriteTracker::Policy policy;
  policy.arm_filter = &ArmFilter;
  policy.on_remap = &OnRemap;
  policy.before_collect = &Refresh;
  GuestWriteTracker().SetPolicy(policy);
  ReportRemapsToHostMappings();
}

namespace {
const guest::SessionReset g_session_reset([] {
  g_aliased_version = ~0ull;
  guest::ResetResource(g_aliased);
});
}  // namespace

}  // namespace gpu::ps5
