#pragma once
#include <string_view>
#include "base/containers/span.h"
#include "base/containers/vector.h"
#include "gpu/render/command.h"

namespace gpu::render {
// The process's readable host mappings, from /proc/self/maps. Guest memory is
// mapped at its guest addresses on both consoles, so these are also the
// guest's mappings; each console only differs in which address ranges hold
// memory its GPU may reach.
struct HostMapping {
  unsigned long long begin, end, offset, inode;
  unsigned major, minor;
  char perm[5];
};
bool ParseHostMapping(std::string_view line, HostMapping& mapping);
// In address order.
const base::Vector<HostMapping>& HostMappings();
// Index of the mapping holding `address`, or the mapping count.
u32 FindHostMapping(const base::Vector<HostMapping>& mappings, u64 address);
void MarkHostMappingsStale();
u64 HostMappingsVersion();
// Moves only when the file-backed mappings change.
u64 HostFileMappingsVersion();
bool IsGuestWritable(u64 base, u64 bytes);
void ReportRemapsToHostMappings();

// A span of guest addresses [base, end) a console's GPU may reach.
struct GuestRegion {
  u64 base = 0, end = 0;
};

// The mapped guest memory FLAT/global accesses of a dispatch may reach: every
// mapping within `regions`, and the whole of any mapping holding one of
// `addresses` (which also forces a re-read of the mappings when one isn't
// known yet). Sorted by base and disjoint; writability per mapping.
base::Vector<GuestMemoryRange> GuestMemoryRanges(
    const base::Vector<u64>& addresses,
    base::Span<const GuestRegion> regions);
}  // namespace gpu::render
