#pragma once
#include <string_view>
#include "base/containers/vector.h"
#include "gpu/render/command.h"

namespace gpu::ps5 {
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

base::Vector<render::GuestMemoryRange> GuestMemoryRanges(
    const base::Vector<u64>& addresses);
}  // namespace gpu::ps5
