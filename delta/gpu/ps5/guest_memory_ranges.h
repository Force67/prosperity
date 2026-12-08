#pragma once
#include "base/containers/vector.h"
#include "gpu/render/command.h"
#include "gpu/render/memory/host_mappings.h"

namespace gpu::ps5 {
using render::FindHostMapping;
using render::HostFileMappingsVersion;
using render::HostMapping;
using render::HostMappings;
using render::HostMappingsVersion;
using render::IsGuestWritable;
using render::MarkHostMappingsStale;
using render::ParseHostMapping;
using render::ReportRemapsToHostMappings;

// The memory a PS5 dispatch's global accesses may reach: its GPU pools, and
// the whole mappings holding `addresses`.
base::Vector<render::GuestMemoryRange> GuestMemoryRanges(
    const base::Vector<u64>& addresses);
}  // namespace gpu::ps5
