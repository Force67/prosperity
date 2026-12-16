#pragma once

// The operating-system half of host_memory. host_memory.cc keeps the mapping
// registry, pins and hooks; host_memory_posix.cc and host_memory_win.cc
// implement these against mmap and VirtualAlloc.

#include <cstddef>
#include <cstdint>

namespace host_memory::internal {
uintptr_t PageSize();
// Releases [addr, addr+len): later accesses fault, like munmap.
bool OsUnmap(void* addr, size_t len);
// Whether every page in [addr, addr+len) is mapped or reserved. Both ends are
// page aligned.
bool OsRangeMapped(uintptr_t addr, size_t len);
}  // namespace host_memory::internal
