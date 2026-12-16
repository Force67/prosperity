/*
 * UTL : The universal utility library
 *
 * Copyright 2019-2020 Force67.
 * For information regarding licensing see LICENSE
 * in the root of the source tree.
 */

#include "host_memory/host_memory.h"

#include <sys/mman.h>
#include <unistd.h>
#include "base/containers/vector.h"
#include "host_memory/host_memory_internal.h"
#include "profile/profile.h"

namespace host_memory {

namespace internal {
uintptr_t PageSize() {
  const long size = ::sysconf(_SC_PAGESIZE);
  return size > 0 ? static_cast<uintptr_t>(size) : 4096;
}

bool OsUnmap(void* addr, size_t len) {
  return ::munmap(addr, len) == 0;
}

bool OsRangeMapped(uintptr_t addr, size_t len) {
  const size_t pages = len / PageSize();
  base::Vector<unsigned char> residency(pages);
  return ::mincore(reinterpret_cast<void*>(addr), len, residency.data()) == 0;
}
}  // namespace internal

static int ProtectionToPosix(PageProtection prot) {
  switch (prot) {
    case PageProtection::kPriv:
      return PROT_NONE;
    case PageProtection::kR:
      return PROT_READ;
    case PageProtection::kW:
      return PROT_READ | PROT_WRITE;
    case PageProtection::kRx:
      return PROT_READ | PROT_EXEC;
    case PageProtection::kRwx:
      return PROT_READ | PROT_WRITE | PROT_EXEC;
    default:
      __builtin_trap();
      return 0;
  }
}

void* AllocMem(void* preferred_addr,
               size_t length,
               PageProtection prot,
               AllocationType type) {
  DELTA_ZONE("mem.alloc");
  int flags = MAP_PRIVATE | MAP_ANONYMOUS;
  int posix_prot;

  if (type == AllocationType::kReserve) {
    // reserve: mapped but inaccessible, and don't clobber an existing mapping
    posix_prot = PROT_NONE;
    if (preferred_addr)
      flags |= MAP_FIXED_NOREPLACE;
  } else {
    // commit: overlay a sub-range of the reservation. has to be MAP_FIXED –
    // MAP_FIXED_NOREPLACE hits EEXIST and the page stays unwritable.
    posix_prot = ProtectionToPosix(prot);
    if (preferred_addr)
      flags |= MAP_FIXED;
  }

  void* p = ::mmap(preferred_addr, length, posix_prot, flags, -1, 0);
  if (p == MAP_FAILED)
    return nullptr;
  TrackMemoryMapping(p, length, type == AllocationType::kReserve);
  return p;
}

bool ProtectMem(void* addr, size_t len, PageProtection prot) {
  DELTA_ZONE("mem.protect");
  return ::mprotect(addr, len, ProtectionToPosix(prot)) == 0;
}

bool DiscardMem(void* addr, size_t len) {
  return ::madvise(addr, len, MADV_DONTNEED) == 0;
}

size_t GetAvailableMem() {
  long pages = ::sysconf(_SC_PHYS_PAGES);
  long page_size = ::sysconf(_SC_PAGE_SIZE);
  if (pages <= 0 || page_size <= 0)
    return static_cast<size_t>(-1);
  return static_cast<size_t>(pages) * static_cast<size_t>(page_size);
}

}  // namespace host_memory
