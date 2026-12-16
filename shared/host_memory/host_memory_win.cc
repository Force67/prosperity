/*
 * UTL : The universal utility library
 *
 * Copyright 2019-2020 Force67.
 * For information regarding licensing see LICENSE
 * in the root of the source tree.
 */

// VirtualAlloc backend for host_memory. Callers are written against mmap, so
// this keeps its semantics where VirtualAlloc differs:
//  - A commit over committed pages zeroes them, as MAP_FIXED replaces them.
//  - Unmapping part of an allocation works: VirtualFree only releases whole
//    allocations, so a partial unmap decommits and leaves the range reserved,
//    and a later fixed reserve over such a range is accepted as is.
//  - Protecting reserved pages commits them, as mprotect on a PROT_NONE
//    mapping makes it usable.
//  - Every call walks VirtualQuery regions, because VirtualAlloc, VirtualFree
//    and VirtualProtect refuse ranges that span allocations.
//
// Fixed addresses still have to respect the 64 KiB allocation granularity
// when nothing is reserved there yet.

#include "host_memory/host_memory.h"

#include <windows.h>
#include "host_memory/host_memory_internal.h"
#include "profile/profile.h"

namespace host_memory {

namespace {
DWORD ProtectionToWin(PageProtection prot) {
  switch (prot) {
    case PageProtection::kPriv:
      return PAGE_NOACCESS;
    case PageProtection::kR:
      return PAGE_READONLY;
    case PageProtection::kW:
      return PAGE_READWRITE;
    case PageProtection::kRx:
      return PAGE_EXECUTE_READ;
    case PageProtection::kRwx:
      return PAGE_EXECUTE_READWRITE;
    default:
      __builtin_trap();
      return PAGE_NOACCESS;
  }
}

// Calls fn(region_base, region_size, info) for each VirtualQuery region in
// [addr, addr+len), clipped to the range. Stops early when fn returns false.
template <typename Fn>
bool ForEachRegion(uintptr_t addr, size_t len, Fn&& fn) {
  const uintptr_t end = addr + len;
  while (addr < end) {
    MEMORY_BASIC_INFORMATION info;
    if (!::VirtualQuery(reinterpret_cast<void*>(addr), &info, sizeof(info)))
      return false;
    const uintptr_t region_end =
        reinterpret_cast<uintptr_t>(info.BaseAddress) + info.RegionSize;
    const uintptr_t clip_end = region_end < end ? region_end : end;
    if (!fn(addr, clip_end - addr, info))
      return false;
    addr = clip_end;
  }
  return true;
}

// The extent of the allocation VirtualAlloc returned at `allocation_base`.
uintptr_t AllocationEnd(void* allocation_base) {
  uintptr_t at = reinterpret_cast<uintptr_t>(allocation_base);
  MEMORY_BASIC_INFORMATION info;
  while (::VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof(info)) &&
         info.AllocationBase == allocation_base)
    at = reinterpret_cast<uintptr_t>(info.BaseAddress) + info.RegionSize;
  return at;
}

bool CommitRange(uintptr_t addr, size_t len, DWORD protect) {
  return ForEachRegion(addr, len, [&](uintptr_t at, size_t size,
                                      const MEMORY_BASIC_INFORMATION& info) {
    void* p = reinterpret_cast<void*>(at);
    if (info.State == MEM_FREE)
      return ::VirtualAlloc(p, size, MEM_RESERVE | MEM_COMMIT, protect) != nullptr;
    // Committed pages keep their contents through MEM_COMMIT; decommit first
    // so they read as zero, as a MAP_FIXED overlay would.
    if (info.State == MEM_COMMIT && !::VirtualFree(p, size, MEM_DECOMMIT))
      return false;
    return ::VirtualAlloc(p, size, MEM_COMMIT, protect) != nullptr;
  });
}
}  // namespace

namespace internal {
uintptr_t PageSize() {
  SYSTEM_INFO info;
  ::GetSystemInfo(&info);
  return info.dwPageSize;
}

bool OsUnmap(void* addr, size_t len) {
  const uintptr_t begin = reinterpret_cast<uintptr_t>(addr);
  const uintptr_t end = begin + len;
  return ForEachRegion(begin, len, [&](uintptr_t at, size_t size,
                                       const MEMORY_BASIC_INFORMATION& info) {
    if (info.State == MEM_FREE)
      return true;
    const uintptr_t alloc_begin =
        reinterpret_cast<uintptr_t>(info.AllocationBase);
    if (alloc_begin >= begin && AllocationEnd(info.AllocationBase) <= end) {
      // The whole allocation goes. Later regions of it are already free once
      // this returns, so ForEachRegion steps over them as MEM_FREE.
      return alloc_begin != at ||
             ::VirtualFree(info.AllocationBase, 0, MEM_RELEASE) != 0;
    }
    return info.State != MEM_COMMIT ||
           ::VirtualFree(reinterpret_cast<void*>(at), size, MEM_DECOMMIT) != 0;
  });
}

bool OsRangeMapped(uintptr_t addr, size_t len) {
  return ForEachRegion(
      addr, len, [](uintptr_t, size_t, const MEMORY_BASIC_INFORMATION& info) {
        return info.State != MEM_FREE;
      });
}
}  // namespace internal

void* AllocMem(void* preferred_addr,
               size_t length,
               PageProtection prot,
               AllocationType type) {
  DELTA_ZONE("mem.alloc");
  const uintptr_t at = reinterpret_cast<uintptr_t>(preferred_addr);
  void* p = nullptr;
  if (type == AllocationType::kReserve) {
    p = ::VirtualAlloc(preferred_addr, length, MEM_RESERVE, PAGE_NOACCESS);
    // A partial unmap leaves its pages reserved; that is what was asked for.
    if (!p && preferred_addr &&
        ForEachRegion(at, length, [](uintptr_t, size_t,
                                     const MEMORY_BASIC_INFORMATION& info) {
          return info.State == MEM_RESERVE;
        }))
      p = preferred_addr;
  } else if (!preferred_addr) {
    p = ::VirtualAlloc(nullptr, length, MEM_RESERVE | MEM_COMMIT,
                       ProtectionToWin(prot));
  } else if (CommitRange(at, length, ProtectionToWin(prot))) {
    p = preferred_addr;
  }
  if (!p)
    return nullptr;
  TrackMemoryMapping(p, length, type == AllocationType::kReserve);
  return p;
}

bool ProtectMem(void* addr, size_t len, PageProtection prot) {
  DELTA_ZONE("mem.protect");
  const DWORD protect = ProtectionToWin(prot);
  return ForEachRegion(
      reinterpret_cast<uintptr_t>(addr), len,
      [&](uintptr_t at, size_t size, const MEMORY_BASIC_INFORMATION& info) {
        void* p = reinterpret_cast<void*>(at);
        if (info.State == MEM_FREE)
          return false;
        if (info.State == MEM_RESERVE)
          return prot == PageProtection::kPriv ||
                 ::VirtualAlloc(p, size, MEM_COMMIT, protect) != nullptr;
        DWORD old;
        return ::VirtualProtect(p, size, protect, &old) != 0;
      });
}

bool DiscardMem(void* addr, size_t len) {
  // DiscardVirtualMemory leaves the contents undefined; callers expect zeros,
  // so decommit and recommit with the protection each region had.
  return ForEachRegion(
      reinterpret_cast<uintptr_t>(addr), len,
      [](uintptr_t at, size_t size, const MEMORY_BASIC_INFORMATION& info) {
        if (info.State != MEM_COMMIT)
          return true;
        void* p = reinterpret_cast<void*>(at);
        return ::VirtualFree(p, size, MEM_DECOMMIT) &&
               ::VirtualAlloc(p, size, MEM_COMMIT, info.Protect);
      });
}

size_t GetAvailableMem() {
  MEMORYSTATUSEX status{sizeof(status)};
  if (!::GlobalMemoryStatusEx(&status))
    return static_cast<size_t>(-1);
  return static_cast<size_t>(status.ullTotalPhys);
}

}  // namespace host_memory
