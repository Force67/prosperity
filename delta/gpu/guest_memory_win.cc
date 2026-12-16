/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include <windows.h>
#include "gpu/guest_memory.h"

namespace gpu {

namespace {
constexpr DWORD kReadable = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY |
                            PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE |
                            PAGE_EXECUTE_WRITECOPY;
constexpr DWORD kWritable = PAGE_READWRITE | PAGE_WRITECOPY |
                            PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;

// Whether every committed region over [address, address+bytes) passes `ok`.
template <typename Ok>
bool AllRegions(u64 address, u64 bytes, Ok&& ok) {
  if (!bytes || address > std::numeric_limits<u64>::max() - bytes)
    return false;
  const u64 end = address + bytes;
  for (u64 at = address; at < end;) {
    MEMORY_BASIC_INFORMATION info;
    if (!::VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof(info)))
      return false;
    if (info.State != MEM_COMMIT || (info.Protect & PAGE_GUARD) ||
        !ok(info, at))
      return false;
    at = reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize;
  }
  return true;
}
}  // namespace

// VirtualQuery already answers from the address space itself, so there is no
// cheaper probe to fall back from as on Linux.
bool IsReadableMapping(u64 address, u64 bytes) {
  return IsReadableRange(address, bytes);
}

bool IsReadableRange(u64 address, u64 bytes) {
  return AllRegions(address, bytes,
                    [](const MEMORY_BASIC_INFORMATION& info, u64) {
                      return (info.Protect & kReadable) != 0;
                    });
}

bool IsWritableRange(u64 address, u64 bytes) {
  return AllRegions(
      address, bytes, [](const MEMORY_BASIC_INFORMATION& info, u64 at) {
        if (info.Protect & kWritable)
          return true;
        // The write tracker protects pages it watches; they are writable to
        // the guest, which faults them open.
        const GuestPageTable::Page* p = GuestPages().Find(at);
        return (info.Protect & kReadable) && p &&
               p->armed.load(base::memory_order_relaxed);
      });
}

}  // namespace gpu
