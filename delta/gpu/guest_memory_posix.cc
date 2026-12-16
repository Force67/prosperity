/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include "gpu/guest_memory.h"

namespace gpu {

bool IsReadableMapping(u64 address, u64 bytes) {
  FILE* maps = std::fopen("/proc/self/maps", "r");
  if (!maps)
    return false;

  const u64 end = address + bytes;
  u64 cursor = address;
  char line[512];
  while (cursor < end && std::fgets(line, sizeof(line), maps)) {
    unsigned long long begin, mapping_end;
    char permissions[5] = {};
    if (std::sscanf(line, "%llx-%llx %4s", &begin, &mapping_end, permissions) !=
            3 ||
        mapping_end <= cursor)
      continue;
    if (begin > cursor || permissions[0] != 'r')
      break;
    cursor = base::Min<u64>(end, mapping_end);
  }
  std::fclose(maps);
  return cursor == end;
}

bool IsReadableRange(u64 address, u64 bytes) {
  if (!bytes || address > std::numeric_limits<u64>::max() - bytes)
    return false;
  static const long kPageSize = sysconf(_SC_PAGESIZE);
  if (kPageSize <= 0)
    return false;
  static const pid_t kSelf = getpid();

  const u64 page = static_cast<u64>(kPageSize);
  const u64 end = address + bytes;

  unsigned char probe[2];
  iovec remote[2];
  size_t count = 0;
  remote[count++] = {reinterpret_cast<void*>(address), 1};
  const u64 first_page = address & ~(page - 1);
  const u64 last_page = (end - 1) & ~(page - 1);
  if (last_page > first_page)
    remote[count++] = {reinterpret_cast<void*>(last_page), 1};
  iovec local{probe, count};
  ssize_t read = -1;
  for (u32 attempt = 0; attempt < 2 && read != static_cast<ssize_t>(count);
       attempt++) {
    do {
      read = syscall(SYS_process_vm_readv, kSelf, &local, 1, remote, count, 0);
    } while (read < 0 && errno == EINTR);
  }
  if (read != static_cast<ssize_t>(count) && !GuestOwnerHolds(address, end))
    return read < 0 && errno != EFAULT && IsReadableMapping(address, bytes);

  // A fixed window: a garbage size of terabytes once sized this to gigabytes.
  constexpr u64 kWindowPages = 1 << 16;
  static thread_local unsigned char residency[kWindowPages];
  for (u64 at = first_page; at <= last_page; at += kWindowPages * page) {
    const u64 pages = base::Min<u64>((last_page - at) / page + 1, kWindowPages);
    if (mincore(reinterpret_cast<void*>(at), pages * page, residency) != 0)
      return errno != ENOMEM && IsReadableMapping(address, bytes);
  }
  return true;
}

bool IsWritableRange(u64 address, u64 bytes) {
  if (!IsReadableRange(address, bytes))
    return false;
  static const pid_t kSelf = getpid();
  static const long kPageSize = sysconf(_SC_PAGESIZE);
  const u64 last = (address + bytes - 1) & ~(static_cast<u64>(kPageSize) - 1);
  for (u64 at : {address, last > address ? last : address}) {
    const GuestPageTable::Page* p = GuestPages().Find(at);
    if (p && p->armed.load(base::memory_order_relaxed))
      continue;
    u8 byte = *reinterpret_cast<const volatile u8*>(at);
    iovec local{&byte, 1};
    iovec remote{reinterpret_cast<void*>(at), 1};
    ssize_t wrote;
    do {
      wrote = syscall(SYS_process_vm_writev, kSelf, &local, 1, &remote, 1, 0);
    } while (wrote < 0 && errno == EINTR);
    if (wrote != 1)
      return false;
  }
  return true;
}

}  // namespace gpu
