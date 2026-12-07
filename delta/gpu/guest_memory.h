/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <limits>
#include "base/arch.h"
#include "base/atomic.h"
#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/vector.h"
#include "base/math/value_bounds.h"
#include "gpu/guest_page_table.h"

namespace gpu {

inline bool IsReadableMapping(u64 address, u64 bytes) {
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

inline bool IsReadableRange(u64 address, u64 bytes) {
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

inline bool IsWritableRange(u64 address, u64 bytes) {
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

inline u64& MemoryGeneration() {
  static u64 gen = 1;
  return gen;
}

inline void NextMemoryGeneration() {
  MemoryGeneration()++;
}

inline base::Atomic<bool>& MemoryRemapped() {
  static base::Atomic<bool> remapped{true};
  return remapped;
}

inline base::Atomic<u64>& GuestMappingGeneration() {
  static base::Atomic<u64> generation{1};
  return generation;
}

// Readability answers outlive a remap elsewhere: a remap clears its own pages
// (InvalidateReadable), and this only moves for a remap too large to clear
// page by page, or every 60 frames. A title that streams by remapping every
// frame otherwise sent every check back to a syscall.
inline base::Atomic<u64>& ReadableSpanGeneration() {
  static base::Atomic<u64> generation{0};
  return generation;
}

inline base::Atomic<u64>& ReadableGeneration() {
  static base::Atomic<u64> generation{1};
  return generation;
}

inline void FrameMemoryGeneration() {
  static u32 frames = 0;
  const bool remapped =
      MemoryRemapped().exchange(false, base::memory_order_acq_rel);
  const bool periodic = ++frames >= 60;
  if (periodic) {
    frames = 0;
    ReadableGeneration().fetch_add(1, base::memory_order_acq_rel);
  }
  if (remapped || periodic)
    NextMemoryGeneration();
}

inline void InvalidateReadable(u64 address, u64 bytes) {
  constexpr u64 kPageShift = GuestPageTable::kPageShift;
  constexpr u64 kMaxPages = 1u << 16;
  if (!bytes)
    return;
  const u64 first = address >> kPageShift;
  const u64 last = (address + bytes - 1) >> kPageShift;
  if (last - first >= kMaxPages) {
    ReadableGeneration().fetch_add(1, base::memory_order_acq_rel);
    return;
  }
  for (u64 page = first; page <= last; page++)
    if (const GuestPageTable::Page* p = GuestPages().Find(page << kPageShift))
      p->readable.store(0, base::memory_order_relaxed);
  // Spans too large for the page entries are cached per call.
  ReadableSpanGeneration().fetch_add(1, base::memory_order_acq_rel);
}

inline bool IsReadableRangeCached(u64 address, u64 bytes) {
  constexpr u64 kPageShift = GuestPageTable::kPageShift;
  constexpr u64 kMaxPagedSpan = 64;
  const u64 readable_gen =
      ReadableGeneration().load(base::memory_order_acquire);
  const u32 gen = static_cast<u32>(readable_gen) & ~GuestPageTable::kUnreadable;
  const bool paged =
      bytes && address <= std::numeric_limits<u64>::max() - bytes &&
      ((address + bytes - 1) >> kPageShift) - (address >> kPageShift) <
          kMaxPagedSpan;
  const u64 first = address >> kPageShift;
  const u64 last = paged ? (address + bytes - 1) >> kPageShift : 0;
  GuestPageTable& table = GuestPages();
  if (paged) {
    bool all = true;
    for (u64 page = first; page <= last; page++) {
      const GuestPageTable::Page* p = table.Find(page << kPageShift);
      const u32 known = p ? p->readable.load(base::memory_order_relaxed) : 0;
      if (known == (gen | GuestPageTable::kUnreadable))
        return false;
      all &= known == gen;
    }
    if (all)
      return true;
  }
  // A fixed direct-mapped table: lookups with garbage descriptor addresses
  // made a hash map rehash itself to gigabytes.
  struct Entry {
    u64 address = 0;
    u64 bytes = 0;
    u64 generation = 0;
    bool readable = false;
  };
  constexpr u32 kSlots = 4096;
  static thread_local Entry cache[kSlots];
  const u64 span_gen =
      readable_gen ^ (ReadableSpanGeneration().load(base::memory_order_acquire)
                      << 32);
  Entry& slot =
      cache[((address >> 4) ^ (address >> 20) ^ (bytes * 0x9e3779b1u)) &
            (kSlots - 1)];
  if (slot.generation == span_gen && slot.address == address &&
      slot.bytes == bytes)
    return slot.readable;
  const bool readable = IsReadableRange(address, bytes);
  if (readable && paged) {
    for (u64 page = first; page <= last; page++)
      if (GuestPageTable::Page* p = table.At(page << kPageShift))
        p->readable.store(gen, base::memory_order_relaxed);
    return true;
  }
  if (!readable && paged && first == last)
    if (GuestPageTable::Page* p = table.At(first << kPageShift))
      p->readable.store(gen | GuestPageTable::kUnreadable,
                        base::memory_order_relaxed);
  slot = {address, bytes, span_gen, readable};
  return readable;
}

}  // namespace gpu
