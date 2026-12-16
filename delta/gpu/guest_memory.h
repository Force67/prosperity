/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

#if !defined(_WIN32)
// No longer needed here; kept for the files that still get them through this
// header.
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif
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

// Probes of the host's view of guest memory, without faulting: whether every
// byte of [address, address+bytes) can be read, or also written. Pages the
// write tracker armed count as writable. guest_memory_posix.cc and
// guest_memory_win.cc ask the OS.
bool IsReadableMapping(u64 address, u64 bytes);
bool IsReadableRange(u64 address, u64 bytes);
bool IsWritableRange(u64 address, u64 bytes);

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
