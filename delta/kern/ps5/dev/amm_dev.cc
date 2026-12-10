/*
 * PS4Delta : PS4/PS5 emulation and research project
 *
 * PS5 /dev/a53mm (AMM). Every page in the window is backed by the shared
 * direct-memory memfd, so a remap keeps its bytes and a multimap aliases them.
 * Pages for a plain map come from the pool the title hands over with
 * giveDirectMemory(kAuto); PRT pages have no physical memory and read zero.
 * Command buffers run on the AMPR queues shared with APR.
 */

#include "kern/ps5/dev/amm_dev.h"

#include <sys/mman.h>
#include <cstring>

#include "base/containers/map.h"
#include "base/containers/pair.h"
#include "base/containers/vector.h"
#include "base/logging.h"
#include "base/math/value_bounds.h"
#include "base/threading/lock_guard.h"
#include "base/threading/mutex.h"
#include "guest/session.h"
#include "host_memory/host_memory.h"
#include "kern/lv2/error_table.h"
#include "kern/lv2/ps5/ampr.h"
#include "kern/lv2/sys_mem.h"
#include "kern/process.h"
#include "kern/ps4/dev/dma_dev.h"
#include "kern/ps5/dev/dma_dev.h"
#include "options/options.h"

namespace kern {
namespace {
DELTA_OPTION(bool, kAmmTrace, "DELTA_AMM_TRACE", false);

constexpr u64 kPage = 0x4000;
constexpr u64 k2MiB = 0x200000;
// Not in any binary; libSceAgc and libSceVdecCore treat [8 TiB, 15 TiB) as AMM
// memory, and the multimap band has to lie inside the window.
constexpr u64 kVaStart = 0x0000'0800'0000'0000ull;
constexpr u64 kVaEnd = 0x0000'1000'0000'0000ull;
constexpr u64 kMultimapStart = 0x0000'0f00'0000'0000ull;
constexpr u64 kMultimapEnd = kVaEnd;

constexpr int kErrOpcode = static_cast<int>(0x81912002);
constexpr int kErrFormat = static_cast<int>(0x81912004);
constexpr int kErrVaRange = static_cast<int>(0x81912008);
constexpr int kErrMapped = static_cast<int>(0x81912009);
constexpr int kErrOutOfPa = static_cast<int>(0x8191200a);
constexpr int kErrSize = static_cast<int>(0x8191200d);
constexpr int kErrNotMapped = static_cast<int>(0x81912011);

enum Op : u8 {
  kMap = 0x21,
  kUnmap = 0x22,
  kRemap = 0x23,
  kMultiMap = 0x24,
  kMapDirect = 0x25,
  kModifyProtect = 0x26,
  kRemapIntoPrt = 0x27,
  kUnmapToPrt = 0x28,
};

enum class Kind : u8 { kDirect, kPooled, kPrt };

struct Extent {
  u64 end;
  u64 dmem;  // physical offset of the extent's first page; unused for kPrt
  Kind kind;
};

// The giveDirectMemory(kAuto) pool, one reference count per 16 KiB page.
struct PoolChunk {
  u64 base;
  base::Vector<u16> refs;
};

struct Run {
  u64 dmem, size;
};

base::Mutex g_m;
base::Map<u64, Extent> g_extents;  // start -> extent, never overlapping
base::Vector<PoolChunk> g_pool;

const guest::SessionReset g_reset([] {
  base::LockGuard<base::Mutex> lk(g_m);
  guest::ResetResource(g_extents);
  guest::ResetResource(g_pool);
});

bool InWindow(u64 lo, u64 size) {
  return lo >= kVaStart && size <= kVaEnd - lo;
}

void PoolRef(u64 dmem, u64 size, int delta) {
  for (auto& c : g_pool) {
    const u64 end = c.base + c.refs.size() * kPage;
    if (dmem < c.base || dmem >= end)
      continue;
    for (u64 i = (dmem - c.base) / kPage, n = size / kPage; n--; ++i)
      c.refs[i] = static_cast<u16>(c.refs[i] + delta);
    return;
  }
}

// Takes `size` bytes of free pool pages, as few runs as the pool allows.
bool PoolTake(u64 size, base::Vector<Run>& runs) {
  u64 need = size / kPage;
  for (auto& c : g_pool) {
    for (u64 i = 0; i < c.refs.size() && need;) {
      if (c.refs[i]) {
        ++i;
        continue;
      }
      const u64 first = i;
      while (i < c.refs.size() && !c.refs[i] && i - first < need)
        ++i;
      runs.push_back({c.base + first * kPage, (i - first) * kPage});
      need -= i - first;
    }
    if (!need)
      break;
  }
  // A title may map before handing AMM any pool: grow it
  // from direct memory.
  if (need) {
    const u64 bytes = (need * kPage + k2MiB - 1) & ~(k2MiB - 1);
    u64 off = 0;
    if (AllocateDirectMemory(0, 0, bytes, k2MiB, 0, &off) < 0) {
      BASE_LOGW("amm", "out of direct memory growing the pool by {:#x}",
                bytes);
      runs.clear();
      return false;
    }
    PoolChunk c{off, {}};
    c.refs.resize(bytes / kPage);
    g_pool.push_back(base::move(c));
    runs.push_back({off, need * kPage});
  }
  for (const Run& r : runs)
    PoolRef(r.dmem, r.size, 1);
  return true;
}

// Makes `at` an extent boundary.
void Split(u64 at) {
  auto it = g_extents.upper_bound(at);
  if (it == g_extents.begin())
    return;
  --it;
  const u64 start = it->first;
  Extent& e = it->second;
  if (at <= start || at >= e.end)
    return;
  Extent tail{e.end, e.kind == Kind::kPrt ? 0 : e.dmem + (at - start), e.kind};
  e.end = at;
  g_extents.insert(at, tail);
}

bool AnyMapped(u64 lo, u64 hi) {
  auto it = g_extents.upper_bound(lo);
  if (it != g_extents.begin()) {
    auto prev = it;
    --prev;
    if (prev->second.end > lo)
      return true;
  }
  return it != g_extents.end() && it->first < hi;
}

// True when [lo, hi) is wholly covered by extents with physical memory.
bool Backed(u64 lo, u64 hi) {
  Split(lo);
  Split(hi);
  u64 at = lo;
  for (auto it = g_extents.lower_bound(lo);
       it != g_extents.end() && it->first < hi; ++it) {
    if (it->first != at || it->second.kind == Kind::kPrt)
      return false;
    at = it->second.end;
  }
  return at == hi;
}

bool HostMapDmem(u64 va, u64 size, u64 dmem, u32 prot) {
  return sys_mmap_dmem(reinterpret_cast<void*>(va), size,
                       static_cast<int>(prot), MFlags::kFixed, 0,
                       static_cast<i64>(dmem)) >= 0;
}

bool HostMapZero(u64 va, u64 size) {
  void* p =
      ::mmap(reinterpret_cast<void*>(va), size, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
  return p != MAP_FAILED;
}

void HostRelease(u64 va, u64 size) {
  ::mmap(reinterpret_cast<void*>(va), size, PROT_NONE,
         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
  if (auto* proc = Process::GetActive())
    proc->GetVma().Remove(reinterpret_cast<u8*>(va), size);
  ForgetDmemVa(reinterpret_cast<u8*>(va), size);
}

// Drops every extent in [lo, hi); pool pages go back once nothing maps them.
void Release(u64 lo, u64 hi, bool unref) {
  Split(lo);
  Split(hi);
  for (auto it = g_extents.lower_bound(lo);
       it != g_extents.end() && it->first < hi;) {
    const Extent& e = it->second;
    if (unref && e.kind == Kind::kPooled)
      PoolRef(e.dmem, e.end - it->first, -1);
    it = g_extents.erase(it);
  }
  HostRelease(lo, hi - lo);
}

// Pool pages come back holding what their last mapping left; a fresh mapping
// reads zero.
int MapPooled(u64 va, u64 size, u32 prot) {
  base::Vector<Run> runs;
  if (!PoolTake(size, runs))
    return kErrOutOfPa;
  for (const Run& r : runs) {
    ZeroDirectMemory(r.dmem, r.size);
    if (!HostMapDmem(va, r.size, r.dmem, prot))
      return kErrOutOfPa;
    g_extents.insert(va, {va + r.size, r.dmem, Kind::kPooled});
    va += r.size;
  }
  return 0;
}

// Maps the physical pages behind [src, src + size) again at dst.
int Alias(u64 dst, u64 src, u64 size, u32 prot, bool move) {
  if (!Backed(src, src + size))
    return kErrNotMapped;
  base::Vector<base::Pair<u64, Extent>> parts;
  for (auto it = g_extents.lower_bound(src);
       it != g_extents.end() && it->first < src + size; ++it)
    parts.push_back({it->first, it->second});
  if (move) {
    for (const auto& p : parts)
      g_extents.erase(p.first);
    HostRelease(src, size);
  }
  for (const auto& p : parts) {
    const u64 at = dst + (p.first - src), len = p.second.end - p.first;
    if (!HostMapDmem(at, len, p.second.dmem, prot))
      return kErrOutOfPa;
    g_extents.insert(at, {at + len, p.second.dmem, p.second.kind});
    if (!move && p.second.kind == Kind::kPooled)
      PoolRef(p.second.dmem, len, 1);
  }
  return 0;
}

// Gives every PRT page in [lo, hi) physical memory.
int CommitPrt(u64 lo, u64 hi, u32 prot) {
  Split(lo);
  Split(hi);
  base::Vector<base::Pair<u64, u64>> prt;
  for (auto it = g_extents.lower_bound(lo);
       it != g_extents.end() && it->first < hi; ++it)
    if (it->second.kind == Kind::kPrt)
      prt.push_back({it->first, it->second.end});
  for (const auto& r : prt) {
    g_extents.erase(r.first);
    if (const int err = MapPooled(r.first, r.second - r.first, prot))
      return err;
  }
  return 0;
}

// Layout "A" (map, modifyProtect): pages at bits 2..28 of the size dword.
u64 SizeA(u32 dw) {
  return u64((dw >> 2) & 0x7ffffff) * kPage;
}
// Layouts "B" (mapDirect, unmap, unmapToPrt) and "C" (remap, multiMap): pages
// from bit 5.
u64 SizeBC(u32 dw) {
  return u64(dw >> 5) * kPage;
}
u64 Va(u32 dw, u32 high) {
  return u64(dw) * kPage | u64(high & 3) << 46;
}

int Command(const u32* c, u32 n) {
  const u32 hdr = c[0];
  const u8 op = static_cast<u8>(hdr);
  const u32 prot = (hdr >> 12) & 0x3ff & ~0x8u;
  const bool prt = (hdr & 0x8000) != 0;
  base::LockGuard<base::Mutex> lk(g_m);
  switch (op) {
    case kMap:
    case kMapDirect:
    case kUnmap:
    case kUnmapToPrt:
    case kModifyProtect: {
      if (n < 3)
        return kErrFormat;
      const u64 va = Va(c[1], c[2]);
      const bool layout_a = op == kMap || op == kModifyProtect;
      const u64 size = layout_a ? SizeA(c[2]) : SizeBC(c[2]);
      if (!size)
        return kErrSize;
      if (!InWindow(va, size))
        return kErrVaRange;
      if (op == kUnmap) {
        Release(va, va + size, true);
        return 0;
      }
      if (op == kUnmapToPrt) {
        Release(va, va + size, true);
        HostMapZero(va, size);
        g_extents.insert(va, {va + size, 0, Kind::kPrt});
        return 0;
      }
      if (op == kModifyProtect) {
        // CPU protection is not enforced; setting the memory type over PRT
        // pages (allocatePaForPrt) commits them.
        if (n < 4)
          return kErrFormat;
        return (c[2] >> 30) & 1 ? CommitPrt(va, va + size, prot) : 0;
      }
      if (AnyMapped(va, va + size))
        return kErrMapped;
      if (op == kMapDirect) {
        if (n < 4)
          return kErrFormat;
        const u64 dmem = u64(c[3] & 0x3ffffff) * kPage;
        if (!HostMapDmem(va, size, dmem, prot))
          return kErrOutOfPa;
        g_extents.insert(va, {va + size, dmem, Kind::kDirect});
        return 0;
      }
      if (prt) {
        HostMapZero(va, size);
        g_extents.insert(va, {va + size, 0, Kind::kPrt});
        return 0;
      }
      return MapPooled(va, size, prot);
    }
    case kRemap:
    case kMultiMap:
    case kRemapIntoPrt: {
      if (n < 4)
        return kErrFormat;
      const u64 dst = Va(c[1], c[3]);
      const u64 src = Va(c[2], c[3] >> 2);
      const u64 size = SizeBC(c[3]);
      if (!size)
        return kErrSize;
      if (!InWindow(dst, size) || !InWindow(src, size))
        return kErrVaRange;
      if (op == kMultiMap &&
          (dst < kMultimapStart || dst + size > kMultimapEnd))
        return kErrVaRange;
      if (op == kRemapIntoPrt) {
        Split(dst);
        Split(dst + size);
        for (auto it = g_extents.lower_bound(dst);
             it != g_extents.end() && it->first < dst + size;) {
          if (it->second.kind != Kind::kPrt)
            return kErrMapped;
          it = g_extents.erase(it);
        }
      } else if (AnyMapped(dst, dst + size)) {
        return kErrMapped;
      }
      return Alias(dst, src, size, prot, op != kMultiMap);
    }
    default:
      return kErrOpcode;
  }
}

int Execute(const u32* cmd, u32 ndw, u32* err_dw) {
  for (u32 pos = 0; pos < ndw;) {
    *err_dw = pos;
    const u32* c = cmd + pos;
    const u32 n = ((c[0] >> 8) & 0xf) + 1;
    if (pos + n > ndw)
      return static_cast<int>(0x81912001);
    pos += n;
    const u8 op = static_cast<u8>(c[0]);
    const int err = op >= kMap && op <= kUnmapToPrt ? Command(c, n)
                                                    : AmprCommonCommand(c, n);
    if (kAmmTrace)
      BASE_LOGI("amm", "op {:#x} dw {:#x} {:#x} {:#x} {:#x} -> {:#x}", op, c[0],
                n > 1 ? c[1] : 0, n > 2 ? c[2] : 0, n > 3 ? c[3] : 0,
                static_cast<u32>(err));
    if (err)
      return err;
  }
  return 0;
}

bool ValidGuest(const void* p, size_t n) {
  return p && host_memory::IsMemoryRangeMapped(p, n);
}

i32 Err(SysError e) {
  return -static_cast<i32>(e);
}

struct GiveDirect {
  i64 search_start, search_end;
  u64 size, align;
  u32 usage;
  u32 pad;
  u64* offset;
};
static_assert(sizeof(GiveDirect) == 0x30);

struct Submit {
  u32 priority;
  u32 pad0;
  const u32* cmd;
  u32 ndw;
  u32 pad1;
  u32* result;
  u32* id;
  u32 flag;
  u32 pad2;
};
static_assert(sizeof(Submit) == 0x30);

i32 GiveDirectMemory(GiveDirect& a) {
  if (!a.size || a.size % k2MiB || a.align % k2MiB || a.usage > 1)
    return Err(SysError::eINVAL);
  if (!ValidGuest(a.offset, 8))
    return Err(SysError::eFAULT);
  u64 off = 0;
  const int r = AllocateDirectMemory(static_cast<u64>(a.search_start),
                                     static_cast<u64>(a.search_end), a.size,
                                     a.align ? a.align : k2MiB, 0, &off);
  if (r == -12)
    return Err(SysError::eAGAIN);
  if (r < 0)
    return r;
  if (a.usage == 1) {
    base::LockGuard<base::Mutex> lk(g_m);
    PoolChunk c{off, {}};
    c.refs.resize(a.size / kPage);
    g_pool.push_back(base::move(c));
  }
  *a.offset = off;
  if (kAmmTrace)
    BASE_LOGI("amm", "giveDirectMemory {:#x} bytes usage {} -> {:#x}", a.size,
              a.usage, off);
  return 0;
}

i32 SubmitBuffer(const Submit& a) {
  if (a.priority > 2 || !a.ndw || (reinterpret_cast<uintptr_t>(a.cmd) & 3))
    return Err(SysError::eINVAL);
  return AmprEnqueue(Execute, a.cmd, a.ndw, kAmmQueueBase + a.priority,
                     a.id != nullptr, a.result, a.id);
}

void FillStats(u8* s) {
  u64 free_bytes = 0;
  {
    base::LockGuard<base::Mutex> lk(g_m);
    for (const auto& c : g_pool)
      for (u16 r : c.refs)
        free_bytes += r ? 0 : kPage;
  }
  const u16 entries = 0x4000;
  std::memcpy(s + 8, &entries, 2);
  std::memset(s + 0xa, 0, 6);
  const u32 bits =
      7u | static_cast<u32>(base::Min<u64>(free_bytes / k2MiB, 0xffff)) << 16;
  std::memcpy(s + 0x10, &bits, 4);
}
}  // namespace

void FillAmmParam(u64* param) {
  param[1] = kVaStart;
  param[2] = kVaEnd;
  param[3] = kMultimapStart;
  param[4] = kMultimapEnd;
  param[5] = 0;
  param[6] = 0;
}

i32 AmmDevice::Ioctl(u32 command, void* args) {
  if (!ValidGuest(args, (command >> 16) & 0x1fff))
    return Err(SysError::eFAULT);
  switch (command) {
    case 0xc038ac06:  // mm param
      FillAmmParam(static_cast<u64*>(args));
      return 0;
    case 0xc030ac02:
      return GiveDirectMemory(*static_cast<GiveDirect*>(args));
    case 0xc030ac03:
      return SubmitBuffer(*static_cast<const Submit*>(args));
    case 0xc004ac0d:
      return AmprWait(*static_cast<const u32*>(args));
    case 0xc018ac10: {  // usage stats
      auto* s = static_cast<u8*>(args);
      u64 size;
      std::memcpy(&size, s, 8);
      if (size != 0x18)
        return Err(SysError::eINVAL);
      FillStats(s);
      return 0;
    }
    case 0xc004ac11:  // page-table pool notification threshold
    case 0xc018ac0e:  // register a range for decoder/encoder access
    case 0xc018ac15:  // AGC semaphore memory
      return 0;
    default:
      return Device::Ioctl(command, args);
  }
}


bool DescribeAmmAddress(u64 va, char* out, size_t out_size) {
  if (va < kVaStart || va >= kVaEnd || !g_m.try_lock())
    return false;
  const auto unlock = [] { g_m.unlock(); };
  auto it = g_extents.upper_bound(va);
  if (it == g_extents.begin()) {
    unlock();
    return false;
  }
  --it;
  if (va >= it->second.end) {
    unlock();
    std::snprintf(out, out_size, "AMM window, nothing mapped");
    return true;
  }
  const Extent& e = it->second;
  const char* kind = e.kind == Kind::kPrt      ? "prt"
                     : e.kind == Kind::kPooled ? "pooled"
                                               : "direct";
  const u64 page = e.kind == Kind::kPrt
                       ? 0
                       : e.dmem + ((va - it->first) & ~(kPage - 1));
  int n = std::snprintf(out, out_size, "AMM %s extent %#llx-%#llx", kind,
                        (unsigned long long)it->first,
                        (unsigned long long)e.end);
  if (e.kind != Kind::kPrt) {
    n += std::snprintf(out + n, out_size - n, " page dmem %#llx",
                       (unsigned long long)page);
    // Any other VA backed by the same physical page.
    for (const auto& [start, other] : g_extents) {
      if (&other == &e || other.kind == Kind::kPrt || page < other.dmem ||
          page >= other.dmem + (other.end - start) ||
          n >= static_cast<int>(out_size) - 48)
        continue;
      n += std::snprintf(out + n, out_size - n, " also at %#llx",
                         (unsigned long long)(start + (page - other.dmem)));
    }
  }
  unlock();
  return true;
}

}  // namespace kern
