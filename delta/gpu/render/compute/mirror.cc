/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "gpu/render/compute/internal.h"
#include "host_memory/host_memory.h"

#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>
#include <cstring>

#include "base/algorithm.h"
#include "base/containers/array.h"
#include "base/logging.h"
#include "base/math/value_bounds.h"
#include "gpu/gcn/gcn_abi.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/utility_shaders.h"
#include "gpu/guest_memory.h"
#include "gpu/render/frame.h"
#include "gpu/render/memory/guest_direct.h"
#include "gpu/render/image/render_target.h"
#include "gpu/render/image/texture_cache.h"
#include "gpu/render/memory/upload_ring.h"
#include "gpu/rhi/write_journal.h"
#include "gpu/write_tracker.h"
#include "guest/session.h"
#include "profile/profile.h"

namespace gpu::render {

constexpr u64 kMirrorImport = 2ull << 20;

rhi::Buffer* Mirror() {
  if (!g_cs.mirror_tried) {
    g_cs.mirror_tried = true;
    rhi::BufferDesc desc;
    desc.size = kMirrorSize;
    desc.sparse = true;
    desc.usage = rhi::kBufferStorage | rhi::kBufferUniform |
                 rhi::kBufferCopySrc | rhi::kBufferCopyDst |
                 rhi::kBufferAddress | rhi::kBufferIndirect |
                 rhi::kBufferVertex | rhi::kBufferIndex;
    desc.name = "guest mirror";
    if (Device().caps().sparse_buffer)
      g_cs.mirror = CreateBuffer(Pool::kMirror, desc);
    BASE_LOGI("mirror", "guest mirror {:#x}+{:#x}, {:#x}+{:#x}: {}",
              kMirrorPs4Base, kMirrorLowWindow, kMirrorPs5Base, kMirrorWindow,
              g_cs.mirror ? "up" : "unavailable");
  }
  return g_cs.mirror;
}

namespace {
// Ranges the guest remapped, queued by its threads for the render thread.
base::Mutex g_remapped_lock;
base::Vector<base::Pair<u64, u64>> g_remapped;
base::Atomic<bool> g_remapped_any{false};

// A cached import still pins the pages the range had when it was created: a
// remap gives the guest new pages (and an unmap's discard waits on the pin),
// so the import is dropped and the next use imports what is there now. A
// chunk an owned block still copies through keeps its import.
void RetireRemappedImports() {
  if (!g_remapped_any.exchange(false, base::memory_order_acq_rel))
    return;
  base::Vector<base::Pair<u64, u64>> remapped;
  {
    base::LockGuard<base::Mutex> lock(g_remapped_lock);
    remapped.swap(g_remapped);
  }
  for (const auto& [base, end] : remapped) {
    for (u64 chunk = base & ~(kMirrorImport - 1); chunk < end;
         chunk += kMirrorImport) {
      const auto found = g_cs.mirror_imports.find(chunk);
      if (found == g_cs.mirror_imports.end())
        continue;
      bool owned = false;
      for (u64 block = chunk; block < chunk + kMirrorImport && !owned;
           block += kMirrorBlock)
        owned = InMirror(block) && OwnAt(block).state.load() != 0;
      if (owned)
        continue;
      if (found->second)
        g_cs.frame_retired.push_back(found->second);
      g_cs.mirror_imports.erase(found);
    }
  }
}
}  // namespace

void MirrorNoteRemapped(u64 base, u64 bytes) {
  if (!bytes)
    return;
  base::LockGuard<base::Mutex> lock(g_remapped_lock);
  if (g_remapped.size() < 65536)
    g_remapped.push_back({base, base + bytes});
  g_remapped_any.store(true, base::memory_order_release);
}

rhi::Buffer* MirrorImport(u64 address, u64* import_base) {
  RetireRemappedImports();
  u64 offset = 0, bytes = 0;
  if (auto* direct = DirectImportAt(address, &offset, &bytes);
      direct && direct->desc().host_pointer &&
      bytes == direct->desc().size - offset) {
    *import_base = address - offset;
    return direct;
  }
  const u64 chunk = address & ~(kMirrorImport - 1);
  auto found = g_cs.mirror_imports.find(chunk);
  if (found == g_cs.mirror_imports.end()) {
    rhi::Buffer* buf = nullptr;
    const rhi::Caps& caps = Device().caps();
    if (caps.host_import && gpu::IsWritableRange(chunk, kMirrorImport)) {
      DELTA_ZONE("mirror.import");
      GuestWriteTracker().Release(chunk, kMirrorImport);
      rhi::BufferDesc desc;
      desc.size = kMirrorImport;
      desc.usage =
          rhi::kBufferStorage | rhi::kBufferCopyDst | rhi::kBufferCopySrc;
      desc.host_pointer = reinterpret_cast<void*>(chunk);
      buf = CreateBuffer(Pool::kMirror, desc);
    }
    found = g_cs.mirror_imports.insert_or_assign(chunk, buf).first;
  }
  if (found->second) {
    *import_base = chunk;
    return found->second;
  }
  *import_base = address & ~(kGuestPageImport - 1);
  return ImportGuestPage(*import_base);
}

bool MirrorEligible(const ComputeInfo::Res& r, u64 bytes) {
  // Later bindings have no push word for an alignment bias. Stage these
  // views at offset zero instead of rejecting the whole dispatch.
  if (r.binding >= gcn::kCsBoundWords &&
      r.base % base::Max(Device().caps().storage_offset_alignment, 4u))
    return false;
  return kMirror && !r.zero_fill && !r.image_staging && bytes &&
         MirrorCovers(r.base, bytes) && !(r.base & 3) && Mirror();
}

const char* StagedWhy(const ComputeInfo::Res& r) {
  const u64 bytes = r.guest_size ? r.guest_size : r.size;
  const u64 span = base::Max<u64>(bytes, (r.size + 3) & ~u64(3));
  if (r.zero_fill)
    return "zero-fill";
  if (r.image_staging)
    return "image";
  if (!kMirror || !Mirror())
    return "no-mirror";
  if (!MirrorCovers(r.base, span))
    return "outside-mirror";
  if (r.base & 3)
    return "unaligned";
  if (CsRangeDirtyOverlapping(r.base, span))
    return "dirty-range";
  for (u64 block = r.base & ~(kMirrorBlock - 1); block < r.base + span;
       block += kMirrorBlock)
    if (MirrorOwned(block))
      return "owned-block";
  if (MirrorHoldsNewest(r.base, span))
    return "mirror-newest";
  if (SplitsMemory())
    return "split-memory";
  return "import-failed";
}

bool MirrorCopy(u64 base,
                u64 bytes,
                bool to_guest,
                rhi::CommandList* list = nullptr) {
  base::Vector<base::Pair<rhi::Buffer*, base::Pair<u64, u64>>> pieces;
  for (u64 at = base; at < base + bytes;) {
    u64 import_base = 0;
    rhi::Buffer* import = MirrorImport(at, &import_base);
    if (!import)
      return false;
    const u64 end = base::Min(base + bytes, import_base + import->desc().size);
    pieces.push_back({import, {at, end}});
    at = end;
  }
  if (!list)
    list = g_cs.list;
  if (to_guest)
    host_memory::NoteEmulatorWrite(base, bytes, "mirror-to-guest");
  list->ProfileBegin(to_guest ? 3 : 16);
  list->Barrier(kAccessComputeRW | kAccessCopyRW, rhi::kAccessCopyWrite);
  for (const auto& [import, span] : pieces) {
    u64 import_base = 0;
    MirrorImport(span.first, &import_base);
    const u64 n = span.second - span.first;
    if (to_guest)
      list->CopyBuffer(import, span.first - import_base, g_cs.mirror,
                       MirrorOffset(span.first), n);
    else
      list->CopyBuffer(g_cs.mirror, MirrorOffset(span.first), import,
                       span.first - import_base, n);
  }
  list->Barrier(rhi::kAccessCopyWrite, kAccessAll | rhi::kAccessHostRead);
  list->ProfileEnd();
  return true;
}

bool GuestImportable(u64 base, u64 bytes) {
  for (u64 at = base; at < base + bytes;) {
    u64 import_base = 0;
    rhi::Buffer* import = MirrorImport(at, &import_base);
    if (!import)
      return false;
    at = base::Min(base + bytes, import_base + import->desc().size);
  }
  return true;
}

bool RecordGuestRead(rhi::CommandList* list,
                     u64 base,
                     u64 bytes,
                     rhi::Buffer* dst,
                     u64 dst_off) {
  const auto owned = [](u64 at) {
    return InMirror(at) && MirrorOwned(at & ~(kMirrorBlock - 1));
  };
  const auto block_end = [&](u64 at) {
    return base::Min(base + bytes, (at & ~(kMirrorBlock - 1)) + kMirrorBlock);
  };
  const auto direct = [](u64 at, u64 end) {
    for (u64 offset, n; at < end; at += n)
      if (!DirectImportAt(at, &offset, &n))
        return false;
    return true;
  };
  // kHole: an unmapped block of a partly resident (sparse) resource.
  enum Source { kMirrorSource, kImport, kDirect, kUpload, kHole };
  const auto source = [&](u64 at) {
    if (owned(at))
      return kMirrorSource;
    if (!gpu::IsReadableRangeCached(at, block_end(at) - at))
      return kHole;
    if (GuestImportable(at, block_end(at) - at))
      return kImport;
    return direct(at, block_end(at)) ? kDirect : kUpload;
  };
  list->Barrier(kAccessComputeRW | kAccessCopyRW, kAccessCopyRW);
  for (u64 at = base; at < base + bytes;) {
    const Source from = source(at);
    u64 end = block_end(at);
    while (end < base + bytes && source(end) == from)
      end = block_end(end);
    const u64 n = end - at;
    if (from == kHole) {
      const u64 lo = (dst_off + at - base + 3) & ~u64(3);
      const u64 hi = (dst_off + end - base) & ~u64(3);
      if (hi > lo)
        list->FillBuffer(dst, lo, hi - lo, 0);
    } else if (from == kMirrorSource) {
      list->CopyBuffer(dst, dst_off + at - base, g_cs.mirror, MirrorOffset(at),
                       n);
    } else if (from == kImport) {
      for (u64 piece = at; piece < end;) {
        u64 import_base = 0;
        rhi::Buffer* import = MirrorImport(piece, &import_base);
        const u64 to = base::Min(end, import_base + import->desc().size);
        list->CopyBuffer(dst, dst_off + piece - base, import,
                         piece - import_base, to - piece);
        piece = to;
      }
    } else if (from == kDirect) {
      for (u64 piece = at, offset, len; piece < end; piece += len) {
        rhi::Buffer* import = DirectImportAt(piece, &offset, &len);
        len = base::Min(len, end - piece);
        list->CopyBuffer(dst, dst_off + piece - base, import, offset, len);
      }
    } else {
      if (!gpu::IsReadableRange(at, n))
        return false;
      TextureUploadSlice upload;
      if (!AllocateTextureUpload(g_frame.slot_idx, n, 16, upload)) {
        rhi::BufferDesc desc;
        desc.size = n;
        desc.usage = rhi::kBufferCopySrc;
        desc.memory = rhi::MemoryKind::kUpload;
        rhi::Buffer* own = CreateBuffer(Pool::kMirror, desc);
        if (!own || !own->mapped())
          return false;
        g_cs.frame_retired.push_back(own);
        upload = {own, 0, static_cast<u8*>(own->mapped())};
      }
      std::memcpy(upload.map, reinterpret_cast<const void*>(at), n);
      list->CopyBuffer(dst, dst_off + at - base, upload.buffer, upload.offset,
                       n);
    }
    at = end;
  }
  if (g_cs.batch_open && !g_cs.batches[g_cs.batch_cur].in_frame)
    g_cs.chunk_needs_batch = true;
  return true;
}


constexpr u32 kOwnMaxFaults = 4;
u64 g_capped_block[512];
int g_capped_frame[512];
base::Atomic<u32> g_capped_n{0};

OwnBlock& OwnAt(u64 block) {
  // Fault handlers on any thread can get here first; exactly one table wins.
  OwnBlock* own = __atomic_load_n(&g_cs.own, __ATOMIC_ACQUIRE);
  if (!own) {
    void* p =
        mmap(nullptr, kOwnBlocks * sizeof(OwnBlock), PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (__atomic_compare_exchange_n(&g_cs.own, &own, static_cast<OwnBlock*>(p),
                                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
      own = static_cast<OwnBlock*>(p);
    else
      munmap(p, kOwnBlocks * sizeof(OwnBlock));
  }
  return own[MirrorOffset(block) / kMirrorBlock];
}

void MirrorReportCapped() {
  static u32 printed = 0;
  const u32 n =
      base::Min<u32>(g_capped_n.load(base::memory_order_relaxed), 512);
  for (; printed < n; printed++)
    BASE_LOGI("csmirror", "block {:#x} unownable after {} faults at frame {}",
              (unsigned long)g_capped_block[printed], kOwnMaxFaults,
              g_capped_frame[printed]);
}

bool MirrorOwned(u64 block) {
  return g_cs.own && InMirror(block) &&
         OwnAt(block).state.load(base::memory_order_acquire) != 0;
}

u64 MirrorOwnedStamp(u64 first, u64 end) {
  if (!g_cs.own || first >= end)
    return 0;
  u64 stamp = 1;
  for (u64 block = first & ~(kMirrorBlock - 1); block < end;
       block += kMirrorBlock) {
    if (!InMirror(block))
      return 0;
    const OwnBlock& o = OwnAt(block);
    if (!(o.state.load(base::memory_order_acquire) & kOwnProtected))
      return 0;
    stamp = stamp * 0x100000001b3ull + block +
            o.faults.load(base::memory_order_relaxed);
  }
  return stamp;
}

bool InMirror(u64 address) {
  return MirrorOffset(address) != kNotMirrored;
}

namespace {
// Notes the pages of mirror offsets [lo, hi) a commit bound, under their
// backing blocks, for TrimMirror.
void NoteMirrorPages(u64 lo, u64 hi, u64 page) {
  rhi::Device& device = Device();
  const u64 sparse = device.caps().sparse_page;
  for (u64 at = lo & ~(page - 1); at < hi; at += page) {
    if (g_cs.mirror_pages.count(at))
      continue;
    u32 last = ~0u;
    for (u64 piece = at; piece < at + page; piece += sparse) {
      u32 block = 0, pages = 0;
      if (!device.SparseBacking(g_cs.mirror, piece, &block, &pages) ||
          block == last)
        continue;
      g_cs.mirror_backings[block].pages.push_back(at);
      last = block;
    }
    if (last != ~0u)
      g_cs.mirror_pages.insert(at);
  }
}
}  // namespace

namespace {
void NoteProt(OwnBlock& o, u8 op) {
  o.last_prot.store(op, base::memory_order_relaxed);
  o.last_prot_frame.store(g_frame.num, base::memory_order_relaxed);
}

// Signal-safe: the kernel reports EFAULT for a page this process can't read.
bool PageReadable(u64 address) {
  u8 byte;
  iovec local{&byte, 1};
  iovec remote{reinterpret_cast<void*>(address), 1};
  return ::process_vm_readv(::getpid(), &local, 1, &remote, 1, 0) == 1;
}

// Two threads fault on one protected block: the second can reach its handler
// after the first reopened it, find nothing to resolve, and must just retry.
// Bounded, so a fault the mirror can't explain still dies.
bool MirrorFaultRaced(u64 page) {
  static thread_local u64 last = 0;
  static thread_local u32 repeats = 0;
  repeats = page == last ? repeats + 1 : 0;
  last = page;
  if (!InMirror(page))
    return repeats < 4096 && PageReadable(page);
  const u64 block = page & ~(kMirrorBlock - 1);
  // Reopened, or already owned again by the next protect: either way the
  // retried access reaches a resolvable state. A protect takes Busy before
  // its mprotect, so the state is read after the page: an unreadable page
  // with the block neither Busy nor Protected is reopened by then.
  const bool readable = PageReadable(page);
  const u64 s = OwnAt(block).state.load(base::memory_order_acquire);
  if (repeats < 4096 &&
      (readable || (s & (kOwnBusy | kOwnProtected)) || PageReadable(page)))
    return true;
  // About to become a crash: say what the mirror believed about the block.
  bool queued = false;
  for (u64 b : g_cs.own_unsubmitted)
    queued = queued || b == block;
  BASE_LOGW("csmirror",
            "unresolved fault in block {:#x}: state={:#x} (protected={} "
            "pending={} busy={} submission={}) queued={} protecting={}/{} "
            "resolves={} retries={} last-prot={} at frame {} (now {})",
            (unsigned long)block, (unsigned long)s, (s & kOwnProtected) != 0,
            (s & kOwnPending) != 0, (s & kOwnBusy) != 0,
            (unsigned long)(s & kOwnSubmission), queued,
            g_cs.own_protecting.size(), g_cs.own_unsubmitted.size(),
            g_mirror_resolves.load(base::memory_order_relaxed), repeats,
            OwnAt(block).last_prot.load() == 1   ? "protect"
            : OwnAt(block).last_prot.load() == 2 ? "resolve"
            : OwnAt(block).last_prot.load() == 3 ? "forget"
                                                 : "none",
            OwnAt(block).last_prot_frame.load(), g_frame.num);
  return false;
}
}  // namespace

bool MirrorResolve(u64 first, u64 end) {
  if (!g_cs.own)
    return false;
  bool resolved = false;
  for (u64 block = first & ~(kMirrorBlock - 1); block < end;
       block += kMirrorBlock) {
    if (!InMirror(block))
      continue;
    OwnBlock& o = OwnAt(block);
    for (;;) {
      u64 s = o.state.load(base::memory_order_acquire);
      // MirrorProtectSubmitted holds Busy across its mprotect and sets
      // Protected only after, so a fault in that window must wait for it.
      if (s & kOwnBusy)
        continue;
      if (!(s & kOwnProtected))
        break;
      if (!o.state.compare_exchange_weak(s, s | kOwnBusy,
                                         base::memory_order_acq_rel))
        continue;
      for (u32 i = 0; i < o.spans; i++) {
        host_memory::NoteEmulatorWrite(block + o.lo[i], o.hi[i] - o.lo[i],
                                       "mirror-copyback");
        Device().CopyAfter(g_cs.mirror, MirrorOffset(block) + o.lo[i], o.import,
                           o.import_offset + o.lo[i], o.hi[i] - o.lo[i],
                           s & kOwnSubmission);
      }
      ::mprotect(reinterpret_cast<void*>(block), kMirrorBlock,
                 PROT_READ | PROT_WRITE | PROT_EXEC);
      NoteProt(o, 2);
      WriteTracker::OpenedByOwner(block, block + kMirrorBlock);
      if (!(o.state.load(base::memory_order_acquire) & kOwnPending)) {
        DirectRestore(block);
        o.spans = 0;
      }
      o.cpu_dirty.store(1, base::memory_order_relaxed);
      if (o.faults.fetch_add(1, base::memory_order_relaxed) + 1 ==
          kOwnMaxFaults) {
        const u32 i = g_capped_n.fetch_add(1, base::memory_order_relaxed);
        if (i < 512) {
          g_capped_block[i] = block;
          g_capped_frame[i] = g_frame.num;
        }
      }
      g_mirror_resolves.fetch_add(1, base::memory_order_relaxed);
      // MirrorOwn may have queued the block since `s` was read; dropping its
      // pending bit would queue it twice and spin MirrorProtectSubmitted.
      if (o.state.fetch_and(kOwnPending, base::memory_order_acq_rel) &
          kOwnPending)
        o.reopened.store(1, base::memory_order_release);
      resolved = true;
      break;
    }
  }
  return resolved;
}

void MirrorForget(u64 base, u64 bytes) {
  if (!g_cs.own || !bytes)
    return;
  const u64 end = base + bytes;
  for (u64 block = base & ~(kMirrorBlock - 1); block < end;
       block += kMirrorBlock) {
    if (!InMirror(block))
      continue;
    OwnBlock& o = OwnAt(block);
    u64 s;
    for (;;) {
      s = o.state.load(base::memory_order_acquire);
      if (!s)
        break;
      if (!(s & kOwnBusy) && o.state.compare_exchange_weak(
                                 s, s | kOwnBusy, base::memory_order_acq_rel))
        break;
    }
    if (!s)
      continue;
    // Offsets of the remapped part within the block; the rest is untouched.
    const u32 cut_lo = static_cast<u32>(base::Max(block, base) - block);
    const u32 cut_hi =
        static_cast<u32>(base::Min(block + kMirrorBlock, end) - block);
    if (s & kOwnProtected) {
      const auto copy_back = [&](u32 lo, u32 hi) {
        if (lo >= hi)
          return;
        host_memory::NoteEmulatorWrite(block + lo, hi - lo, "mirror-forget");
        Device().CopyAfter(g_cs.mirror, MirrorOffset(block) + lo, o.import,
                           o.import_offset + lo, hi - lo, s & kOwnSubmission);
      };
      for (u32 i = 0; i < o.spans; i++) {
        copy_back(o.lo[i], base::Min(o.hi[i], cut_lo));
        copy_back(base::Max(o.lo[i], cut_hi), o.hi[i]);
      }
      if (cut_lo)
        ::mprotect(reinterpret_cast<void*>(block), cut_lo,
                   PROT_READ | PROT_WRITE | PROT_EXEC);
      if (cut_hi < kMirrorBlock)
        ::mprotect(reinterpret_cast<void*>(block + cut_hi),
                   kMirrorBlock - cut_hi, PROT_READ | PROT_WRITE | PROT_EXEC);
    }
    NoteProt(o, 3);
    DirectRestore(block);
    o.state.store(0, base::memory_order_release);
  }
}

bool MirrorOwnsAny(u64 first, u64 end) {
  if (!g_cs.own || first >= end ||
      (first >= kMirrorLowWindow &&
       (end <= kMirrorPs5Base || first >= kMirrorPs5Base + kMirrorWindow)))
    return false;
  for (u64 block = first & ~(kMirrorBlock - 1); block < end;
       block += kMirrorBlock)
    if (InMirror(block) && MirrorOwned(block))
      return true;
  return false;
}

bool MirrorUsesImport(rhi::Buffer* buffer) {
  const u64 first = reinterpret_cast<u64>(buffer->desc().host_pointer);
  const u64 end = first + buffer->desc().size;
  if (!MirrorOwnsAny(first, end))
    return false;
  for (u64 block = first & ~(kMirrorBlock - 1); block < end;
       block += kMirrorBlock)
    if (MirrorOwned(block) && OwnAt(block).import == buffer)
      return true;
  return false;
}

namespace {
base::Pair<u32, u32> SpanIn(u64 block, u64 base, u64 end) {
  return {static_cast<u32>(base::Max(block, base) - block),
          static_cast<u32>(base::Min(end, block + kMirrorBlock) - block)};
}

bool SpanFits(const OwnBlock& o, u32 lo, u32 hi) {
  if (!o.state.load(base::memory_order_acquire) || o.spans < kOwnSpans)
    return true;
  for (u32 i = 0; i < o.spans; i++)
    if (lo <= o.hi[i] && o.lo[i] <= hi)
      return true;
  return false;
}

void AddSpan(OwnBlock& o, u32 lo, u32 hi) {
  u32 n = 0;
  for (u32 i = 0; i < o.spans; i++) {
    if (lo <= o.hi[i] && o.lo[i] <= hi) {
      lo = base::Min(lo, o.lo[i]);
      hi = base::Max(hi, o.hi[i]);
      continue;
    }
    o.lo[n] = o.lo[i];
    o.hi[n++] = o.hi[i];
  }
  o.lo[n] = lo;
  o.hi[n++] = hi;
  o.spans = n;
}
}  // namespace

// IsReadableRangeCached over a whole block walks its 16 pages; the answer
// only changes with the memory generation, so it is kept per block.
bool BlockReadable(u64 block) {
  base::Atomic<u64>& memo = OwnAt(block).readable;
  const u64 gen = gpu::ReadableGeneration().load(base::memory_order_acquire);
  const u64 seen = memo.load(base::memory_order_relaxed);
  if (seen >> 1 == gen)
    return seen & 1;
  const bool readable = gpu::IsReadableRangeCached(block, kMirrorBlock);
  memo.store(gen << 1 | readable, base::memory_order_relaxed);
  return readable;
}

bool MirrorOwnable(u64 base, u64 bytes) {
  if (!gcn::g_direct_table || !Device().caps().copy_after ||
      !g_cs.mirror || !g_cs.mirror->address())
    return false;
  for (u64 block = base & ~(kMirrorBlock - 1); block < base + bytes;
       block += kMirrorBlock) {
    const OwnBlock& o = OwnAt(block);
    const auto [lo, hi] = SpanIn(block, base, base + bytes);
    if (!BlockReadable(block) ||
        o.faults.load(base::memory_order_relaxed) >= kOwnMaxFaults ||
        !SpanFits(o, lo, hi))
      return false;
  }
  return true;
}

rhi::Buffer* MirrorImport(u64 address, u64* import_base);

void MirrorOwn(u64 base, u64 bytes) {
  static bool hooked = false;
  if (!hooked) {
    hooked = true;
    WriteTracker::SetOwner(&MirrorResolve, &MirrorOwnsAny, &MirrorFaultRaced);
  }
  const u64 end = base + bytes;
  for (u64 block = base & ~(kMirrorBlock - 1); block < end;
       block += kMirrorBlock) {
    OwnBlock& o = OwnAt(block);
    const auto [lo, hi] = SpanIn(block, base, end);
    if (!o.state.load(base::memory_order_acquire)) {
      u64 import_base = 0;
      o.import = MirrorImport(block, &import_base);
      o.import_offset = block - import_base;
      o.spans = 0;
      DirectRedirect(block, g_cs.mirror->address() + MirrorOffset(block));
      g_cs.mirror_was_owned.insert(block);
    }
    AddSpan(o, lo, hi);
    // Publish it with the latest list that writes it.
    o.owner_list = g_cs.list;
    if (!(o.state.fetch_or(kOwnPending, base::memory_order_acq_rel) &
          kOwnPending))
      g_cs.own_unsubmitted.push_back(block);
  }
}

DELTA_OPTION(bool,
             kMirrorRefreshAsync,
             "DELTA_GPU_MIRROR_REFRESH_ASYNC",
             true,
             "Queue the refresh of newly protected mirror blocks ahead of the "
             "submit instead of waiting for the GPU to finish it");

void MirrorProtectBegin(rhi::CommandList* list) {
  base::Vector<u64>& blocks = g_cs.own_protecting;
  if (!blocks.empty())
    return;
  // A block MirrorForget dropped is no longer pending; one re-owned since
  // may be queued twice.
  for (u64 block : g_cs.own_unsubmitted) {
    const OwnBlock& o = OwnAt(block);
    if (o.owner_list == list &&
        (o.state.load(base::memory_order_acquire) & kOwnPending))
      blocks.push_back(block);
  }
  if (blocks.empty())
    return;
  g_cs.own_protect_list = list;
  DELTA_ZONE("mirror.protect");
  base::Sort(blocks.begin(), blocks.end());
  blocks.erase(base::Unique(blocks.begin(), blocks.end()), blocks.end());
  base::Vector<u64> opened;
  for (u64 block : blocks) {
    OwnBlock& o = OwnAt(block);
    u64 s = o.state.load(base::memory_order_acquire);
    while ((s & kOwnBusy) || !o.state.compare_exchange_weak(
                                 s, kOwnBusy, base::memory_order_acq_rel))
      s = o.state.load(base::memory_order_acquire);
    if (!(s & kOwnProtected))
      opened.push_back(block);
  }
  for (size_t i = 0; i < blocks.size();) {
    size_t j = i + 1;
    while (j < blocks.size() && blocks[j] == blocks[j - 1] + kMirrorBlock)
      j++;
    ::mprotect(reinterpret_cast<void*>(blocks[i]), (j - i) * kMirrorBlock,
               PROT_NONE);
    for (size_t k = i; k < j; k++)
      NoteProt(OwnAt(blocks[k]), 1);
    i = j;
  }
  // Shut again, so guest memory is stable: give the mirror the CPU writes made
  // while it was open, ahead of the queued dispatches in submission order. A
  // block that was open until now counts too: its copy-in can have been
  // skipped as fresh before CPU writes since were collected, and a resolve
  // would copy those stale words back over the guest's (SotC's heap).
  rhi::CommandList* refresh = nullptr;
  for (u64 block : blocks) {
    OwnBlock& o = OwnAt(block);
    const bool reopened = o.reopened.exchange(0, base::memory_order_acq_rel);
    if ((!reopened && !opened.Contains(block)) || !o.import)
      continue;
    if (!refresh) {
      if (!(refresh = BeginImmediate()))
        break;
      if (kMirrorRefreshAsync)
        refresh->Barrier(kAccessAll, kAccessCopyRW);
    }
    refresh->CopyBuffer(g_cs.mirror, MirrorOffset(block), o.import,
                        o.import_offset, kMirrorBlock);
  }
  if (!refresh)
    return;
  if (!kMirrorRefreshAsync) {
    EndImmediate(refresh, "mirror.refresh");
    return;
  }
  refresh->Barrier(kAccessCopyRW, kAccessAll);
  SubmitImmediate(refresh);
}

void MirrorProtectSubmitted(u64 submission) {
  if (g_cs.own_protecting.empty())
    return;
  for (u64 block : g_cs.own_protecting)
    OwnAt(block).state.store(submission | kOwnProtected,
                             base::memory_order_release);
  auto& queued = g_cs.own_unsubmitted;
  size_t kept = 0;
  for (u64 block : queued)
    if (OwnAt(block).owner_list != g_cs.own_protect_list)
      queued[kept++] = block;
  queued.resize(kept);
  g_cs.own_protecting.clear();
  g_cs.own_protect_list = nullptr;
}

namespace {
struct MirrorDraw {
  int frame = -1;
  u64 chunk = 0;
} g_mirror_draw;
const guest::SessionReset reset_mirror_draw([] {
  guest::ResetResource(g_mirror_draw);
});

bool OrderMirrorAfterFrameRead() {
  if (g_mirror_draw.frame != g_frame.num ||
      g_mirror_draw.chunk != g_frame.chunk_seq)
    return true;
  if (!CsSplitFrameChunk())
    return false;
  CsBatchBeginImpl();
  if (!g_cs.batch_open)
    return false;
  g_cs.list->Barrier(rhi::kAccessVertexRead | rhi::kAccessIndexRead |
                         rhi::kAccessShaderRead | rhi::kAccessUniformRead |
                         rhi::kAccessCopyRead | rhi::kAccessComputeRead |
                         rhi::kAccessIndirectRead,
                     kAccessComputeRW | kAccessCopyRW);
  g_mirror_draw.frame = -1;
  return true;
}
}  // namespace

void MirrorFrameRead() {
  g_mirror_draw = {g_frame.num, g_frame.chunk_seq};
}

bool MirrorCopyIn(Renderer& renderer, u64 base, u64 bytes) {
  if (CsRangeDirtyOverlapping(base, bytes) &&
      !FlushCsWritesForGpu(renderer, base, bytes, "mirror"))
    return false;
  return MirrorCopyInGuest(base, bytes);
}


rhi::Buffer* MirrorBypass(Renderer& renderer,
                          u64 base,
                          u64 bytes,
                          u64* offset,
                          bool refused) {
  if (SplitsMemory() && !refused)
    return nullptr;
  if (CsRangeDirtyOverlapping(base, bytes) &&
      !FlushCsWritesForGpu(renderer, base, bytes, "mirror"))
    return nullptr;
  for (u64 block = base & ~(kMirrorBlock - 1); block < base + bytes;
       block += kMirrorBlock)
    if (MirrorOwned(block))
      return nullptr;
  if (MirrorHoldsNewest(base, bytes))
    return nullptr;
  return DirectBindAt(base, bytes, offset);
}

bool MirrorCopyInGuest(u64 base, u64 bytes) {
  if (!OrderMirrorAfterFrameRead())
    return false;
  CsBatchBeginImpl();
  if (!g_cs.batch_open)
    return false;
  const u64 page = base::Max(Device().caps().sparse_page, kMirrorBlock);
  const u64 end = base + bytes;
  u64 run = 0, run_end = 0;
  bool in_run = false;
  // A block is clean only once its copy is recorded. A refused sparse commit
  // leaves the run unbacked or stale, and a clean block is never copied again:
  // a later write-back would hand its zeros to the guest.
  thread_local base::Vector<u64> armed;
  armed.clear();
  const auto copy_run = [&] {
    in_run = false;
    const u64 lo = MirrorOffset(run) & ~(page - 1);
    const u64 hi = (MirrorOffset(run_end - 1) + page) & ~(page - 1);
    g_cs_stats.mirror_in_bytes += run_end - run;
    g_cs_stats.mirror_in_n++;
    if (CsSyncReporting()) {
      u64& e = g_cs_stats.mirror_in_union[run];
      e = base::Max(e, run_end);
      auto& t = g_cs_stats.mirror_in_top[run];
      t.first += run_end - run;
      t.second++;
    }
    const bool committed = Device().CommitSparse(g_cs.mirror, lo, hi - lo);
    NoteMirrorPages(lo, hi, page);
    const bool copied = committed && MirrorCopy(run, run_end - run, false);
    if (copied) {
      for (u64 block : armed)
        g_cs.mirror_clean.insert(block);
    } else {
      for (u64 block = run & ~(kMirrorBlock - 1); block < run_end;
           block += kMirrorBlock)
        g_cs.mirror_clean.erase(block);
    }
    armed.clear();
    return copied;
  };
  for (u64 block = base & ~(kMirrorBlock - 1); block < end;
       block += kMirrorBlock) {
    OwnAt(block).used_frame = g_frame.num;
    bool fresh = MirrorOwned(block);
    if (!fresh) {
      const bool cpu_dirty = OwnAt(block).cpu_dirty.exchange(0);
      fresh = g_cs.mirror_clean.count(block) && !cpu_dirty;
    }
    if (fresh) {
      if (in_run && !copy_run())
        return false;
      continue;
    }
    const bool whole = BlockReadable(block);
    const u64 at = whole ? block : base::Max(block, base);
    const u64 to =
        whole ? block + kMirrorBlock : base::Min(end, block + kMirrorBlock);
    if (in_run && at != run_end && !copy_run())
      return false;
    if (!in_run)
      run = at;
    in_run = true;
    run_end = to;
    if (whole && GuestWriteTracker().Arm(block, kMirrorBlock))
      armed.push_back(block);
  }
  return !in_run || copy_run();
}

namespace {
// How a write-back reaches guest memory: through the mirror, straight into
// guest memory, or split by which blocks the mirror owns.
enum class GuestWriteVia : u8 { kMirror, kGuest, kByOwner };
}  // namespace

static bool PrepareGuestWrite(u64 base, u64 bytes, GuestWriteVia* via) {
  const bool mirrored = kMirror && Mirror() && MirrorCovers(base, bytes);
  *via = mirrored ? GuestWriteVia::kMirror : GuestWriteVia::kGuest;
  if (CsTracksGuestWrites())
    CollectGuestWritesForSubmission();
  if (!OrderMirrorAfterFrameRead())
    return false;
  if (!mirrored)
    return GuestImportable(base, bytes);
  if (MirrorCopyInGuest(base, bytes))
    return true;
  // The mirror cannot hold the range (VRAM spent): blocks it owns still take
  // the write through it, the rest goes straight to guest memory.
  if (!GuestImportable(base, bytes))
    return false;
  g_cs_stats.NoteWriteback("mirror-full");
  *via = MirrorOwnsAny(base, base + bytes) ? GuestWriteVia::kByOwner
                                           : GuestWriteVia::kGuest;
  return true;
}

namespace {
struct WordMergePipe {
  rhi::BindGroupLayout* set = nullptr;
  rhi::PipelineLayout* layout = nullptr;
  rhi::Pipeline* pipe = nullptr;
  bool tried = false;
};

const WordMergePipe* WordMerge() {
  static WordMergePipe p;
  if (!p.tried) {
    p.tried = true;
    const auto code = gcn::BuildWordMergeShader();
    rhi::BindGroupLayoutDesc set;
    for (u32 i = 0; i < 3; i++)
      set.bindings.push_back(
          {i, rhi::BindingType::kStorageBuffer, rhi::kStageCompute});
    set.push = true;
    p.set = code.empty() ? nullptr : Device().CreateBindGroupLayout(set);
    rhi::PipelineLayoutDesc layout;
    layout.groups = {p.set};
    layout.push_constant_bytes = 16;
    layout.push_constant_stages = rhi::kStageCompute;
    p.layout = p.set ? Device().CreatePipelineLayout(layout) : nullptr;
    rhi::ComputePipelineDesc pipe;
    pipe.layout = p.layout;
    pipe.code = rhi::Code(code);
    p.pipe = p.layout ? Device().CreateComputePipeline(pipe) : nullptr;
  }
  return p.pipe ? &p : nullptr;
}

struct MergeOperand {
  rhi::Buffer* buffer;
  u64 offset;
};

// Records the merge of `bytes` of `result` against `shadow` into `dst`.
void RecordMergePass(rhi::CommandList* c,
                     const WordMergePipe& p,
                     MergeOperand result,
                     MergeOperand shadow,
                     MergeOperand dst,
                     u64 bytes) {
  const u64 align = Device().caps().storage_offset_alignment;
  const u64 max_words =
      base::Min<u64>(u64(65535) * gcn::kWordMergeGroup,
                     (Device().caps().max_storage_buffer_range - align) / 4);
  c->SetPipeline(p.pipe);
  for (u64 done = 0; done < bytes;) {
    const u64 words = base::Min((bytes - done) / 4, max_words);
    const MergeOperand ops[3] = {result, shadow, dst};
    rhi::BindingWrite writes[3];
    u32 params[4];
    for (u32 i = 0; i < 3; i++) {
      const u64 offset = ops[i].offset + done;
      const u64 window = offset & ~(align - 1);
      writes[i].binding = i;
      writes[i].buffer = ops[i].buffer;
      writes[i].offset = window;
      writes[i].range = offset + words * 4 - window;
      params[i] = static_cast<u32>((offset - window) / 4);
    }
    params[3] = static_cast<u32>(words);
    c->PushBindGroup(0, p.set, writes, 3);
    c->SetPushConstants(0, sizeof(params), params);
    c->Dispatch(static_cast<u32>((words + gcn::kWordMergeGroup - 1) /
                                 gcn::kWordMergeGroup),
                1, 1);
    rhi::write_journal::Record(dst.buffer, dst.offset + done, words * 4, 'm');
    done += words * 4;
  }
}

// Merges mirror [run, to) into guest memory against `shadow`.
bool RecordWordMerge(u64 run, u64 to, const MirrorShadow& shadow) {
  const WordMergePipe* p = WordMerge();
  if (!p || ((run | to) & 3))
    return false;
  base::Vector<base::Pair<rhi::Buffer*, u64>> imports;
  for (u64 at = run; at < to;) {
    u64 import_base = 0;
    rhi::Buffer* import = MirrorImport(at, &import_base);
    if (!import)
      return false;
    imports.push_back({import, import_base});
    at = base::Min(to, import_base + import->desc().size);
  }
  rhi::CommandList* const c = g_cs.list;
  c->ProfileBegin(3);
  c->Barrier(kAccessComputeRW | kAccessCopyRW, kAccessComputeRW);
  u64 at = run;
  for (const auto& [import, import_base] : imports) {
    const u64 end = base::Min(to, import_base + import->desc().size);
    RecordMergePass(c, *p, {g_cs.mirror, MirrorOffset(at)},
                    {shadow.buffer, shadow.offset + (at - shadow.base)},
                    {import, at - import_base}, end - at);
    at = end;
  }
  c->Barrier(rhi::kAccessComputeWrite, kAccessAll | rhi::kAccessHostRead);
  c->ProfileEnd();
  return true;
}
}  // namespace

// Inlined so the mirror records each caller as the writer.
[[gnu::always_inline]] static inline void RecordGuestWrite(
    rhi::CommandList* c,
                             bool mirrored,
                             u64 base,
                             u64 n,
                             rhi::Buffer* src,
                             const base::Vector<base::Pair<u64, u64>>& skip,
                             u64 src_off = 0,
                             const MergeOperand* shadow = nullptr) {
  const WordMergePipe* const publish_merge = shadow ? WordMerge() : nullptr;
  const WordMergePipe* merge = publish_merge;
  // A merge pass leaves its shadow equal to what it wrote. The mirror is
  // published against the staged shadow afterwards, so merge into the mirror
  // against a copy: against the shadow itself, every word the dispatch
  // changed would compare equal there and the guest's old word would win.
  MergeOperand mirror_before{nullptr, 0};
  if (merge && mirrored) {
    const u64 padded = (n + 3) & ~u64(3);
    if (rhi::Buffer* copy = AcquireScratch(padded)) {
      c->Barrier(kAccessComputeRW | kAccessCopyRW, kAccessCopyRW);
      c->CopyBuffer(copy, 0, shadow->buffer, shadow->offset, padded);
      mirror_before = {copy, 0};
    } else {
      merge = nullptr;  // Copy into the mirror; publishing still merges.
    }
  }
  c->Barrier(kAccessComputeRW | kAccessCopyRW,
             kAccessComputeRW | kAccessCopyRW);
  const auto copy = [&](u64 lo, u64 hi) {
    if (merge && !((lo | hi) & 3)) {
      const MergeOperand result{src, src_off + lo - base};
      const MergeOperand before{shadow->buffer, shadow->offset + lo - base};
      if (mirrored) {
        RecordMergePass(c, *merge, result,
                        {mirror_before.buffer, mirror_before.offset + lo - base},
                        {g_cs.mirror, MirrorOffset(lo)}, hi - lo);
        return;
      }
      for (u64 at = lo; at < hi;) {
        u64 import_base = 0;
        rhi::Buffer* import = MirrorImport(at, &import_base);
        const u64 to = base::Min(hi, import_base + import->desc().size);
        RecordMergePass(c, *merge, {src, result.offset + at - lo},
                        {before.buffer, before.offset + at - lo},
                        {import, at - import_base}, to - at);
        at = to;
      }
      return;
    }
    if (mirrored) {
      c->CopyBuffer(g_cs.mirror, MirrorOffset(lo), src, src_off + lo - base,
                    hi - lo);
      return;
    }
    for (u64 at = lo; at < hi;) {
      u64 import_base = 0;
      rhi::Buffer* import = MirrorImport(at, &import_base);
      const u64 to = base::Min(hi, import_base + import->desc().size);
      c->CopyBuffer(import, at - import_base, src, src_off + at - base,
                    to - at);
      at = to;
    }
  };
  u64 at = base;
  for (const auto& [lo, hi] : skip) {
    if (at < lo)
      copy(at, lo);
    at = base::Max(at, hi);
  }
  if (at < base + n)
    copy(at, base + n);
  c->Barrier(rhi::kAccessCopyWrite | rhi::kAccessComputeWrite,
             kAccessComputeRW | kAccessCopyRW | rhi::kAccessHostRead);
  if (mirrored) {
    // Publish from the mirror against the same staged shadow, or every word
    // the dispatch left alone goes out as the mirror's own copy of the guest,
    // which can predate the CPU's stores (SotC's freed heap chunks).
    const MirrorShadow staged{publish_merge ? shadow->buffer : nullptr, base,
                              publish_merge ? shadow->offset : 0, n};
    MirrorWriteBack(base, n, true, publish_merge ? &staged : nullptr);
  } else if (kMirror && g_cs.mirror && MirrorCovers(base, n)) {
    MirrorBypassWritten(base, n);
  } else {
    NotePendingGuestWrite(base, base + n);
    NoteGuestWrite(base, n);
  }
}

[[gnu::always_inline]] static inline void RecordPreparedGuestWrite(
    rhi::CommandList* c,
    GuestWriteVia via,
    u64 base,
    u64 n,
    rhi::Buffer* src,
    const base::Vector<base::Pair<u64, u64>>& skip,
    u64 src_off = 0,
    const MergeOperand* shadow = nullptr,
    const char* tag = "gpu-writeback") {
  host_memory::NoteEmulatorWrite(base, n, shadow ? "gpu-writeback-merged" : tag);
  if (via != GuestWriteVia::kByOwner) {
    RecordGuestWrite(c, via == GuestWriteVia::kMirror, base, n, src, skip,
                     src_off, shadow);
    return;
  }
  const u64 end = base + n;
  for (u64 at = base; at < end;) {
    const bool owned = MirrorOwned(at & ~(kMirrorBlock - 1));
    u64 to = at;
    while (to < end && MirrorOwned(to & ~(kMirrorBlock - 1)) == owned)
      to = base::Min(end, (to & ~(kMirrorBlock - 1)) + kMirrorBlock);
    base::Vector<base::Pair<u64, u64>> part;
    for (const auto& [lo, hi] : skip)
      if (base::Max(lo, at) < base::Min(hi, to))
        part.emplace_back(base::Max(lo, at), base::Min(hi, to));
    const MergeOperand sub =
        shadow ? MergeOperand{shadow->buffer, shadow->offset + (at - base)}
               : MergeOperand{nullptr, 0};
    RecordGuestWrite(c, owned, at, to - at, src, part, src_off + (at - base),
                     shadow ? &sub : nullptr);
    at = to;
  }
}

DELTA_OPTION(bool, kStageShadow, "DELTA_GPU_STAGE_SHADOW", true);

void CaptureStageShadow(CsRange& e, u64 bytes) {
  bytes &= ~u64(3);
  if (!kStageShadow || !bytes || !e.buf || e.imported || !WordMerge())
    return;
  if (!e.shadow || e.shadow->desc().size < bytes) {
    if (e.shadow)
      g_cs.frame_retired.push_back(e.shadow);
    e.shadow = CreateCsBuffer((bytes + 0xFFFF) & ~u64(0xFFFF),
                              rhi::kBufferStorage | rhi::kBufferCopyDst,
                              Place(Traffic::kGpuOnly), Pool::kMirror);
    if (!e.shadow)
      return;
  }
  rhi::CommandList* const c = g_cs.list;
  c->Barrier(kAccessComputeRW | kAccessCopyRW, kAccessCopyRW);
  c->CopyBuffer(e.shadow, 0, e.buf, 0, bytes);
  c->Barrier(kAccessCopyRW, kAccessComputeRW | kAccessCopyRW);
  e.shadow_bytes = bytes;
  e.shadow_stamp = e.staged_stamp;
}

bool GpuWriteBack(u64 base, CsRange& e, bool* kept) {
  *kept = false;
  const auto decline = [](const char* why) {
    g_cs_stats.NoteWriteback("declined/", why);
    return false;
  };
  const bool retile = e.image_staging && !e.truth;
  // A buffer V# may start at any byte; only the tiled path needs dwords.
  if (!e.buf || e.imported || (retile && (base & 3)))
    return decline("shape");
  gcn::TextureLayout32 tiled, linear;
  const TileTable* table = nullptr;
  if (retile) {
    if (CsBcFormat(e.res.dfmt) ||
        !BuildCsImageLayouts(e.res, tiled, linear))
      return decline("layout");
    table = GetTileTable(
        tiled, linear,
        tiled.elem_bytes < 4 && linear.elem_bytes == tiled.elem_bytes, false,
        e.res.dfmt == 7);
    if (!table)
      return decline("table");
  }
  const u64 n = retile          ? tiled.size
                : e.guest_bytes ? base::Min(e.size, e.guest_bytes)
                                : e.size;
  GuestWriteVia via;
  if (!PrepareGuestWrite(base, n, &via))
    return decline(via == GuestWriteVia::kMirror ? "copy-in" : "import");
  CsBatchBeginImpl();
  if (!g_cs.batch_open)
    return decline("batch");
  rhi::CommandList* const c = g_cs.list;
  rhi::Buffer* src = e.buf;
  const u64 staged_bytes = retile ? linear.size & ~u64(3) : n & ~u64(3);
  const bool shadowed = e.shadow && e.staged_stamp &&
                        e.shadow_stamp == e.staged_stamp &&
                        e.shadow_bytes >= staged_bytes && !(base & 3);
  if (!shadowed) {
    static base::HashSet<u64> logged;
    if (base >= 0x80000000000ull && logged.size() < 64 &&
        logged.insert(base).second)
      BASE_LOGI("cswb",
                "unmerged write-back {:#x}+{:#x}: shadow={} stamps {}/{} "
                "bytes {:#x}/{:#x} truth={} res.written={} retile={} rt={}",
                base, n, e.shadow != nullptr, e.shadow_stamp, e.staged_stamp,
                e.shadow_bytes, staged_bytes, e.truth, e.res.written, retile,
                e.rt_sourced);
  }
  MergeOperand shadow{e.shadow, 0};
  if (retile) {
    // Both sides are tiled over the same guest read, so a texel the dispatches
    // left alone, and every byte between texels, compares equal and keeps the
    // CPU's word: the title reuses an image's memory for its own heap.
    const u64 padded = (n + 3) & ~u64(3);
    const u64 linear_bytes = (linear.size + 3) & ~u64(3);
    src = AcquireScratch(padded);
    if (!src || !RecordGuestRead(c, base, n, src))
      return decline("read");
    RecordImageTiling(c, *table, src, 0, padded, e.buf, linear_bytes, false);
    shadow.buffer = nullptr;
    if (shadowed) {
      rhi::Buffer* before = AcquireScratch(padded);
      if (before && RecordGuestRead(c, base, n, before)) {
        RecordImageTiling(c, *table, before, 0, padded, e.shadow, linear_bytes,
                          false);
        shadow.buffer = before;
      }
    }
  }
  base::Vector<base::Pair<u64, u64>> skip;
  for (const auto* spans : {&e.cpu_writes, &e.fill_kept})
    for (const auto& [lo, hi] : *spans)
      if (base::Max(lo, base) < base::Min(hi, base + n))
        skip.emplace_back(base::Max(lo, base), base::Min(hi, base + n));
  base::Sort(skip.begin(), skip.end());
  *kept = !skip.empty();
  RecordPreparedGuestWrite(c, via, base, n, src, skip, 0,
                           shadowed && shadow.buffer ? &shadow : nullptr,
                           "gpu-writeback-full");
  e.fill_kept.clear();
  MarkPending(e);
  return true;
}

bool GpuWriteBackSpan(u64 base, CsRange& e, u64 lo, u64 hi) {
  lo = base::Max(lo, base);
  hi = base::Min(hi, base + base::Min(e.size, e.guest_bytes ? e.guest_bytes
                                                              : e.size));
  if (!e.buf || e.imported || e.image_staging || e.truth || lo >= hi ||
      (lo & 3) || (hi & 3))
    return false;
  if (e.published_seq != e.write_seq) {
    e.published.clear();
    e.published_seq = e.write_seq;
  }
  for (const auto& [plo, phi] : e.published)
    if (plo <= lo && hi <= phi)
      return true;
  GuestWriteVia via;
  if (!PrepareGuestWrite(lo, hi - lo, &via))
    return false;
  CsBatchBeginImpl();
  if (!g_cs.batch_open)
    return false;
  base::Vector<base::Pair<u64, u64>> skip;
  for (const auto* spans : {&e.cpu_writes, &e.fill_kept})
    for (const auto& [slo, shi] : *spans)
      if (base::Max(slo, lo) < base::Min(shi, hi))
        skip.emplace_back(base::Max(slo, lo), base::Min(shi, hi));
  base::Sort(skip.begin(), skip.end());
  const bool shadowed = e.shadow && e.staged_stamp &&
                        e.shadow_stamp == e.staged_stamp &&
                        e.shadow_bytes >= hi - base;
  const MergeOperand shadow{e.shadow, lo - base};
  RecordPreparedGuestWrite(g_cs.list, via, lo, hi - lo, e.buf, skip, lo - base,
                           shadowed ? &shadow : nullptr, "gpu-writeback-span");
  MarkPending(e);
  e.published.emplace_back(lo, hi);
  return true;
}

bool WriteTextureToGuest(rhi::Texture* texture,
                         rhi::TextureState& state,
                         u64 base,
                         const gcn::TextureLayout32& tiled,
                         const gcn::TextureLayout32& linear,
                         u8 aspect,
                         bool repack111110) {
  const TileTable* table = GetTileTable(tiled, linear, tiled.elem_bytes < 4,
                                        false, repack111110);
  if (!table || !g_frame.recording)
    return false;
  CsBatchBeginImpl();
  if (g_cs.batch_open && !g_cs.batches[g_cs.batch_cur].in_frame) {
    if (!CsBatchSubmit())
      return false;
    CsBatchBeginImpl();
  }
  if (!g_cs.batch_open || !g_cs.batches[g_cs.batch_cur].in_frame)
    return false;
  g_cs.scratch_owner++;
  const u64 tiled_bytes = (tiled.size + 3) & ~u64(3);
  const u64 linear_bytes = (linear.size + 3) & ~u64(3);
  rhi::Buffer* raw = AcquireScratch(tiled_bytes);
  rhi::Buffer* pixels = raw ? AcquireScratch(linear_bytes) : nullptr;
  GuestWriteVia via;
  if (!pixels || !PrepareGuestWrite(base, tiled.size, &via))
    return false;
  rhi::CommandList* const c = g_cs.list;
  if (!RecordGuestRead(c, base, tiled.size, raw))
    return false;
  const auto& level = linear.mips[0];
  rhi::BufferTextureCopy copy;
  copy.row_length = level.pitch;
  copy.image_height = level.stored_height;
  copy.region.width = level.width;
  copy.region.height = level.height;
  copy.region.aspect = aspect;
  const rhi::TextureState old_state = state;
  TransitionImage(c, texture, state, rhi::TextureState::kCopySrc, aspect);
  c->CopyTextureToBuffer(pixels, texture, &copy, 1);
  TransitionImage(c, texture, state, old_state, aspect);
  RecordImageTiling(c, *table, raw, 0, tiled_bytes, pixels, linear_bytes,
                    false);
  RecordPreparedGuestWrite(c, via, base, tiled.size, raw, {}, 0, nullptr,
                           "gpu-writeback-retile");
  return true;
}

const MirrorWrite* MirrorWritten(u64 base, u64 bytes) {
  auto it = g_cs.mirror_writes.upper_bound(base);
  if (it == g_cs.mirror_writes.begin())
    return nullptr;
  --it;
  return base + bytes <= it->second.end ? &it->second : nullptr;
}

namespace {
void RecordMirrorWrite(u64 first, u64 bytes, const void* site) {
  u64 end = first + bytes;
  auto it = g_cs.mirror_writes.upper_bound(first);
  if (it != g_cs.mirror_writes.begin()) {
    --it;
    if (end <= it->second.end) {
      it->second.seq = ++g_cs.mirror_seq;
      it->second.site = site;
      return;
    }
    if (it->second.end < first)
      ++it;
  }
  while (it != g_cs.mirror_writes.end() && it->first <= end) {
    first = base::Min(first, it->first);
    end = base::Max(end, it->second.end);
    it = g_cs.mirror_writes.erase(it);
  }
  g_cs.mirror_writes[first] = {end, ++g_cs.mirror_seq, site};
}
}  // namespace

bool CaptureMirrorShadows(const u64* bases,
                          const u64* sizes,
                          u32 count,
                          MirrorShadow* out) {
  static rhi::Buffer* pool = nullptr;
  static const guest::SessionReset reset_pool([] {
    if (pool && HasDevice())
      Device().Destroy(pool);
    pool = nullptr;
  });
  if (!WordMerge())
    return false;
  const u64 align = Device().caps().storage_offset_alignment;
  u64 total = 0;
  for (u32 i = 0; i < count; i++)
    total += (sizes[i] + align - 1) & ~(align - 1);
  if (!total)
    return true;
  if (!pool || pool->desc().size < total) {
    if (pool)
      g_cs.frame_retired.push_back(pool);
    pool = CreateCsBuffer((total + 0xFFFFF) & ~u64(0xFFFFF),
                          rhi::kBufferStorage | rhi::kBufferCopyDst,
                          Place(Traffic::kGpuOnly), Pool::kMirror);
    if (!pool)
      return false;
  }
  rhi::CommandList* const c = g_cs.list;
  c->Barrier(kAccessComputeRW | kAccessCopyRW, kAccessCopyRW);
  u64 offset = 0;
  for (u32 i = 0; i < count; i++) {
    out[i] = {pool, bases[i], offset, sizes[i]};
    const u64 end = bases[i] + sizes[i];
    for (u64 at = bases[i]; at < end;) {
      const bool owned = MirrorOwned(at & ~(kMirrorBlock - 1));
      u64 to = at;
      while (to < end && MirrorOwned(to & ~(kMirrorBlock - 1)) == owned)
        to = base::Min(end, (to & ~(kMirrorBlock - 1)) + kMirrorBlock);
      if (!owned)
        c->CopyBuffer(pool, offset + (at - bases[i]), g_cs.mirror,
                      MirrorOffset(at), to - at);
      at = to;
    }
    offset += (sizes[i] + align - 1) & ~(align - 1);
  }
  c->Barrier(kAccessCopyRW, kAccessComputeRW);
  return true;
}

void MirrorWriteBack(u64 base,
                     u64 bytes,
                     bool may_own,
                     const MirrorShadow* shadow) {
  const void* const site = __builtin_return_address(0);
  RecordMirrorWrite(base, bytes, site);
  g_cs.mirror_self.push_back({base, base + bytes});
  const u64 end = base + bytes;
  const auto publish = [&](u64 run, u64 to) {
    if (!shadow || !shadow->buffer)
      return MirrorCopy(run, to - run, true);
    for (u64 at = run; at < to;) {
      const bool owned = MirrorOwned(at & ~(kMirrorBlock - 1));
      u64 end = at;
      while (end < to && MirrorOwned(end & ~(kMirrorBlock - 1)) == owned)
        end = base::Min(to, (end & ~(kMirrorBlock - 1)) + kMirrorBlock);
      if (owned ? !MirrorCopy(at, end - at, true)
                : !RecordWordMerge(at, end, *shadow) &&
                      !MirrorCopy(at, end - at, true))
        return false;
      at = end;
    }
    return true;
  };
  const auto finish = [&](u64 run, u64 to, bool owned) {
    if (rhi::write_journal::Watched(run, to))
      BASE_LOGI("writewatch", "mirror write-back [{:#x},{:#x}) of [{:#x},{:#x}) "
                "owned={} shadow={}",
                run, to, base, end, (int)owned,
                (int)(shadow && shadow->buffer));
    if (owned) {
      for (u64 at = run; at < to;) {
        const u64 end =
            base::Min(to, (at & ~(kMirrorBlock - 1)) + kMirrorBlock);
        OwnBlock& o = OwnAt(at & ~(kMirrorBlock - 1));
        const bool merged = shadow && shadow->buffer &&
                            !MirrorOwned(at & ~(kMirrorBlock - 1)) &&
                            RecordWordMerge(at, end, *shadow);
        o.owned_by = site;
        o.owned_merged = merged;
        at = end;
      }
      MirrorOwn(run, to - run);
      g_cs_stats.mirror_own_bytes += to - run;
      return;
    }
    g_cs_stats.mirror_wb_bytes += to - run;
    g_cs_stats.mirror_wb_n++;
    if (CsSyncReporting()) {
      u64& e = g_cs_stats.mirror_wb_union[run];
      e = base::Max(e, to);
      auto& t = g_cs_stats.mirror_wb_top[run];
      t.first += to - run;
      t.second++;
    }
    if (publish(run, to))
      NotePendingGuestWrite(run, to);
  };
  u64 run = base;
  bool run_owned = false;
  for (u64 at = base; at < end;) {
    const u64 to = base::Min(end, (at & ~(kMirrorBlock - 1)) + kMirrorBlock);
    // Only a block the write covers whole is the GPU's alone. A partial one
    // shares its pages with CPU data (SotC keeps its heap tree next to its
    // compute buffers), and a later resolve would copy the span's stale words
    // back over the CPU's: publish it now, merged, instead.
    const bool whole = to - at == kMirrorBlock ||
                       MirrorOwned(at & ~(kMirrorBlock - 1));
    const bool owned = may_own && whole && MirrorOwnable(at, to - at);
    if (at != base && owned != run_owned) {
      finish(run, at, run_owned);
      run = at;
    }
    run_owned = owned;
    at = to;
  }
  finish(run, end, run_owned);
  NoteGuestWrite(base, bytes);
  InvalidateTexRange(base, bytes);
}

void MirrorBypassWritten(u64 base, u64 bytes) {
  // A new revision readers must take from guest memory: the mirror's copy of
  // these blocks is stale until the next copy-in.
  RecordMirrorWrite(base, bytes, __builtin_return_address(0));
  MirrorNoteGuestWrites(base, base + bytes, false);
  NotePendingGuestWrite(base, base + bytes);
  NoteGuestWrite(base, bytes);
  InvalidateTexRange(base, bytes);
}

bool MirrorFillable(u64 base, u64 bytes) {
  return kMirror && Mirror() && !(base & 3) && !(bytes & 3) &&
         MirrorCovers(base, bytes) &&
         (MirrorOwnable(base, bytes) || GuestImportable(base, bytes));
}

bool MirrorFill(u64 base, u64 bytes, u32 value) {
  if (!MirrorFillable(base, bytes) || !OrderMirrorAfterFrameRead())
    return false;
  const bool own = MirrorOwnable(base, bytes);
  if (own) {
    if (!MirrorCopyInGuest(base, bytes))
      return false;
  } else {
    const u64 page = base::Max(Device().caps().sparse_page, kMirrorBlock);
    const u64 lo = MirrorOffset(base) & ~(page - 1);
    const u64 hi = (MirrorOffset(base) + bytes + page - 1) & ~(page - 1);
    for (u64 block = base & ~(kMirrorBlock - 1); block < base + bytes;
         block += kMirrorBlock)
      OwnAt(block).used_frame = g_frame.num;
    const bool committed = Device().CommitSparse(g_cs.mirror, lo, hi - lo);
    NoteMirrorPages(lo, hi, page);
    if (!committed)
      return false;
  }
  CsBatchBeginImpl();
  if (!g_cs.batch_open)
    return false;
  g_cs.list->Barrier(kAccessComputeRW | kAccessCopyRW, rhi::kAccessCopyWrite);
  g_cs.list->FillBuffer(g_cs.mirror, MirrorOffset(base), bytes, value);
  g_cs.list->Barrier(rhi::kAccessCopyWrite, kAccessComputeRW | kAccessCopyRW);
  MirrorWriteBack(base, bytes, own);
  return true;
}

bool GpuFill(u64 base, u64 bytes, u32 lo, u32 hi) {
  if (!bytes || ((base | bytes) & (lo == hi ? 3 : 7)))
    return false;
  if (lo == hi && MirrorFill(base, bytes, lo))
    return true;
  CsBatchBeginImpl();
  if (!g_cs.batch_open)
    return false;
  g_cs.scratch_owner++;
  rhi::Buffer* src = AcquireScratch(bytes);
  if (!src)
    return false;
  rhi::CommandList* const c = g_cs.list;
  c->Barrier(kAccessComputeRW | kAccessCopyRW, rhi::kAccessCopyWrite);
  if (lo == hi) {
    c->FillBuffer(src, 0, bytes, lo);
  } else {
    const u32 pattern[2] = {lo, hi};
    c->UpdateBuffer(src, 0, sizeof(pattern), pattern);
    for (u64 n = sizeof(pattern); n < bytes; n *= 2) {
      c->Barrier(rhi::kAccessCopyWrite, kAccessCopyRW);
      c->CopyBuffer(src, n, src, 0, base::Min(n, bytes - n));
    }
  }
  return GpuWriteGuest(base, bytes, src, 0);
}

bool GpuCopy(u64 dst, u64 src, u64 bytes) {
  CsBatchBeginImpl();
  if (!bytes || !g_cs.batch_open)
    return false;
  g_cs.scratch_owner++;
  rhi::Buffer* tmp = AcquireScratch(bytes);
  return tmp && RecordGuestRead(g_cs.list, src, bytes, tmp) &&
         GpuWriteGuest(dst, bytes, tmp, 0);
}

bool GpuWriteGuest(u64 dst, u64 bytes, rhi::Buffer* src, u64 src_off) {
  CsBatchBeginImpl();
  GuestWriteVia via;
  if (!g_cs.batch_open || !PrepareGuestWrite(dst, bytes, &via))
    return false;
  RecordPreparedGuestWrite(g_cs.list, via, dst, bytes, src, {}, src_off,
                           nullptr, "gpu-writeback-copy");
  return true;
}

// The compute batch recording on the frame list, so what it records orders
// against the draws around it.
static bool InFrameBatch() {
  if (!g_frame.recording)
    return false;
  CsBatchBeginImpl();
  if (g_cs.batch_open && !g_cs.batches[g_cs.batch_cur].in_frame) {
    if (!CsBatchSubmit())
      return false;
    CsBatchBeginImpl();
  }
  return g_cs.batch_open && g_cs.batches[g_cs.batch_cur].in_frame;
}

namespace {
// Per slot, the buffers of the draws' writable guest views. They persist so
// the draws' cached bind groups stay valid; the frame list orders one
// draw's use against the next one's staging.
struct WriteViewBuffers {
  rhi::Buffer* buffer = nullptr;
  rhi::Buffer* shadow = nullptr;
  u64 cap = 0;
};
WriteViewBuffers g_write_views[32];
const guest::SessionReset g_write_views_reset([] {
  for (WriteViewBuffers& v : g_write_views)
    v = {};
});
}  // namespace

bool StageGuestBufferWrite(u32 slot,
                           u64 base,
                           u64 bytes,
                           u64 tail,
                           GuestBufferWrite* out) {
  *out = {};
  if (!bytes || slot >= base::ArraySize(g_write_views) ||
      ((base | bytes | tail) & 3) || !InFrameBatch())
    return false;
  WriteViewBuffers& view = g_write_views[slot];
  if (view.cap < bytes + tail) {
    for (rhi::Buffer* b : {view.buffer, view.shadow})
      if (b)
        g_cs.frame_retired.push_back(b);
    view = {};
    constexpr u32 kUsage =
        rhi::kBufferStorage | rhi::kBufferCopyDst | rhi::kBufferCopySrc;
    const u64 cap = (bytes + tail + 0xFFFFF) & ~u64(0xFFFFF);
    // With a device address a draw's FLAT map can point into the view.
    view.buffer = CreateCsBuffer(
        cap,
        kUsage | (Device().caps().buffer_address ? rhi::kBufferAddress : 0u),
        Place(Traffic::kGpuOnly), Pool::kMirror);
    view.shadow = view.buffer
                      ? CreateCsBuffer(cap, kUsage, Place(Traffic::kGpuOnly),
                                       Pool::kMirror)
                      : nullptr;
    if (!view.shadow) {
      if (view.buffer)
        g_cs.frame_retired.push_back(view.buffer);
      view = {};
      return false;
    }
    view.cap = cap;
  }
  rhi::CommandList* const c = g_cs.list;
  if (!RecordGuestRead(c, base, bytes, view.buffer, 0))
    return false;
  c->Barrier(kAccessCopyRW, kAccessCopyRW);
  if (tail)
    c->FillBuffer(view.buffer, bytes, tail, 0);
  c->CopyBuffer(view.shadow, 0, view.buffer, 0, bytes);
  c->Barrier(rhi::kAccessCopyWrite,
             rhi::kAccessShaderRead | rhi::kAccessShaderWrite | kAccessCopyRW);
  *out = {view.buffer, view.shadow, base, bytes};
  return true;
}

bool FinishGuestBufferWrite(GuestBufferWrite& write) {
  bool published = false;
  GuestWriteVia via;
  if (write.buffer && InFrameBatch() &&
      PrepareGuestWrite(write.base, write.bytes, &via)) {
    rhi::CommandList* const c = g_cs.list;
    c->Barrier(rhi::kAccessShaderWrite, kAccessComputeRW | kAccessCopyRW);
    // Only the words the draw changed go out: the rest of the guest range
    // keeps whatever the CPU or the GPU put there since the staging.
    const MergeOperand shadow{write.shadow, 0};
    RecordPreparedGuestWrite(c, via, write.base, write.bytes, write.buffer, {},
                             0, WordMerge() ? &shadow : nullptr);
    published = true;
  }
  write = {};
  return published;
}

namespace {
// The draws' FLAT views. Like the writable buffer views they persist and
// are reused draw after draw: the frame list orders one draw's use against
// the next one's staging.
constexpr u64 kFlatHeader = 512;  // dirty word at 0, lock words at 256
constexpr u64 kFlatLocks = 256;
constexpr u32 kFlatMissSlots = 63;
struct FlatBuffers {
  rhi::Buffer* table = nullptr;
  rhi::Buffer* arena = nullptr;
  rhi::Buffer* shadow = nullptr;
  u64 arena_cap = 0;
  // Per frame slot, where the shaders report addresses outside the windows,
  // and the frame that last used it.
  rhi::Buffer* misses[2] = {};
  u64 misses_frame[2] = {};
};
FlatBuffers g_flat;
base::Vector<u64> g_flat_misses;
const guest::SessionReset g_flat_reset([] {
  g_flat = {};
  guest::ResetResource(g_flat_misses);
});

// Collects what the slot's buffer holds once the frame that used it is done.
// False while that frame may still be writing it.
bool HarvestFlatMisses(u32 slot) {
  rhi::Buffer* const buffer = g_flat.misses[slot];
  if (!buffer)
    return true;
  if (g_flat.misses_frame[slot] == g_frame.num)
    return true;
  if (!Device().IsComplete(g_frame.slots[slot].submission))
    return false;
  auto* words = reinterpret_cast<u32*>(buffer->mapped());
  const u32 count = base::Min(words[0], kFlatMissSlots);
  for (u32 i = 0; i < count; i++)
    g_flat_misses.push_back(words[2 + i * 2] | (u64(words[3 + i * 2]) << 32));
  words[0] = 0;
  return true;
}
}  // namespace

bool StageGuestFlatView(base::Span<const GuestFlatWindow> windows,
                        base::Span<const GuestFlatAlias> aliases,
                        GuestFlatView* out) {
  *out = {};
  // The map goes in with one buffer update, at most 64 KiB.
  constexpr size_t kMaxWindows = 65536 / sizeof(base::Array<u64, 4>) - 1;
  if (windows.size() + aliases.size() > kMaxWindows ||
      !Device().caps().buffer_address || !InFrameBatch())
    return false;
  for (const GuestFlatAlias& a : aliases)
    if (!a.buffer || !a.buffer->address())
      return false;
  u64 need = kFlatHeader;
  for (const GuestFlatWindow& w : windows) {
    if ((w.base | w.bytes) & 3)
      return false;
    out->offsets.push_back(need);
    need += (w.bytes + 255) & ~u64(255);
  }
  if (g_flat.arena_cap < need) {
    for (rhi::Buffer* b : {g_flat.arena, g_flat.shadow})
      if (b)
        g_cs.frame_retired.push_back(b);
    g_flat.arena = g_flat.shadow = nullptr;
    g_flat.arena_cap = 0;
    constexpr u32 kUsage =
        rhi::kBufferStorage | rhi::kBufferCopyDst | rhi::kBufferCopySrc;
    const u64 cap = (need + 0xFFFFF) & ~u64(0xFFFFF);
    g_flat.arena = CreateCsBuffer(cap, kUsage | rhi::kBufferAddress,
                                  Place(Traffic::kGpuOnly), Pool::kMirror);
    g_flat.shadow = g_flat.arena
                        ? CreateCsBuffer(cap, kUsage, Place(Traffic::kGpuOnly),
                                         Pool::kMirror)
                        : nullptr;
    if (!g_flat.shadow || !g_flat.arena->address()) {
      for (rhi::Buffer* b : {g_flat.arena, g_flat.shadow})
        if (b)
          g_cs.frame_retired.push_back(b);
      g_flat.arena = g_flat.shadow = nullptr;
      return false;
    }
    g_flat.arena_cap = cap;
  }
  if (!g_flat.table) {
    g_flat.table = CreateCsBuffer(
        65536, rhi::kBufferStorage | rhi::kBufferCopyDst,
        Place(Traffic::kGpuOnly), Pool::kMirror);
    if (!g_flat.table)
      return false;
  }
  const u32 slot = g_frame.slot_idx & 1;
  if (!g_flat.misses[slot]) {
    rhi::BufferDesc desc;
    desc.size = 8 + kFlatMissSlots * 8;
    desc.usage = rhi::kBufferStorage | rhi::kBufferAddress;
    desc.memory = rhi::MemoryKind::kReadback;
    g_flat.misses[slot] = CreateBuffer(Pool::kMirror, desc);
    if (rhi::Buffer* b = g_flat.misses[slot];
        b && (!b->mapped() || !b->address())) {
      Device().Destroy(b);
      g_flat.misses[slot] = nullptr;
    }
    if (g_flat.misses[slot])
      std::memset(g_flat.misses[slot]->mapped(), 0, desc.size);
  }
  // A frame still running may report into the slot's buffer: this draw then
  // reports nothing.
  const bool report = g_flat.misses[slot] && HarvestFlatMisses(slot);
  if (report)
    g_flat.misses_frame[slot] = g_frame.num;

  const u64 arena = g_flat.arena->address();
  base::Vector<base::Array<u64, 4>> table;
  table.push_back({0, 0, report ? g_flat.misses[slot]->address() : 0,
                   arena + kFlatLocks});
  for (size_t i = 0; i < windows.size(); i++)
    table.push_back({windows[i].base, windows[i].base + windows[i].bytes,
                     arena + out->offsets[i], arena});
  for (const GuestFlatAlias& a : aliases)
    table.push_back({a.base, a.base + a.bytes, a.buffer->address(), arena});
  // The shaders binary-search the records past the first by base.
  base::Sort(table.begin() + 1, table.end(),
             [](const auto& x, const auto& y) { return x[0] < y[0]; });

  rhi::CommandList* const c = g_cs.list;
  // The previous draw's view may still be read: by its shaders, by the
  // publishing of its writes.
  c->Barrier(kAccessAll, kAccessCopyRW);
  c->FillBuffer(g_flat.arena, 0, kFlatHeader, 0);
  for (size_t i = 0; i < windows.size(); i++)
    if (!RecordGuestRead(c, windows[i].base, windows[i].bytes, g_flat.arena,
                         out->offsets[i]))
      return false;
  c->Barrier(kAccessCopyRW, kAccessCopyRW);
  c->CopyBuffer(g_flat.shadow, 0, g_flat.arena, 0, need);
  const u64 table_bytes = table.size() * sizeof(table[0]);
  c->UpdateBuffer(g_flat.table, 0, table_bytes, table.data());
  c->Barrier(rhi::kAccessCopyWrite,
             rhi::kAccessShaderRead | rhi::kAccessShaderWrite | kAccessCopyRW);
  out->table = g_flat.table;
  out->table_bytes = table_bytes;
  out->arena = g_flat.arena;
  out->shadow = g_flat.shadow;
  out->windows.assign(windows.begin(), windows.end());
  return true;
}

bool FinishGuestFlatView(GuestFlatView& view, bool written) {
  bool published = true;
  if (written && view.arena && InFrameBatch()) {
    rhi::CommandList* const c = g_cs.list;
    c->Barrier(rhi::kAccessShaderWrite, kAccessComputeRW | kAccessCopyRW);
    for (size_t i = 0; i < view.windows.size(); i++) {
      const GuestFlatWindow& w = view.windows[i];
      GuestWriteVia via;
      if (!PrepareGuestWrite(w.base, w.bytes, &via)) {
        published = false;
        continue;
      }
      // Only the words the draw changed go out, as for buffer views.
      const MergeOperand shadow{view.shadow, view.offsets[i]};
      RecordPreparedGuestWrite(c, via, w.base, w.bytes, view.arena, {},
                               view.offsets[i],
                               WordMerge() ? &shadow : nullptr);
    }
  } else if (written) {
    published = false;
  }
  view = {};
  return published;
}

base::Vector<u64> TakeGuestFlatMisses() {
  for (u32 slot = 0; slot < 2; slot++)
    HarvestFlatMisses(slot);
  return base::move(g_flat_misses);
}

static bool MirrorWatch(u64 first, u64 end) {
  if (GuestWriteTracker().Arm(first, end - first, true))
    return true;
  for (u64 page = first; page < end; page += kMirrorHotPage)
    if (!GuestWriteTracker().Arm(page, kMirrorHotPage, true))
      g_cs.mirror_hot.insert(page);
  return false;
}

u64 MirrorCacheBlock(u64 block) {
  if (!kMirror || !Mirror() || !g_cs.mirror->address() || !InMirror(block) ||
      MirrorOwned(block) || !BlockReadable(block))
    return 0;
  const u64 address = g_cs.mirror->address() + MirrorOffset(block);
  if (g_cs.mirror_cached.count(block))
    return address;
  OwnAt(block).used_frame = g_frame.num;
  const bool committed =
      Device().CommitSparse(g_cs.mirror, MirrorOffset(block), kMirrorBlock);
  NoteMirrorPages(MirrorOffset(block), MirrorOffset(block) + kMirrorBlock,
                  base::Max(Device().caps().sparse_page, kMirrorBlock));
  if (!committed)
    return 0;
  if (!GuestImportable(block, kMirrorBlock))
    return 0;
  const bool watched = MirrorWatch(block, block + kMirrorBlock);
  rhi::CommandList* list = nullptr;
  if (g_frame.recording) {
    EndRegion();
    list = g_frame.list;
  } else {
    CsBatchBeginImpl();
    if (!g_cs.batch_open)
      return 0;
  }
  if (!MirrorCopy(block, kMirrorBlock, false, list))
    return 0;
  if (watched)
    g_cs.mirror_clean.insert(block);
  g_cs.mirror_cached.insert(block);
  return address;
}

bool GpuIndirectArgs(u64 args, u64 bytes) {
  if (!kMirror || !gcn::g_direct_table || !Mirror() ||
      !g_cs.mirror->address() || (args & 3) || !InMirror(args) ||
      (args & ~(kMirrorBlock - 1)) !=
          ((args + bytes - 1) & ~(kMirrorBlock - 1)))
    return false;
  if (!ResolveGuestTableWrites(args, bytes) ||
      CsRangeDirtyOverlapping(args, bytes))
    return false;
  CollectGuestWrites();
  const u64 block = args & ~(kMirrorBlock - 1);
  // A partial argument update can be pending without owning the block.
  // Submit it before the frame copies the block back from guest memory.
  if (g_cs.batch_open && !g_cs.batches[g_cs.batch_cur].in_frame &&
      PendingGuestWriteBatch(block, kMirrorBlock) == g_cs.batch_id &&
      !CsBatchSubmit())
    return false;
  if (MirrorOwned(block))
    return !(OwnAt(block).state.load(base::memory_order_acquire) &
             kOwnPending) ||
           CsBatchSubmit();
  return MirrorCacheBlock(block) != 0;
}

bool CanDrawIndirect(u32 prim_type, bool indexed) {
  return Device().caps().draw_indirect && (prim_type != 19 || indexed) &&
         !(Device().caps().backend == rhi::Backend::kD3D12 && prim_type == 5);
}

bool DrawParametersSupported() {
  return Device().caps().draw_parameters;
}

bool CanDrawMeshIndirect() {
  return Device().caps().mesh_shader;
}

rhi::Buffer* IndirectArgsBuffer(u64 args, u64* offset) {
  MirrorFrameRead();
  *offset = MirrorOffset(args);
  return g_cs.mirror;
}

constexpr u64 kIndirectRing = 4ull << 20;
constexpr u64 kIndirectEntry = 32;

// A slot in the indirect ring, or false when the ring is full this frame.
static bool IndirectRingSlot(u64* offset) {
  if (!g_cs.indirect_ring) {
    rhi::BufferDesc desc;
    desc.size = kIndirectRing;
    desc.usage = rhi::kBufferIndirect | rhi::kBufferCopySrc |
                 rhi::kBufferCopyDst | rhi::kBufferStorage;
    if (Device().caps().conditional)
      desc.usage |= rhi::kBufferPredicate;
    desc.name = "indirect args";
    g_cs.indirect_ring = CreateBuffer(Pool::kStreaming, desc);
    if (!g_cs.indirect_ring)
      return false;
  }
  if (g_cs.indirect_frame != g_frame.num) {
    g_cs.indirect_frame = g_frame.num;
    g_cs.indirect_frame_n = 0;
  }
  if (++g_cs.indirect_frame_n > kIndirectRing / kIndirectEntry / 4)
    return false;
  *offset = g_cs.indirect_head;
  g_cs.indirect_head = (g_cs.indirect_head + kIndirectEntry) % kIndirectRing;
  return true;
}

static rhi::Buffer* StageArgs(rhi::CommandList* list,
                              u64 args,
                              u64 bytes,
                              u64* offset,
                              u32 dst_access) {
  if (bytes > kIndirectEntry || !gpu::IsReadableRangeCached(args, bytes) ||
      !IndirectRingSlot(offset))
    return nullptr;
  if (!RecordGuestRead(list, args, bytes, g_cs.indirect_ring, *offset))
    return nullptr;
  list->Barrier(rhi::kAccessCopyWrite, dst_access);
  g_cs_stats.indirect_staged_n++;
  return g_cs.indirect_ring;
}

rhi::Buffer* StageIndirectArgs(rhi::CommandList* list,
                               u64 args,
                               u64 bytes,
                               u64* offset) {
  return StageArgs(list, args, bytes, offset, rhi::kAccessIndirectRead);
}

DELTA_OPTION(bool, kIndirectZeroBase, "DELTA_GPU_INDIRECT_ZERO_BASE", true);
// With draw parameters the shader reads the bases from BaseVertex and
// BaseInstance, so they stay. But GCN fetches vertex inputs by the raw index
// (the CP writes the base vertex only to a user SGPR), while Vulkan adds
// vertexOffset to the attribute fetch: a draw with vertex attributes still
// needs the vertex offset zeroed.

// GCN never adds an indirect draw's start vertex or start instance to the
// vertex and instance ids a shader sees: the CP writes them into user SGPRs
// and the shader adds them if it wants them. Vulkan folds firstVertex,
// vertexOffset and firstInstance into VertexIndex and InstanceIndex, so a
// shader indexing by instance id would read another element. Draw from a
// copy of the arguments with those fields zeroed.
DELTA_OPTION(bool,
             kIndirectDrawGuard,
             "DELTA_GPU_INDIRECT_DRAW_GUARD",
             true,
             "Skip an indirect draw whose GPU-read vertex or instance counts "
             "are out of range instead of letting it run for minutes");

struct DrawArgsGuard {
  rhi::BindGroupLayout* set = nullptr;
  rhi::PipelineLayout* layout = nullptr;
  rhi::Pipeline* pipeline = nullptr;
  bool tried = false;
} g_draw_guard;
const guest::SessionReset reset_draw_guard([] { g_draw_guard = {}; });

// The guest's counts reach the GPU unchecked; a garbage count makes one draw
// run for minutes with the shader cores idle. Zero its instance count.
bool GuardDrawArgs(rhi::CommandList* list, u64 slot) {
  auto& g = g_draw_guard;
  if (!g.tried) {
    g.tried = true;
    const auto code = gcn::BuildDrawArgsGuardShader();
    rhi::BindGroupLayoutDesc desc;
    desc.bindings = {{0, rhi::BindingType::kStorageBuffer, rhi::kStageCompute}};
    desc.push = true;
    g.set = Device().CreateBindGroupLayout(desc);
    rhi::PipelineLayoutDesc layout;
    layout.groups = {g.set};
    layout.push_constant_bytes = 16;
    layout.push_constant_stages = rhi::kStageCompute;
    g.layout = g.set ? Device().CreatePipelineLayout(layout) : nullptr;
    rhi::ComputePipelineDesc pipeline;
    pipeline.layout = g.layout;
    pipeline.code = rhi::Code(code);
    g.pipeline = g.layout && !code.empty()
                     ? Device().CreateComputePipeline(pipeline)
                     : nullptr;
  }
  if (!g.pipeline)
    return false;
  rhi::BindingWrite write;
  write.buffer = g_cs.indirect_ring;
  write.range = g_cs.indirect_ring->desc().size;
  const u32 params[] = {u32(slot / 4), 1u << 26, 1u << 20, 1u << 28};
  list->Barrier(rhi::kAccessCopyWrite,
                rhi::kAccessComputeRead | rhi::kAccessComputeWrite);
  list->SetPipeline(g.pipeline);
  list->PushBindGroup(0, g.set, &write, 1);
  list->SetPushConstants(0, sizeof(params), params);
  list->Dispatch(1, 1, 1);
  list->Barrier(rhi::kAccessComputeWrite, rhi::kAccessIndirectRead);
  return true;
}

rhi::Buffer* ZeroIndirectBases(rhi::CommandList* list,
                               rhi::Buffer* args,
                               u64 args_offset,
                               bool indexed,
                               const DrawInfo& draw,
                               u64* offset) {
  const bool offset_only = gcn::g_draw_parameters && draw.num_vattrs;
  const bool zero = kIndirectZeroBase && draw.indirect_base_sgprs &&
                    (!gcn::g_draw_parameters || offset_only);
  if (!zero && !kIndirectDrawGuard)
    return args;
  u64 slot;
  if (!IndirectRingSlot(&slot))
    return args;
  const u64 bytes = indexed ? 20 : 16;
  list->Barrier(rhi::kAccessAllWrite, rhi::kAccessCopyRead);
  list->CopyBuffer(g_cs.indirect_ring, slot, args, args_offset, bytes);
  list->Barrier(rhi::kAccessCopyWrite, rhi::kAccessCopyWrite);
  if (zero)
    list->FillBuffer(g_cs.indirect_ring, slot + (indexed ? 12 : 8),
                     offset_only ? 4 : 8, 0);
  if (!kIndirectDrawGuard || !GuardDrawArgs(list, slot))
    list->Barrier(rhi::kAccessCopyWrite, rhi::kAccessIndirectRead);
  *offset = slot;
  return g_cs.indirect_ring;
}

bool BeginGuestPredicate(u64 flag) {
  if (!Device().caps().conditional || !g_frame.recording || g_cs.predicate ||
      !FlushCsWritesForGpu(DefaultRenderer(), flag, 4, "cond"))
    return false;
  EndRegion();
  g_cs.predicate = StageArgs(g_frame.list, flag, 4, &g_predicate_offset,
                             rhi::kAccessPredicateRead);
  return g_cs.predicate != nullptr;
}

void EndGuestPredicate() {
  g_cs.predicate = nullptr;
}

rhi::Buffer* GuestPredicate(u64* offset) {
  *offset = g_predicate_offset;
  return g_cs.predicate;
}

namespace {
bool MirrorLive(u64 at) {
  const u64 block = at & ~(kMirrorBlock - 1);
  return g_cs.mirror_cached.count(block) && !MirrorOwned(block);
}

rhi::CommandList* MirrorRefreshList() {
  if (g_frame.recording) {
    EndRegion();
    return g_frame.list;
  }
  CsBatchBeginImpl();
  return g_cs.batch_open ? g_cs.list : nullptr;
}
}  // namespace

void MirrorRefreshWritten() {
  if (g_cs.mirror_stale.empty())
    return;
  rhi::CommandList* list = MirrorRefreshList();
  if (!list)
    return;
  list->Barrier(kAccessAll, rhi::kAccessCopyWrite);
  for (const auto& [first, end] : g_cs.mirror_stale) {
    if (!MirrorLive(first))
      continue;
    if (MirrorWatch(first, end))
      g_cs.mirror_clean.insert(first & ~(kMirrorBlock - 1));
    MirrorCopy(first, end - first, false, list);
  }
  g_cs.mirror_stale.clear();
}

void MirrorRefreshCached() {
  CollectGuestWrites();
  static int scanned_frame = -1;
  base::Vector<u64> released;
  if (scanned_frame != g_frame.num) {
    scanned_frame = g_frame.num;
    for (u64 block : g_cs.mirror_was_owned)
      if (!MirrorOwned(block))
        released.push_back(block);
  }
  for (u64 block : released) {
    g_cs.mirror_was_owned.erase(block);
    g_cs.mirror_cached.erase(block);
    if (const u64 address = MirrorCacheBlock(block))
      DirectRedirect(block, address);
  }
  if (g_cs.mirror_hot.empty())
    return;
  rhi::CommandList* list = MirrorRefreshList();
  if (!list)
    return;
  list->Barrier(kAccessAll, rhi::kAccessCopyWrite);
  base::Vector<u64> pages(g_cs.mirror_hot.begin(), g_cs.mirror_hot.end());
  base::Sort(pages.begin(), pages.end());
  for (size_t i = 0; i < pages.size();) {
    const u64 first = pages[i];
    u64 end = first + kMirrorHotPage;
    for (++i; i < pages.size() && pages[i] == end; ++i)
      end += kMirrorHotPage;
    const bool copy = MirrorLive(first);
    for (u64 page = first; page < end; page += kMirrorHotPage)
      if (!copy || GuestWriteTracker().Arm(page, kMirrorHotPage, true))
        g_cs.mirror_hot.erase(page);
    if (copy)
      MirrorCopy(first, end - first, false, list);
  }
}

namespace {
void AdvanceMirrorWindows(u64 first, u64 end) {
  auto it = g_cs.mirror_writes.upper_bound(first);
  if (it != g_cs.mirror_writes.begin())
    --it;
  u64 revision = 0;
  for (; it != g_cs.mirror_writes.end() && it->first < end; ++it)
    if (first < it->second.end) {
      if (!revision)
        revision = ++g_cs.mirror_seq;
      it->second.seq = revision;
    }
}

bool WatchMirrorHostReads(u64 base, u64 bytes) {
  bool tracked = true;
  for (u64 block = base & ~(kMirrorBlock - 1); block < base + bytes;
       block += kMirrorBlock)
    if (!InMirror(block) || !MirrorOwned(block)) {
      const u64 lo = base::Max(base, block);
      const u64 hi = base::Min(base + bytes, block + kMirrorBlock);
      tracked &= GuestWriteTracker().Arm(lo, hi - lo);
    }
  return tracked;
}
}  // namespace

bool MirrorSupplyTexture(u64 base,
                         const gcn::TextureLayout32& tiled,
                         const gcn::TextureLayout32& linear,
                         rhi::Texture* img,
                         rhi::TextureState state,
                         u64* seq) {
  const MirrorWrite* written = MirrorWritten(base, tiled.size);
  if (!written || !g_frame.recording)
    return false;
  const TileTable* table = GetTileTable(tiled, linear, tiled.elem_bytes < 4);
  if (!table)
    return false;
  if (!img)
    return true;
  if (*seq == written->seq)
    return true;
  const u64 revision = written->seq;
  g_cs.scratch_owner++;
  rhi::Buffer* scratch = AcquireScratch(linear.size);
  const bool mirrored = MirrorHoldsNewest(base, tiled.size);
  rhi::Buffer* source = mirrored ? g_cs.mirror : AcquireScratch(tiled.size);
  if (!scratch || !source)
    return false;
  rhi::BufferTextureCopy copies[16];
  for (u32 mip = 0; mip < linear.mip_levels; mip++) {
    const auto& level = linear.mips[mip];
    copies[mip].buffer_offset = level.offset;
    copies[mip].row_length = level.pitch;
    copies[mip].image_height = level.stored_height;
    copies[mip].region.mip = mip;
    copies[mip].region.layers = linear.layers;
    copies[mip].region.width = level.width;
    copies[mip].region.height = level.height;
  }
  EndRegion();
  rhi::CommandList* const list = g_frame.list;
  list->Barrier(rhi::kAccessComputeWrite | rhi::kAccessCopyWrite,
                rhi::kAccessCopyRead | rhi::kAccessComputeRead);
  if (!mirrored && !RecordGuestRead(list, base, tiled.size, source))
    return false;
  list->Barrier(rhi::kAccessCopyWrite, rhi::kAccessComputeRead);
  RecordImageTiling(list, *table, source, mirrored ? MirrorOffset(base) : 0,
                    tiled.size, scratch, linear.size, true);
  MirrorFrameRead();
  rhi::TextureBarrier b;
  b.texture = img;
  b.before = state;
  b.after = rhi::TextureState::kCopyDst;
  b.range.mips = linear.mip_levels;
  b.range.layers = linear.layers;
  list->Barrier(0, 0, &b, 1);
  list->CopyBufferToTexture(img, scratch, copies, linear.mip_levels);
  b.before = rhi::TextureState::kCopyDst;
  b.after = rhi::TextureState::kShaderRead;
  list->Barrier(0, 0, &b, 1);
  *seq = revision;
  if (!mirrored && !WatchMirrorHostReads(base, tiled.size))
    AdvanceMirrorWindows(base, base + tiled.size);
  if (g_cs.batch_open && !g_cs.batches[g_cs.batch_cur].in_frame)
    g_cs.chunk_needs_batch = true;
  g_cs_stats.tex_bridge_n++;
  g_cs_stats.tex_bridge_bytes += tiled.size;
  return true;
}

u64 MirrorRevision(u64 base, u64 bytes) {
  const MirrorWrite* written = MirrorWritten(base, bytes);
  return written && g_frame.recording ? written->seq : 0;
}

bool MirrorSupplyBuffer(u64 base, u64 bytes, rhi::Buffer* dst, u64 dst_off) {
  EndRegion();
  rhi::CommandList* const list = g_frame.list;
  list->Barrier(rhi::kAccessComputeWrite | rhi::kAccessCopyWrite,
                rhi::kAccessCopyRead);
  const bool mirrored = MirrorHoldsNewest(base, bytes);
  if (mirrored)
    list->CopyBuffer(dst, dst_off, g_cs.mirror, MirrorOffset(base), bytes);
  else if (!RecordGuestRead(list, base, bytes, dst, dst_off))
    return false;
  MirrorFrameRead();
  list->Barrier(rhi::kAccessCopyWrite, kAccessAll);
  if (!mirrored && !WatchMirrorHostReads(base, bytes))
    AdvanceMirrorWindows(base, base + bytes);
  if (g_cs.batch_open && !g_cs.batches[g_cs.batch_cur].in_frame)
    g_cs.chunk_needs_batch = true;
  g_cs_stats.buf_bridge_n++;
  g_cs_stats.buf_bridge_bytes += bytes;
  return true;
}

void MirrorNoteGuestWrites(u64 first, u64 end, bool announced) {
  if (g_cs.mirror_clean.empty() && g_cs.mirror_writes.empty())
    return;
  if (first >= end ||
      (first >= kMirrorLowWindow &&
       (end <= kMirrorPs5Base || first >= kMirrorPs5Base + kMirrorWindow)))
    return;
  if (announced)
    for (const auto& [lo, hi] : g_cs.mirror_self)
      if ((lo & ~u64(0xFFF)) <= first && end <= ((hi + 0xFFF) & ~u64(0xFFF)))
        return;
  AdvanceMirrorWindows(first, end);
  for (u64 block = first & ~(kMirrorBlock - 1); block < end;
       block += kMirrorBlock) {
    if (g_cs.own && InMirror(block) && !MirrorOwned(block))
      OwnAt(block).cpu_dirty.store(1, base::memory_order_release);
    g_cs.mirror_clean.erase(block);
    if (g_cs.mirror_cached.count(block))
      g_cs.mirror_stale.push_back(
          {base::Max(first, block), base::Min(end, block + kMirrorBlock)});
  }
}

void MirrorWritesCollected() {
  g_cs.mirror_self.clear();
}

DELTA_OPTION(bool,
             kMirrorTrim,
             "DELTA_GPU_MIRROR_TRIM",
             true,
             "Free mirror memory holding idle copies of guest memory when "
             "VRAM runs short");

namespace {
constexpr u64 MirrorAddress(u64 offset) {
  return offset < kMirrorLowWindow
             ? kMirrorPs4Base + offset
             : kMirrorPs5Base + (offset - kMirrorLowWindow);
}

// Whether the mirror's copy of `block` can go: guest memory holds its newest
// bytes, no frame since `idle_before` used it, and nothing reaches it
// through the mirror's address. Its next use copies it in again.
bool MirrorDroppable(u64 block, int idle_before) {
  const OwnBlock& o = OwnAt(block);
  if (o.used_frame > idle_before || o.state.load(base::memory_order_acquire))
    return false;
  for (const PendingGuestWrite& w : g_cs.pending_guest_writes)
    if (w.base < block + kMirrorBlock && block < w.end)
      return false;
  return !g_cs.mirror_cached.count(block) &&
         !g_cs.mirror_was_owned.count(block) && !DirectRedirected(block);
}

// Whether every block of the mirror page at `offset` can go; notes the
// newest frame that used one.
bool MirrorPageDroppable(u64 offset, u64 page, int idle_before, int* newest) {
  for (u64 at = offset; at < offset + page; at += kMirrorBlock) {
    const u64 block = MirrorAddress(at);
    if (!MirrorDroppable(block, idle_before))
      return false;
    *newest = base::Max(*newest, OwnAt(block).used_frame);
  }
  return true;
}

// Unbinds the mirror pages of backing blocks that hold nothing else, oldest
// first: unbinding part of a block frees nothing. A block's page that was in
// use at the last trim is checked first, so a busy block costs one check.
// It runs between frames: with the compute batch submitted, every list that
// read those pages is submitted, and the unbind runs after them on the GPU
// without the CPU waiting.
u64 TrimMirror(const TrimRequest& request) {
  if (!kMirrorTrim || request.spilled || !g_cs.mirror || !g_cs.own ||
      g_frame.recording || g_cs.failed ||
      (g_cs.batch_open && !CsBatchOpenOutOfFrame()))
    return 0;
  rhi::Device& device = Device();
  const u64 page = base::Max(device.caps().sparse_page, kMirrorBlock);
  const int idle_before =
      g_frame.num -
      static_cast<int>(base::Max<u32>(request.min_idle_frames, 8));
  base::Vector<base::Pair<int, u32>> idle;
  for (auto& [block, b] : g_cs.mirror_backings) {
    int newest = 0;
    if (b.hot != ~0ull && g_cs.mirror_pages.count(b.hot) &&
        !MirrorPageDroppable(b.hot, page, idle_before, &newest))
      continue;
    bool droppable = true;
    for (size_t i = 0; i < b.pages.size();) {
      // A page unbound with another block's pages.
      if (!g_cs.mirror_pages.count(b.pages[i])) {
        b.pages[i] = b.pages.back();
        b.pages.pop_back();
        continue;
      }
      if (!MirrorPageDroppable(b.pages[i], page, idle_before, &newest)) {
        b.hot = b.pages[i];
        droppable = false;
        break;
      }
      i++;
    }
    if (droppable && !b.pages.empty())
      idle.push_back({newest, block});
  }
  if (idle.empty())
    return 0;
  base::Sort(idle.begin(), idle.end(),
             [](const auto& a, const auto& b) { return a.first < b.first; });
  // BeginFrame submits it next anyway; the unbind must follow it.
  if (g_cs.batch_open && !CsBatchSubmit())
    return 0;
  const auto held = [&] {
    const rhi::MemoryUsage u =
        device.PoolUsage(static_cast<u32>(Pool::kMirror));
    return u.vram + u.system;
  };
  const u64 before = held();
  u64 freed = 0;
  for (const auto& [newest, block] : idle) {
    if (freed >= request.bytes)
      break;
    base::Vector<u64> offsets =
        base::move(g_cs.mirror_backings.find(block)->second.pages);
    g_cs.mirror_backings.erase(block);
    base::Sort(offsets.begin(), offsets.end());
    for (size_t i = 0; i < offsets.size();) {
      const u64 lo = offsets[i];
      u64 hi = lo + page;
      for (++i; i < offsets.size() && offsets[i] <= hi; ++i)
        hi = base::Max(hi, offsets[i] + page);
      for (u64 at = lo; at < hi; at += kMirrorBlock)
        g_cs.mirror_clean.erase(MirrorAddress(at));
      for (u64 at = lo; at < hi; at += page)
        g_cs.mirror_pages.erase(at);
      device.DecommitSparse(g_cs.mirror, lo, hi - lo);
    }
    const u64 now = held();
    freed = before > now ? before - now : 0;
  }
  return freed;
}

const VramTrimmer g_trim_mirror(Pool::kMirror, 60, TrimMirror);
}  // namespace

}  // namespace gpu::render
