/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "kern/probe/sotc_heap.h"

#include <sys/mman.h>
#include <unistd.h>
#include <cstdio>

#include "base/logging.h"
#include "base/strings/format.h"
#include "kern/crash.h"
#include "kern/module.h"
#include "kern/process.h"
#include "options/options.h"

namespace kern::probe {
namespace {

DELTA_OPTION(bool, kSotcHeapDiag, "DELTA_SOTC_HEAP_DIAG", false);

enum {
  RAX,
  RCX,
  RDX,
  RBX,
  RSP,
  RBP,
  RSI,
  RDI,
  R8,
  R9,
  R10,
  R11,
  R12,
  R13,
  R14,
  R15
};

bool IsMapped(u64 va) {
  if (va < 0x10000)
    return false;
  const long pg = sysconf(_SC_PAGESIZE);
  unsigned char vec = 0;
  void* pa = reinterpret_cast<void*>(va & ~((u64)pg - 1));
  return mincore(pa, 1, &vec) == 0;
}

bool TrkRd64(u64 va, u64& out) {
  if (!IsMapped(va) || !IsMapped(va + 7))
    return false;
  out = *reinterpret_cast<const u64*>(va);
  return true;
}

// ---------------------------------------------------------------------------
// SOTC AllocationTracker walk (crash-scoped diagnostic): the eboot's record
// lookup @+0x47ab0 returned NULL and the caller deref'd [rec+0x58]/[rec+0x50];
// walk the tracker's record list to answer whether the freed KEY is absent,
// relocated, or in the other tracker. Layout (from disasm): tracker +0x28
// listener, +0x38 sentinel, +0x48 first record, +0x70 spinlock, +0x80 bytes,
// +0x90 count; record node +0x08 prev, +0x10 next, +0x58 size, +0x60 base.
// (tracker,key) are recovered from RSP ([rsp+0x18]=r13, [rsp+0x20]=r14; both
// fns push rbp;r15;r14;r13;r12;rbx;rax before the fault), not the callee-saved
// regs, whose FEX reconstruction is unreliable.
// ---------------------------------------------------------------------------
// Re-walk the title's size-ordered free tree like the faulting insert and name
// the FIELD holding the bad pointer (the insert only ever has the VALUE in a
// register). The walk (eboot+0x48a70, dlmalloc-shaped): state+0x80 is tree head
// and sentinel, a node points at chunk+0x10 (size word at node-8), children are
// node[0]/node[1], branch is `newsz < cursz ? 0 : 1`, exact match ends the
// walk.
// The whole tree, depth first, for a fault elsewhere in the allocator (the
// insert replay above needs the insert's live size): names the first link
// that points at something that is no longer a free chunk, and its writer.
void SotcScanFreeTree(u64 state) {
  const u64 sentinel = state + 0x80;
  u64 head = 0;
  if (!TrkRd64(sentinel, head)) {
    BASE_LOGI("freetree", "  scan: state {:#x} not mapped", state);
    return;
  }
  u64 stack[512], fields[512];
  int sp = 0, visited = 0;
  stack[sp] = head;
  fields[sp++] = sentinel;
  while (sp > 0) {
    --sp;
    const u64 cur = stack[sp], field = fields[sp];
    if (cur == sentinel || cur == 0)
      continue;
    if (++visited > 1 << 16) {
      BASE_LOGI("freetree", "  scan: over {} nodes, stopped", visited);
      return;
    }
    u64 sz = 0;
    if (!TrkRd64(cur - 8, sz) || !(sz & ~7ull) || (sz & ~7ull) >= 0x8000000) {
      BASE_LOGI("freetree",
                "  scan: the link at {:#x} points at {:#x} (size word {:#x}), "
                "not a free chunk; {} nodes visited",
                field, cur, sz, visited);
      char csr[512];
      for (const u64 at : {field, cur})
        BASE_LOGI("freetree", "    {:#x}: {}", at,
                  DescribeCsRange(at, csr, sizeof(csr))
                      ? csr
                      : "no GPU range or write covers it");
      return;
    }
    for (int c = 0; c < 2 && sp < 510; c++) {
      u64 child = 0;
      if (!TrkRd64(cur + c * 8, child))
        continue;
      stack[sp] = child;
      fields[sp++] = cur + c * 8;
    }
  }
  BASE_LOGI("freetree", "  scan: {} nodes, every link is a free chunk",
            visited);
}

void SotcWalkFreeTree(u64 state, u64 newsz) {
  const u64 sentinel = state + 0x80;
  BASE_LOGI("freetree", "  state={:#x} sentinel={:#x} newsz={:#x}",
            (unsigned long long)state, (unsigned long long)sentinel,
            (unsigned long long)newsz);
  u64 cur = 0;
  if (!TrkRd64(sentinel, cur)) {
    BASE_LOGI("freetree", "  head not mapped, nothing to walk");
    return;
  }
  u64 field = sentinel;  // where `cur` was loaded from
  for (int step = 0; step < 64; step++) {
    if (cur == sentinel) {
      BASE_LOGI("freetree",
                "  step {}: back at the sentinel, the tree is intact, the "
                "bad pointer is NOT here",
                step);
      return;
    }
    u64 sz = 0;
    if (!TrkRd64(cur - 8, sz)) {
      BASE_LOGI("freetree",
                "  step {}: node {:#x} is UNMAPPED (its size word at {:#x} "
                "cannot be read) - THIS IS THE FAULT",
                step, (unsigned long long)cur, (unsigned long long)(cur - 8));
      BASE_LOGI("freetree",
                "  the bad pointer was loaded FROM {:#x}  <== arm the write "
                "census here (DELTA_GUEST_WHIST={:x}:8:8)",
                (unsigned long long)field, (unsigned long long)field);
      // What surrounds the corrupt field: its neighbours often show the intact
      // originals, which says whether the whole node or just one word was hit.
      const u64 win = field & ~0x3full;
      base::String winwords;
      for (int i = 0; i < 8; i++) {
        u64 v = 0;
        if ((i % 4) == 0)
          base::FormatTo(winwords,
                         "\n  {:#x}:", (unsigned long long)(win + i * 8));
        base::FormatTo(winwords, " {:016x}",
                       (unsigned long long)(TrkRd64(win + i * 8, v) ? v : 0));
      }
      BASE_LOGI("freetree", "{}", winwords.c_str());
      // SotC's stale links read as a valid 40-bit guest pointer with rubbish
      // above: the word is whatever the reused chunk's new owner stored there.
      BASE_LOGI("freetree",
                "\n  bad value {:#x}: low40={:#x}, "
                "bits40+={:#x} (so probably not a pointer)",
                (unsigned long long)cur,
                (unsigned long long)(cur & 0xffffffffffull),
                (unsigned long long)(cur >> 40));
      // Inside guest memory the GPU module snapshots and copies back? Then the
      // compute writeback is reverting the allocator's own stores.
      char csr[256];
      if (DescribeCsRange(field, csr, sizeof(csr)))
        BASE_LOGI("freetree",
                  "  the field IS inside a compute staging range: {}", csr);
      else
        BASE_LOGI("freetree", "  no compute staging range covers the field");
      return;
    }
    sz &= ~7ull;
    const int idx = (newsz < sz) ? 0 : 1;
    // A free chunk's size is small, non-zero and 8-granular (the allocator
    // masks the size word with ~7; a real 0x158 chunk failed a 16-alignment
    // test). A walk running off the tree shows up HERE, one step before it
    // dereferences something unmapped; blaming the dereference blames the
    // wrong field.
    const bool plausible = sz && sz < 0x8000000ull && (sz & 7) == 0;
    BASE_LOGI("freetree", "  step {}: node={:#x} size={:#x} -> child[{}]{}",
              step, (unsigned long long)cur, (unsigned long long)sz, idx,
              plausible ? "" : "   <== NOT A FREE CHUNK ANY MORE");
    if (!plausible) {
      BASE_LOGI("freetree",
                "  the tree left itself here: the link at {:#x} still points "
                "at {:#x}, which is no longer a free chunk",
                (unsigned long long)field, (unsigned long long)cur);
      char csr1[256];
      if (DescribeCsRange(field, csr1, sizeof(csr1)))
        BASE_LOGI("freetree",
                  "    the STALE LINK is inside a compute staging range: {}",
                  csr1);
      else
        BASE_LOGI("freetree",
                  "    no compute staging range covers the stale link at {:#x}",
                  (unsigned long long)field);
      if (DescribeCsRange(cur, csr1, sizeof(csr1)))
        BASE_LOGI("freetree",
                  "    the reused CHUNK is inside a compute staging range: {}",
                  csr1);
      const u64 win2 = (field & ~0x1full) - 0x20;
      base::String win2words;
      for (int i = 0; i < 12; i++) {
        u64 v = 0;
        if ((i % 4) == 0)
          base::FormatTo(win2words,
                         "\n  {:#x}:", (unsigned long long)(win2 + i * 8));
        base::FormatTo(win2words, " {:016x}",
                       (unsigned long long)(TrkRd64(win2 + i * 8, v) ? v : 0));
      }
      base::FormatTo(win2words, "\n");
      BASE_LOGI("freetree", "{}", win2words.c_str());
    }
    if (newsz == sz) {
      BASE_LOGI("freetree", "  exact size match, walk ends here");
      return;
    }
    field = cur + (u64)idx * 8;
    if (!TrkRd64(field, cur)) {
      BASE_LOGI("freetree", "  child field {:#x} unmapped, stop",
                (unsigned long long)field);
      return;
    }
  }
  BASE_LOGI("freetree", "  64 steps without terminating (a cycle?)");
}

// Walk one tracker's record list; report count/bytes, whether `key` is covered,
// and the 8 records nearest by |base-key|. True if `key` is inside a record.
bool SotcWalkTracker(u64 tracker, u64 key, const char* tag) {
  BASE_LOGI("trkwalk", "{}  tracker={:#x} key={:#x}", tag,
            (unsigned long long)tracker, (unsigned long long)key);
  if (!IsMapped(tracker) || !IsMapped(tracker + 0x98)) {
    BASE_LOGI("trkwalk", "{}    tracker not mapped, skip", tag);
    return false;
  }
  u64 sentinel = tracker + 0x38;
  u64 first = 0, hdr_count = 0, hdr_bytes = 0, listener = 0;
  TrkRd64(tracker + 0x48, first);
  TrkRd64(tracker + 0x90, hdr_count);
  TrkRd64(tracker + 0x80, hdr_bytes);
  TrkRd64(tracker + 0x28, listener);
  BASE_LOGI("trkwalk",
            "{}    listener={:#x} first={:#x} count(+0x90)={} "
            "bytes(+0x80)={:#x}",
            tag, (unsigned long long)listener, (unsigned long long)first,
            (unsigned long long)hdr_count, (unsigned long long)hdr_bytes);
  // Nearest-8 online selection by absolute distance from key.
  u64 nb[8], ns[8], nd[8];
  for (int i = 0; i < 8; i++) {
    nb[i] = ns[i] = 0;
    nd[i] = ~0ull;
  }
  u64 node = first, walked = 0, sum_size = 0;
  bool covered = false, cover_printed = false;
  for (; walked < 200000; walked++) {
    if (node == sentinel || node == 0)
      break;
    if (!IsMapped(node) || !IsMapped(node + 0x60 + 7)) {
      BASE_LOGI("trkwalk", "{}    node {:#x} unmapped, stop", tag,
                (unsigned long long)node);
      break;
    }
    u64 base = 0, size = 0, next = 0;
    TrkRd64(node + 0x60, base);
    TrkRd64(node + 0x58, size);
    TrkRd64(node + 0x10, next);
    sum_size += size;
    if (base <= key && key < base + size) {
      covered = true;
      if (!cover_printed) {
        BASE_LOGI("trkwalk",
                  "{}    *** COVER: rec {:#x} base={:#x} size={:#x} "
                  "end={:#x} contains key ***",
                  tag, (unsigned long long)node, (unsigned long long)base,
                  (unsigned long long)size, (unsigned long long)(base + size));
        cover_printed = true;
      }
    }
    u64 d = base > key ? base - key : key - base;
    // insert into nearest-8 if closer than the current worst
    int worst = 0;
    for (int i = 1; i < 8; i++)
      if (nd[i] > nd[worst])
        worst = i;
    if (d < nd[worst]) {
      nd[worst] = d;
      nb[worst] = base;
      ns[worst] = size;
    }
    node = next;
  }
  BASE_LOGI("trkwalk", "{}    walked {} records, sum(size)={:#x}, key {}", tag,
            (unsigned long long)walked, (unsigned long long)sum_size,
            covered ? "IS COVERED" : "is NOT covered by any record");
  // sort nearest-8 by distance (tiny insertion sort)
  for (int i = 0; i < 8; i++)
    for (int j = i + 1; j < 8; j++)
      if (nd[j] < nd[i]) {
        u64 t;
        t = nd[i];
        nd[i] = nd[j];
        nd[j] = t;
        t = nb[i];
        nb[i] = nb[j];
        nb[j] = t;
        t = ns[i];
        ns[i] = ns[j];
        ns[j] = t;
      }
  BASE_LOGI("trkwalk", "{}    8 nearest records to key (by |base-key|):", tag);
  for (int i = 0; i < 8; i++) {
    if (nd[i] == ~0ull)
      break;
    long long signed_delta = (long long)(nb[i] - key);
    BASE_LOGI("trkwalk",
              "{}     base={:#x} size={:#x} end={:#x}  base-key={:+} ({:#x})",
              tag, (unsigned long long)nb[i], (unsigned long long)ns[i],
              (unsigned long long)(nb[i] + ns[i]), signed_delta,
              (unsigned long long)nd[i]);
  }
  return covered;
}

}  // namespace

void SotcHeapFault(u64 grip, const u64* g) {
  if (!kSotcHeapDiag)
    return;
  // The eboot's base, from the module whose text holds the fault.
  u64 ebase = 0;
  if (auto* proc = Process::GetActive()) {
    for (auto& mod : proc->GetModuleList()) {
      auto& mi = mod->GetInfo();
      auto* t = mi.text_seg.addr;
      if (t && grip >= (uintptr_t)t && grip < (uintptr_t)t + mi.text_seg.size) {
        ebase = (u64)t;
        break;
      }
    }
  }
  if (!ebase)
    return;
  const u64 off = grip - ebase;

  // ---- SOTC free-tree walk (diagnostic; see helper above) ----
  // Fire inside the eboot's free-tree insert (+0x48a70..+0x48b64), where
  // every heap-corruption fault in this title lands; r15=arg0, rdx=size, both
  // live.
  {
    if (off >= 0x48a70 && off < 0x48b64)
      SotcWalkFreeTree(g[R15], g[RDX] & ~7ull);
    else if (off >= 0x47000 && off < 0x4b000 && g[RDI] >= 0x8000000000ull &&
             g[RDI] < 0x8700000000ull)
      SotcScanFreeTree(g[RDI]);
  }

  // ---- SOTC AllocationTracker walk (diagnostic; see helper above) ----
  // Fire only inside the eboot's untrack-on-free fns (+0x18920 CPU / +0x8d930
  // GPU); resolve the eboot base from the module containing grip.
  {
    bool inTrk = ((off >= 0x18000 && off < 0x19000) ||
                  (off >= 0x8d000 && off < 0x8e000));
    if (inTrk) {
      BASE_LOGI("trkwalk",
                "\n  === SOTC tracker walk (eboot base={:#x}, fault off={:#x}) "
                "===",
                (unsigned long long)ebase, (unsigned long long)off);
      // Recover (tracker,key) from the saved-register slots on the stack
      // (reliable regardless of FEX callee-saved reconstruction):
      // [rsp+0x18]=saved r13=TRACKER  [rsp+0x20]=saved r14=KEY
      u64 rsp = g[RSP];
      u64 trkStk = 0, keyStk = 0;
      bool haveStk = TrkRd64(rsp + 0x18, trkStk) && TrkRd64(rsp + 0x20, keyStk);
      BASE_LOGI("trkwalk",
                " from-stack: tracker={:#x} key={:#x} (ok={}) | "
                "from-reg: r13={:#x} r14={:#x}",
                (unsigned long long)trkStk, (unsigned long long)keyStk, haveStk,
                (unsigned long long)g[R13], (unsigned long long)g[R14]);
      // Prefer the stack-recovered tracker/key; fall back to the regs if the
      // stack slot doesn't look like a mapped module-space pointer.
      auto plausible = [](u64 t) { return InModuleRegion(t) && IsMapped(t); };
      u64 tracker = plausible(trkStk) ? trkStk : g[R13];
      u64 key = (haveStk && keyStk) ? keyStk : g[R14];
      // Raw tracker header window (fallback context: +0x00..0xa0).
      if (IsMapped(tracker)) {
        auto* q = reinterpret_cast<const u64*>(tracker);
        base::String trkwords;
        for (int i = 0; i < 20; i++) {
          if ((i % 4) == 0)
            base::FormatTo(trkwords, "\n  trk+{:03x}:", i * 8);
          base::FormatTo(trkwords, " {:016x}", (unsigned long long)q[i]);
        }
        base::FormatTo(trkwords, "\n");
        BASE_LOGI("trkwalk", "{}", trkwords.c_str());
      }
      // 1) Walk the tracker the fault came from.
      bool inThis = SotcWalkTracker(tracker, key, "fault");
      // 2) Cross-check the other known tracker instances (the two
      // GPU/renderer
      //    tracker globals @ base+0x2ed3350 / +0x2ed33b0) for the same key.
      u64 gpuA = ebase + 0x2ed3350, gpuB = ebase + 0x2ed33b0;
      bool inA = false, inB = false;
      if (gpuA != tracker)
        inA = SotcWalkTracker(gpuA, key, "gpuA");
      if (gpuB != tracker)
        inB = SotcWalkTracker(gpuB, key, "gpuB");
      // 3) Emulator-side VMA view of the key.
      if (auto* proc = Process::GetActive()) {
        auto pi = proc->GetVma().Get(reinterpret_cast<u8*>(key));
        if (pi) {
          u64 vb = (u64)pi->ptr, ve = vb + pi->size;
          BASE_LOGI("trkwalk",
                    " emu VMA: key {:#x} is IN region [{:#x},{:#x}) "
                    "size={:#x} sceProt={:#x} reserved={} name={}  "
                    "key-regionbase={:+}",
                    (unsigned long long)key, (unsigned long long)vb,
                    (unsigned long long)ve, (unsigned long long)pi->size,
                    pi->sce_prot, pi->reserved, pi->name ? pi->name : "(null)",
                    (long long)(key - vb));
        } else {
          BASE_LOGI("trkwalk", " emu VMA: key {:#x} is in NO tracked region",
                    (unsigned long long)key);
        }
      }
      BASE_LOGI("trkwalk",
                " SUMMARY: key covered in fault-tracker={} gpuA={} gpuB={}",
                inThis, inA, inB);
      BASE_LOGI("trkwalk", "  === end SOTC tracker walk ===\n");
      std::fflush(stderr);
    }
  }
}

}  // namespace kern::probe
