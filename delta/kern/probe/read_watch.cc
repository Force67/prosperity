/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "kern/probe/read_watch.h"

#include <sys/uio.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>

#include "base/algorithm.h"
#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/memory/unique_pointer.h"
#include "base/containers/vector.h"
#include "base/logging.h"
#include "base/strings/xstring.h"
#include "base/threading/lock_guard.h"
#include "base/threading/mutex.h"
#include "base/time/time.h"
#include "guest/session.h"
#include "io/file.h"
#include "kern/vfs.h"
#include "options/options.h"

namespace kern::probe {
namespace {
DELTA_OPTION(const char*,
             kReadWatch,
             "DELTA_READ_WATCH",
             nullptr,
             "<hex addr>[:<hex size>] or all: log file reads into that range");
DELTA_OPTION(u32,
             kReadVerify,
             "DELTA_READ_VERIFY",
             0,
             "every N seconds, re-read recent file reads and report guest "
             "memory that no longer matches the file");

struct Range {
  bool all = false;
  uintptr_t lo = 0, hi = 0;
};

Range Parse() {
  Range r;
  const char* s = kReadWatch;
  if (!s || !*s)
    return r;
  if (std::strcmp(s, "all") == 0) {
    r.all = true;
    return r;
  }
  r.lo = std::strtoull(s, nullptr, 16);
  const char* colon = std::strchr(s, ':');
  r.hi = r.lo + (colon ? std::strtoull(colon + 1, nullptr, 16) : 0x10000);
  return r;
}

const Range& Watched() {
  static const Range range = Parse();
  return range;
}

// DELTA_READ_VERIFY: the reads of the last few seconds, checked against the
// file once they are old enough that the guest has consumed them. A read a
// later read overlapped is skipped (the buffer was reused); what is left and
// differs from the file was written by something that is not a read.
struct Recent {
  base::String path;
  i64 offset;
  uintptr_t dst;
  u64 size;
  u64 seq;
  base::TimeTicks at;
};

constexpr u64 kRing = 8192;
base::Mutex g_ring_m;
base::Vector<Recent> g_ring;
u64 g_seq = 0;

bool ReadGuest(uintptr_t addr, void* out, size_t n) {
  iovec local{out, n};
  iovec remote{reinterpret_cast<void*>(addr), n};
  return ::process_vm_readv(::getpid(), &local, 1, &remote, 1, 0) ==
         static_cast<ssize_t>(n);
}

using FileCache = base::HashMap<base::String, base::UniquePointer<io::File>>;

void Verify(const Recent& r, FileCache& files) {
  auto it = files.find(r.path);
  if (it == files.end()) {
    auto f = base::MakeUnique<io::File>();
    f->Reset(vfs::OpenRead(r.path.c_str()).GetBase());
    it = files.emplace(r.path, base::move(f)).first;
  }
  io::File& file = *it->second;
  if (!file.Exists())
    return;
  base::Vector<u8> want(r.size), have(r.size);
  file.Seek(r.offset, io::SeekMode::kSeekSet);
  const u64 got = file.Read(want.data(), r.size);
  if (!ReadGuest(r.dst, have.data(), got))
    return;
  u64 first = got, diff = 0, zero = 0;
  for (u64 i = 0; i < got; i++) {
    if (want[i] == have[i])
      continue;
    if (first == got)
      first = i;
    diff++;
    zero += have[i] == 0;
  }
  if (!diff)
    return;
  BASE_LOGW("readverify",
            "{} off={:#x} dst={:#x} size={:#x}: {:#x} bytes differ from "
            "+{:#x} ({:#x} of them zero), {:.1f} s after the read",
            r.path.c_str(), r.offset, r.dst, r.size, diff, first, zero,
            (base::TimeTicks::Now() - r.at).InSecondsF());
}

void Verifier() {
  const u32 period = kReadVerify;
  FileCache files;
  u64 checked = 0;
  while (!guest::Stopping()) {
    guest::SleepForMilliseconds(period * 1000);
    base::Vector<Recent> batch;
    {
      base::LockGuard<base::Mutex> lk(g_ring_m);
      batch = g_ring;
    }
    // Newest first, so a range a later read covered is known before the
    // older read into it comes up.
    base::Sort(batch.data(), batch.data() + batch.size(),
               [](const Recent& a, const Recent& b) { return a.seq > b.seq; });
    base::Map<uintptr_t, uintptr_t> covered;
    auto overlaps = [&](uintptr_t lo, uintptr_t hi) {
      auto c = covered.upper_bound(lo);
      if (c != covered.begin()) {
        auto p = c;
        --p;
        if (p->second > lo)
          return true;
      }
      return c != covered.end() && c->first < hi;
    };
    const base::TimeTicks now = base::TimeTicks::Now();
    u64 newest = checked;
    for (const Recent& r : batch) {
      const uintptr_t lo = r.dst, hi = r.dst + r.size;
      const bool hidden = overlaps(lo, hi);
      covered.insert(lo, hi);
      if (hidden || r.seq < checked ||
          now - r.at < base::Seconds(static_cast<i64>(period)))
        continue;
      newest = base::Max(newest, r.seq + 1);
      Verify(r, files);
    }
    checked = newest;
  }
}
}  // namespace

bool ReadWatching() {
  return Watched().all || Watched().hi != 0 || kReadVerify != 0;
}

void NoteFileRead(const char* how,
                  const char* path,
                  i64 offset,
                  const void* dst,
                  u64 size,
                  i64 result) {
  const uintptr_t lo = reinterpret_cast<uintptr_t>(dst);
  if (kReadVerify && result > 0 && path) {
    static const bool started = [] {
      guest::SpawnThread("readverify", [] { Verifier(); });
      return true;
    }();
    (void)started;
    base::LockGuard<base::Mutex> lk(g_ring_m);
    Recent r{base::String(path),           offset, lo, static_cast<u64>(result),
             g_seq++, base::TimeTicks::Now()};
    if (g_ring.size() < kRing)
      g_ring.push_back(base::move(r));
    else
      g_ring[r.seq % kRing] = base::move(r);
  }
  const Range& range = Watched();
  if (!range.all && (range.hi == 0 || lo >= range.hi || lo + size <= range.lo))
    return;
  const auto* b = static_cast<const u8*>(dst);
  u8 head[8] = {};
  if (result > 0)
    std::memcpy(head, b, result < 8 ? static_cast<size_t>(result) : 8);
  BASE_LOGI("readwatch",
            "{} {} off={:#x} dst={:#x} size={:#x} -> {:#x} "
            "head={:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            how, path ? path : "?", offset, lo, size, result, head[0], head[1],
            head[2], head[3], head[4], head[5], head[6], head[7]);
}

}  // namespace kern::probe
