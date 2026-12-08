/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "kern/probe/shm_audio.h"

#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "base/atomic.h"
#include "base/containers/hash_map.h"
#include "base/containers/vector.h"
#include "base/logging.h"
#include "base/time/time.h"
#include "guest/session.h"
#include "kern/lv2/sys_mem.h"
#include "options/options.h"

namespace kern::probe {
namespace {

DELTA_OPTION(const char*, kShmFilter, "DELTA_SHM_AUDIO_FILTER", nullptr);
DELTA_OPTION(const char*, kShmPoison, "DELTA_SHM_AUDIO_POISON", nullptr);
DELTA_OPTION(const char*,
             kShmPoisonFilter,
             "DELTA_SHM_AUDIO_POISON_FILTER",
             nullptr);
DELTA_OPTION(bool, kShmRepoison, "DELTA_SHM_AUDIO_REPOISON", false);
DELTA_OPTION(const char*, kShmProbe, "DELTA_SHM_AUDIO_PROBE", nullptr);
DELTA_OPTION(const char*, kShmDump, "DELTA_SHM_AUDIO_DUMP", nullptr);
DELTA_OPTION(unsigned, kShmDumpMs, "DELTA_SHM_AUDIO_DUMP_MS", 10);
DELTA_OPTION(unsigned, kShmDumpN, "DELTA_SHM_AUDIO_DUMP_N", 400);
DELTA_OPTION(size_t, kShmDumpMax, "DELTA_SHM_AUDIO_DUMP_MAX", 1u << 20);
DELTA_OPTION(bool, kShmAudioDumpDelta, "DELTA_SHM_AUDIO_DUMP_DELTA", false);
DELTA_OPTION(bool, kShmAudioTrace, "DELTA_SHM_AUDIO_TRACE", false);

const char* ShmAudioFilter() {
  const char* v = kShmFilter;
  return (v && *v) ? v : "shm_";
}

bool ShmAudioMatch(const base::String& n) {
  return n.find(ShmAudioFilter()) != base::String::npos;
}

bool ShmAudioTraceOn() {
  return kShmAudioTrace;
}

u64 ShmAudioNowUs() {
  return (u64)(base::TickClock::NowNs() / 1000);
}

base::String ShmAudioSanitize(const base::String& n) {
  base::String s;
  for (char c : n)
    s += (c == '/' || c == '\\') ? '_' : c;
  return s;
}

// DELTA_SHM_AUDIO_POISON=<byte>: fill matching regions (filter default "_A") on
// first map; silence is otherwise indistinguishable from untouched.
bool ShmAudioPoisonQuiet(const base::String& name, u8* base, size_t size) {
  const char* pv = kShmPoison;
  if (!pv || !base || !size)
    return false;
  const char* pf = (kShmPoisonFilter && *kShmPoisonFilter.get())
                       ? kShmPoisonFilter.get()
                       : "_A";
  if (name.find(pf) == base::String::npos)
    return false;
  std::memset(base, (int)std::strtol(pv, nullptr, 0), size);
  return true;
}

void ShmAudioRepoison(const base::String& name, u8* base, size_t size) {
  if (!kShmRepoison)
    return;
  ShmAudioPoisonQuiet(name, base, size);
}

base::Atomic<bool> g_shm_audio_dumper{false};
const guest::SessionReset g_reset_dumper(
    [] { guest::ResetResource(g_shm_audio_dumper); });

void ShmAudioDumperMain(base::String dir,
                        unsigned period_ms,
                        unsigned max_snaps,
                        size_t max_bytes,
                        bool delta_only) {
  base::HashMap<base::String, FILE*> files;
  base::HashMap<base::String, base::Vector<u8>> prev;
  FILE* idx = std::fopen((dir + "/index.txt").c_str(), "w");
  struct CloseFiles {
    base::HashMap<base::String, FILE*>& files;
    FILE* index;
    ~CloseFiles() {
      for (auto& [name, file] : files)
        if (file)
          std::fclose(file);
      if (index)
        std::fclose(index);
    }
  } close_files{files, idx};
  struct Reg {
    base::String n;
    u8* b;
    size_t sz;
  };
  base::Vector<u8> cur;
  for (unsigned seq = 0; seq < max_snaps; seq++) {
    base::Vector<Reg> regs;
    // map_size, not size: AudioOut writes its port slots into the page
    // padding beyond the ftruncate'd length (see audio_daemon.cc).
    ForEachShm([&](const base::String& n, u8* b, size_t, size_t map_size) {
      if (map_size && ShmAudioMatch(n))
        regs.push_back({n, b, map_size});
    });
    const u64 t = ShmAudioNowUs();
    for (auto& r : regs) {
      FILE*& f = files[r.n];
      if (!f)
        f = std::fopen((dir + "/" + ShmAudioSanitize(r.n) + ".bin").c_str(),
                       "wb");
      if (!f)
        continue;
      const size_t len = r.sz < max_bytes ? r.sz : max_bytes;
      // Racy by construction: tearing shows up as torn samples, never a wrong
      // cursor value.
      cur.assign(r.b, r.b + len);
      auto& p = prev[r.n];
      const bool same =
          (p.size() == len) && std::memcmp(p.data(), cur.data(), len) == 0;
      // Per-tick fingerprint (non-zero count + FNV-1a) so a long run can be
      // judged without keeping its bytes.
      size_t nz = 0;
      u64 h = 1469598103934665603ull;
      for (size_t i = 0; i < len; i++) {
        nz += cur[i] != 0;
        h = (h ^ cur[i]) * 1099511628211ull;
      }
      long off = -1;
      if (!delta_only || !same) {
        off = std::ftell(f);
        std::fwrite(cur.data(), 1, len, f);
        p = cur;
      }
      // Repoison after sampling so the next snapshot shows exactly this tick's
      // writes; destroys the contents.
      ShmAudioRepoison(r.n, r.b, len);
      if (idx)
        std::fprintf(idx, "%u %llu %s %ld %zu %zu %016llx\n", seq,
                     (unsigned long long)t, r.n.c_str(), off, len, nz,
                     (unsigned long long)h);
    }
    if (idx)
      std::fflush(idx);
    guest::SleepForMilliseconds(period_ms);
  }
  BASE_LOGI("shmaudio", "dumper finished");
}

// ---------------------------------------------------------------------------
// DELTA_SHM_AUDIO_PROBE=<us>: SPEC VALIDATION HARNESS, default OFF. Plays
// nothing; performs the consumer half of the LLE audio output client handshake:
// walk the 26 port slots of "/shm_<pid>_C", read a block from the matching
// "_A" region, compute a peak, zero +0x00 to release the port. Pair with
// DELTA_AUDIOMIX_ACK. Correct layout => peaks track the HLE reference.
// ---------------------------------------------------------------------------
void ShmAudioProbeMain(long period_us) {
  constexpr size_t kHdr = 0x20, kStride = 0x250, kSlots = 26;
  u64 ticks = 0, blocks = 0;
  float peak_max = 0.f;
  auto last = ShmAudioNowUs();
  for (;;) {
    guest::SleepForMicroseconds(period_us);
    ticks++;
    u8* ctl_raw = nullptr;
    size_t ctl_size = 0;
    struct Areg {
      int idx;
      u8* b;
      size_t sz;
    };
    base::Vector<Areg> as;
    ForEachShm([&](const base::String& n, u8* b, size_t size, size_t) {
      if (n.size() <= 2 || n.compare(0, 5, "/shm_") != 0)
        return;
      if (n.compare(n.size() - 2, 2, "_C") == 0) {
        ctl_raw = b;
        ctl_size = size;
      } else if (n.compare(n.size() - 2, 2, "_A") == 0) {
        // "/shm_<pid>_<idx>_A" -> idx
        size_t s = n.rfind('_', n.size() - 3);
        if (s != base::String::npos)
          as.push_back({std::atoi(n.c_str() + s + 1), b, size});
      }
    });
    if (!ctl_raw || ctl_size < kHdr + kSlots * kStride)
      continue;
    for (size_t k = 0; k < kSlots; k++) {
      u8* slot = ctl_raw + kHdr + k * kStride;
      auto word = [&](size_t o) {
        return *reinterpret_cast<volatile u32*>(slot + o);
      };
      const u32 bpf = word(0x08), rate = word(0x34), grain = word(0x60);
      const u32 stype = word(0x2c), state = word(0x90);
      if (!bpf || !grain)
        continue;  // slot never opened
      if (!word(0x00))
        continue;  // no block pending
      u8* src = nullptr;
      size_t src_sz = 0;
      for (auto& a : as)
        if (a.idx == (int)k) {
          src = a.b;
          src_sz = a.sz;
        }
      const size_t need = (size_t)grain * bpf;
      float peak = 0.f;
      if (src && src_sz >= need) {
        const u32 bps = (stype == 0) ? 2u : 4u;
        const u32 n = need / bps;
        if (stype == 1) {
          const float* p = reinterpret_cast<const float*>(src);
          for (u32 i = 0; i < n; i++) {
            float a = p[i] < 0 ? -p[i] : p[i];
            if (a > peak)
              peak = a;
          }
        } else if (stype == 0) {
          const i16* p = reinterpret_cast<const i16*>(src);
          for (u32 i = 0; i < n; i++) {
            float a = (p[i] < 0 ? -p[i] : p[i]) / 32768.f;
            if (a > peak)
              peak = a;
          }
        } else {
          const i32* p = reinterpret_cast<const i32*>(src);
          for (u32 i = 0; i < n; i++) {
            float a = (p[i] < 0 ? -(float)p[i] : (float)p[i]) / 2147483648.f;
            if (a > peak)
              peak = a;
          }
        }
      }
      blocks++;
      if (peak > peak_max)
        peak_max = peak;
      const u64 now = ShmAudioNowUs();
      if (now - last > 2000000) {
        last = now;
        BASE_LOGI("shmprobe",
                  "port={} bpf={} type={} ch={} rate={} grain={} state={} "
                  "blocks={} peak={:.4f} peakMax={:.4f}",
                  k, bpf, stype, bpf / (stype == 0 ? 2u : 4u), rate, grain,
                  state, (unsigned long long)blocks, peak, peak_max);
      }
      // Release the port: the guest's next submit is gated on this being 0.
      *reinterpret_cast<volatile u64*>(slot + 0x00) = 0;
    }
    (void)ticks;
  }
}

void ProbeMaybeStart() {
  const char* v = kShmProbe;
  if (!v || !*v)
    return;
  static base::Atomic<bool> started{false};
  bool e = false;
  if (!started.compare_exchange_strong(e, true))
    return;
  const long us = std::strtol(v, nullptr, 0);
  BASE_LOGI("shmprobe", "consumer probe every {}us", us);
  guest::SpawnThread("shmprobe",
                     [us] { ShmAudioProbeMain(us > 0 ? us : 10667); });
}

// Start the periodic dumper once, on the first matching shm we see.
void DumpMaybeStart() {
  const char* dir = kShmDump;
  if (!dir || !*dir)
    return;
  bool expected = false;
  if (!g_shm_audio_dumper.compare_exchange_strong(expected, true))
    return;
  const unsigned ms = kShmDumpMs;
  const unsigned n = kShmDumpN;
  const size_t mx = kShmDumpMax;
  BASE_LOGI("shmaudio", "dumper -> {} every {}ms x{} (<={:#x} B){}", dir, ms, n,
            mx, kShmAudioDumpDelta ? " delta-only" : "");
  guest::SpawnThread("shmaudio", [dir = base::String(dir), ms, n, mx,
                                  delta = kShmAudioDumpDelta.get()] {
    ShmAudioDumperMain(dir, ms, n, mx, delta);
  });
}

}  // namespace

void ShmAudioTrace(const char* op,
                   const base::String& name,
                   const void* base,
                   size_t size,
                   size_t off) {
  if (!ShmAudioTraceOn() || !ShmAudioMatch(name))
    return;
  BASE_LOGI("shmaudio", "t={} tid={} {:<9} '{}' base={:p} size={:#x} off={:#x}",
            (unsigned long long)ShmAudioNowUs(), (long)gettid(), op,
            name.c_str(), base, size, off);
}

void ShmAudioPoison(const base::String& name, u8* base, size_t size) {
  if (ShmAudioPoisonQuiet(name, base, size))
    BASE_LOGI("shmaudio", "poisoned '{}' {:p} +{:#x}", name.c_str(), base,
              size);
}

void ShmAudioStart() {
  DumpMaybeStart();
  ProbeMaybeStart();
}

}  // namespace kern::probe
