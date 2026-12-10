/*
 * PS4Delta : PS4 emulation and research project
 *
 * Copyright 2019-2020 Force67.
 * For information regarding licensing see LICENSE
 * in the root of the source tree.
 */

#define _GNU_SOURCE  // NOLINT(readability-identifier-naming)
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "base/arch.h"
#include "guest/session.h"

#include "base/logging.h"
#include "base/strings/format.h"
#include "base/strings/xstring.h"

#include "kern/crash.h"
#include "kern/ps5/dev/amm_dev.h"
#include "kern/lv2/dispatch.h"
#include "kern/lv2/sys_signal.h"
#include "kern/probe/probe_arm.h"
#include "kern/probe/sotc_heap.h"

#include "base/atomic.h"
#include "cpu/backend.h"
#include "cpu/mmio.h"
#include "host_memory/host_memory.h"
#include "kern/lv2/sys_thread.h"
#include "kern/module.h"
#include "kern/process.h"
#include "kern/ps4/dev/gc_dev.h"
#include "kern/vfs.h"
#include "logger/logger.h"
#include "options/options.h"
#include "write_watch/write_watch.h"

extern "C" char __executable_start, etext;  // linker-defined bounds

namespace {
DELTA_OPTION(uintptr_t, kBrkTrace, "DELTA_GUEST_BRK_TRACE", 0);
DELTA_OPTION(const char*, kBrkDump, "DELTA_GUEST_BRK_DUMP", nullptr);
DELTA_OPTION(uintptr_t, kBrkArm, "DELTA_GUEST_BRK_ARM", 0);
DELTA_OPTION(u32, kBrkArmPos, "DELTA_GUEST_BRK_ARM_POS", 0);
DELTA_OPTION(const char*, kBrkPeek, "DELTA_GUEST_BRK_PEEK", nullptr);
DELTA_OPTION(const char*, kBrkWprot, "DELTA_GUEST_BRK_WPROT", nullptr);
DELTA_OPTION(const char*, kCrashPeek, "DELTA_CRASH_PEEK", nullptr);
DELTA_OPTION(const char*,
             kCrashScan,
             "DELTA_CRASH_SCAN",
             nullptr,
             "<reg>[:<hex size>]: scan the buffer a register points at on a crash");
DELTA_OPTION(uintptr_t,
             kAssertDump,
             "DELTA_ASSERT_DUMP",
             0,
             "guest address of an assert whose first hits dump registers");
DELTA_OPTION(bool, kCntClamp, "DELTA_CNT_CLAMP", false);
DELTA_OPTION(bool, kHdrFill, "DELTA_HDR_FILL", false);
DELTA_OPTION(bool, kHdrWait, "DELTA_HDR_WAIT", false);
DELTA_OPTION(bool, kPs5Dcbforce, "DELTA_PS5_DCBFORCE", false);
DELTA_OPTION(bool, kRdoffNofix, "DELTA_RDOFF_NOFIX", false);
DELTA_OPTION(bool, kRdoffTrace, "DELTA_RDOFF_TRACE", false);
}  // namespace

namespace kern {

namespace {
CsRangeDescriber g_cs_range_describer = nullptr;

}
void SetCsRangeDescriber(CsRangeDescriber fn) {
  g_cs_range_describer = fn;
}
bool DescribeCsRange(u64 addr, char* out, size_t n) {
  return g_cs_range_describer && g_cs_range_describer(addr, out, n);
}

// Resolve a host address to "<module>+0x<off> (<seg>)" by scanning loaded
// module images, so a guest fault points straight at a guest module offset.
void Symbolize(uintptr_t addr, char* out, size_t n) {
  if (auto* proc = Process::GetActive()) {
    for (auto& mod : proc->GetModuleList()) {
      auto& mi = mod->GetInfo();
      auto* t = mi.text_seg.addr;
      auto* d = mi.data_seg.addr;
      if (t && addr >= (uintptr_t)t && addr < (uintptr_t)t + mi.text_seg.size) {
        std::snprintf(out, n, "%s+%#lx (.text)", mi.name.c_str(),
                      addr - (uintptr_t)t);
        return;
      }
      if (d && addr >= (uintptr_t)d && addr < (uintptr_t)d + mi.data_seg.size) {
        std::snprintf(out, n, "%s+%#lx (.data)", mi.name.c_str(),
                      addr - (uintptr_t)d);
        return;
      }
    }
  }
  std::snprintf(out, n, "%#lx (??)", addr);
}

// Walk the rbp frame chain and symbolize each return address; bounded and
// range-checked so a bad frame can't loop or fault. Host-arch agnostic.
void Backtrace(uintptr_t rbp) {
  BASE_LOGI("crashHandler", "  --- backtrace ---");
  for (int i = 0; i < 32; i++) {
    if (rbp < 0x10000 || (rbp & 7))
      break;
    // A thread parked deep in host code has no frame chain at rbp; the walk
    // faulted reading it, fatal from the SIGUSR1 probe asking a live run.
    if (!host_memory::IsMemoryRangeMapped(reinterpret_cast<void*>(rbp),
                                          2 * sizeof(uintptr_t)))
      break;
    auto* frame = reinterpret_cast<uintptr_t*>(rbp);
    uintptr_t next = frame[0];
    uintptr_t ret = frame[1];
    if (!ret)
      break;
    char sym[256];
    Symbolize(ret, sym, sizeof(sym));
    BASE_LOGI("crashHandler", "  #{:<2} {:016x}  {}", i, ret, sym);
    if (next <= rbp)  // frames grow upward; stop if it doesn't
      break;
    rbp = next;
  }
}

namespace {
inline bool IsMapped(u64 va) {
  if (va < 0x10000)
    return false;
  long pg = sysconf(_SC_PAGESIZE);
  unsigned char vec = 0;
  void* pa = reinterpret_cast<void*>(va & ~((u64)pg - 1));
  return mincore(pa, 1, &vec) == 0;
}

#if defined(__x86_64__)
// Skipped guest asserts, counted per site: the first hit of every site and each
// power of ten after it are logged, so a site that fires in a loop shows up as
// one climbing line instead of hiding behind the first sites to assert.
// DELTA_ASSERT_DUMP=<hex addr>: the first hits at that site also dump the
// registers, what they point at and the strings on the stack.
struct AssertSite {
  base::Atomic<uintptr_t> rip{0};
  base::Atomic<u64> hits{0};
};
AssertSite g_assert_sites[256];

void DumpAssertSite(const greg_t* g) {
  static const struct {
    const char* name;
    int idx;
  } kRegs[] = {{"rax", REG_RAX}, {"rbx", REG_RBX}, {"rcx", REG_RCX},
               {"rdx", REG_RDX}, {"rsi", REG_RSI}, {"rdi", REG_RDI},
               {"r8", REG_R8},   {"r9", REG_R9},   {"r10", REG_R10},
               {"r11", REG_R11}, {"r12", REG_R12}, {"r13", REG_R13},
               {"r14", REG_R14}, {"r15", REG_R15}};
  for (const auto& r : kRegs) {
    const uintptr_t v = g[r.idx];
    base::String line;
    base::FormatTo(line, "  {}={:#x}", r.name, (unsigned long long)v);
    if (v >= 0x10000 && IsMapped(v) && IsMapped(v + 0x3f)) {
      const auto* q = reinterpret_cast<const u64*>(v);
      for (int i = 0; i < 8; i++)
        base::FormatTo(line, " {:016x}", (unsigned long long)q[i]);
    }
    BASE_LOGI("assert", "{}", line.c_str());
  }
  const auto* s = reinterpret_cast<const char*>(g[REG_RSP]);
  for (int o = 0; o < 0x1000; o++) {
    if (!IsMapped(g[REG_RSP] + o))
      break;
    int len = 0;
    while (len < 160 && s[o + len] >= 0x20 && s[o + len] < 0x7f)
      len++;
    if (len >= 8 && s[o + len] == 0) {
      BASE_LOGI("assert", "  rsp+{:#x}: \"{}\"", o,
                base::String(s + o, len).c_str());
      o += len;
    }
  }
}

void NoteSkippedAssert(const greg_t* g, u8 vector) {
  const uintptr_t rip = g[REG_RIP];
  u64 hits = 0;
  for (auto& site : g_assert_sites) {
    uintptr_t cur = site.rip.load();
    if (cur == 0 && site.rip.compare_exchange_strong(cur, rip))
      cur = rip;
    if (cur == rip) {
      hits = site.hits.fetch_add(1) + 1;
      break;
    }
  }
  u64 mark = 1;
  while (mark < hits)
    mark *= 10;
  if (hits && hits != mark)
    return;
  char sym[256];
  Symbolize(rip, sym, sizeof(sym));
  BASE_LOGI("assert",
            "skipped guest int 0x{:02x} @ {} hits={} "
            "rsi={} rdx={} r15={} rax={} rcx={}",
            vector, sym, hits, (long long)g[REG_RSI], (long long)g[REG_RDX],
            (long long)g[REG_R15], (long long)g[REG_RAX], (long long)g[REG_RCX]);
  if (kAssertDump && rip == kAssertDump && hits <= 3)
    DumpAssertSite(g);
}
#endif
}  // namespace

struct NullGuard {
  uintptr_t addr;
  int greg;  // REG_* index to zero
  int len;   // faulting instruction length
};
NullGuard g_null_guards[16] = {};
int g_null_guard_count = 0;
static void CrashHandler(int sig, siginfo_t* si, void* ucv) {
  if (sig == SIGSEGV && si && si->si_code == SEGV_ACCERR &&
      GcDevice::IsDoorbellAddress(reinterpret_cast<uintptr_t>(si->si_addr)) &&
      cpu::HandleMmioWrite(ucv, reinterpret_cast<uintptr_t>(si->si_addr),
                           GcDevice::WriteDoorbell))
    return;
  // A write to a page a cache protected: opened and noted, resume.
  if (sig == SIGSEGV && si && si->si_code == SEGV_ACCERR &&
      host_memory::HandleWriteFault(reinterpret_cast<uintptr_t>(si->si_addr)))
    return;
  if (probe::OnSignal(sig, si, ucv))
    return;
  // Let the CPU backend handle JIT-internal signals (e.g. FEX unaligned-atomic
  // SIGBUS) and resume; only a genuinely fatal fault falls through to the dump.
  if (cpu::TryHandleJitSignal(sig, si, ucv))
    return;

#if defined(__x86_64__)
  // DELTA_PS5_GLYPHGUARD: recover a registered null-object deref by zeroing the
  // destination register and stepping past the faulting load.
  if (sig == SIGSEGV && g_null_guard_count && ucv) {
    auto* uc = static_cast<ucontext_t*>(ucv);
    auto* gr = uc->uc_mcontext.gregs;
    for (int i = 0; i < g_null_guard_count; i++) {
      if ((uintptr_t)gr[REG_RIP] != g_null_guards[i].addr)
        continue;
      gr[g_null_guards[i].greg] = 0;
      gr[REG_RIP] += g_null_guards[i].len;
      return;
    }
  }

  // Guest SDK assert/__debugbreak is `int 0xNN` raising SIGSEGV (#GP); with no
  // kernel debugger the console steps over it, so skip the 2-byte instruction
  // and resume (PS4 int 0x41; PS5 also int 0x44/0x45). Must stay ahead of the
  // dump latch: a skipped assert is a resume, not a fault to park on.
  if (sig == SIGSEGV && ucv) {
    auto* uc = static_cast<ucontext_t*>(ucv);
    auto* ip = reinterpret_cast<const u8*>(uc->uc_mcontext.gregs[REG_RIP]);
    // A jump into unmapped memory faults with rip THERE, so check the page
    // first: the handler dying re-entrantly buries the real report.
    if (ip) {
      const long pgsz = sysconf(_SC_PAGESIZE);
      unsigned char vec = 0;
      if (mincore(reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(ip) &
                                          ~((uintptr_t)pgsz - 1)),
                  1, &vec) != 0)
        ip = nullptr;
    }
    if (ip && ip[0] == 0xcd &&
        (ip[1] == 0x41 || ip[1] == 0x44 || ip[1] == 0x45)) {
      NoteSkippedAssert(uc->uc_mcontext.gregs, ip[1]);
      uc->uc_mcontext.gregs[REG_RIP] += 2;
      return;
    }
  }
#endif

  // A fault in guest code the guest installed a handler for is the guest's,
  // as on the console.
  if (sig != SIGABRT && DeliverGuestFault(sig, si, ucv))
    return;

  // Async-signal-safe entry marker: proves the handler ran even if a later
  // step re-faults (otherwise indistinguishable from never being entered).
  {
    char m[48];
    int n =
        std::snprintf(m, sizeof(m), "\n[crashHandler] entered sig=%d\n", sig);
    if (n > 0) {
      ssize_t w = write(2, m, (size_t)n);
      (void)w;
    }
  }

  // Only the first faulting thread prints (a concurrent second fault
  // interleaves and truncates the dump); a dumper re-entering after a step
  // re-faulted must bail out, not park, or the process hangs.
  static base::Atomic<bool> s_dumping{false};
  static base::Atomic<pid_t> s_dumper{0};
  const pid_t self = static_cast<pid_t>(syscall(SYS_gettid));
  if (s_dumping.exchange(true)) {
    if (s_dumper.load() == self) {
      static const char kM[] = "[crashHandler] re-faulted while dumping\n";
      ssize_t w = write(2, kM, sizeof(kM) - 1);
      (void)w;
      std::_Exit(128 + sig);
    }
    for (;;)
      pause();  // park until the first thread's _Exit ends the process
  }
  s_dumper.store(self);
  logger::SilenceLogging();  // stop the async log thread racing us on stderr

  probe::OnFatal();

  char fault[256];
  Symbolize((uintptr_t)si->si_addr, fault, sizeof(fault));
  BASE_LOGI("crashHandler",
            "\n=== GUEST FAULT: {} (signal {}) ===", strsignal(sig), sig);
  if (int sc = cpu::FaultingSyscall(); sc >= 0)
    BASE_LOGI("crashHandler", "  in syscall {} ({})", sc,
              SyscallGetname((u32)sc));
  BASE_LOGI("crashHandler", "  fault = {:016x}  {}  ({})",
            (unsigned long long)si->si_addr, fault,
            si->si_code == SEGV_MAPERR   ? "not mapped"
            : si->si_code == SEGV_ACCERR ? "no access"
                                         : "other");
  // A fault inside the host-thunk pool is a call through a bound-but-unserviced
  // HLE import slot; name it (the raw address looks like unrelated garbage).
  {
    u32 ti = 0;
    if (const char* tn = cpu::HostThunkNameForAddr((uintptr_t)si->si_addr, &ti))
      BASE_LOGI("crashHandler",
                "  ^ inside the HLE host-thunk pool: thunk #{} {}", ti,
                *tn ? tn : "(bound without a name)");
  }
  // Show what the host VA space holds around the fault: which mapping it hit,
  // or which two mappings it fell between. Async-signal-safe (read+write only).
  if (si->si_addr) {
    const u64 fa = (u64)si->si_addr;
    int mf = open("/proc/self/maps", O_RDONLY);
    if (mf >= 0) {
      // Stream a line at a time: slurping truncated at the buffer brim (tens of
      // thousands of mappings push /proc/self/maps past a megabyte) and the
      // walk then reported the last half-read line as the fault's neighbour.
      static char buf[65536];
      static char prev[512];
      size_t held = 0;  // bytes of a partial line kept at buf's front
      bool have_prev = false, found = false, eof = false;
      int after = -1;  // counts the trailing lines once the hit is printed
      while (!found || after >= 0) {
        if (!eof) {
          ssize_t r = read(mf, buf + held, sizeof(buf) - held);
          if (r > 0)
            held += (size_t)r;
          else
            eof = true;
        }
        size_t start = 0;
        for (;;) {
          char* nl =
              static_cast<char*>(memchr(buf + start, '\n', held - start));
          if (!nl)
            break;
          *nl = 0;
          char* line = buf + start;
          start = (size_t)(nl - buf) + 1;
          if (after >= 0) {  // trailing context after the hit
            BASE_LOGI("crashHandler", "  maps  +{} : {}", after + 1, line);
            if (++after >= 3) {
              after = -1;
              found = true;
            }
            continue;
          }
          const u64 lo = strtoull(line, nullptr, 16);
          const char* dash = strchr(line, '-');
          const u64 hi = dash ? strtoull(dash + 1, nullptr, 16) : 0;
          if (fa < hi) {
            if (have_prev)
              BASE_LOGI("crashHandler", "  maps prev: {}", prev);
            BASE_LOGI("crashHandler", "  maps {} : {}",
                      (fa >= lo && fa < hi) ? "HIT "
                                            : "next (fault is in a "
                                              "GAP, unmapped)",
                      line);
            after = 0;
            continue;
          }
          size_t len = (size_t)(nl - line);
          if (len >= sizeof(prev))
            len = sizeof(prev) - 1;
          memcpy(prev, line, len);
          prev[len] = 0;
          have_prev = true;
        }
        held -= start;
        memmove(buf, buf + start, held);
        if (held == sizeof(buf))  // a single line longer than the buffer
          held = 0;
        if (eof && held == 0) {
          if (!found && after < 0)
            BASE_LOGI("crashHandler",
                      "  maps: fault is above every mapping (last was {})",
                      have_prev ? prev : "(none)");
          break;
        }
      }
      close(mf);
    }
  }
#if defined(__x86_64__)
  // Native x86 host: the host signal context IS the guest context.
  auto* uc = static_cast<ucontext_t*>(ucv);
  auto* gr = uc->uc_mcontext.gregs;
  char rip[256];
  Symbolize(gr[REG_RIP], rip, sizeof(rip));
  BASE_LOGI("crashHandler", "  rip   = {:016x}  {}",
            (unsigned long long)gr[REG_RIP], rip);
  BASE_LOGI("crashHandler", "  rax={:016x} rbx={:016x} rcx={:016x} rdx={:016x}",
            (unsigned long long)gr[REG_RAX], (unsigned long long)gr[REG_RBX],
            (unsigned long long)gr[REG_RCX], (unsigned long long)gr[REG_RDX]);
  BASE_LOGI("crashHandler", "  rsi={:016x} rdi={:016x} rbp={:016x} rsp={:016x}",
            (unsigned long long)gr[REG_RSI], (unsigned long long)gr[REG_RDI],
            (unsigned long long)gr[REG_RBP], (unsigned long long)gr[REG_RSP]);
  BASE_LOGI("crashHandler", "  r8 ={:016x} r9 ={:016x} r10={:016x} r11={:016x}",
            (unsigned long long)gr[REG_R8], (unsigned long long)gr[REG_R9],
            (unsigned long long)gr[REG_R10], (unsigned long long)gr[REG_R11]);
  BASE_LOGI("crashHandler", "  r12={:016x} r13={:016x} r14={:016x} r15={:016x}",
            (unsigned long long)gr[REG_R12], (unsigned long long)gr[REG_R13],
            (unsigned long long)gr[REG_R14], (unsigned long long)gr[REG_R15]);
  {
    static constexpr int kRegs[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX,
                                      REG_RSP, REG_RBP, REG_RSI, REG_RDI,
                                      REG_R8,  REG_R9,  REG_R10, REG_R11,
                                      REG_R12, REG_R13, REG_R14, REG_R15};
    static const char* kNames[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp",
                                     "rsi", "rdi", "r8",  "r9",  "r10", "r11",
                                     "r12", "r13", "r14", "r15"};
    char what[256];
    for (int i = 0; i < 16; i++) {
      const u64 v = static_cast<u64>(gr[kRegs[i]]);
      if (DescribeCsRange(v, what, sizeof(what)))
        BASE_LOGI("crashHandler", "  [gpu] {} in {}", kNames[i], what);
      if (DescribeAmmAddress(v, what, sizeof(what)))
        BASE_LOGI("crashHandler", "  [amm] {} in {}", kNames[i], what);
      char writes[512];
      if (v >= 0x1000000 && host_memory::DescribeEmulatorWrites(
                                (v & ~0xfffull), (v & ~0xfffull) + 0x1000,
                                writes, sizeof(writes)))
        BASE_LOGI("crashHandler", "  [wrote] {} page: {}", kNames[i], writes);
    }
  }
  // A jump into unmapped memory faults with rip THERE, so the opcode dump would
  // fault again and bury the report, so check the page first.
  if (gr[REG_RIP] && [&] {
        const long pgsz = sysconf(_SC_PAGESIZE);
        unsigned char vec = 0;
        return mincore(reinterpret_cast<void*>((uintptr_t)gr[REG_RIP] &
                                               ~((uintptr_t)pgsz - 1)),
                       1, &vec) == 0;
      }()) {
    auto* b = reinterpret_cast<const u8*>(gr[REG_RIP]);
    base::String insn;
    base::FormatTo(insn, "  insn bytes:");
    for (int i = 0; i < 16; i++)
      base::FormatTo(insn, " {:02x}", b[i]);
    BASE_LOGI("crashHandler", "{}", insn.c_str());
  }
  // The host TLS base the faulting code was using; a fault in host library code
  // reached from the guest is usually a wrong fs base (errno writes near zero).
  {
    unsigned long fsb = 0;
    if (::syscall(SYS_arch_prctl, 0x1003 /*ARCH_GET_FS*/, &fsb) == 0)
      BASE_LOGI("crashHandler", "  host fs base = {:#x}", fsb);
  }
  // A rip in HOST code symbolizes to nothing above; name the library and the
  // nearest exported symbol so the handler that was running is identifiable.
  {
    char sym[256];
    Symbolize(gr[REG_RIP], sym, sizeof(sym));
    if (std::strstr(sym, "(??)")) {
      Dl_info di{};
      if (dladdr(reinterpret_cast<void*>(gr[REG_RIP]), &di) && di.dli_fname)
        BASE_LOGI("crashHandler", "  host rip = {}+{:#x}  {}+{:#x}",
                  di.dli_fname,
                  (unsigned long)(gr[REG_RIP] - (uintptr_t)di.dli_fbase),
                  di.dli_sname ? di.dli_sname : "?",
                  di.dli_saddr
                      ? (unsigned long)(gr[REG_RIP] - (uintptr_t)di.dli_saddr)
                      : 0ul);
    }
  }
  // DELTA_GUEST_BRK_DUMP=<reg>|all: follow an argument register one level; what
  // the object POINTS AT is the whole question, registers only say which
  // object.
  if (const char* rn = kBrkDump) {
    static const struct {
      const char* name;
      int idx;
    } kRegs[] = {{"rdi", REG_RDI}, {"rsi", REG_RSI}, {"rdx", REG_RDX},
                 {"rcx", REG_RCX}, {"rbx", REG_RBX}, {"r14", REG_R14},
                 {"r13", REG_R13}, {"r8", REG_R8},   {"r9", REG_R9},
                 {"r11", REG_R11}, {"r12", REG_R12}, {"r15", REG_R15},
                 {"rax", REG_RAX}};
    for (const auto& r : kRegs) {
      if (std::strcmp(rn, r.name) != 0 && std::strcmp(rn, "all") != 0)
        continue;
      const uintptr_t base = gr[r.idx];
      // A register holding a non-pointer must not take the handler down with
      // it: "all" is the mode used when the interesting register is unknown.
      if (base < 0x10000 || !IsMapped(base))
        continue;
      base::String qwords;
      base::FormatTo(qwords, "  --- {} = {:#x} ---", r.name,
                     (unsigned long long)base);
      const auto* q = reinterpret_cast<const u64*>(base);
      for (int i = 0; i < 16; i++) {
        if (i % 4 == 0)
          base::FormatTo(qwords, "\n  {}+{:03x}:", r.name, i * 8);
        base::FormatTo(qwords, " {:016x}", (unsigned long long)q[i]);
      }
      base::FormatTo(qwords, "\n");
      BASE_LOGI("crashHandler", "{}", qwords.c_str());
      for (int i = 0; i < 16; i++) {
        const uintptr_t p = q[i];
        if (p < 0x8000000000ull || p >= 0x8100000000ull)
          continue;
        const auto* b8 = reinterpret_cast<const u8*>(p);
        base::String b8bytes;
        base::FormatTo(b8bytes, "  {}+{:03x} -> {:#x}:", r.name, i * 8,
                       (unsigned long long)p);
        for (int k = 0; k < 48; k++)
          base::FormatTo(b8bytes, " {:02x}", b8[k]);
        BASE_LOGI("crashHandler", "{}", b8bytes.c_str());
      }
    }
    std::fflush(stderr);
  }
  // DELTA_GUEST_BRK_PEEK=<hex addr>[:<bytes>]: dump a fixed guest address
  // (often one reached by arithmetic, held by no register).
  // "scan:<base>:<size>" instead reports non-zero byte counts per 4 KiB block,
  // showing where the data went.
  if (const char* pk = kBrkPeek; pk && std::strncmp(pk, "scan:", 5) == 0) {
    const uintptr_t base = std::strtoull(pk + 5, nullptr, 16);
    const char* c2 = std::strchr(pk + 5, ':');
    const u64 size = c2 ? std::strtoull(c2 + 1, nullptr, 16) : 0x100000;
    const long pgsz = sysconf(_SC_PAGESIZE);
    for (u64 off = 0; off < size; off += 0x1000) {
      unsigned char vec = 0;
      const uintptr_t a = base + off;
      if (mincore(reinterpret_cast<void*>(a & ~((uintptr_t)pgsz - 1)), 1,
                  &vec) != 0)
        continue;
      const auto* b = reinterpret_cast<const u8*>(a);
      unsigned nz = 0;
      for (int i = 0; i < 0x1000; i++)
        nz += b[i] != 0;
      if (nz)
        BASE_LOGI("crashHandler", "  scan {:#x}: {}/4096 non-zero",
                  (unsigned long long)a, nz);
    }
    std::fflush(stderr);
    // "find:<hex base>:<hex size>:<hex value>" reports every 8-byte slot in the
    // range holding that value, which is how you name the field a wild pointer
    // came from.
  } else if (const char* pk = kBrkPeek;
             pk && std::strncmp(pk, "find:", 5) == 0) {
    const uintptr_t base = std::strtoull(pk + 5, nullptr, 16);
    const char* c2 = std::strchr(pk + 5, ':');
    const u64 size = c2 ? std::strtoull(c2 + 1, nullptr, 16) : 0x100000;
    const char* c3 = c2 ? std::strchr(c2 + 1, ':') : nullptr;
    const u64 want = c3 ? std::strtoull(c3 + 1, nullptr, 16) : 0;
    const long pgsz = sysconf(_SC_PAGESIZE);
    int hits = 0;
    for (u64 off = 0; off < size && hits < 32; off += pgsz) {
      unsigned char vec = 0;
      const uintptr_t a = base + off;
      if (mincore(reinterpret_cast<void*>(a), 1, &vec) != 0)
        continue;
      const auto* q = reinterpret_cast<const u64*>(a);
      for (long i = 0; i < pgsz / 8 && hits < 32; i++)
        if (q[i] == want) {
          BASE_LOGI("crashHandler", "  find {:#x} at {:#x}",
                    (unsigned long long)want, (unsigned long long)(a + i * 8));
          hits++;
        }
    }
    BASE_LOGI("crashHandler", "  find: {} hit(s)", hits);
    std::fflush(stderr);
  } else if (const char* list = kBrkPeek) {
    // "deref:<hex addr>:<bytes>" dumps what the POINTER at addr points at, for
    // a table the guest reaches through a field rather than a register. Several
    // entries may be given, separated by commas.
    for (const char* pk = list; pk && *pk;) {
      const char* next = std::strchr(pk, ',');
      const bool deref = std::strncmp(pk, "deref:", 6) == 0;
      if (deref)
        pk += 6;
      uintptr_t at = std::strtoull(pk, nullptr, 16);
      const char* colon = std::strchr(pk, ':');
      if (colon && next && colon > next)
        colon = nullptr;
      const size_t n = colon ? std::strtoul(colon + 1, nullptr, 0) : 256;
      const long pgsz = sysconf(_SC_PAGESIZE);
      unsigned char vec = 0;
      if (deref && at >= 0x10000 &&
          mincore(reinterpret_cast<void*>(at & ~((uintptr_t)pgsz - 1)), 1,
                  &vec) == 0) {
        const uintptr_t via = at;
        at = *reinterpret_cast<const uintptr_t*>(via);
        BASE_LOGI("crashHandler", "  peek deref {:#x} -> {:#x}",
                  (unsigned long long)via, (unsigned long long)at);
      }
      if (at >= 0x10000 &&
          mincore(reinterpret_cast<void*>(at & ~((uintptr_t)pgsz - 1)), 1,
                  &vec) == 0) {
        if (FILE* m = std::fopen("/proc/self/maps", "r")) {
          char line[512];
          while (std::fgets(line, sizeof(line), m)) {
            unsigned long lo = 0, hi = 0;
            if (std::sscanf(line, "%lx-%lx", &lo, &hi) == 2 && at >= lo &&
                at < hi) {
              BASE_LOGI("crashHandler", "  peek maps: {}", line);
              break;
            }
          }
          std::fclose(m);
        }
        const auto* b = reinterpret_cast<const u8*>(at);
        base::String peekbytes;
        for (size_t i = 0; i < n; i++) {
          if (i % 32 == 0)
            base::FormatTo(peekbytes,
                           "\n  peek {:#x}:", (unsigned long long)(at + i));
          base::FormatTo(peekbytes, " {:02x}", b[i]);
        }
        base::FormatTo(peekbytes, "\n");
        BASE_LOGI("crashHandler", "{}", peekbytes.c_str());
      } else {
        BASE_LOGI("crashHandler", "  peek {:#x}: not mapped",
                  (unsigned long long)at);
      }
      pk = next ? next + 1 : nullptr;
    }
    std::fflush(stderr);
  }
  Backtrace(gr[REG_RBP]);
  // Raw stack scan: optimised guest code omits frame pointers, so scan the
  // guest stack for module .text return addresses and printable ASCII strings
  // in the guest heap arena (always mapped, can't fault). DELTA_CRASH_PEEK:
  // the raw top of stack, which the symbolising scan hides.
  // DELTA_CRASH_SCAN=<reg>[:<hex size>]: per-4 KiB non-zero byte counts and
  // the FourCC chunk tags in the buffer a register points at, to tell a buffer
  // that was never filled from one filled with the wrong bytes.
  if (const char* cs = kCrashScan) {
    static const struct {
      const char* name;
      int idx;
    } kRegs[] = {{"rax", REG_RAX}, {"rbx", REG_RBX}, {"rcx", REG_RCX},
                 {"rdx", REG_RDX}, {"rsi", REG_RSI}, {"rdi", REG_RDI},
                 {"r8", REG_R8},   {"r9", REG_R9},   {"r10", REG_R10},
                 {"r11", REG_R11}, {"r12", REG_R12}, {"r13", REG_R13},
                 {"r14", REG_R14}, {"r15", REG_R15}};
    const char* colon = std::strchr(cs, ':');
    const size_t name_len = colon ? static_cast<size_t>(colon - cs) : std::strlen(cs);
    const u64 size = colon ? std::strtoull(colon + 1, nullptr, 16) : 0x10000;
    for (const auto& r : kRegs) {
      if (std::strlen(r.name) != name_len || std::strncmp(cs, r.name, name_len))
        continue;
      const uintptr_t base = gr[r.idx];
      const auto* b = reinterpret_cast<const u8*>(base);
      for (u64 blk = 0; blk < size && IsMapped(base + blk); blk += 0x1000) {
        const u64 end = base::Min<u64>(blk + 0x1000, size);
        u32 nz = 0;
        for (u64 k = blk; k < end; k++)
          nz += b[k] != 0;
        BASE_LOGI("crashHandler", "  scan {}+{:#x}: {} of {:#x} bytes non-zero",
                  r.name, blk, nz, end - blk);
      }
      auto upper = [](u8 c) { return c >= 'A' && c <= 'Z'; };
      for (u64 o = 0; o + 8 <= size && IsMapped(base + o + 7); o += 4) {
        if (upper(b[o]) && upper(b[o + 1]) && upper(b[o + 2]) &&
            upper(b[o + 3]))
          BASE_LOGI("crashHandler",
                    "  scan {}+{:#x}: tag {}{}{}{} next {:02x}{:02x}{:02x}{:02x}",
                    r.name, o, (char)b[o], (char)b[o + 1], (char)b[o + 2],
                    (char)b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]);
      }
    }
  }
  if (kCrashPeek && gr[REG_RSP] >= 0x10000) {
    auto* q = reinterpret_cast<const u64*>(gr[REG_RSP] & ~7ull);
    base::String rspwords;
    for (int i = 0; i < 16; i++) {
      if (i % 4 == 0)
        base::FormatTo(rspwords, "\n  rsp+{:02x}:", i * 8);
      base::FormatTo(rspwords, " {:016x}", (unsigned long long)q[i]);
    }
    base::FormatTo(rspwords, "\n");
    BASE_LOGI("crashHandler", "{}", rspwords.c_str());
    // ...and the objects rbx/r12 point at: a breakpoint's registers name a
    // `this`, and the fields behind it are why we stopped there. Guest heap
    // only.
    const struct {
      const char* name;
      u64 v;
    } objs[] = {{"rbx", (u64)gr[REG_RBX]}, {"r12", (u64)gr[REG_R12]}};
    for (const auto& o : objs) {
      if (o.v < 0x1000000000ull || o.v >= 0x20000000000ull ||
          !host_memory::IsMemoryRangeMapped(reinterpret_cast<const void*>(o.v),
                                            128))
        continue;
      const auto* q = reinterpret_cast<const u64*>(o.v);
      base::String words;
      for (int i = 0; i < 16; i++) {
        if (i % 4 == 0)
          base::FormatTo(words, "\n  [{}+{:02x}]:", o.name, i * 8);
        base::FormatTo(words, " {:016x}", (unsigned long long)q[i]);
      }
      BASE_LOGI("crashHandler", "{}", words.c_str());
    }
  }
  BASE_LOGI("crashHandler", "  --- stack scan ---");
  if (uintptr_t rsp = gr[REG_RSP]; rsp >= 0x10000) {
    auto* sp = reinterpret_cast<uintptr_t*>(rsp);
    for (int i = 0; i < 512; i++) {
      uintptr_t v = sp[i];
      char sym[256];
      Symbolize(v, sym, sizeof(sym));
      if (std::strstr(sym, "(.text)")) {
        BASE_LOGI("crashHandler", "  sp+{:<5x} {:016x}  {}", i * 8, v, sym);
      } else if (v >= reinterpret_cast<uintptr_t>(&__executable_start) &&
                 v < reinterpret_cast<uintptr_t>(&etext)) {
        // A host fault inside a library leaves no frame pointers to walk:
        // our own return addresses on the stack are the backtrace.
        BASE_LOGI("crashHandler", "  sp+{:<5x} {:016x}  host+{:#x}", i * 8, v,
                  v - reinterpret_cast<uintptr_t>(&__executable_start));
      } else if (v >= 0x4000000000ull && v < 0x4100000000ull) {
        auto* s = reinterpret_cast<const char*>(v);
        int n = 0;
        while (n < 40 && s[n] >= 0x20 && s[n] <= 0x7e)
          n++;
        if (n >= 5 && s[n] == 0)
          BASE_LOGI("crashHandler", "  sp+{:<5x} {:016x}  str=\"{:.40}\"",
                    i * 8, v, s);
      }
    }
  }
#else
  // aarch64 host: guest x86 state lives in the FEXCore CPUState, not the ARM
  // signal context; reconstruct the exact guest RIP from the host JIT PC.
  u64 hostpc = 0;
#if defined(__aarch64__)
  if (ucv)
    hostpc = static_cast<ucontext_t*>(ucv)->uc_mcontext.pc;
#endif
  u64 recon = cpu::ReconstructGuestRip(hostpc);
  u64 grip = recon ? recon : cpu::CurrentGuestRip();  // fall back to block rip
  BASE_LOGI("crashHandler", "  host pc in JIT: {}",
            recon ? "yes" : "no (FEX/HLE C++)");
  char ripsym[256];
  Symbolize(grip, ripsym, sizeof(ripsym));
  BASE_LOGI("crashHandler", "  host pc   = {:016x}",
            (unsigned long long)hostpc);
  if (!recon) {
    // Emulator code faulted: its own call chain is what explains it.
    void* frames[32];
    const int n = backtrace(frames, 32);
    for (int i = 0; i < n; i++) {
      Dl_info info{};
      const bool named = dladdr(frames[i], &info) && info.dli_fbase;
      const char* file = named && info.dli_fname ? info.dli_fname : "?";
      if (const char* slash = std::strrchr(file, '/'))
        file = slash + 1;
      BASE_LOGI("crashHandler", "  host #{:<2} {}+{:#x} {}", i, file,
                named ? reinterpret_cast<u64>(frames[i]) -
                            reinterpret_cast<u64>(info.dli_fbase)
                      : reinterpret_cast<u64>(frames[i]),
                named && info.dli_sname ? info.dli_sname : "");
    }
  }
  BASE_LOGI("crashHandler", "  guest rip = {:016x}  {}",
            (unsigned long long)grip, ripsym);
  if (grip) {
    auto* b = reinterpret_cast<const u8*>(grip);
    base::String insnb;
    base::FormatTo(insnb, "  insn bytes:");
    for (int i = 0; i < 16; i++)
      base::FormatTo(insnb, " {:02x}", b[i]);
    BASE_LOGI("crashHandler", "{}", insnb.c_str());
  }
  // Guest GPR dump + rbp backtrace (parity with the native x86 dump above);
  // gregs order is FEXCore::X86State::REG_*, mirrored locally to avoid FEXCore
  // headers. Registers come from the SIGNAL CONTEXT, not CPUState: FEX pins
  // guest GPRs to fixed host registers, so the context holds the values AT the
  // faulting instruction, while CPUState.gregs holds whatever the last syscall
  // published (how SotC's New-Game crash got misdiagnosed). The fallback is
  // labelled so a stale dump is never mistaken for a precise one.
  u64 sig_gregs[16];
  const bool gexact = cpu::GuestGregsFromSignal(ucv, sig_gregs);
  if (!gexact)
    BASE_LOGI("crashHandler",
              "  [regs] NOT from the fault: host pc is outside the JIT, so "
              "these are the last spilled CPUState values (STALE)");
  if (const u64* g = gexact ? sig_gregs : cpu::CurrentGuestGregs()) {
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
    BASE_LOGI("crashHandler",
              "  rax={:016x} rbx={:016x} rcx={:016x} rdx={:016x}",
              (unsigned long long)g[RAX], (unsigned long long)g[RBX],
              (unsigned long long)g[RCX], (unsigned long long)g[RDX]);
    BASE_LOGI("crashHandler",
              "  rsi={:016x} rdi={:016x} rbp={:016x} rsp={:016x}",
              (unsigned long long)g[RSI], (unsigned long long)g[RDI],
              (unsigned long long)g[RBP], (unsigned long long)g[RSP]);
    BASE_LOGI("crashHandler",
              "  r8 ={:016x} r9 ={:016x} r10={:016x} r11={:016x}",
              (unsigned long long)g[R8], (unsigned long long)g[R9],
              (unsigned long long)g[R10], (unsigned long long)g[R11]);
    BASE_LOGI("crashHandler",
              "  r12={:016x} r13={:016x} r14={:016x} r15={:016x}",
              (unsigned long long)g[R12], (unsigned long long)g[R13],
              (unsigned long long)g[R14], (unsigned long long)g[R15]);
    // Corrupted guest data near GPU-touched memory points at the GPU path.
    {
      static const char* kRegName[16] = {"rax", "rcx", "rdx", "rbx",
                                         "rsp", "rbp", "rsi", "rdi",
                                         "r8",  "r9",  "r10", "r11",
                                         "r12", "r13", "r14", "r15"};
      char cs[256];
      for (int i = 0; i < 16; i++) {
        if (DescribeCsRange(g[i], cs, sizeof(cs)))
          BASE_LOGI("crashHandler", "  [gpu] {} in {}", kRegName[i], cs);
        if (DescribeAmmAddress(g[i], cs, sizeof(cs)))
          BASE_LOGI("crashHandler", "  [amm] {} in {}", kRegName[i], cs);
      }
    }

    // Corroborate against si_addr: some GPR should sit within a small
    // displacement of the faulting address; if none does, say so instead of
    // printing plausible lies (vendored FEX's x64::SRA may have moved).
    if (gexact && si && si->si_addr) {
      static const char* kN[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp",
                                   "rsi", "rdi", "r8",  "r9",  "r10", "r11",
                                   "r12", "r13", "r14", "r15"};
      const u64 fa = (u64)si->si_addr;
      bool any = false;
      for (int i = 0; i < 16; i++) {
        const i64 d = (i64)fa - (i64)g[i];
        if (d >= -0x2000 && d <= 0x2000) {
          BASE_LOGI("crashHandler",
                    "  [regs] fault = {}{:+}  (exact, from the JIT "
                    "signal context)",
                    kN[i], (long long)d);
          any = true;
        }
      }
      if (!any)
        BASE_LOGI("crashHandler",
                  "  [regs] WARNING no GPR is within 0x2000 of the fault "
                  "address; the SRA recovery is suspect, do not trust "
                  "these values");
    }

    if (gexact)
      probe::SotcHeapFault(grip, g);

    // DELTA_CRASH_PEEK: dump a window around each GPR pointing into
    // loaded-module space; an indirect call through a garbage vtable slot is
    // our most common late-boot fault, and the object bytes identify the
    // uninitialised object.
    if (const char* pk = kCrashPeek) {
      const u64 regs[] = {g[RAX], g[RBX], g[RDI], g[RSI], g[RCX], g[RDX]};
      const char* rn[] = {"rax", "rbx", "rdi", "rsi", "rcx", "rdx"};
      for (int r = 0; r < 6; r++) {
        u64 base = regs[r];
        if (!InModuleRegion(base))
          continue;  // only the module VA window is reliably mapped to read
        auto* q = reinterpret_cast<const u64*>(base);
        // rax/rbx are the usual object/this pointers: dump deep enough for a
        // far vtable/member-fn slot; other regs get just a header.
        int n = (r < 2) ? 56 : 8;
        base::String peekr;
        for (int i = 0; i < n; i++) {
          if ((i % 4) == 0)
            base::FormatTo(peekr, "\n  peek {}+{:03x}:", rn[r], i * 8);
          base::FormatTo(peekr, " {:016x}", (unsigned long long)q[i]);
        }
        base::FormatTo(peekr, "\n");
        BASE_LOGI("crashHandler", "{}", peekr.c_str());
      }
      // Explicit address list (comma/space separated), not restricted to the
      // loaded-module window, so low ET_SCE_EXEC globals/BSS are readable;
      // mincore-guarded so an unmapped address can't fault the handler.
      for (const char* p = pk; *p;) {
        while (*p == ',' || *p == ' ')
          p++;
        char* end = nullptr;
        u64 va = std::strtoull(p, &end, 0);
        if (end == p) {
          if (*p)
            p++;
          continue;
        }
        p = end;
        if (va < 0x10000)
          continue;  // "1"/tiny -> register scan only
        long pg = sysconf(_SC_PAGESIZE);
        unsigned char vec[2] = {0, 0};
        void* pa = reinterpret_cast<void*>(va & ~((u64)pg - 1));
        if (mincore(pa, 1, vec) != 0) {
          BASE_LOGI("crashHandler", "  peek {:#x}: <unmapped>",
                    (unsigned long long)va);
          continue;
        }
        auto* q = reinterpret_cast<const u64*>(va);
        base::String peeks;
        for (int i = 0; i < 16; i++) {
          if ((i % 4) == 0)
            base::FormatTo(
                peeks, "\n  peek {:#x}+{:03x}:", (unsigned long long)va, i * 8);
          base::FormatTo(peeks, " {:016x}", (unsigned long long)q[i]);
        }
        base::FormatTo(peeks, "\n");
        BASE_LOGI("crashHandler", "{}", peeks.c_str());
      }
    }
    // DELTA_CRASH_PEEK also dumps the stack window around rsp: for a fault in a
    // leaf helper, the caller's locals are the fastest route to what data was
    // actually being worked on.
    if (kCrashPeek && g[RSP] >= 0x10000) {
      long pg = sysconf(_SC_PAGESIZE);
      unsigned char vec[2] = {0, 0};
      void* pa = reinterpret_cast<void*>(g[RSP] & ~((u64)pg - 1));
      if (mincore(pa, 1, vec) == 0) {
        auto* q = reinterpret_cast<const u64*>(g[RSP] & ~7ull);
        base::String stackwords;
        for (int i = -8; i < 64; i++) {
          if (((i + 8) % 4) == 0)
            base::FormatTo(stackwords, "\n  stack rsp{:+05x}:", i * 8);
          base::FormatTo(stackwords, " {:016x}", (unsigned long long)q[i]);
        }
        base::FormatTo(stackwords, "\n");
        BASE_LOGI("crashHandler", "{}", stackwords.c_str());
      }
    }
    // DELTA_GUEST_BRK_DUMP=<reg>: follow an argument register one level; what
    // the object POINTS AT is the whole question, registers only name it.
    if (const char* rn = kBrkDump) {
      static const struct {
        const char* name;
        int idx;
      } kRegs[] = {{"rdi", RDI}, {"rsi", RSI}, {"rdx", RDX}, {"rcx", RCX},
                   {"rbx", RBX}, {"r14", R14}, {"r13", R13}, {"r8", R8},
                   {"r9", R9},   {"r11", R11}, {"r12", R12}, {"r15", R15},
                   {"rax", RAX}};
      for (const auto& r : kRegs) {
        if (std::strcmp(rn, r.name) != 0 && std::strcmp(rn, "all") != 0)
          continue;
        const uintptr_t base = g[r.idx];
        // A register holding a non-pointer must not take the handler down with
        // it: "all" is the mode used when the interesting register is unknown.
        if (base < 0x10000 || !IsMapped(base))
          continue;
        base::String qw;
        base::FormatTo(qw, "  --- {} = {:#x} ---\n", r.name,
                       (unsigned long long)base);
        const auto* q = reinterpret_cast<const u64*>(base);
        for (int i = 0; i < 16; i++) {
          if (i % 4 == 0)
            base::FormatTo(qw, "\n  {}+{:03x}:", r.name, i * 8);
          base::FormatTo(qw, " {:016x}", (unsigned long long)q[i]);
        }
        base::FormatTo(qw, "\n");
        BASE_LOGI("crashHandler", "{}", qw.c_str());
        // One level down: any field that looks like a guest pointer gets its
        // first 64 bytes dumped, which is where a byte stream shows itself.
        for (int i = 0; i < 16; i++) {
          const uintptr_t p = q[i];
          if (p < 0x8000000000ull || p >= 0x8100000000ull)
            continue;
          const auto* b = reinterpret_cast<const u8*>(p);
          base::String b8b;
          base::FormatTo(b8b, "  {}+{:03x} -> {:#x}:", r.name, i * 8,
                         (unsigned long long)p);
          for (int k = 0; k < 48; k++)
            base::FormatTo(b8b, " {:02x}", b[k]);
          BASE_LOGI("crashHandler", "{}", b8b.c_str());
        }
      }
      std::fflush(stderr);
    }
    // DELTA_GUEST_BRK_PEEK=<hex addr>[:<bytes>]: dump a fixed guest address,
    // often one reached by arithmetic that no register holds.
    if (const char* pk = kBrkPeek) {
      const uintptr_t at = std::strtoull(pk, nullptr, 16);
      const char* colon = std::strchr(pk, ':');
      const size_t n = colon ? std::strtoul(colon + 1, nullptr, 0) : 256;
      long pgsz = sysconf(_SC_PAGESIZE);
      unsigned char vec = 0;
      if (at >= 0x10000 &&
          mincore(reinterpret_cast<void*>(at & ~((uintptr_t)pgsz - 1)), 1,
                  &vec) == 0) {
        const auto* b = reinterpret_cast<const u8*>(at);
        base::String pbytes;
        for (size_t i = 0; i < n; i++) {
          if (i % 32 == 0)
            base::FormatTo(pbytes,
                           "\n  peek {:#x}:", (unsigned long long)(at + i));
          base::FormatTo(pbytes, " {:02x}", b[i]);
        }
        base::FormatTo(pbytes, "\n");
        BASE_LOGI("crashHandler", "{}", pbytes.c_str());
      } else {
        BASE_LOGI("crashHandler", "  peek {:#x}: not mapped",
                  (unsigned long long)at);
      }
      std::fflush(stderr);
    }
    // Print the boundary-call trace before the (best-effort, occasionally
    // out-of-bounds) stack scan so it survives even if the scan faults.
    cpu::DumpThreadTrace(stderr);
    std::fflush(stderr);
    Backtrace(g[RBP]);
    // Raw stack scan: optimised guest code omits frame pointers, so scan for
    // any value landing in a loaded module's .text (the real call chain).
    BASE_LOGI("crashHandler", "  --- stack scan ---");
    auto* sp = reinterpret_cast<uintptr_t*>(g[RSP]);
    if (g[RSP] >= 0x10000) {
      for (int i = 0; i < 256; i++) {
        uintptr_t v = sp[i];
        char sym[256];
        Symbolize(v, sym, sizeof(sym));
        if (std::strstr(sym, "(.text)"))
          BASE_LOGI("crashHandler", "  sp+{:<4x} {:016x}  {}", i * 8, v, sym);
      }
    }
  }
#endif
  std::fflush(stderr);
  std::fflush(
      stdout);  // _Exit won't flush; keep the guest trace up to the fault
  std::_Exit(128 + sig);
}

void SetNullGuard(uintptr_t addr, GuardReg reg, int insn_len) {
#if defined(__x86_64__)
  if (g_null_guard_count >= 16)
    return;
  int greg = reg == GuardReg::rax ? REG_RAX : REG_RSI;
  g_null_guards[g_null_guard_count++] = {addr, greg, insn_len};
#else
  (void)addr;
  (void)reg;
  (void)insn_len;
#endif
}

// Scan the CALLING thread's stack for module return addresses. A syscall
// handler runs on the guest stack (the native trampoline does not switch), so
// this names the guest code that reached the handler even with no frame
// pointer.
static thread_local uintptr_t t_guest_sp = 0;
void SetGuestStackScanBase(uintptr_t sp) {
  t_guest_sp = sp;
}
uintptr_t GuestStackScanBase() {
  return t_guest_sp;
}

// A stack scan runs into the guard page at the top of the stack, and a
// diagnostic must not be what kills the process; copy the window out via
// process_vm_readv, which reports an unmapped page instead of faulting.
static size_t CopyStackWindow(uintptr_t base, uintptr_t* out, size_t words) {
  while (words) {
    iovec local{out, words * sizeof(uintptr_t)};
    iovec remote{reinterpret_cast<void*>(base), local.iov_len};
    if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) ==
        static_cast<ssize_t>(local.iov_len))
      return words;
    words /= 2;
  }
  return 0;
}

void GuestStackTraceFrom(uintptr_t base,
                         const char* tag,
                         int max_frames,
                         long tid) {
  if (!base)
    return;
  uintptr_t sp[512];
  const size_t n = CopyStackWindow(base, sp, 512);
  int printed = 0;
  for (size_t i = 0; i < n && printed < max_frames; i++) {
    char sym[256];
    Symbolize(sp[i], sym, sizeof(sym));
    if (std::strstr(sym, "(.text)")) {
      BASE_LOGI(tag, "    tid={} sp+{:<5x} {}", tid, (unsigned)(i * 8), sym);
      printed++;
    }
  }
}

void GuestStackTrace(const char* tag, int max_frames) {
  uintptr_t here = 0;
  const uintptr_t base =
      t_guest_sp ? t_guest_sp : reinterpret_cast<uintptr_t>(&here);
  uintptr_t sp[512];
  const size_t n = CopyStackWindow(base, sp, 512);
  BASE_LOGI(tag, "tid={} guest stack:", (long)gettid());
  int printed = 0;
  for (size_t i = 0; i < n && printed < max_frames; i++) {
    char sym[256];
    Symbolize(sp[i], sym, sizeof(sym));
    if (std::strstr(sym, "(.text)")) {
      BASE_LOGI(tag, "  sp+{:<5x} {:016x} {}", (unsigned)(i * 8), sp[i], sym);
      printed++;
    }
  }
}

void InstallSigAltStack() {
  struct AltStack {
    stack_t stack{};
    ~AltStack() {
      if (!stack.ss_sp)
        return;
      stack_t disabled{};
      disabled.ss_flags = SS_DISABLE;
      sigaltstack(&disabled, nullptr);
      std::free(stack.ss_sp);
    }
  };
  static thread_local AltStack alt;
  auto& s_alt = alt.stack;
  if (s_alt.ss_sp)
    return;  // already installed for this thread
  constexpr size_t kAltSz = 256 * 1024;
  void* mem = std::malloc(kAltSz);
  if (!mem)
    return;
  s_alt.ss_sp = mem;
  s_alt.ss_size = kAltSz;
  s_alt.ss_flags = 0;
  sigaltstack(&s_alt, nullptr);

  // Guest libthr (or a syscall the lifter missed) can leave the fatal signals
  // blocked, force-killing the process before our handler runs (silent core);
  // unblock them unconditionally.
  sigset_t unb;
  sigemptyset(&unb);
  sigaddset(&unb, SIGSEGV);
  sigaddset(&unb, SIGILL);
  sigaddset(&unb, SIGBUS);
  sigaddset(&unb, SIGFPE);
  sigaddset(&unb, SIGTRAP);
  sigaddset(&unb, SIGABRT);
  sigaddset(&unb,
            SIGUSR1);  // keep the deadlock probe deliverable on guest threads
  pthread_sigmask(SIG_UNBLOCK, &unb, nullptr);
}

void InstallCrashHandler() {
  // Let layers that cannot reach the kernel arm a watch: the GPU only learns
  // the address worth watching while a draw is being processed.
  write_watch::SetArmer([](uintptr_t addr, size_t bytes, unsigned every_ms) {
    probe::StartWriteWatch(addr, bytes, every_ms);
  });
  struct sigaction sa = {};
  sa.sa_sigaction = CrashHandler;
  // SA_NODEFER: a re-fault inside the dump stays catchable (s_dumping parks it)
  // instead of the kernel forcing the default action (silent core).
  // SA_ONSTACK: run on each thread's sigaltstack so a stack-overflow fault is
  // still deliverable.
  sa.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
  sigemptyset(&sa.sa_mask);
  InstallSigAltStack();  // for the installing (ctx) thread
  sigaction(SIGSEGV, &sa, nullptr);
  sigaction(SIGILL, &sa, nullptr);
  sigaction(SIGTRAP, &sa, nullptr);
  sigaction(SIGFPE, &sa, nullptr);
  sigaction(SIGBUS, &sa, nullptr);
  sigaction(SIGABRT, &sa, nullptr);  // guest/runtime std::abort, assert, libc
#if defined(__x86_64__) || defined(__aarch64__)
  struct sigaction pa = {};
  probe::InstallThreadProbeHandler(pa);
  pa.sa_flags =
      SA_SIGINFO | SA_RESTART;  // don't abort the thread's blocking call
  sigemptyset(&pa.sa_mask);
  sigaction(SIGUSR1, &pa, nullptr);
#endif
}

namespace {
const guest::SessionReset g_session_reset([] {
  guest::ResetResource(g_null_guards);
  guest::ResetResource(g_null_guard_count);
});
}  // namespace

}  // namespace kern
