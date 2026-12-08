/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "kern/probe/hw_watch.h"

#include <linux/hw_breakpoint.h>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#include "base/atomic.h"
#include "base/logging.h"
#include "host_memory/host_memory.h"
#include "kern/crash.h"
#include "options/options.h"

namespace kern::probe {
// Host debug registers and int3 single-stepping: native x86-64 only.
#if defined(__x86_64__)
namespace {
DELTA_OPTION(const char*,
             kHwWatch,
             "DELTA_HW_WATCH",
             nullptr,
             "<hex addr>[:<len 1|2|4|8>][:<dumps>],... names the CPU stores "
             "to an address; x<hex addr>[:<dumps>][:<reg>=<hex>] dumps the "
             "registers when an instruction runs (hardware, up to 4)");

#ifndef TRAP_PERF
#define TRAP_PERF 6
#endif

struct Watch {
  uintptr_t addr = 0;
  u32 len = 4;
  u32 want = 8;
  bool exec = false;
  int reg = -1;  // execution condition register (greg index)
  u64 value = 0;
  base::Atomic<u32> dumped{0};
};

const struct {
  const char* name;
  int idx;
} kRegs[] = {{"rax", REG_RAX}, {"rbx", REG_RBX}, {"rcx", REG_RCX},
             {"rdx", REG_RDX}, {"rsi", REG_RSI}, {"rdi", REG_RDI},
             {"rbp", REG_RBP}, {"rsp", REG_RSP}, {"r8", REG_R8},
             {"r9", REG_R9},   {"r10", REG_R10}, {"r11", REG_R11},
             {"r12", REG_R12}, {"r13", REG_R13}, {"r14", REG_R14},
             {"r15", REG_R15}};

constexpr int kMax = 4;
Watch g_watches[kMax];
int g_count = -1;  // -1 = not parsed yet
base::Atomic<bool> g_warned{false};

void Parse() {
  g_count = 0;
  const char* spec = kHwWatch;
  if (!spec)
    return;
  for (const char* p = spec; *p && g_count < kMax;) {
    while (*p == ',' || *p == ' ')
      p++;
    if (!*p)
      break;
    Watch& w = g_watches[g_count];
    char* q = nullptr;
    w.exec = *p == 'x';
    w.addr = std::strtoull(p + (w.exec ? 1 : 0), &q, 16);
    if (w.exec) {
      w.len = sizeof(long);
      while (*q == ':') {
        const char* f = q + 1;
        const char* eq = std::strchr(f, '=');
        const char* end = f + std::strcspn(f, ":,");
        if (eq && eq < end) {
          for (const auto& r : kRegs)
            if (std::strncmp(r.name, f, static_cast<size_t>(eq - f)) == 0 &&
                std::strlen(r.name) == static_cast<size_t>(eq - f))
              w.reg = r.idx;
          w.value = std::strtoull(eq + 1, &q, 16);
        } else {
          w.want = static_cast<u32>(std::strtoul(f, &q, 10));
        }
      }
    } else if (*q == ':') {
      w.len = static_cast<u32>(std::strtoul(q + 1, &q, 10));
      if (*q == ':')
        w.want = static_cast<u32>(std::strtoul(q + 1, &q, 10));
    }
    if (w.len != 1 && w.len != 2 && w.len != 4 && w.len != 8)
      w.len = 4;
    w.addr &= ~static_cast<uintptr_t>(w.exec ? 0 : w.len - 1);
    BASE_LOGI("hwwatch", "{} {:#x}+{} ({} dumps)",
              w.exec ? "breaking at" : "watching", (unsigned long)w.addr,
              w.len, w.want);
    g_count++;
    p = q;
    while (*p && *p != ',')
      p++;
  }
}
}  // namespace

void ArmHwWatchThread() {
  if (g_count < 0)
    Parse();
  for (int i = 0; i < g_count; i++) {
    perf_event_attr attr{};
    attr.type = PERF_TYPE_BREAKPOINT;
    attr.size = sizeof(attr);
    attr.bp_type = g_watches[i].exec ? HW_BREAKPOINT_X : HW_BREAKPOINT_W;
    attr.bp_addr = g_watches[i].addr;
    attr.bp_len = g_watches[i].len;
    attr.sample_period = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.sigtrap = 1;
    attr.remove_on_exec = 1;
    attr.sig_data = static_cast<u64>(i) + 1;
    const long fd = syscall(SYS_perf_event_open, &attr, 0, -1, -1,
                            PERF_FLAG_FD_CLOEXEC);
    if (fd < 0 && !g_warned.exchange(true))
      BASE_LOGW("hwwatch", "perf_event_open failed: {}", std::strerror(errno));
  }
}

bool OnHwWatchTrap(siginfo_t* si, void* ucv) {
  if (g_count <= 0 || !si || si->si_code != TRAP_PERF || !ucv)
    return false;
  const auto at = reinterpret_cast<uintptr_t>(si->si_addr);
  for (int i = 0; i < g_count; i++) {
    Watch& w = g_watches[i];
    if (at != w.addr)
      continue;
    const auto* g = static_cast<ucontext_t*>(ucv)->uc_mcontext.gregs;
    if (w.exec) {
      // A value that fits 32 bits compares the low half (eax, not rax).
      const u64 mask = w.value >> 32 ? ~0ull : 0xffffffffull;
      if (w.reg >= 0 && (static_cast<u64>(g[w.reg]) & mask) != w.value)
        return true;
      if (w.dumped.fetch_add(1) >= w.want)
        return true;
      BASE_LOGI("hwwatch", "{:#x} reached (tid {})", (unsigned long)w.addr,
                (long)syscall(SYS_gettid));
      for (const auto& r : kRegs) {
        const uintptr_t v = g[r.idx];
        if (v >= 0x10000 && host_memory::IsMemoryRangeMapped(
                                reinterpret_cast<void*>(v), 32)) {
          const auto* m = reinterpret_cast<const u64*>(v);
          BASE_LOGI("hwwatch", "  {}={:#x} {:016x} {:016x} {:016x} {:016x}",
                    r.name, (unsigned long)v, m[0], m[1], m[2], m[3]);
        } else {
          BASE_LOGI("hwwatch", "  {}={:#x}", r.name, (unsigned long)v);
        }
      }
      GuestStackTraceFrom(static_cast<uintptr_t>(g[REG_RSP]), "hwwatch", 12,
                          (long)syscall(SYS_gettid));
      return true;
    }
    if (w.dumped.fetch_add(1) >= w.want)
      return true;
    char where[160];
    Symbolize(static_cast<uintptr_t>(g[REG_RIP]), where, sizeof(where));
    u64 value = 0;
    if (host_memory::IsMemoryRangeMapped(reinterpret_cast<void*>(w.addr), 8))
      value = *reinterpret_cast<const volatile u64*>(w.addr);
    BASE_LOGI("hwwatch",
              "{:#x} = {:#x} written before {} (tid {}) rsp={:#x} rbp={:#x}",
              (unsigned long)w.addr, (unsigned long)value, where,
              (long)syscall(SYS_gettid), (unsigned long)g[REG_RSP],
              (unsigned long)g[REG_RBP]);
    GuestStackTraceFrom(static_cast<uintptr_t>(g[REG_RSP]), "hwwatch", 10,
                        (long)syscall(SYS_gettid));
    return true;
  }
  return false;
}

#else
void ArmHwWatchThread() {}

bool OnHwWatchTrap(siginfo_t*, void*) {
  return false;
}
#endif

}  // namespace kern::probe
