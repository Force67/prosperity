/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "kern/probe/guest_break.h"

#include <ucontext.h>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include "base/atomic.h"
#include "base/logging.h"
#include "base/strings/format.h"
#include "base/strings/xstring.h"
#include "host_memory/host_memory.h"
#include "kern/module.h"
#include "options/options.h"

namespace kern::probe {
// Host debug registers and int3 single-stepping: native x86-64 only.
#if defined(__x86_64__)
namespace {
DELTA_OPTION(const char*,
             kGuestBreak,
             "DELTA_GUEST_BREAK",
             nullptr,
             "<eboot offset>[:<dumps>][:<reg>=<hex>][:<reg>*<hex len>]"
             "[:t<seconds>][:a<index>],...: dump registers at an instruction");

constexpr u64 kTrapFlag = 0x100;

const struct {
  const char* name;
  int idx;
} kRegs[] = {{"rax", REG_RAX}, {"rbx", REG_RBX}, {"rcx", REG_RCX},
             {"rdx", REG_RDX}, {"rsi", REG_RSI}, {"rdi", REG_RDI},
             {"rbp", REG_RBP}, {"rsp", REG_RSP}, {"r8", REG_R8},
             {"r9", REG_R9},   {"r10", REG_R10}, {"r11", REG_R11},
             {"r12", REG_R12}, {"r13", REG_R13}, {"r14", REG_R14},
             {"r15", REG_R15}};

struct Break {
  uintptr_t addr = 0;
  u64 offset = 0;
  u8 orig = 0;
  u32 want = 3;
  int reg = -1;  // condition register (greg index), -1 for none
  u64 value = 0;
  int dump_reg = -1;  // <reg>*<hex bytes>: dump this much at that register
  u64 dump_len = 0;
  u64 after_ns = 0;  // t<seconds>: hits before this only step
  int after_break = -1;  // a<index>: hits before that break dumped only step
  base::Atomic<u32> dumped{0};
  base::Atomic<u64> hits{0};
};

constexpr int kMax = 16;
Break g_breaks[kMax];
int g_count = 0;
thread_local int t_stepping = -1;

int RegIndex(const char* name, size_t len) {
  for (const auto& r : kRegs)
    if (std::strlen(r.name) == len && std::strncmp(r.name, name, len) == 0)
      return r.idx;
  return -1;
}

u64 NowNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<u64>(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}

void Dump(const Break& b, const greg_t* g, u64 hit) {
  BASE_LOGI("guestbreak", "eboot+{:#x} hit {}", b.offset, hit);
  for (const auto& r : kRegs) {
    const uintptr_t v = g[r.idx];
    base::String line;
    base::FormatTo(line, "  {}={:#x}", r.name, (unsigned long long)v);
    if (v >= 0x10000 &&
        host_memory::IsMemoryRangeMapped(reinterpret_cast<void*>(v), 64)) {
      const auto* q = reinterpret_cast<const u64*>(v);
      for (int i = 0; i < 8; i++)
        base::FormatTo(line, " {:016x}", (unsigned long long)q[i]);
    }
    BASE_LOGI("guestbreak", "{}", line.c_str());
  }
  if (b.dump_reg < 0 || !b.dump_len)
    return;
  const uintptr_t at = g[b.dump_reg];
  for (u64 o = 0; o < b.dump_len; o += 32) {
    if (!host_memory::IsMemoryRangeMapped(reinterpret_cast<void*>(at + o), 32))
      break;
    const auto* q = reinterpret_cast<const u64*>(at + o);
    BASE_LOGI("guestbreak", "  {:#x}: {:016x} {:016x} {:016x} {:016x}",
              (unsigned long long)(at + o), (unsigned long long)q[0],
              (unsigned long long)q[1], (unsigned long long)q[2],
              (unsigned long long)q[3]);
  }
}

void Plant(Break& b) {
  *reinterpret_cast<volatile u8*>(b.addr) = 0xCC;
}
}  // namespace

void ArmGuestBreaks(Module& main_image) {
  const char* spec = kGuestBreak;
  if (!spec)
    return;
  u8* base = main_image.GetInfo().base;
  for (const char* p = spec; *p && g_count < kMax;) {
    while (*p == ',' || *p == ' ')
      p++;
    if (!*p)
      break;
    const char* end = std::strchr(p, ',');
    if (!end)
      end = p + std::strlen(p);
    Break& b = g_breaks[g_count];
    char* q = nullptr;
    b.offset = std::strtoull(p, &q, 16);
    // Fields after the offset: a decimal dump count and/or <reg>=<hex>.
    for (const char* f = q; f < end && *f == ':';) {
      const char* stop = std::strchr(f + 1, ':');
      if (!stop || stop > end)
        stop = end;
      const char* eq = std::strchr(f + 1, '=');
      const char* star = std::strchr(f + 1, '*');
      if (f[1] == 'a') {
        b.after_break = static_cast<int>(std::strtol(f + 2, nullptr, 10));
      } else if (f[1] == 't') {
        b.after_ns = NowNs() + static_cast<u64>(
                                   std::strtod(f + 2, nullptr) * 1e9);
      } else if (star && star < stop) {
        b.dump_reg = RegIndex(f + 1, static_cast<size_t>(star - f - 1));
        b.dump_len = std::strtoull(star + 1, nullptr, 16);
      } else if (eq && eq < stop) {
        b.reg = RegIndex(f + 1, static_cast<size_t>(eq - f - 1));
        b.value = std::strtoull(eq + 1, nullptr, 16);
      } else {
        b.want = static_cast<u32>(std::strtoul(f + 1, nullptr, 10));
      }
      f = stop;
    }
    b.addr = reinterpret_cast<uintptr_t>(base) + b.offset;
    host_memory::ProtectMem(reinterpret_cast<void*>(b.addr & ~0xFFFull),
                            0x2000, host_memory::PageProtection::kRwx);
    b.orig = *reinterpret_cast<u8*>(b.addr);
    Plant(b);
    BASE_LOGI("guestbreak", "armed eboot+{:#x} ({} dumps{})", b.offset, b.want,
             b.reg >= 0 ? ", conditional" : "");
    g_count++;
    p = end;
  }
}

bool OnGuestBreakTrap(void* ucv) {
  if (!g_count || !ucv)
    return false;
  auto* uc = static_cast<ucontext_t*>(ucv);
  auto* g = uc->uc_mcontext.gregs;
  if (t_stepping >= 0) {
    Break& b = g_breaks[t_stepping];
    t_stepping = -1;
    g[REG_EFL] &= ~kTrapFlag;
    if (b.dumped.load() < b.want)
      Plant(b);
    return true;
  }
  const uintptr_t rip = g[REG_RIP];
  for (int i = 0; i < g_count; i++) {
    Break& b = g_breaks[i];
    if (rip != b.addr + 1)
      continue;
    const u64 hit = b.hits.fetch_add(1) + 1;
    // A value that fits 32 bits compares the low half, so rcx=ff also
    // matches an ecx the code only ever reads 32 bits of.
    const u64 mask = b.value >> 32 ? ~0ull : 0xffffffffull;
    const bool gated =
        (b.after_ns && NowNs() < b.after_ns) ||
        (b.after_break >= 0 && b.after_break < g_count &&
         !g_breaks[b.after_break].dumped.load());
    if (!gated &&
        (b.reg < 0 || (static_cast<u64>(g[b.reg]) & mask) == b.value) &&
        b.dumped.fetch_add(1) < b.want)
      Dump(b, g, hit);
    *reinterpret_cast<volatile u8*>(b.addr) = b.orig;
    g[REG_RIP] = b.addr;
    g[REG_EFL] |= kTrapFlag;
    t_stepping = i;
    return true;
  }
  return false;
}

#else
void ArmGuestBreaks(Module&) {}

bool OnGuestBreakTrap(void*) {
  return false;
}
#endif

}  // namespace kern::probe
