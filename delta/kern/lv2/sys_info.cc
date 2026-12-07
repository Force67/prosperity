/*
 * PS4Delta : PS4 emulation and research project
 *
 * Copyright 2019-2020 Force67.
 * For information regarding licensing see LICENSE
 * in the root of the source tree.
 */

#include "base/arch.h"
#include "base/logging.h"
#include "base/strings/format.h"
#include "base/strings/string_ref.h"
#include "base/strings/xstring.h"
#include "guest/session.h"
#include "guest_abi.h"

#ifdef _MSC_VER
#include <intrin.h>
#endif

#include <sys/random.h>
#include <cstdio>
#include <cstring>
#include "kern/crash.h"
#include "kern/lv2/error_table.h"
#include "kern/memory_budget.h"
#include "kern/process.h"
#include "kern/ps4/hardware_mode.h"
#include "kern/ps5/dev/amm_dev.h"

#include <ctime>
#include "base/algorithm.h"
#include "base/containers/set.h"
#include "base/threading/lock_guard.h"
#include "base/threading/mutex.h"
#include "kern/lv2/dispatch.h"
#include "kern/lv2/sys_budget.h"
#include "kern/lv2/sys_info.h"
#include "options/options.h"
#include "host_memory/host_memory.h"

// Declared unconditionally: read unconditionally below. They used to sit behind
// DELTA_BACKEND_NATIVE, leaving the FEX/ARM build uses without declarations.
namespace {
DELTA_OPTION(bool, kArndZero, "DELTA_ARND_ZERO", false);
DELTA_OPTION(bool, kSotc7core, "DELTA_SOTC_7CORE", false);
// libkernel's sceKernelHasTrinityMode is (socid & ~0x1f) == 0x840fc0. Titles
// then take their Pro path, whose shaders target a newer GPU than RDNA2.
DELTA_OPTION(bool,
             kPs5Pro,
             "DELTA_PS5_PRO",
             false,
             "Report a PS5 Pro SoC id (titles take their Pro path)");
DELTA_OPTION(bool, kSysctlCaller, "DELTA_SYSCTL_CALLER", false);
}  // namespace

namespace kern {

// The guest TSC. machdep.tsc_freq must match the rate the guest's rdtsc
// actually advances or every libkernel timer runs at the wrong speed. Native
// x86: the guest rdtsc IS the host's (report the calibrated host rate;
// rescaling rdtsc in the lifter is not viable, it's a 2-byte op). FEX/aarch64:
// the JIT emulates rdtsc, so keep the PS4-native 1.6 GHz.
static u64 GuestTscFreq() {
#if defined(DELTA_BACKEND_NATIVE)
  static const u64 kHz = [] {
    auto now_ns = [] {
      timespec t{};
      clock_gettime(CLOCK_MONOTONIC, &t);
      return static_cast<u64>(t.tv_sec) * 1000000000ull + t.tv_nsec;
    };
    u64 t0 = now_ns(), c0 = __builtin_ia32_rdtsc();
    timespec s{0,
               20 * 1000 * 1000};  // ~20 ms; actual elapsed is measured below
    nanosleep(&s, nullptr);
    u64 dt = now_ns() - t0, dc = __builtin_ia32_rdtsc() - c0;
    if (dt == 0)
      return u64(1600000000);
    u64 f = static_cast<u64>(
        static_cast<double>(dc) * 1e9 / static_cast<double>(dt) + 0.5);
    BASE_LOGI("tsc", "calibrated host TSC = {} Hz (rdtsc==tsc_freq)",
              (unsigned long long)f);
    return f;
  }();
  return kHz;
#elif defined(__aarch64__)
  // FEX's rdtsc reads CNTVCT_EL0 unscaled, so it advances at CNTFRQ.
  static const u64 kHz = [] {
    u64 f;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
  }();
  return kHz;
#else
  return u64(1600000000);
#endif
}

// The oid names we have already reported as unhandled, so a polling caller
// cannot flood the log. Guarded because sysctl runs on any guest thread.
static base::Set<base::String>& LoggedOidNames() {
  static base::Set<base::String> names;
  static const guest::SessionReset reset_names(
      [] { guest::ResetResource(names); });
  return names;
}
static base::Mutex g_logged_oid_lock;

int PS4ABI sys_is_in_sandbox() {
  return 0;
}

int PS4ABI sys_cpuset_getaffinity(int /*level*/,
                                  int /*which*/,
                                  i64 /*id*/,
                                  size_t cpusetsize,
                                  void* mask) {
  // Report the CPUs the title may run on. Base PS4 grants 6 cores (OS keeps
  // 6/7). Doom64's KEX engine sizes its worker pool from the set-bit count; the
  // old no-op gave 0 cores and ran every job serially on the main thread. Fill
  // the low 6 bits.
  if (mask && cpusetsize) {
    std::memset(mask, 0, cpusetsize);
    u64 bits = 0x3F;  // cores 0..5
    // DELTA_SOTC_7CORE: also grant core 6. SotC pins its "Resource Loading"
    // thread to core 6 (mask 0x40) and sizes its JobSystem workers from the
    // set-bit count; a job pinned to core 6 is UNCLAIMABLE by workers 0..5, so
    // the workers hot-spin on the scheduler umutex and the world-load finalize
    // never dispatches. Granting core 6 spawns the 7th worker (ordinal 6, bit
    // 0x40) that makes it claimable. Off by default (Isaac/Doom64 keep 6
    // cores).
    if (kSotc7core)
      bits = 0x7F;  // cores 0..6
    std::memcpy(mask, &bits,
                cpusetsize < sizeof(bits) ? cpusetsize : sizeof(bits));
  }
  return 0;
}

int PS4ABI sys_get_authinfo(int pid, void* info_out) {
  // SceSelfAuthInfo is 0x88 bytes, copied from the process ucred (+88); without
  // privilege 0x2AE the kernel masks it to the top three bits of qword[1]. Hand
  // back a plausible non-privileged identity (auth_id + permissive caps);
  // returning 1 (the old behaviour) reads as EPERM and aborts libc.
  std::memset(info_out, 0, 136);
  auto* p = reinterpret_cast<u64*>(info_out);
  p[0] = 0x3100000000000001ull;  // auth_id: regular application
  p[2] = 0x2000038000000000ull;  // capability bits
  p[4] = 0x4000400040000000ull;  // attributes / shared
  return 0;
}

/*maybe should be moved to a proc file*/
int PS4ABI sys_get_proc_type_info(void* oinfo) {
  // Fixed 16-byte block: +0x00 size (the caller passes 0x10, the kernel writes
  // it back), +0x08 int32 ptype (0..3), +0x0c uint8
  // cptype, +0x0d pad. cptype bits: 0x01 JIT compiler, 0x02 JIT application,
  // 0x04 video player, 0x08 disk-player UI, 0x10 video-service capability,
  // 0x20 webcore, 0x40 has sce program attribute. A game SELF is a JIT
  // application with the sce attribute, so cptype = 0x42; without the JIT-app
  // bit libkernel's process-init skips the JIT shm setup it expects later.
  struct ProcTypeInfo {
    u64 size;
    i32 ptype;
    u8 cptype;
    u8 pad[3];
  };
  static_assert(sizeof(ProcTypeInfo) == 16);

  auto* out = reinterpret_cast<ProcTypeInfo*>(oinfo);
  out->size = sizeof(ProcTypeInfo);
  out->ptype = sys_budget_get_ptype();
  out->cptype = 0x42;  // JIT application | sce program attribute
  out->pad[0] = out->pad[1] = out->pad[2] = 0;
  return 0;
}

int PS4ABI sys_sysctl(int* name,
                      u32 namelen,
                      void* oldp,
                      size_t* oldlenp,
                      const void* newp,
                      size_t newlen) {
  // for sceKernelGetAppInfo
  if (name[0] == 1 && name[1] == 14 && name[2] == 35 && namelen == 4) {
    std::memset(oldp, 0, 72);
    return 0;
  }

  // PS5 kern.proc.36: SDK version the title was compiled against (read by
  // sceKernelGetCompiledSdkVersion). Below 1.70 libkernel carves the initial
  // thread's static TLS from the small internal arena instead of mmap'ing,
  // which a 2 MiB PT_TLS (Skyrim) overflows.
  else if (name[0] == 1 && name[1] == 14 && name[2] == 36 && namelen >= 3 &&
           Process::GetActive()->GetPlatform() == Process::Platform::kPs5) {
    if (oldp && oldlenp) {
      std::memset(oldp, 0, *oldlenp);
      if (*oldlenp >= sizeof(u32))
        *reinterpret_cast<u32*>(oldp) = Process::GetActive()->GetSdkVersion();
    }
    return 0;
  }

  // PS5 kern.proc.68: 8-byte per-process info libkernel caches; the second
  // dword is the title's SDK version. Left ENOENT the getter returns 0x80020001
  // forever and save-data init spins at 100% CPU. libSceAudioOut gates
  // sceAudioOut2GetSpeakerInfo modes on it, so 0 refused the newer ones.
  else if (name[0] == 1 && name[1] == 14 && name[2] == 68 && namelen >= 3 &&
           Process::GetActive()->GetPlatform() == Process::Platform::kPs5) {
    if (oldp && oldlenp) {
      std::memset(oldp, 0, *oldlenp);
      if (*oldlenp >= 2 * sizeof(u32)) {
        static_cast<u32*>(oldp)[0] = 1;
        static_cast<u32*>(oldp)[1] = Process::GetActive()->GetSdkVersion();
      }
    }
    return 0;
  }

  // PS5 kern.proc.69: geometry of the per-thread TLS/TCB arena (count * pages *
  // 16 KiB ending at 0x9_0000_0000, block index = (block-base)/blocksize). The
  // reply must be exactly this 24-byte struct or libkernel zero it, reserve
  // nothing, and abort the first thread ('Invalid TCB initialization'). The
  // third count reserves a second arena below 0xf_c2000000 (0 skips).
  else if (name[0] == 1 && name[1] == 14 && name[2] == 69 && namelen >= 3 &&
           Process::GetActive()->GetPlatform() == Process::Platform::kPs5) {
    struct TlsArenaInfo {
      u64 size;
      u32 version;
      u32 blocks;
      u32 block_pages;
      u32 secondary_pages;
    };
    static_assert(sizeof(TlsArenaInfo) == 0x18);

    if (!oldp || !oldlenp || *oldlenp < sizeof(TlsArenaInfo))
      return -SysError::eINVAL;

    // The secondary block holds the thread's copy of the static TLS image, so
    // it has to fit every loaded module's PT_TLS at once.
    size_t tls = 0;
    for (auto& m : Process::GetActive()->GetModuleList())
      tls += m->GetInfo().tls_size_mem + m->GetInfo().tlsalign;
    constexpr size_t kPage = 0x4000;
    size_t tls_pages = (tls + 0xFFFF + kPage - 1) / kPage;
    tls_pages = base::Clamp<size_t>(tls_pages, 16, 1024);

    auto* out = static_cast<TlsArenaInfo*>(oldp);
    out->size = sizeof(TlsArenaInfo);
    out->version = 1;
    // This count is the thread ceiling: block N sits at base + N*blocksize and
    // the arena ends at 0x9_0000_0000, so past the count scePthreadCreate fails
    // without reaching the kernel (Astro Bot stopped dead at 64). The other
    // bound is libkernel's 0x100-byte free-slot bitmap, so anything up to 2048
    // works.
    out->blocks = 256;
    out->block_pages = 16;  // the TCB and the thread's own bookkeeping
    // Never 0: that means "no secondary arena", and libkernel then derives the
    // thread's TLS pointer from the null block address and memsets through it.
    out->secondary_pages = static_cast<u32>(tls_pages);
    *oldlenp = sizeof(TlsArenaInfo);
    return 0;
  }

  // PS5 kern.proc.79: another app/process-info selector polled during net/NP
  // init. Left ENOENT it reads "retry": the client spins re-querying, leaking
  // the fixed ScePthread heap until bad_alloc. Answer zeroed + success (like
  // .35). PS5-only.
  else if (name[0] == 1 && name[1] == 14 && name[2] == 79 && namelen >= 3 &&
           Process::GetActive()->GetPlatform() == Process::Platform::kPs5) {
    if (oldp && oldlenp) {
      std::memset(oldp, 0, *oldlenp);
    }
    return 0;
  }

  // PS5 kern.61: a 24-byte status block a libkernel getter reads; Minecraft's
  // main loop stalls in it while it errors. The getter zeroes most of the
  // struct itself, so all-zero is in-band.
  else if (name[0] == 1 && name[1] == 61 && namelen == 2 &&
           Process::GetActive()->GetPlatform() == Process::Platform::kPs5) {
    if (oldp && oldlenp)
      std::memset(oldp, 0, *oldlenp);
    return 0;
  }

  // kern.userstack
  else if (name[0] == 1 && name[1] == 33 && namelen == 2) {
    auto& info = Process::GetActive()->GetEnv();
    *static_cast<void**>(oldp) = info.user_stack + info.user_stack_size;
    BASE_LOGI("sysctl", "userstack -> base {:p}, end {:p}", info.user_stack,
              oldp);
    return 0;
  }

  // kern.pagesize
  else if (name[0] == 6 && name[1] == 7 && namelen == 2) {
    *reinterpret_cast<u32*>(oldp) = 0x4000;
    if (oldlenp)
      *oldlenp = sizeof(u32);
    return 0;
  }
#if 0
		else if (name[0] == 0x1337 && name[1] == 1 && namelen == 2) {
			*reinterpret_cast<u64*>(oldp) = 1357;
			return 0;
		}
#endif

  else if (name[0] == 0x1337 && name[1] == 1 && namelen == 2) {
    *reinterpret_cast<u64*>(oldp) = 1;
    return 0;
  }

  // kern.proc.<41>: a "proc image area"/sanitizer flag libkernel reads at init.
  // Bit 0 gates loading libSceDbgUBSanitizer.sprx (a debug-only module). Return
  // 0 so libkernel takes the success path and skips the sanitizer preload.
  else if (name[0] == 1 && name[1] == 14 && name[2] == 41 && namelen == 3) {
    if (oldp && oldlenp && *oldlenp >= sizeof(u32)) {
      *reinterpret_cast<u32*>(oldp) = 0;
      *oldlenp = sizeof(u32);
    }
    return 0;
  }

  // kern.cpumode (kern.14.42) is selected by the title's PSF attributes, not by
  // the Base/Neo GPU hardware profile.
  else if (name[0] == 1 && name[1] == 14 && name[2] == 42 && namelen == 3) {
    if (oldp && oldlenp && *oldlenp >= sizeof(u32)) {
      *reinterpret_cast<u32*>(oldp) = ps4::CpuMode();
      *oldlenp = sizeof(u32);
    }
    return 0;
  }

  // kern.arnd (CTL_KERN.37): kernel entropy. An all-zero pool hung Minecraft's
  // OpenSSL in DTLS key generation; DELTA_ARND_ZERO restores the old fill.
  else if (name[0] == 1 && name[1] == 37 && namelen == 2) {
    auto length = *oldlenp;
    if (length > 256)
      length = 256;
    host_memory::BeforeHostWrite(oldp, length);
    if (kArndZero || getrandom(oldp, length, 0) != static_cast<ssize_t>(length))
      std::memset(oldp, 0, length);
    *oldlenp = length;
    return 0;
  }

  // answer kern.prot.ptc
  else if (name[0] == 0x1337 && name[1] == 2 && namelen == 2) {
    *reinterpret_cast<u64*>(oldp) = 1357;
    return 0;
  }

  // answer kern.sched.cpusize
  else if (name[0] == 0x1337 && name[1] == 4 && namelen == 2) {
    *reinterpret_cast<u32*>(oldp) = 8;
    return 0;
  }

  // machdep.tsc_freq (synthetic {0x1337,5}): MUST match the guest rdtsc rate
  // (see guestTscFreq): host TSC on native, 1.6 GHz on FEX.
  else if (name[0] == 0x1337 && name[1] == 5 && namelen == 2) {
    if (oldp && oldlenp && *oldlenp >= sizeof(u64)) {
      *reinterpret_cast<u64*>(oldp) = GuestTscFreq();
      *oldlenp = sizeof(u64);
    }
    return 0;
  }

  // System SDK supported by the installed firmware. Module load-start checks
  // this against the firmware stamp at module-param +0x14, independently of
  // the title's compiled SDK returned by kern.proc.36.
  else if (name[0] == 0x1337 && name[1] == 6 && namelen == 2) {
    if (oldp && oldlenp && *oldlenp >= sizeof(u32)) {
      u32 v = 0x05050001;
      if (auto* active = Process::GetActive();
          active && active->GetPlatform() == Process::Platform::kPs5) {
        auto kernel = active->GetModule("libkernel");
        if (kernel && kernel->GetInfo().module_param &&
            kernel->GetInfo().module_param_size >= 0x18) {
          std::memcpy(&v, kernel->GetInfo().module_param + 0x14, sizeof(v));
        } else if (active->GetSdkVersion()) {
          v = active->GetSdkVersion();
        }
      }
      *reinterpret_cast<u32*>(oldp) = v;
      *oldlenp = sizeof(u32);
    }
    return 0;
  }

  // hw.sce_main_socid (synthetic {0x1337,7}): SoC id = GPU chip revision.
  // libSceAgc shader-create gates on it: shaders with min-GPU-target
  // (.shader_header[0x4c]) > 5 are rejected on an old socid, and fw >= 08.40
  // rejects target >= 0xd when (socid & ~0xf) == 0x840fc0. The modules' bounds
  // pin the answer: libSceAgc 01.14 wants > 0x840f4f, libSceVdecCore >
  // 0x840f7f, libkernel caps at 0x840fdf, and the target-0xe gate excludes
  // 0x840fcx. 0x840f80 is a base PS5, 0x840fd0 a Pro. PS5-only oid.
  else if (name[0] == 0x1337 && name[1] == 7 && namelen == 2) {
    if (oldp && oldlenp && *oldlenp >= sizeof(u32)) {
      const auto* active = Process::GetActive();
      *reinterpret_cast<u32*>(oldp) =
          active && active->GetPlatform() == Process::Platform::kPs5
              ? (kPs5Pro ? 0x840fd0u : 0x840f80u)
              : ps4::GetHardwareModeProfile().main_soc_id;
      *oldlenp = sizeof(u32);
    }
    return 0;
  }

  // vm.budgets.mlock_total (synthetic {0x1337,8}): the flexible-memory budget
  // in bytes (sceKernelConfiguredFlexibleMemorySize).
  else if (name[0] == 0x1337 && name[1] == 8 && namelen == 2) {
    if (oldp && oldlenp) {
      u64 v = FlexibleMemoryBudget();
      size_t n = *oldlenp < sizeof(v) ? *oldlenp : sizeof(v);
      std::memcpy(oldp, &v, n);
      *oldlenp = n;
    }
    return 0;
  }

  // vm.budgets.mlock_avail (synthetic {0x1337,11}): flexible budget still
  // AVAILABLE (sceKernelAvailableFlexibleMemorySize). Left ENOENT, libkernel's
  // internal allocator sizes the SceKernelInternalMemory arena minimally, then
  // "Internal Memory is running out" + std::bad_alloc terminates the process.
  else if (name[0] == 0x1337 && name[1] == 11 && namelen == 2) {
    if (oldp && oldlenp) {
      const GuestMemoryUsage usage = ReadGuestMemoryUsage();
      u64 v = usage.flexible_budget > usage.flexible_used
                  ? usage.flexible_budget - usage.flexible_used
                  : 0;
      size_t n = *oldlenp < sizeof(v) ? *oldlenp : sizeof(v);
      std::memcpy(oldp, &v, n);
      *oldlenp = n;
    }
    return 0;
  }

  // kern.rng_pseudo (synthetic {0x1337,12}): sceRandomGetRandomNumber reads up
  // to 64 bytes here and returns them as its random number. A constant answer
  // made Minecraft generate the same world id every run, reopening an old world
  // instead of creating one; all zeros hung its OpenSSL.
  else if (name[0] == 0x1337 && name[1] == 12 && namelen == 2) {
    if (oldp && oldlenp && *oldlenp) {
      const size_t length = base::Min<size_t>(*oldlenp, 64);
      if (getrandom(oldp, length, 0) != static_cast<ssize_t>(length))
        return -SysError::eIO;
      *oldlenp = length;
    }
    return 0;
  }

  // kern.amm.param (synthetic {0x1337,13}): the AMM window, as /dev/a53mm
  // reports it.
  else if (name[0] == 0x1337 && name[1] == 13 && namelen == 2) {
    if (oldp && oldlenp) {
      u64 param[7] = {0x38};
      FillAmmParam(param);
      const size_t n = base::Min<size_t>(*oldlenp, sizeof(param));
      std::memcpy(oldp, param, n);
      *oldlenp = n;
    }
    return 0;
  }

  // kern.app.memconf (synthetic {0x1337,14}): the app memory configuration.
  // libkernel refuses sceKernelMapDirectMemory2 and two other direct-memory
  // calls with EOPNOTSUPP below 2, and a title asserting past that failure
  // runs on with the pages it asked for unmapped.
  else if (name[0] == 0x1337 && name[1] == 14 && namelen == 2) {
    if (oldp && oldlenp && *oldlenp >= sizeof(u64)) {
      auto* proc = Process::GetActive();
      *static_cast<u64*>(oldp) =
          proc && proc->GetPlatform() == Process::Platform::kPs5 ? 2 : 0;
      *oldlenp = sizeof(u64);
    }
    return 0;
  }

  // Benign zero-filled PS5 config oids ({0x1337,9}):
  // machdep.auto_update_version, kern.gjevmtrb. Zero =
  // default/no-override/off; a missing answer is not survivable (libSceAgc
  // aborts when the gjevmtrb query errors).
  else if (name[0] == 0x1337 && name[1] == 9 && namelen == 2) {
    if (oldp && oldlenp) {
      size_t n = *oldlenp;
      if (n > 256)
        n = 256;
      std::memset(oldp, 0, n);
      *oldlenp = n;
    }
    return 0;
  }

  // kern.neomode (synthetic {0x1337,10}). It deliberately has its own oid so it
  // cannot inherit the unrelated zero-filled PS5 config response above.
  else if (name[0] == 0x1337 && name[1] == 10 && namelen == 2) {
    if (oldp && oldlenp && *oldlenp >= sizeof(u32)) {
      *reinterpret_cast<u32*>(oldp) = ps4::IsNeoMode() ? 1 : 0;
      *oldlenp = sizeof(u32);
    }
    return 0;
  }

  if (name[0] == 0 && name[1] == 3 && namelen == 2) {
    auto name = base::StringRef(static_cast<const char*>(newp), newlen);
    if (kSysctlCaller)
      BASE_LOGI("sysctl", "name2oid '{}'",
                base::String(static_cast<const char*>(newp), newlen).c_str());

    // PS5 system-info oids the net/system-service init resolves; left ENOENT
    // the KAGE net thread spun, leaking sync objects until the pthread heap ran
    // out. Map them to the synthetic oids answered below.
    if (name == "hw.sce_main_socid") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 7;
      *oldlenp = 8;
      return 0;
    } else if (name == "vm.budgets.mlock_total") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 8;
      *oldlenp = 8;
      return 0;
    } else if (name == "vm.budgets.mlock_avail") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 11;
      *oldlenp = 8;
      return 0;
    } else if (name == "kern.amm.param") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 13;
      *oldlenp = 8;
      return 0;
    } else if (name == "kern.app.memconf") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 14;
      *oldlenp = 8;
      return 0;
    } else if (name == "machdep.auto_update_version" ||
               name == "kern.gjevmtrb" || name == "kern.nfxtmeqp" ||
               name == "kern.vegccsjk") {
      // Obfuscated oid names rotate per SDK release (gjevmtrb,
      // nfxtmeqp/vegccsjk in 08.40); the reader discards the value, and zero
      // matches the closed socid gate.
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 9;
      *oldlenp = 8;
      return 0;
    } else if (name == "kern.neomode") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 10;
      *oldlenp = 8;
      return 0;
    } else if (name == "kern.rng_pseudo") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 12;
      *oldlenp = 8;
      return 0;
    } else if (name == "kern.ps4_sdk_version") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 6;  // reuse kern.sdk_version answer
      *oldlenp = 8;
      return 0;
    }

    if (name == "kern.smp.cpus") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 1;
      *oldlenp = 8;
      return 0;
    } else if (name == "kern.proc.ptc") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 2;
      *oldlenp = 8;
      return 0;
    } else if (name == "kern.sched.cpusetsize") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 4;
      *oldlenp = 8;
      return 0;
    }

    else if (name == "vm.ps4dev.vm1.cpu.pt_total" ||
             name == "vm.ps4dev.vm1.cpu.pt_available" ||
             name == "vm.ps4dev.vm1.gpu.pt_total" ||
             name == "vm.ps4dev.vm1.gpu.pt_available" ||
             name == "vm.ps4dev.trcmem_total" ||
             name == "vm.ps4dev.trcmem_avail") {
      /*devkit-only oid, not present on retail*/
      return -SysError::eNOENT;
    }

    else if (name == "machdep.tsc_freq") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 5;
      *oldlenp = 8;
      return 0;
    } else if (name == "kern.sdk_version") {
      static_cast<u32*>(oldp)[0] = 0x1337;
      static_cast<u32*>(oldp)[1] = 6;
      *oldlenp = 8;
      return 0;
    } else if (name == "kern.cpumode") {
      // resolve to the real kern.14.42 mib handled above.
      static_cast<u32*>(oldp)[0] = 1;
      static_cast<u32*>(oldp)[1] = 14;
      static_cast<u32*>(oldp)[2] = 42;
      *oldlenp = 12;
      return 0;
    }

    // An ENOENT answer is often polled from a retry loop (Demon's Souls asks
    // for kern.nfxtmeqp ~9000x/s), so log each distinct name once.
    {
      base::String key(static_cast<const char*>(newp), newlen);
      base::LockGuard<base::Mutex> lock(g_logged_oid_lock);
      if (LoggedOidNames().insert(key).second)
        BASE_LOGI("sysctl", "UNHANDLED name2oid: '{}'", key.c_str());
    }
    return -SysError::eNOENT;
  }

  /*for sceKernelGetLibkernelTextLocation*/

  BASE_LOGI("sysctl", "sysctl referenced by {:p}", __builtin_return_address(0));
  CalledIn(__builtin_return_address(0));
  // SCOUT: log the unhandled mib and soft-fail (ENOENT) instead of trapping so
  // the guest can decide how to cope, and we can see what it queries next.
  base::String mib;
  base::FormatTo(mib, "UNHANDLED mib namelen={}:", namelen);
  for (u32 i = 0; i < namelen && i < 8; i++)
    base::FormatTo(mib, " {}", name[i]);
  BASE_LOGI("sysctl", "{}", mib.c_str());
  // The out buffer is usually a caller stack local, so scanning up from it
  // finds the guest frames that wanted this oid.
  if (kSysctlCaller && oldp) {
    auto* sp = reinterpret_cast<const uintptr_t*>(oldp);
    int shown = 0;
    for (int i = 0; i < 512 && shown < 6; i++) {
      char sym[256];
      Symbolize(sp[i], sym, sizeof(sym));
      if (std::strstr(sym, "(.text)")) {
        BASE_LOGI("sysctl", "  caller {}", sym);
        shown++;
      }
    }
  }
  return -SysError::eNOENT;
}

// sys_uuidgen (392): fill `store` with `count` version-4 UUIDs (FreeBSD's
// struct uuid is 16 bytes). Demon's Souls generates one while bringing up its
// resource system; the old stub returned success without writing the buffer,
// and the engine's I/O layer crashed on the uninitialised id.
int PS4ABI sys_uuidgen(u8* store, int count) {
  if (!store)
    return -SysError::eFAULT;
  if (count < 1 || count > 2048)
    return -SysError::eINVAL;
  static base::Atomic<u64> seq{1};
  for (int i = 0; i < count; i++) {
    u8* p = store + i * 16;
    u64 a = seq.fetch_add(1) * 0x9E3779B97F4A7C15ull;
    u64 b = a * 0xBF58476D1CE4E5B9ull ^ (a >> 31);
    std::memcpy(p, &a, 8);
    std::memcpy(p + 8, &b, 8);
    p[7] = (p[7] & 0x0F) | 0x40;  // version 4
    p[8] = (p[8] & 0x3F) | 0x80;  // variant 10x
  }
  return 0;
}

}  // namespace kern
