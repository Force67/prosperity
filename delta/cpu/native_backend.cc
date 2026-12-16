/*
 * PS4Delta : PS4 emulation and research project
 *
 * NativeBackend (x86-64 host). Guest code runs directly on the host CPU; the
 * lifter has already rewritten syscalls/fs-TLS in-place, so "entering the
 * guest" is just a host function call and the lifted FS stubs read the guest FS
 * base from host thread-local storage.
 */

#include <csetjmp>
#include <cstddef>
#include "base/arch.h"
#include "base/containers/vector.h"
#include "cpu/backend.h"
#include "guest/pause.h"
#include "guest_abi.h"
#include "kern/crash.h"
#include "kern/module.h"
#include "memory_debug/memory_debug.h"

#if defined(_WIN32)
#include <windows.h>
#include <intrin.h>
#endif

namespace cpu {

#if defined(_WIN32)
// Windows has no initial-exec TLS at a fixed thread-pointer offset, but the
// TEB's 64 TlsSlots sit at gs:[0x1480 + 8 * index]. Two slots hold the values
// themselves, so a lifted stub still reads the guest fs base with one gs load.
namespace {
constexpr u32 kTebTlsSlots = 0x1480;
struct TebSlots {
  DWORD fsbase = ::TlsAlloc();
  DWORD scratch = ::TlsAlloc();
  TebSlots() {
    // Indices past 63 live in TlsExpansionSlots, behind a pointer.
    if (fsbase >= 64 || scratch >= 64)
      __builtin_trap();
  }
};
const TebSlots& Slots() {
  static const TebSlots slots;
  return slots;
}
i32 SlotOffset(DWORD index) {
  return static_cast<i32>(kTebTlsSlots + index * sizeof(u64));
}
}  // namespace

i32 HostGuestFsOffset() {
  return SlotOffset(Slots().fsbase);
}
u64 ThreadFsBase() {
  return __readgsqword(SlotOffset(Slots().fsbase));
}
i32 HostFsScratchOffset() {
  return SlotOffset(Slots().scratch);
}
void SetThreadFsBase(u64 v) {
  __writegsqword(SlotOffset(Slots().fsbase), v);
}
#else
// Per-thread guest fs base and spill slot used by stackless FS lift stubs.
__attribute__((tls_model("initial-exec"))) static thread_local u64 t_fsbase = 0;
__attribute__((
    tls_model("initial-exec"))) static thread_local u64 t_fs_scratch = 0;

static i32 HostTlsOffset(const void* address) {
  uintptr_t thread_pointer;
  asm("mov %%fs:0, %0" : "=r"(thread_pointer));
  return static_cast<i32>(reinterpret_cast<uintptr_t>(address) -
                          thread_pointer);
}

i32 HostGuestFsOffset() {
  return HostTlsOffset(&t_fsbase);
}
u64 ThreadFsBase() {
  return t_fsbase;
}
i32 HostFsScratchOffset() {
  return HostTlsOffset(&t_fs_scratch);
}
void SetThreadFsBase(u64 v) {
  t_fsbase = v;
}
#endif

}  // namespace cpu

namespace cpu {

// Per-thread unwind target for thr_exit. The guest pthread trampoline issues
// thr_exit as its last act and treats a return as fatal ("thr_exit()
// returned"). On native the trampoline is just a host call chain
// (RunGuestThread -> guest frames -> the syscall handler), and those guest
// frames carry no C++ unwind info, so we can't throw past them. longjmp
// restores SP/IP directly, so it unwinds straight back to RunGuestThread
// without touching the guest frames.
#if defined(_WIN32)
// The CRT's x64 longjmp unwinds with RtlUnwindEx, which cannot walk the guest
// frames in between. This pair saves and restores just the Win64 callee-saved
// state (rbx, rbp, rdi, rsi, r12-r15, rsp, xmm6-xmm15, mxcsr, x87 control).
struct GuestJmpBuf {
  u64 gpr[10];  // rbx rbp rdi rsi r12 r13 r14 r15 rsp rip
  u32 mxcsr;
  u16 fpucw;
  u16 pad[5];
  u8 xmm[10][16];
};
static_assert(offsetof(GuestJmpBuf, xmm) == 96);

extern "C" __attribute__((naked, returns_twice)) int GuestSetjmp(GuestJmpBuf*) {
  asm("movq %rbx, 0(%rcx)\n"
      "movq %rbp, 8(%rcx)\n"
      "movq %rdi, 16(%rcx)\n"
      "movq %rsi, 24(%rcx)\n"
      "movq %r12, 32(%rcx)\n"
      "movq %r13, 40(%rcx)\n"
      "movq %r14, 48(%rcx)\n"
      "movq %r15, 56(%rcx)\n"
      "leaq 8(%rsp), %rdx\n"
      "movq %rdx, 64(%rcx)\n"
      "movq (%rsp), %rdx\n"
      "movq %rdx, 72(%rcx)\n"
      "stmxcsr 80(%rcx)\n"
      "fnstcw 84(%rcx)\n"
      "movdqu %xmm6, 96(%rcx)\n"
      "movdqu %xmm7, 112(%rcx)\n"
      "movdqu %xmm8, 128(%rcx)\n"
      "movdqu %xmm9, 144(%rcx)\n"
      "movdqu %xmm10, 160(%rcx)\n"
      "movdqu %xmm11, 176(%rcx)\n"
      "movdqu %xmm12, 192(%rcx)\n"
      "movdqu %xmm13, 208(%rcx)\n"
      "movdqu %xmm14, 224(%rcx)\n"
      "movdqu %xmm15, 240(%rcx)\n"
      "xorl %eax, %eax\n"
      "ret\n");
}

extern "C" __attribute__((naked, noreturn)) void GuestLongjmp(GuestJmpBuf*,
                                                              int) {
  asm("movq 0(%rcx), %rbx\n"
      "movq 8(%rcx), %rbp\n"
      "movq 16(%rcx), %rdi\n"
      "movq 24(%rcx), %rsi\n"
      "movq 32(%rcx), %r12\n"
      "movq 40(%rcx), %r13\n"
      "movq 48(%rcx), %r14\n"
      "movq 56(%rcx), %r15\n"
      "ldmxcsr 80(%rcx)\n"
      "fldcw 84(%rcx)\n"
      "movdqu 96(%rcx), %xmm6\n"
      "movdqu 112(%rcx), %xmm7\n"
      "movdqu 128(%rcx), %xmm8\n"
      "movdqu 144(%rcx), %xmm9\n"
      "movdqu 160(%rcx), %xmm10\n"
      "movdqu 176(%rcx), %xmm11\n"
      "movdqu 192(%rcx), %xmm12\n"
      "movdqu 208(%rcx), %xmm13\n"
      "movdqu 224(%rcx), %xmm14\n"
      "movdqu 240(%rcx), %xmm15\n"
      "movl %edx, %eax\n"
      "movq 64(%rcx), %rsp\n"
      "jmpq *72(%rcx)\n");
}

using ExitJmpBuf = GuestJmpBuf;
#define EXIT_SETJMP(jb) GuestSetjmp(&(jb))
#define EXIT_LONGJMP(jb) GuestLongjmp(&(jb), 1)
#else
using ExitJmpBuf = std::jmp_buf;
#define EXIT_SETJMP(jb) setjmp(jb)
#if defined(__GLIBC__)
// The guest switches stacks, so glibc's same-stack fortify check cannot apply.
extern "C" void GuestLongjmp(std::jmp_buf, int) asm("longjmp")
    __attribute__((noreturn));
#define EXIT_LONGJMP(jb) GuestLongjmp(jb, 1)
#else
#define EXIT_LONGJMP(jb) std::longjmp(jb, 1)
#endif
#endif
static thread_local ExitJmpBuf* t_exit_jmp = nullptr;

class NativeBackend final : public Backend {
 public:
  void OnImageMapped(kern::ModuleInfo& info) override {
    guest::RegisterCode(reinterpret_cast<uintptr_t>(info.text_seg.addr),
                        info.text_seg.size);
    guest::RegisterCode(reinterpret_cast<uintptr_t>(info.rip_zone),
                        info.rip_zone_size);
  }

  // Native execution shares the host CPU, so there's no guest CPU state to
  // build ahead of time: just capture the entry parameters.
  struct NativeThread {
    uintptr_t entry;
    void* arg;
    u64 fsbase;
  };

  void* CreateGuestThread(uintptr_t entry, void* arg, u64 fsbase) override {
    const memory_debug::Scope memory_scope(memory_debug::Bucket::kThreadStacks);
    return new NativeThread{entry, arg, fsbase};
  }

  void DiscardGuestThread(void* handle) override {
    delete static_cast<NativeThread*>(handle);
  }

  void RunGuestThread(void* handle) override {
    auto* t = static_cast<NativeThread*>(handle);
    // Give this guest thread a signal alt-stack so the fatal handler still runs
    // (and dumps the guest RIP) when the guest blows or corrupts its own RSP;
    // otherwise the kernel can't deliver SIGSEGV and silently core-dumps.
    kern::InstallSigAltStack();
    guest::ThreadRegistration registration;
    SetThreadFsBase(t->fsbase);
    auto entry = t->entry;
    auto arg = t->arg;
    delete t;
    // thr_exit longjmps back here instead of returning into the guest. The
    // guest entry may also just return naturally (setjmp returns 0 first time).
    ExitJmpBuf jb;
    t_exit_jmp = &jb;
    if (EXIT_SETJMP(jb) == 0) {
      guest::SetThreadExitHandler(&ExitGuestThread);
      guest::PausePoint();
      reinterpret_cast<void(PS4ABI*)(void*)>(entry)(arg);
    }
    guest::SetThreadExitHandler(nullptr);
    t_exit_jmp = nullptr;
  }

  u64 RunGuestFunction(uintptr_t fn, u64 a0, u64 a1, u64 a2, u64 a3) override {
    guest::ThreadRegistration registration;
    ExitJmpBuf jb;
    auto* previous = t_exit_jmp;
    t_exit_jmp = &jb;
    u64 result = 0;
    if (EXIT_SETJMP(jb) == 0) {
      guest::SetThreadExitHandler(&ExitGuestThread);
      guest::PausePoint();
      result = reinterpret_cast<u64(PS4ABI*)(u64, u64, u64, u64)>(fn)(a0, a1,
                                                                      a2, a3);
    }
    t_exit_jmp = previous;
    return result;
  }
};

// Native: unwind out of the guest call chain back to RunGuestThread so the
// host thread ends, instead of returning into the guest pthread trampoline.
void ExitGuestThread() {
  if (t_exit_jmp)
    EXIT_LONGJMP(*t_exit_jmp);
}

// Native pause thunks do not carry export names.
const char* HostThunkNameForAddr(uintptr_t, u32*) {
  return nullptr;
}

// Native x86 host: int3 return hooks work directly, so guest-fn return hooking
// isn't needed; hand back the real target unchanged (no wrap).
uintptr_t MakeGuestReturnHook(void* real_target,
                              u32 /*hookId*/,
                              void* /*loggerFn*/,
                              const char* /*name*/) {
  return reinterpret_cast<uintptr_t>(real_target);
}

uintptr_t MakeGuestLockWrapper(void*, void*, void*, const char*) {
  return 0;
}

uintptr_t MakeGuestTrampoline(const void* fn_bytes,
                              u32 /*prologueLen*/,
                              const void* /*continueAt*/) {
  return reinterpret_cast<uintptr_t>(const_cast<void*>(fn_bytes));
}

void EarlyInit() {}  // native: nothing to segregate

Backend& GetBackend() {
  static NativeBackend instance;
  return instance;
}

u64 CurrentGuestRip() {
  return 0;
}
// The guest fs base lives in host TLS on this backend (the lifter's fs stubs
// read it from there), so it is available to host code without a segment read.
u64 CurrentGuestFsBase() {
  return ThreadFsBase();
}
void GuestThreadFsBases(base::Vector<u64>& /*out*/) {}  // FEX only
const u64* CurrentGuestGregs() {
  return nullptr;
}

bool GuestGregsFromSignal(const void*, u64[16]) {
  return false;
}
int FaultingSyscall() {
  return -1;
}
u64 ReconstructGuestRip(u64) {
  return 0;
}
bool InterruptGuest(void*, GuestInterruptHandler) {
  return false;
}

bool TryHandleJitSignal(int, void*, void*) {
  return false;
}

}  // namespace cpu
