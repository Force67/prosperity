# Windows port

Target: Windows x64 with the native CPU backend, built with clang-cl. Windows
on ARM64 (FEX backend) is a later step.

## In place

- **Toolchain.** `cmake/windows-x64-clang-cl.cmake` (clang-cl, lld-link, the
  SDK's rc.exe). The top-level CMakeLists stops with a message on plain MSVC.
- **Vendor libraries.** equilibrium builds from its `_win` sources with
  `OS_WIN`. mimalloc's malloc override is off on Windows (it needs
  mimalloc-redirect.dll). Tracy links its Windows system libraries.
- **Per-OS sources.** `foo_posix.cc` and `foo_win.cc` are picked by OS, in
  `shared/` and in every `add_delta_module`.
- **host_memory.** The registry, pins and hooks moved to `host_memory.cc`; the
  mmap calls stay in `host_memory_posix.cc`. `host_memory_win.cc` maps the same
  semantics onto VirtualAlloc. Commits zero their pages, partial unmaps
  decommit, and protecting a reserved range commits it.
- **Native backend.** The guest fs base and the lift stubs' scratch slot live
  in two TEB TlsSlots, so a lifted `fs:` access becomes a single `gs:` load.
  `thr_exit` unwinds with its own setjmp/longjmp, because the CRT's longjmp
  calls RtlUnwindEx, which cannot walk guest frames.
- **MMIO stores.** `cpu::HandleMmioWrite` takes a Windows `CONTEXT` as well as
  a `ucontext_t`.
- **GPU readability probes.** `gpu::IsReadableRange`/`IsWritableRange` moved
  out of line, with a VirtualQuery version in `guest_memory_win.cc`.
- **Smaller pieces.** `io::MakeDirectory`, `host_memory::PageSize`, the guest
  worker threads in `guest/session.cc`, and the logger's raw stderr write.

All of `shared`, `cpu`, `runtime`, `formats`, `patch` and the vendor libraries
compile for x64 Windows.

## Left to do

Roughly in order:

1. **Fault handling (`kern/crash.cc`, `kern/probe/*`).** Port from signals to
   a vectored exception handler: write-tracker faults, MMIO doorbells, null
   guards, skipping `int 0x41` asserts, and the fatal dump. The x86 parts read
   `ucontext_t` gregs by index, so a small context accessor shared by both
   OSes is the first step.
2. **The lv2 kernel (`kern/lv2/*`, `kern/ps4/dev/*`, `kern/ps5/dev/*`).**
   Threads (`sys_thread`), signals (`sys_signal`, guest signal delivery),
   timers and clocks (`sys_time`, `sys_timer`: `clock_gettime`, `clockid_t`),
   events (poll/eventfd), sockets (`sys_net`, `socket_dev`: Winsock), and the
   VFS (dirent, realpath).
3. **Shared guest memory in the GPU (`gpu/vulkan/vk_rhi_device.cc`,
   `render/memory/guest_direct.cc`, `guest_vram.cc`, `compute/mirror.cc`).**
   These alias guest memory with `MAP_SHARED`/`MAP_FIXED` mappings. Windows
   needs section objects mapped with `MapViewOfFile3` into placeholders from
   `VirtualAlloc2`. That also lifts the 64 KiB granularity limit on fixed
   reservations.
4. **Debug helpers.** `dladdr`/`dlopen` in the GPU debug code, `sysconf` in the
   UI overlay and perf counters.
5. **Guest stacks.** Host code that runs on a guest stack (syscall handlers)
   probes with `__chkstk`, and Windows checks fault frames against the TEB
   stack bounds. Guest threads probably need `NtTib.StackBase`/`StackLimit`
   pointed at the guest stack while guest code runs.
6. **Tests.** Build the unit tests on Windows (Python is needed for two of
   them) and run them under CI.
