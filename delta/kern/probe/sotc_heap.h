/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

#include "base/arch.h"

namespace kern::probe {

// DELTA_SOTC_HEAP_DIAG: on a guest fault inside Shadow of the Colossus's heap
// allocator or AllocationTracker, walk the structures it was touching and name
// the corrupt link. `gregs` are the exact guest GPRs at the fault (rax, rcx,
// rdx, rbx, rsp, rbp, rsi, rdi, r8..r15).
void SotcHeapFault(u64 rip, const u64* gregs);

}  // namespace kern::probe
