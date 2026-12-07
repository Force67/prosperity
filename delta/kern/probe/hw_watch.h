/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

// DELTA_HW_WATCH=<hex addr>[:<len 1|2|4|8>][:<dumps>],... (up to 4)
//                x<hex addr>[:<dumps>][:<reg>=<hex>] for an execution break
// Hardware write watchpoints (debug registers via perf_event) on every guest
// thread. Each CPU store to a watched address logs the writing instruction,
// the value and the guest stack, <dumps> times (default 8). Unlike a page
// watch it survives mprotect games on the page and sees only real stores, but
// not host-kernel or GPU writes. An execution break dumps the registers and
// guest stack before the instruction runs, without patching code, so it is
// safe on code many threads run at once.

#include <csignal>

namespace kern::probe {

// Arms the watchpoints for the calling thread; call on every guest thread.
void ArmHwWatchThread();

// True when the trap was one of ours.
bool OnHwWatchTrap(siginfo_t* si, void* ucv);

}  // namespace kern::probe
