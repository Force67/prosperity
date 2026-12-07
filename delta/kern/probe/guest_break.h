/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

// DELTA_GUEST_BREAK=<eboot offset>[:<dumps>][:<reg>=<hex>][:<reg>*<hex len>]
//                   [:t<seconds>][:a<index>],...
// Plants int3 at any instruction of the main executable. A hit whose condition
// holds (or every hit, without one) dumps every register and the 64 bytes each
// one points at; the original instruction is then single-stepped and the
// breakpoint planted again until it has dumped <dumps> times (default 3).
// <reg>*<len> also dumps <len> bytes at that register; t<seconds> ignores
// hits until that long after the image loaded, a<index> until the break at
// that list position has dumped.
// For the question "what were the registers when this branch was taken".

#include "base/arch.h"

namespace kern {
class Module;
}

namespace kern::probe {

void ArmGuestBreaks(Module& main_image);

// True when the trap was a guest breakpoint or its single step.
bool OnGuestBreakTrap(void* ucv);

}  // namespace kern::probe
