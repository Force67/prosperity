#pragma once

#include "base/arch.h"
#include "base/functional/function.h"
#include "options/options.h"

namespace guest::display {

DELTA_OPTION_INLINE(bool, kEmulateTiming, "DELTA_DISPLAY_TIMING", true);
DELTA_OPTION_INLINE(u32, kVblankHz, "DELTA_VBLANK_HZ", 60);
// Flip every (rate + 1) vblanks whatever the title asks for; -1 obeys it.
DELTA_OPTION_INLINE(i32, kFlipRate, "DELTA_FLIP_RATE", -1);

u64 VblankCount();
u64 VblankTimeNs();
void WaitVblank();
void SetFlipRate(int rate);
bool QueueFlip(int mode, base::Function<void()> complete);
bool WaitFlip(int mode, base::Function<void()> complete);

}  // namespace guest::display
