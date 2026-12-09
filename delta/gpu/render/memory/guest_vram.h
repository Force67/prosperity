#pragma once
#include "base/arch.h"

namespace gpu::render {

// Placed guest memory the guest mapped something else over, or that gained a
// second mapping: the renderer drops its hold here, between frames.
void ReleaseLostGuestVram();
// Something else is mapped over [base, base + bytes) now.
void NoteGuestVramRemap(u64 base, u64 bytes);

}  // namespace gpu::render
