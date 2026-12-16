#pragma once

#include <cstdint>
#include "base/arch.h"

namespace cpu {
using MmioWrite32 = bool (*)(uintptr_t address, u32 value);
// Completes a faulting 32-bit store to `address` through `write` and steps
// past it. `signal_context` is the fault's ucontext_t on POSIX and its CONTEXT
// on Windows.
bool HandleMmioWrite(void* signal_context,
                     uintptr_t address,
                     MmioWrite32 write);
}  // namespace cpu
