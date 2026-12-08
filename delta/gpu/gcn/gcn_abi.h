#pragma once

// Push-constant layout shared by the GCN and RDNA translators and the
// renderer that fills it.

#include "base/arch.h"

namespace gpu::gcn {

// A stage's user-data SGPRs as pushed by the renderer.
inline constexpr u32 kPushUserDataWords = 16;
inline constexpr u32 kPushUserDataBytes = kPushUserDataWords * 4;

// Graphics: VS user data at 0, PS user data at 64, then, when the host has room
// (PushCodeBase), each stage's code base as {lo, hi} at 128 (VS) and 136 (PS).
inline constexpr u32 kPsUserDataOffset = kPushUserDataBytes;
inline constexpr u32 kPcBaseOffset = 2 * kPushUserDataBytes;
inline constexpr u32 kPcBaseStride = 8;
inline constexpr u32 kGfxPushBytes = kPcBaseOffset;
inline constexpr u32 kGfxPushBytesWithCodeBase = kPcBaseOffset + 2 * kPcBaseStride;

// Compute: the user data, then one bound word per storage binding below
// kCsBoundWords (bindings above it read their size from the buffer).
inline constexpr u32 kCsBoundWords = 48;
inline constexpr u32 kCsPushBytes = (kPushUserDataWords + kCsBoundWords) * 4;

}  // namespace gpu::gcn
