#pragma once

#include "gpu/rhi/device.h"

namespace gpu::render {

// Records a pass on `list` that turns the guest dispatch arguments at
// source+source_offset into host group counts (see BuildDispatchArgsShader).
bool PrepareDispatchArgs(rhi::CommandList* list,
                         rhi::Buffer* source,
                         u64 source_offset,
                         const u32 divisor[3],
                         rhi::Buffer** args,
                         u64* args_offset);

}  // namespace gpu::render
