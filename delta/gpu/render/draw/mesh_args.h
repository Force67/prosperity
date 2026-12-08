#pragma once

#include "gpu/rhi/device.h"

namespace gpu::render {

rhi::BindGroupLayout* MeshArgsLayout();
rhi::BindGroup* MeshArgsSet();
bool PrepareMeshArgs(rhi::Buffer* source,
                     u64 source_offset,
                     u32 inputs_per_group,
                     rhi::Buffer** tasks,
                     u64* tasks_offset,
                     u32* argument_word);
// Records a pass on `list` that turns the guest dispatch arguments at
// source+source_offset into host group counts (see BuildDispatchArgsShader).
bool PrepareDispatchArgs(rhi::CommandList* list,
                         rhi::Buffer* source,
                         u64 source_offset,
                         const u32 divisor[3],
                         rhi::Buffer** args,
                         u64* args_offset);
extern u64 g_mesh_indirect_n;

}  // namespace gpu::render
