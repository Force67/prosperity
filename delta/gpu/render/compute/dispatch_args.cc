#include "gpu/render/compute/dispatch_args.h"
#include "gpu/render/memory/placement.h"

#include "base/math/value_bounds.h"
#include "gpu/gcn/utility_shaders.h"
#include "gpu/render/frame.h"
#include "guest/session.h"

namespace gpu::render {
namespace {
constexpr u64 kSlotBytes = 1ull << 20;
struct DispatchArgs {
  rhi::Buffer* ring = nullptr;
  rhi::BindGroupLayout* set = nullptr;
  rhi::PipelineLayout* layout = nullptr;
  rhi::Pipeline* pipeline = nullptr;
  int frame = -1;
  u64 head = 0;
} g_dispatch_args;
const guest::SessionReset reset_dispatch_args([] { g_dispatch_args = {}; });
}  // namespace

bool PrepareDispatchArgs(rhi::CommandList* list,
                         rhi::Buffer* source,
                         u64 source_offset,
                         const u32 divisor[3],
                         rhi::Buffer** args,
                         u64* args_offset) {
  constexpr u64 kEntry = 16;
  auto& d = g_dispatch_args;
  if (!list || !source || (source_offset & 3))
    return false;
  if (!d.pipeline) {
    const auto code = gcn::BuildDispatchArgsShader();
    rhi::BufferDesc ring;
    ring.size = kSlotBytes * 2;
    ring.usage = rhi::kBufferStorage | rhi::kBufferIndirect;
    ring.name = "dispatch arguments";
    d.ring = CreateBuffer(Pool::kStreaming, ring);
    rhi::BindGroupLayoutDesc desc;
    desc.bindings = {{0, rhi::BindingType::kStorageBuffer, rhi::kStageCompute},
                     {1, rhi::BindingType::kStorageBuffer, rhi::kStageCompute}};
    desc.bindings[0].read_only = true;
    desc.push = true;
    d.set = Device().CreateBindGroupLayout(desc);
    rhi::PipelineLayoutDesc layout;
    layout.groups = {d.set};
    layout.push_constant_bytes = 32;
    layout.push_constant_stages = rhi::kStageCompute;
    d.layout = d.set ? Device().CreatePipelineLayout(layout) : nullptr;
    rhi::ComputePipelineDesc pipeline;
    pipeline.layout = d.layout;
    pipeline.code = rhi::Code(code);
    d.pipeline = d.ring && d.layout && !code.empty()
                     ? Device().CreateComputePipeline(pipeline)
                     : nullptr;
  }
  if (!d.pipeline)
    return false;
  if (d.frame != int(g_frame.num)) {
    d.frame = g_frame.num;
    d.head = 0;
  }
  if (d.head + kEntry > kSlotBytes)
    return false;
  const u64 offset = g_frame.slot_idx * kSlotBytes + d.head;
  d.head += kEntry;
  const u64 alignment = base::Max(Device().caps().storage_offset_alignment, 1u);
  const u64 window = source_offset & ~(alignment - 1);
  rhi::BindingWrite writes[2];
  writes[0].buffer = source;
  writes[0].offset = window;
  writes[0].range = source_offset - window + 12;
  writes[1].binding = 1;
  writes[1].buffer = d.ring;
  writes[1].range = d.ring->desc().size;
  const u32 params[] = {u32((source_offset - window) / 4),
                        u32(offset / 4),
                        base::Max(divisor[0], 1u),
                        base::Max(divisor[1], 1u),
                        base::Max(divisor[2], 1u),
                        1u << 24,
                        0xffffu,
                        1u << 24};
  list->Barrier(rhi::kAccessAllWrite,
                rhi::kAccessComputeRead | rhi::kAccessComputeWrite);
  list->SetPipeline(d.pipeline);
  list->PushBindGroup(0, d.set, writes, 2);
  list->SetPushConstants(0, sizeof(params), params);
  list->Dispatch(1, 1, 1);
  list->Barrier(rhi::kAccessComputeWrite, rhi::kAccessIndirectRead);
  *args = d.ring;
  *args_offset = offset;
  return true;
}

}  // namespace gpu::render
