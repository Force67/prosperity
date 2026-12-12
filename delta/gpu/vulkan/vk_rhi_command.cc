/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include <cstring>

#include "base/atomic.h"
#include "base/logging.h"
#include "gpu/vulkan/vk_rhi_internal.h"
#include "gpu/rhi/write_journal.h"

namespace gpu::vk::rhi_impl {

namespace {

VulkanBuffer* Buf(rhi::Buffer* b) {
  return static_cast<VulkanBuffer*>(b);
}
VulkanTexture* Tex(rhi::Texture* t) {
  return static_cast<VulkanTexture*>(t);
}

VkAccessFlags AccessFor(u32 a) {
  VkAccessFlags out = 0;
  if (a & rhi::kAccessVertexRead)
    out |= VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
  if (a & rhi::kAccessIndexRead)
    out |= VK_ACCESS_INDEX_READ_BIT;
  if (a & rhi::kAccessUniformRead)
    out |= VK_ACCESS_UNIFORM_READ_BIT;
  if (a & rhi::kAccessIndirectRead)
    out |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
  if (a & rhi::kAccessPredicateRead)
    out |= VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
  if (a & (rhi::kAccessShaderRead | rhi::kAccessComputeRead))
    out |= VK_ACCESS_SHADER_READ_BIT;
  if (a & (rhi::kAccessShaderWrite | rhi::kAccessComputeWrite))
    out |= VK_ACCESS_SHADER_WRITE_BIT;
  if (a & rhi::kAccessCopyRead)
    out |= VK_ACCESS_TRANSFER_READ_BIT;
  if (a & rhi::kAccessCopyWrite)
    out |= VK_ACCESS_TRANSFER_WRITE_BIT;
  if (a & rhi::kAccessHostRead)
    out |= VK_ACCESS_HOST_READ_BIT;
  if (a & rhi::kAccessHostWrite)
    out |= VK_ACCESS_HOST_WRITE_BIT;
  if (a & rhi::kAccessColorWrite)
    out |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  if (a & rhi::kAccessDepthWrite)
    out |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  return out;
}

VkPipelineStageFlags StagesFor(u32 a, VkPipelineStageFlags shader) {
  VkPipelineStageFlags out = 0;
  if (a & (rhi::kAccessVertexRead | rhi::kAccessIndexRead))
    out |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
  if (a & rhi::kAccessIndirectRead)
    out |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
  if (a & rhi::kAccessPredicateRead)
    out |= VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT;
  if (a & (rhi::kAccessUniformRead | rhi::kAccessShaderRead |
           rhi::kAccessShaderWrite))
    out |= shader;
  if (a & (rhi::kAccessComputeRead | rhi::kAccessComputeWrite))
    out |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  if (a & (rhi::kAccessCopyRead | rhi::kAccessCopyWrite))
    out |= VK_PIPELINE_STAGE_TRANSFER_BIT;
  if (a & (rhi::kAccessHostRead | rhi::kAccessHostWrite))
    out |= VK_PIPELINE_STAGE_HOST_BIT;
  if (a & rhi::kAccessColorWrite)
    out |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  if (a & rhi::kAccessDepthWrite)
    out |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  return out;
}

void StateAccess(rhi::TextureState s,
                 VkPipelineStageFlags shader,
                 VkAccessFlags& access,
                 VkPipelineStageFlags& stages) {
  using rhi::TextureState;
  switch (s) {
    case TextureState::kUndefined:
      access = 0;
      stages = 0;
      return;
    case TextureState::kGeneral:
      access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      stages = shader | VK_PIPELINE_STAGE_TRANSFER_BIT;
      return;
    case TextureState::kColorTarget:
      access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
      stages = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
      return;
    case TextureState::kDepthTarget:
      access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
      stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
      return;
    case TextureState::kDepthRead:
      access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
               VK_ACCESS_SHADER_READ_BIT;
      stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | shader;
      return;
    case TextureState::kShaderRead:
      access = VK_ACCESS_SHADER_READ_BIT;
      stages = shader;
      return;
    case TextureState::kCopySrc:
      access = VK_ACCESS_TRANSFER_READ_BIT;
      stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
      return;
    case TextureState::kCopyDst:
      access = VK_ACCESS_TRANSFER_WRITE_BIT;
      stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
      return;
  }
}

VkImageSubresourceLayers Layers(const rhi::TextureRegion& r) {
  return {ToVkAspect(r.aspect), r.mip, r.base_layer, r.layers};
}

VkBufferImageCopy ToVkCopy(const rhi::BufferTextureCopy& c) {
  VkBufferImageCopy out{};
  out.bufferOffset = c.buffer_offset;
  out.bufferRowLength = c.row_length;
  out.bufferImageHeight = c.image_height;
  out.imageSubresource = Layers(c.region);
  out.imageOffset = {c.region.x, c.region.y, c.region.z};
  out.imageExtent = {c.region.width, c.region.height, c.region.depth};
  return out;
}

VkAttachmentLoadOp ToVkLoad(rhi::LoadOp op) {
  switch (op) {
    case rhi::LoadOp::kLoad:
      return VK_ATTACHMENT_LOAD_OP_LOAD;
    case rhi::LoadOp::kClear:
      return VK_ATTACHMENT_LOAD_OP_CLEAR;
    case rhi::LoadOp::kDontCare:
      return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  }
  return VK_ATTACHMENT_LOAD_OP_LOAD;
}

VkClearColorValue ToVkClear(const rhi::ClearColor& c) {
  VkClearColorValue v;
  std::memcpy(&v, &c, sizeof(v));
  return v;
}

}  // namespace

VkDescriptorPool VulkanDevice::TakeDescriptorPool() {
  {
    base::LockGuard<base::Mutex> lock(descriptor_pool_mutex_);
    if (!free_descriptor_pools_.empty()) {
      const VkDescriptorPool pool = free_descriptor_pools_.back();
      free_descriptor_pools_.pop_back();
      return pool;
    }
  }
  const VkDescriptorPoolSize sizes[] = {
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4096},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1024},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192},
  };
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = 512;
  pi.poolSizeCount = 4;
  pi.pPoolSizes = sizes;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  if (vkCreateDescriptorPool(native.device, &pi, nullptr, &pool) != VK_SUCCESS)
    return VK_NULL_HANDLE;
  TraceUntrackedVram("descriptor pool", 0);
  static base::Atomic<u32> created{0};
  const u32 n = created.fetch_add(1) + 1;
  if (!(n & (n - 1)))
    BASE_LOGI("gpuvk", "{} transient descriptor pools created", n);
  return pool;
}

void VulkanDevice::ReturnDescriptorPools(base::Vector<VkDescriptorPool>& pools) {
  for (VkDescriptorPool pool : pools)
    vkResetDescriptorPool(native.device, pool, 0);
  base::LockGuard<base::Mutex> lock(descriptor_pool_mutex_);
  for (VkDescriptorPool pool : pools)
    free_descriptor_pools_.push_back(pool);
  pools.clear();
}

VulkanCommandList::~VulkanCommandList() {
  VkDevice dev = device_.native.device;
  if (prof_pool_)
    vkDestroyQueryPool(dev, prof_pool_, nullptr);
  if (cmd)
    vkFreeCommandBuffers(dev, device_.command_pool, 1, &cmd);
  device_.ReturnDescriptorPools(transient_pools_);
}

namespace {
struct AutoSpan {
  VulkanCommandList* list;
  bool opened;
  AutoSpan(VulkanCommandList* l, u32 cat) : list(l), opened(l->CanOpenSpan()) {
    if (opened)
      list->ProfileBegin(cat);
  }
  ~AutoSpan() {
    if (opened)
      list->ProfileEnd();
  }
};
}  // namespace

void VulkanCommandList::Begin() {
  dispatch_based_ = false;
  if (prof_pending_) {
    static u64 stamps[2 + 2 * kProfSpans];
    const u32 n = 2 + 2 * spans_pending_;
    if (vkGetQueryPoolResults(device_.native.device, prof_pool_, 0, n,
                              n * sizeof(u64), stamps, sizeof(u64),
                              VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
      const double period = device_.caps().timestamp_period_ns;
      if (stamps[1] > stamps[0]) {
        rhi::g_list_gpu_ns[prof_pending_ & 3] +=
            static_cast<u64>((stamps[1] - stamps[0]) * period);
        rhi::g_list_gpu_n[prof_pending_ & 3]++;
      }
      for (u32 i = 0; i < spans_pending_; i++) {
        const u64 a = stamps[2 + 2 * i], b = stamps[3 + 2 * i];
        if (b > a)
          rhi::g_prof_cat_ns[span_cat_[i] % rhi::kProfCats] +=
              static_cast<u64>((b - a) * period);
      }
    }
    prof_pending_ = 0;
  }
  spans_ = spans_pending_ = 0;
  span_open_ = false;
  vkResetCommandBuffer(cmd, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &bi);
  serial_ = device_.list_serial_.fetch_add(1) + 1;
  if (device_.checkpoint_lists_)
    Checkpoint((1ull << 62) | (serial_ << 1));
  if (profile_tag_) {
    if (!prof_pool_) {
      VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = 2 + 2 * kProfSpans;
      vkCreateQueryPool(device_.native.device, &qi, nullptr, &prof_pool_);
    }
    vkCmdResetQueryPool(cmd, prof_pool_, 0, 2 + 2 * kProfSpans);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, prof_pool_, 0);
  }
  pipeline_ = nullptr;
  // The command buffer's last use has finished, so its sets have too.
  device_.ReturnDescriptorPools(transient_pools_);
  transient_pool_ = 0;
}

void VulkanCommandList::ProfileBegin(u32 cat) {
  if (!profile_tag_ || !prof_pool_ || span_open_ || spans_ >= kProfSpans)
    return;
  span_cat_[spans_] = static_cast<u8>(cat);
  // Waits for earlier work, so a span is not charged for what was in flight.
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_pool_,
                      2 + 2 * spans_);
  span_open_ = true;
}

void VulkanCommandList::ProfileEnd() {
  if (!span_open_)
    return;
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_pool_,
                      3 + 2 * spans_);
  spans_++;
  span_open_ = false;
}

void VulkanCommandList::End() {
  if (span_open_)
    ProfileEnd();
  if (profile_tag_ && prof_pool_) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_pool_,
                        1);
    prof_pending_ = profile_tag_;
    spans_pending_ = spans_;
  }
  if (device_.checkpoint_lists_)
    Checkpoint((1ull << 62) | (serial_ << 1) | 1);
  vkEndCommandBuffer(cmd);
}

void VulkanCommandList::BeginRenderPass(const rhi::RenderPassDesc& pass) {
  VkRenderingAttachmentInfo colors[8]{};
  for (u32 i = 0; i < pass.color_count && i < 8; i++) {
    const rhi::ColorAttachment& c = pass.colors[i];
    colors[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    colors[i].imageView = Native(c.view);
    colors[i].imageLayout = FixedLayout(
        c.view->texture(), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    colors[i].loadOp = ToVkLoad(c.load);
    colors[i].storeOp = c.store == rhi::StoreOp::kStore
                            ? VK_ATTACHMENT_STORE_OP_STORE
                            : VK_ATTACHMENT_STORE_OP_DONT_CARE;
    colors[i].clearValue.color = ToVkClear(c.clear);
  }
  const rhi::DepthAttachment& d = pass.depth;
  VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  VkRenderingAttachmentInfo stencil{
      VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  if (d.view && d.depth) {
    depth.imageView = Native(d.view);
    depth.imageLayout =
        FixedLayout(d.view->texture(),
                    d.read_only ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL
                                : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    depth.loadOp = ToVkLoad(d.depth_load);
    depth.storeOp = d.read_only ? VK_ATTACHMENT_STORE_OP_NONE
                                : VK_ATTACHMENT_STORE_OP_STORE;
    depth.clearValue.depthStencil = {d.clear_depth, d.clear_stencil};
  }
  if (d.view && d.stencil) {
    stencil.imageView = Native(d.view);
    stencil.imageLayout = FixedLayout(
        d.view->texture(), d.stencil_read_only
                               ? VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL
                               : VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL);
    stencil.loadOp = ToVkLoad(d.stencil_load);
    stencil.storeOp = d.stencil_read_only ? VK_ATTACHMENT_STORE_OP_NONE
                                          : VK_ATTACHMENT_STORE_OP_STORE;
    stencil.clearValue.depthStencil = {d.clear_depth, d.clear_stencil};
  }
  VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
  ri.renderArea = {{pass.x, pass.y}, {pass.width, pass.height}};
  ri.layerCount = pass.layers;
  ri.colorAttachmentCount = pass.color_count;
  ri.pColorAttachments = colors;
  ri.pDepthAttachment = d.view && d.depth ? &depth : nullptr;
  ri.pStencilAttachment = d.view && d.stencil ? &stencil : nullptr;
  ProfileBegin(2);
  device_.cmd_begin_rendering(cmd, &ri);
}

void VulkanCommandList::EndRenderPass() {
  device_.cmd_end_rendering(cmd);
  ProfileEnd();
}

void VulkanCommandList::SetPipeline(rhi::Pipeline* pipeline) {
  pipeline_ = static_cast<VulkanPipeline*>(pipeline);
  vkCmdBindPipeline(cmd, pipeline_->bind_point, pipeline_->pipeline);
}

void VulkanCommandList::SetBindGroup(u32 index,
                                     rhi::BindGroup* group,
                                     const u32* dynamic_offsets,
                                     u32 num_offsets) {
  VkDescriptorSet set = static_cast<VulkanBindGroup*>(group)->set;
  vkCmdBindDescriptorSets(cmd, pipeline_->bind_point, pipeline_->layout->layout,
                          index, 1, &set, num_offsets, dynamic_offsets);
}

void VulkanCommandList::PushBindGroup(u32 index,
                                      rhi::BindGroupLayout* layout,
                                      const rhi::BindingWrite* writes,
                                      u32 num_writes) {
  auto* l = static_cast<VulkanBindGroupLayout*>(layout);
  thread_local base::Vector<VkWriteDescriptorSet> vk_writes;
  thread_local base::Vector<VkDescriptorImageInfo> images;
  thread_local base::Vector<VkDescriptorBufferInfo> buffers;
  vk_writes.resize(num_writes);
  images.resize(num_writes);
  buffers.resize(num_writes);
  u32 n = 0;
  const auto& bindings = l->desc().bindings;
  for (u32 i = 0; i < num_writes; i++)
    for (size_t b = 0; b < bindings.size(); b++)
      if (bindings[b].binding == writes[i].binding) {
        VkDescriptorType type = l->types[b];
        if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)
          type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
          type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        device_.FillWrite(type, writes[i], vk_writes[n], images[n], buffers[n]);
        n++;
        break;
      }
  if (l->desc().push && device_.cmd_push_descriptor_set) {
    device_.cmd_push_descriptor_set(cmd, pipeline_->bind_point,
                                    pipeline_->layout->layout, index, n,
                                    vk_writes.data());
    return;
  }
  VkDevice dev = device_.native.device;
  VkDescriptorSetAllocateInfo ai{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &l->layout;
  VkDescriptorSet set = VK_NULL_HANDLE;
  while (true) {
    if (transient_pool_ == transient_pools_.size()) {
      const VkDescriptorPool pool = device_.TakeDescriptorPool();
      if (!pool)
        return;
      transient_pools_.push_back(pool);
    }
    ai.descriptorPool = transient_pools_[transient_pool_];
    if (vkAllocateDescriptorSets(dev, &ai, &set) == VK_SUCCESS)
      break;
    transient_pool_++;
  }
  for (u32 i = 0; i < n; i++)
    vk_writes[i].dstSet = set;
  vkUpdateDescriptorSets(dev, n, vk_writes.data(), 0, nullptr);
  vkCmdBindDescriptorSets(cmd, pipeline_->bind_point, pipeline_->layout->layout,
                          index, 1, &set, 0, nullptr);
}

void VulkanCommandList::SetPushConstants(u32 offset,
                                         u32 bytes,
                                         const void* data) {
  vkCmdPushConstants(cmd, pipeline_->layout->layout,
                     pipeline_->layout->push_stages, offset, bytes, data);
}

void VulkanCommandList::SetVertexBuffers(u32 first,
                                         u32 count,
                                         rhi::Buffer* const* buffers,
                                         const u64* offsets) {
  VkBuffer vk[16];
  VkDeviceSize offs[16];
  count = count > 16 ? 16 : count;
  for (u32 i = 0; i < count; i++) {
    vk[i] = Buf(buffers[i])->buffer;
    offs[i] = offsets[i];
  }
  vkCmdBindVertexBuffers(cmd, first, count, vk, offs);
}

void VulkanCommandList::SetIndexBuffer(rhi::Buffer* buffer,
                                       u64 offset,
                                       rhi::IndexType type) {
  vkCmdBindIndexBuffer(cmd, Buf(buffer)->buffer, offset,
                       type == rhi::IndexType::kUint32 ? VK_INDEX_TYPE_UINT32
                                                       : VK_INDEX_TYPE_UINT16);
}

void VulkanCommandList::SetViewport(float x,
                                    float y,
                                    float width,
                                    float height,
                                    float min_depth,
                                    float max_depth) {
  const VkViewport vp{x, y, width, height, min_depth, max_depth};
  vkCmdSetViewport(cmd, 0, 1, &vp);
}

void VulkanCommandList::SetScissor(i32 x, i32 y, u32 width, u32 height) {
  const VkRect2D r{{x, y}, {width, height}};
  vkCmdSetScissor(cmd, 0, 1, &r);
}

void VulkanCommandList::SetBlendConstants(const float rgba[4]) {
  vkCmdSetBlendConstants(cmd, rgba);
}

void VulkanCommandList::Draw(u32 vertex_count,
                             u32 instance_count,
                             u32 first_vertex,
                             u32 first_instance) {
  vkCmdDraw(cmd, vertex_count, instance_count, first_vertex, first_instance);
}

void VulkanCommandList::DrawIndexed(u32 index_count,
                                    u32 instance_count,
                                    u32 first_index,
                                    i32 vertex_offset,
                                    u32 first_instance) {
  vkCmdDrawIndexed(cmd, index_count, instance_count, first_index, vertex_offset,
                   first_instance);
}

void VulkanCommandList::DrawMeshTasks(u32 x, u32 y, u32 z) {
  device_.cmd_draw_mesh_tasks(cmd, x, y, z);
}

void VulkanCommandList::DrawMeshTasksIndirect(rhi::Buffer* args, u64 offset) {
  device_.cmd_draw_mesh_tasks_indirect(
      cmd, Buf(args)->buffer, offset, 1,
      sizeof(VkDrawMeshTasksIndirectCommandEXT));
}

void VulkanCommandList::Dispatch(u32 x, u32 y, u32 z) {
  dispatch_based_ = false;
  vkCmdDispatch(cmd, x, y, z);
}

void VulkanCommandList::BeginConditional(rhi::Buffer* predicate,
                                         u64 offset,
                                         bool inverted) {
  VkConditionalRenderingBeginInfoEXT info{
      VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT};
  info.buffer = Buf(predicate)->buffer;
  info.offset = offset;
  info.flags = inverted ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0;
  device_.cmd_begin_conditional(cmd, &info);
}

void VulkanCommandList::EndConditional() {
  device_.cmd_end_conditional(cmd);
}

void VulkanCommandList::DispatchIndirect(rhi::Buffer* args, u64 offset) {
  // Lavapipe retains the previous dispatch base for an indirect dispatch.
  if (dispatch_based_ && std::strstr(device_.caps().device_name, "llvmpipe"))
    vkCmdDispatch(cmd, 0, 0, 0);
  dispatch_based_ = false;
  vkCmdDispatchIndirect(cmd, Buf(args)->buffer, offset);
}

void VulkanCommandList::DrawIndexedIndirect(rhi::Buffer* args, u64 offset) {
  vkCmdDrawIndexedIndirect(cmd, Buf(args)->buffer, offset, 1,
                           sizeof(VkDrawIndexedIndirectCommand));
}

void VulkanCommandList::DrawIndirect(rhi::Buffer* args, u64 offset) {
  vkCmdDrawIndirect(cmd, Buf(args)->buffer, offset, 1,
                    sizeof(VkDrawIndirectCommand));
}

void VulkanCommandList::DispatchBase(u32 bx,
                                     u32 by,
                                     u32 bz,
                                     u32 x,
                                     u32 y,
                                     u32 z) {
  dispatch_based_ = bx || by || bz;
  vkCmdDispatchBase(cmd, bx, by, bz, x, y, z);
}

void VulkanCommandList::ClearAttachment(u32 attachment,
                                        const rhi::ClearColor& color,
                                        float depth,
                                        u8 stencil,
                                        u8 aspect,
                                        i32 x,
                                        i32 y,
                                        u32 width,
                                        u32 height) {
  VkClearAttachment ca{};
  ca.aspectMask = ToVkAspect(aspect);
  if (attachment != ~0u) {
    ca.colorAttachment = attachment;
    ca.clearValue.color = ToVkClear(color);
  } else {
    ca.clearValue.depthStencil = {depth, stencil};
  }
  VkClearRect rect{{{x, y}, {width, height}}, 0, 1};
  vkCmdClearAttachments(cmd, 1, &ca, 1, &rect);
}

void VulkanCommandList::CopyBuffer(rhi::Buffer* dst,
                                   u64 dst_offset,
                                   rhi::Buffer* src,
                                   u64 src_offset,
                                   u64 bytes) {
  AutoSpan span(this, src->mapped() || dst->mapped() ? 14 : 7);
  rhi::write_journal::Record(dst, dst_offset, bytes, 'c');
  const VkBufferCopy region{src_offset, dst_offset, bytes};
  vkCmdCopyBuffer(cmd, Buf(src)->buffer, Buf(dst)->buffer, 1, &region);
}

void VulkanCommandList::CopyBufferToTexture(
    rhi::Texture* dst,
    rhi::Buffer* src,
    const rhi::BufferTextureCopy* regions,
    u32 count) {
  AutoSpan span(this, 10);
  VkBufferImageCopy vk[16];
  for (u32 done = 0; done < count;) {
    const u32 n = count - done > 16 ? 16 : count - done;
    for (u32 i = 0; i < n; i++)
      vk[i] = ToVkCopy(regions[done + i]);
    vkCmdCopyBufferToImage(
        cmd, Buf(src)->buffer, Tex(dst)->image,
        FixedLayout(dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), n, vk);
    done += n;
  }
}

void VulkanCommandList::CopyTextureToBuffer(
    rhi::Buffer* dst,
    rhi::Texture* src,
    const rhi::BufferTextureCopy* regions,
    u32 count) {
  AutoSpan span(this, 11);
  const u32 texel = rhi::GetFormatInfo(src->desc().format).bytes;
  for (u32 i = 0; i < count; i++) {
    const rhi::BufferTextureCopy& r = regions[i];
    const u64 row = r.row_length ? r.row_length : r.region.width;
    const u64 rows = r.image_height ? r.image_height : r.region.height;
    rhi::write_journal::Record(
        dst, r.buffer_offset,
        row * rows * r.region.depth * r.region.layers * (texel ? texel : 4),
        't');
  }
  VkBufferImageCopy vk[16];
  for (u32 done = 0; done < count;) {
    const u32 n = count - done > 16 ? 16 : count - done;
    for (u32 i = 0; i < n; i++)
      vk[i] = ToVkCopy(regions[done + i]);
    vkCmdCopyImageToBuffer(
        cmd, Tex(src)->image,
        FixedLayout(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
        Buf(dst)->buffer, n, vk);
    done += n;
  }
}

void VulkanCommandList::CopyTexture(rhi::Texture* dst,
                                    const rhi::TextureRegion& dst_region,
                                    rhi::Texture* src,
                                    const rhi::TextureRegion& src_region) {
  AutoSpan span(this, 12);
  VkImageCopy c{};
  c.srcSubresource = Layers(src_region);
  c.srcOffset = {src_region.x, src_region.y, src_region.z};
  c.dstSubresource = Layers(dst_region);
  c.dstOffset = {dst_region.x, dst_region.y, dst_region.z};
  c.extent = {src_region.width, src_region.height, src_region.depth};
  vkCmdCopyImage(cmd, Tex(src)->image,
                 FixedLayout(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                 Tex(dst)->image,
                 FixedLayout(dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), 1, &c);
}

void VulkanCommandList::BlitTexture(rhi::Texture* dst,
                                    const rhi::TextureRegion& dst_region,
                                    rhi::Texture* src,
                                    const rhi::TextureRegion& src_region,
                                    rhi::Filter filter) {
  AutoSpan span(this, 13);
  VkImageBlit b{};
  b.srcSubresource = Layers(src_region);
  b.srcOffsets[0] = {src_region.x, src_region.y, src_region.z};
  b.srcOffsets[1] = {src_region.x + static_cast<i32>(src_region.width),
                     src_region.y + static_cast<i32>(src_region.height),
                     src_region.z + static_cast<i32>(src_region.depth)};
  b.dstSubresource = Layers(dst_region);
  b.dstOffsets[0] = {dst_region.x, dst_region.y, dst_region.z};
  b.dstOffsets[1] = {dst_region.x + static_cast<i32>(dst_region.width),
                     dst_region.y + static_cast<i32>(dst_region.height),
                     dst_region.z + static_cast<i32>(dst_region.depth)};
  vkCmdBlitImage(
      cmd, Tex(src)->image,
      FixedLayout(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), Tex(dst)->image,
      FixedLayout(dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), 1, &b,
      filter == rhi::Filter::kLinear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
}

void VulkanCommandList::ClearTexture(rhi::Texture* texture,
                                     rhi::TextureState state,
                                     const rhi::TextureRange& range,
                                     const rhi::ClearColor& color) {
  AutoSpan span(this, 8);
  const VkClearColorValue v = ToVkClear(color);
  const VkImageSubresourceRange r{ToVkAspect(range.aspect), range.base_mip,
                                  range.mips, range.base_layer, range.layers};
  vkCmdClearColorImage(cmd, Tex(texture)->image,
                       ToVkLayout(state, range.aspect, Exported(texture)), &v,
                       1, &r);
}

void VulkanCommandList::ClearDepthStencil(rhi::Texture* texture,
                                          rhi::TextureState state,
                                          const rhi::TextureRange& range,
                                          float depth,
                                          u8 stencil) {
  const VkClearDepthStencilValue v{depth, stencil};
  const VkImageSubresourceRange r{ToVkAspect(range.aspect), range.base_mip,
                                  range.mips, range.base_layer, range.layers};
  vkCmdClearDepthStencilImage(
      cmd, Tex(texture)->image,
      ToVkLayout(state, range.aspect, Exported(texture)), &v, 1, &r);
}

void VulkanCommandList::FillBuffer(rhi::Buffer* buffer,
                                   u64 offset,
                                   u64 bytes,
                                   u32 value) {
  AutoSpan span(this, 8);
  rhi::write_journal::Record(buffer, offset, bytes, 'f');
  vkCmdFillBuffer(cmd, Buf(buffer)->buffer, offset, bytes, value);
}

void VulkanCommandList::UpdateBuffer(rhi::Buffer* buffer,
                                     u64 offset,
                                     u64 bytes,
                                     const void* data) {
  AutoSpan span(this, 8);
  rhi::write_journal::Record(buffer, offset, bytes, 'u');
  vkCmdUpdateBuffer(cmd, Buf(buffer)->buffer, offset, bytes, data);
}

void VulkanCommandList::Barrier(u32 src_access,
                                u32 dst_access,
                                const rhi::TextureBarrier* textures,
                                u32 num_textures) {
  AutoSpan span(this, 9);
  const VkPipelineStageFlags shader = device_.ShaderStages();
  VkPipelineStageFlags src_stages = StagesFor(src_access, shader);
  VkPipelineStageFlags dst_stages = StagesFor(dst_access, shader);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = AccessFor(src_access);
  mb.dstAccessMask = AccessFor(dst_access);
  constexpr u32 kMax = 32;
  VkImageMemoryBarrier ib[kMax];
  const u32 n = num_textures > kMax ? kMax : num_textures;
  for (u32 i = 0; i < n; i++) {
    const rhi::TextureBarrier& t = textures[i];
    VkAccessFlags src_a, dst_a;
    VkPipelineStageFlags src_s, dst_s;
    StateAccess(t.before, shader, src_a, src_s);
    StateAccess(t.after, shader, dst_a, dst_s);
    src_stages |= src_s;
    dst_stages |= dst_s;
    ib[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    ib[i].srcAccessMask = src_a;
    ib[i].dstAccessMask = dst_a;
    const bool exported = Exported(t.texture);
    ib[i].oldLayout = ToVkLayout(t.before, t.range.aspect, exported);
    ib[i].newLayout = ToVkLayout(t.after, t.range.aspect, exported);
    ib[i].srcQueueFamilyIndex = ib[i].dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    ib[i].image = Tex(t.texture)->image;
    const u32 layers = t.texture->desc().dim == rhi::TextureDim::k3D
                           ? VK_REMAINING_ARRAY_LAYERS
                           : t.range.layers;
    ib[i].subresourceRange = {ToVkAspect(t.range.aspect), t.range.base_mip,
                              t.range.mips, t.range.base_layer, layers};
  }
  if (!src_stages)
    src_stages = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  if (!dst_stages)
    dst_stages = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
  if (device_.full_barriers_) {
    src_stages = dst_stages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    mb.srcAccessMask = mb.dstAccessMask =
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    for (u32 i = 0; i < n; i++)
      ib[i].srcAccessMask = ib[i].dstAccessMask = mb.srcAccessMask;
  }
  const bool memory = mb.srcAccessMask || mb.dstAccessMask;
  vkCmdPipelineBarrier(cmd, src_stages, dst_stages, 0, memory ? 1 : 0, &mb, 0,
                       nullptr, n, ib);
  if (num_textures > kMax)
    Barrier(0, 0, textures + kMax, num_textures - kMax);
}

void VulkanCommandList::ResetTimestamps(rhi::TimestampPool* pool,
                                        u32 first,
                                        u32 count) {
  vkCmdResetQueryPool(cmd, static_cast<VulkanTimestampPool*>(pool)->pool, first,
                      count);
}

void VulkanCommandList::WriteTimestamp(rhi::TimestampPool* pool,
                                       u32 index,
                                       bool start) {
  // Both ends wait for the work recorded before them, so a span is the work
  // between its stamps and not whatever was still in flight at its start.
  (void)start;
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                      static_cast<VulkanTimestampPool*>(pool)->pool, index);
}

void VulkanCommandList::PushLabel(const char* label) {
  if (!device_.cmd_begin_label)
    return;
  VkDebugUtilsLabelEXT l{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
  l.pLabelName = label;
  device_.cmd_begin_label(cmd, &l);
}

void VulkanCommandList::PopLabel() {
  if (device_.cmd_end_label)
    device_.cmd_end_label(cmd);
}

void VulkanCommandList::InsertLabel(const char* label) {
  if (!device_.cmd_insert_label)
    return;
  VkDebugUtilsLabelEXT l{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
  l.pLabelName = label;
  device_.cmd_insert_label(cmd, &l);
}

void VulkanCommandList::Checkpoint(u64 marker) {
  if (device_.cmd_set_checkpoint)
    device_.cmd_set_checkpoint(
        cmd, reinterpret_cast<const void*>(static_cast<uintptr_t>(marker)));
}

}  // namespace gpu::vk::rhi_impl
