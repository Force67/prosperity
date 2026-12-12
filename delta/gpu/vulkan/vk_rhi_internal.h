/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

#include <vulkan/vulkan.h>

#include "base/arch.h"
#include "base/atomic.h"
#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/vector.h"
#include "base/strings/xstring.h"
#include "base/threading/mutex.h"
#include "gpu/rhi/device.h"
#include "gpu/vulkan/vk_memory_span.h"
#include "gpu/vulkan/vk_rhi.h"
#include "memory_debug/memory_debug.h"

namespace gpu::vk::rhi_impl {

class VulkanDevice;

struct Allocation {
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize offset = 0;
  VkDeviceSize size = 0;
  u32 type = 0;
  bool dedicated = false;
  // The limits refused VRAM, so the image was meant for system memory.
  bool refused = false;
  [[no_unique_address]] memory_debug::Record debug_backing;
};

class ImageAllocator {
 public:
  bool Allocate(VulkanDevice& device, VkImage image, Allocation& out);
  void Free(VulkanDevice& device, Allocation& allocation);
  void Release(VulkanDevice& device);

 private:
  struct Block {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    u32 type = 0;
    MemorySpanAllocator spans;
    // The block's unused bytes: the images in it charge only their own size.
    rhi::MemoryCharge slack;
    [[no_unique_address]] memory_debug::Record debug_backing;
  };
  void ChargeSlack(VulkanDevice& device, Block& block);
  bool AllocateIn(VulkanDevice& device,
                  VkImage image,
                  const VkMemoryRequirements& mr,
                  bool dedicated,
                  u32 type,
                  Allocation& out);

  base::Mutex mutex_;
  base::Vector<Block> blocks_;
};

// Memory mapped at a fixed address by BufferDesc::place_at. Buffers that
// import host pointers inside the range bind it too, and the last one
// destroyed frees it.
struct PlacedMemory {
  VkDeviceMemory memory = VK_NULL_HANDLE;
  u8* at = nullptr;
  u64 size = 0;
  u32 type = 0;
  u32 refs = 1;
  // Mapped by the driver (VK_EXT_map_memory_placed), not through a dma-buf.
  bool by_driver = false;
  // Something else is mapped at the address now.
  bool lost = false;
  u64 rebar_bytes = 0;
  rhi::MemoryCharge charge;
};

class VulkanBuffer final : public rhi::Buffer {
 public:
  VulkanBuffer(const rhi::BufferDesc& desc) { desc_ = desc; }
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  // Sparse: the backing block and offset each committed page is bound to.
  struct SparsePage {
    u32 block;
    u64 offset;
  };
  struct SparseBlock {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    u64 used = 0;
    u32 live = 0;
    // Unbound pages below `used`.
    base::Vector<u64> free;
  };
  base::HashMap<u64, SparsePage> committed;
  base::Vector<SparseBlock> blocks;
  u32 memory_type = 0;
  u64 rebar_bytes = 0;
  // Set when the buffer's memory is mapped at a fixed address: made with
  // place_at, or importing a host pointer inside such a range.
  PlacedMemory* placed = nullptr;
  rhi::MemoryCharge charge;
  [[no_unique_address]] memory_debug::Record debug_memory;
  void SetMapped(u8* p) { mapped_ = p; }
  void SetAddress(u64 a) { address_ = a; }
  void SetInVram(bool vram) { in_vram_ = vram; }
};

class VulkanTexture final : public rhi::Texture {
 public:
  VulkanTexture(const rhi::TextureDesc& desc) { desc_ = desc; }
  VkImage image = VK_NULL_HANDLE;
  Allocation allocation;
  rhi::MemoryCharge charge;
  [[no_unique_address]] memory_debug::Record debug_memory;
  VkImageAspectFlags aspects = 0;
  void SetInVram(bool vram) { in_vram_ = vram; }
};

class VulkanView final : public rhi::TextureView {
 public:
  VulkanView(rhi::Texture* texture, const rhi::TextureViewDesc& desc) {
    texture_ = texture;
    desc_ = desc;
  }
  VkImageView view = VK_NULL_HANDLE;
};

class VulkanSampler final : public rhi::Sampler {
 public:
  VkSampler sampler = VK_NULL_HANDLE;
};

class VulkanBindGroupLayout final : public rhi::BindGroupLayout {
 public:
  VulkanBindGroupLayout(const rhi::BindGroupLayoutDesc& desc) { desc_ = desc; }
  VkDescriptorSetLayout layout = VK_NULL_HANDLE;
  base::Vector<VkDescriptorType> types;
  u32 dynamic_count = 0;
  bool bindless = false;
};

class VulkanBindGroup final : public rhi::BindGroup {
 public:
  VulkanBindGroupLayout* layout = nullptr;
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  bool owns_pool = false;
};

class VulkanPipelineLayout final : public rhi::PipelineLayout {
 public:
  VulkanPipelineLayout(const rhi::PipelineLayoutDesc& desc) { desc_ = desc; }
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkShaderStageFlags push_stages = 0;
};

class VulkanPipeline final : public rhi::Pipeline {
 public:
  VkPipeline pipeline = VK_NULL_HANDLE;
  VulkanPipelineLayout* layout = nullptr;
  VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
};

class VulkanTimestampPool final : public rhi::TimestampPool {
 public:
  VkQueryPool pool = VK_NULL_HANDLE;
  u32 count = 0;
};

class VulkanCommandList final : public rhi::CommandList {
 public:
  explicit VulkanCommandList(VulkanDevice& device) : device_(device) {}
  ~VulkanCommandList() override;

  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkQueryPool prof_pool_ = VK_NULL_HANDLE;
  u8 prof_pending_ = 0;
  static constexpr u32 kProfSpans = 4096;
  u8 span_cat_[kProfSpans] = {};
  u32 spans_ = 0, spans_pending_ = 0;
  bool span_open_ = false;
  void ProfileBegin(u32 cat) override;
  bool CanOpenSpan() const { return profile_tag_ && prof_pool_ && !span_open_; }
  void ProfileEnd() override;

  void Begin() override;
  void End() override;
  void BeginRenderPass(const rhi::RenderPassDesc& pass) override;
  void EndRenderPass() override;
  void SetPipeline(rhi::Pipeline* pipeline) override;
  void SetBindGroup(u32 index,
                    rhi::BindGroup* group,
                    const u32* dynamic_offsets,
                    u32 num_offsets) override;
  void PushBindGroup(u32 index,
                     rhi::BindGroupLayout* layout,
                     const rhi::BindingWrite* writes,
                     u32 num_writes) override;
  void SetPushConstants(u32 offset, u32 bytes, const void* data) override;
  void SetVertexBuffers(u32 first,
                        u32 count,
                        rhi::Buffer* const* buffers,
                        const u64* offsets) override;
  void SetIndexBuffer(rhi::Buffer* buffer,
                      u64 offset,
                      rhi::IndexType type) override;
  void SetViewport(float x,
                   float y,
                   float width,
                   float height,
                   float min_depth,
                   float max_depth) override;
  void SetScissor(i32 x, i32 y, u32 width, u32 height) override;
  void SetBlendConstants(const float rgba[4]) override;
  void Draw(u32 vertex_count,
            u32 instance_count,
            u32 first_vertex,
            u32 first_instance) override;
  void DrawIndexed(u32 index_count,
                   u32 instance_count,
                   u32 first_index,
                   i32 vertex_offset,
                   u32 first_instance) override;
  void DrawMeshTasks(u32 x, u32 y, u32 z) override;
  void DrawMeshTasksIndirect(rhi::Buffer* args, u64 offset) override;
  void Dispatch(u32 x, u32 y, u32 z) override;
  void DispatchBase(u32 bx, u32 by, u32 bz, u32 x, u32 y, u32 z) override;
  void DispatchIndirect(rhi::Buffer* args, u64 offset) override;
  void BeginConditional(rhi::Buffer* predicate,
                        u64 offset,
                        bool inverted) override;
  void EndConditional() override;
  void DrawIndexedIndirect(rhi::Buffer* args, u64 offset) override;
  void DrawIndirect(rhi::Buffer* args, u64 offset) override;
  void ClearAttachment(u32 attachment,
                       const rhi::ClearColor& color,
                       float depth,
                       u8 stencil,
                       u8 aspect,
                       i32 x,
                       i32 y,
                       u32 width,
                       u32 height) override;
  void CopyBuffer(rhi::Buffer* dst,
                  u64 dst_offset,
                  rhi::Buffer* src,
                  u64 src_offset,
                  u64 bytes) override;
  void CopyBufferToTexture(rhi::Texture* dst,
                           rhi::Buffer* src,
                           const rhi::BufferTextureCopy* regions,
                           u32 count) override;
  void CopyTextureToBuffer(rhi::Buffer* dst,
                           rhi::Texture* src,
                           const rhi::BufferTextureCopy* regions,
                           u32 count) override;
  void CopyTexture(rhi::Texture* dst,
                   const rhi::TextureRegion& dst_region,
                   rhi::Texture* src,
                   const rhi::TextureRegion& src_region) override;
  void BlitTexture(rhi::Texture* dst,
                   const rhi::TextureRegion& dst_region,
                   rhi::Texture* src,
                   const rhi::TextureRegion& src_region,
                   rhi::Filter filter) override;
  void ClearTexture(rhi::Texture* texture,
                    rhi::TextureState state,
                    const rhi::TextureRange& range,
                    const rhi::ClearColor& color) override;
  void ClearDepthStencil(rhi::Texture* texture,
                         rhi::TextureState state,
                         const rhi::TextureRange& range,
                         float depth,
                         u8 stencil) override;
  void FillBuffer(rhi::Buffer* buffer,
                  u64 offset,
                  u64 bytes,
                  u32 value) override;
  void UpdateBuffer(rhi::Buffer* buffer,
                    u64 offset,
                    u64 bytes,
                    const void* data) override;
  void Barrier(u32 src_access,
               u32 dst_access,
               const rhi::TextureBarrier* textures,
               u32 num_textures) override;
  void ResetTimestamps(rhi::TimestampPool* pool, u32 first, u32 count) override;
  void WriteTimestamp(rhi::TimestampPool* pool, u32 index, bool start) override;
  void PushLabel(const char* label) override;
  void PopLabel() override;
  void InsertLabel(const char* label) override;
  void Checkpoint(u64 marker) override;
  u64 Serial() const override { return serial_; }
  u64 serial_ = 0;

 private:
  VulkanDevice& device_;
  VulkanPipeline* pipeline_ = nullptr;
  bool dispatch_based_ = false;
  base::Vector<VkDescriptorPool> transient_pools_;
  u32 transient_pool_ = 0;
};

class VulkanDevice final : public rhi::Device {
 public:
  ~VulkanDevice() override;
  bool Init(const VulkanOptions& options);

  const rhi::Caps& caps() const override { return caps_; }
  rhi::Buffer* CreateBuffer(const rhi::BufferDesc& desc) override;
  rhi::Texture* CreateTexture(const rhi::TextureDesc& desc) override;
  rhi::TextureView* CreateView(rhi::Texture* texture,
                               const rhi::TextureViewDesc& desc) override;
  rhi::Sampler* CreateSampler(const rhi::SamplerDesc& desc) override;
  rhi::BindGroupLayout* CreateBindGroupLayout(
      const rhi::BindGroupLayoutDesc& desc) override;
  rhi::BindGroup* CreateBindGroup(const rhi::BindGroupDesc& desc) override;
  void UpdateBindGroup(rhi::BindGroup* group,
                       const rhi::BindingWrite* writes,
                       u32 count) override;
  rhi::PipelineLayout* CreatePipelineLayout(
      const rhi::PipelineLayoutDesc& desc) override;
  rhi::Pipeline* CreateGraphicsPipeline(
      const rhi::GraphicsPipelineDesc& desc) override;
  rhi::Pipeline* CreateComputePipeline(
      const rhi::ComputePipelineDesc& desc) override;
  rhi::TimestampPool* CreateTimestampPool(u32 count) override;
  rhi::CommandList* CreateCommandList() override;
  void Destroy(rhi::Object* object) override;
  void SetName(rhi::Object* object, const char* name) override;
  bool SupportsFormat(rhi::Format format, u32 usage) const override;
  bool CommitSparse(rhi::Buffer* buffer, u64 offset, u64 bytes) override;
  u64 DecommitSparse(rhi::Buffer* buffer, u64 offset, u64 bytes) override;
  void PlacedAddressLost(rhi::Buffer* buffer) override;
  bool SparseBacking(rhi::Buffer* buffer,
                     u64 offset,
                     u32* block,
                     u32* pages) override;
  int ExportFd(rhi::Texture* texture, u64* bytes) override;
  bool AllocateExported(VkImage image, Allocation& out);
  bool CopyAfter(rhi::Buffer* src,
                 u64 src_offset,
                 rhi::Buffer* dst,
                 u64 dst_offset,
                 u64 bytes,
                 u64 after) override;
  bool SupportsBlit(rhi::Format src, rhi::Format dst) const override;
  void QueryMemoryBudget(u64* used, u64* budget) const override;
  bool VramFits(u64 bytes) const;
  bool IsVram(u32 memory_type) const;
  // Moves `charge` to `bytes`, counted against the pool-less "other" pool.
  void ChargeTo(rhi::MemoryCharge& charge, bool vram, u64 bytes);
  // The driver reserves VRAM for the largest per-invocation private array any
  // pipeline has (NVIDIA local memory: bytes x every resident thread), outside
  // the memory budget it reports. Counts that reservation as ours.
  void NoteLocalMemory(const rhi::ShaderCode& code);
  // Transient descriptor pools shared by every command list.
  VkDescriptorPool TakeDescriptorPool();
  void ReturnDescriptorPools(base::Vector<VkDescriptorPool>& pools);
  // Logs the pipeline's statistics and charges its local memory (register
  // spills included) as the driver reports it.
  void ReadPipelineStats(VkPipeline pipeline, u64 code_hash, u64 code_words);
  // The driver reserves the largest local memory of any pipeline for every
  // resident thread.
  void ChargeLocalMemory(u64 bytes, const char* what);
  void ReserveLocalMemory(u64 bytes);
  VkDescriptorSetLayout reserve_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout reserve_layout_ = VK_NULL_HANDLE;
  VkPipeline reserve_pipeline_ = VK_NULL_HANDLE;
  void TraceUntrackedVram(const char* what, u64 detail);
  // Logs what one call grew this process's VRAM by, with DELTA_GPU_VRAM_TRACE.
  void TraceVramGrowth(const char* what, u64 before, u64 id);
  void (*describe_checkpoint_)(u64 marker) = nullptr;
  bool vram_trace_ = false;
  u64 untracked_seen_ = 0;
  // Whether memory of `memory_type` counts as VRAM, given the limits refused
  // VRAM for it.
  bool CountsAsVram(u32 memory_type, bool refused) const;
  u64 Submit(rhi::CommandList* const* lists, u32 count) override;
  bool IsComplete(u64 submission) override;
  bool Wait(u64 submission, u64 timeout_ns) override;
  void WaitIdle() override;
  void ReleaseSessionObjects() override;
  u64 LastSubmission() const override { return submitted_; }
  bool ReadTimestamps(rhi::TimestampPool* pool,
                      u32 first,
                      u32 count,
                      u64* out) override;
  void Maintain() override;
  void ReportDeviceLoss() override;
  void* CaptureHandle() const override {
    return *reinterpret_cast<void**>(native.instance);
  }

  void FillWrite(VkDescriptorType type,
                 const rhi::BindingWrite& in,
                 VkWriteDescriptorSet& write,
                 VkDescriptorImageInfo& image,
                 VkDescriptorBufferInfo& buffer) const;
  u32 FindMemoryType(u32 bits, VkMemoryPropertyFlags want) const;
  u32 FindRebarMemoryType(u32 bits) const;
  u32 FindSystemMemoryType(u32 bits, VkMemoryPropertyFlags want) const;
  void NoteVramExhausted(const char* name, u64 bytes) const;
  VkPipelineStageFlags ShaderStages() const { return shader_stages_; }
  bool full_barriers_ = false;
  // Checkpoints only where command lists begin and end.
  bool checkpoint_lists_ = false;
  base::Atomic<u64> list_serial_{0};

  NativeDevice native;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  PFN_vkCmdBeginRenderingKHR cmd_begin_rendering = nullptr;
  PFN_vkCmdEndRenderingKHR cmd_end_rendering = nullptr;
  PFN_vkCmdPushDescriptorSetKHR cmd_push_descriptor_set = nullptr;
  PFN_vkGetMemoryFdKHR get_memory_fd = nullptr;
  PFN_vkGetPipelineExecutablePropertiesKHR get_executable_properties = nullptr;
  PFN_vkGetPipelineExecutableStatisticsKHR get_executable_statistics = nullptr;
  PFN_vkCmdBeginConditionalRenderingEXT cmd_begin_conditional = nullptr;
  PFN_vkCmdEndConditionalRenderingEXT cmd_end_conditional = nullptr;
  PFN_vkCmdDrawMeshTasksEXT cmd_draw_mesh_tasks = nullptr;
  PFN_vkCmdDrawMeshTasksIndirectEXT cmd_draw_mesh_tasks_indirect = nullptr;
  PFN_vkCmdSetCheckpointNV cmd_set_checkpoint = nullptr;
  PFN_vkSetDebugUtilsObjectNameEXT set_object_name = nullptr;
  PFN_vkCmdBeginDebugUtilsLabelEXT cmd_begin_label = nullptr;
  PFN_vkCmdEndDebugUtilsLabelEXT cmd_end_label = nullptr;
  PFN_vkCmdInsertDebugUtilsLabelEXT cmd_insert_label = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties{};
  base::Mutex queue_mutex;

 private:
  VkDescriptorPool GrowSetPool();
  void SavePipelineCache(bool force);
  void SaveAfterSlowBuild(u64 started);
  void WritePipelineCache(bool force);
  void PinSubgroupSize(
      VkPipelineShaderStageCreateInfo& stage,
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo& required) const;

  rhi::Caps caps_;
  base::String device_name_;
  base::String pipeline_cache_path_;
  VkPipelineStageFlags shader_stages_ = 0;
  VkShaderStageFlags pinned_subgroup_stages_ = 0;
  VkSemaphore timeline_ = VK_NULL_HANDLE;
  VkSemaphore sparse_timeline_ = VK_NULL_HANDLE;
  u64 sparse_value_ = 0;
  u64 sparse_waited_ = 0;
  // Sparse blocks to free once the unbind that emptied them has run.
  base::Vector<base::Pair<VkDeviceMemory, u64>> sparse_frees_;
  void FreeRetiredSparse(bool all = false);
  bool BindSparse(VulkanBuffer* b,
                  const base::Vector<VkSparseMemoryBind>& binds,
                  bool after_submitted);
  VkQueue side_queue_ = VK_NULL_HANDLE;
  VkCommandPool side_pool_ = VK_NULL_HANDLE;
  VkCommandBuffer side_cmd_ = VK_NULL_HANDLE;
  VkFence side_fence_ = VK_NULL_HANDLE;
  // Held across the fence wait in CopyAfter.
  base::Mutex side_mutex_;
  base::Atomic<u64> rebar_used_{0};
  bool memory_budget_ = false;
  // Threads the GPU keeps resident at once; 0 when unknown.
  u64 resident_threads_ = 0;
  base::Mutex local_mutex_;
  // Reset transient descriptor pools any command list may take. Each filled
  // pool holds ~1.6 MB of VRAM the budget does not see; kept per list, the
  // total was the sum of every list's peak.
  base::Mutex descriptor_pool_mutex_;
  base::Vector<VkDescriptorPool> free_descriptor_pools_;
  u64 local_bytes_ = 0;
  rhi::MemoryCharge local_charge_;
  // VK_EXT_map_memory_placed, with VK_MEMORY_UNMAP_RESERVE_BIT_EXT.
  bool map_placed_ = false;
  bool unmap_reserve_ = false;
  bool PlaceMemory(VulkanBuffer* b, void* address, u64 bytes);
  void UnplaceMemory(PlacedMemory* placed);
  PlacedMemory* AcquirePlaced(u8* at, u64 bytes);
  void ReleasePlaced(PlacedMemory* placed);
  // Placed memory by address, for host pointers that fall inside it.
  base::Mutex placed_mutex_;
  base::Map<u64, PlacedMemory*> placed_;
  // The driver's budget as of fits_ns_, for VramFits; refreshed every 1 ms.
  mutable base::Mutex fits_mutex_;
  mutable u64 fits_ns_ = 0, fits_used_ = 0, fits_budget_ = 0, fits_held_ = 0;
  u64 submitted_ = 0;
  ImageAllocator images_;
  base::Mutex set_pool_mutex_;
  base::Vector<VkDescriptorPool> set_pools_;
  base::Atomic<u64> last_pipeline_build_ns_{0};
  u64 last_cache_write_ns_ = 0;
  size_t last_cache_size_ = 0;
  base::Atomic<bool> cache_saving_{false};
  base::Atomic<bool> save_requested_{false};
  bool fault_reported_ = false;
  VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
  float max_lod_bias_ = 0.0f;
  float max_anisotropy_ = 1.0f;
};

inline VulkanDevice& Impl(rhi::Device* device) {
  return *static_cast<VulkanDevice*>(device);
}

VkShaderStageFlags ToVkStages(u32 stages);
VkDescriptorType ToVkDescriptorType(rhi::BindingType type);
VkImageAspectFlags ToVkAspect(u8 aspect);

}  // namespace gpu::vk::rhi_impl
