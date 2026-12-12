/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include <cstdio>
#include <cstring>
#include "hash/fnv.h"
#include "host_memory/host_memory.h"
#include "guest/session.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdlib>
#include "base/logging.h"

#include "base/algorithm.h"
#include "base/containers/hash_map.h"
#include "base/containers/pair.h"
#include "base/containers/vector.h"
#include "base/math/value_bounds.h"
#include "base/memory/move.h"
#include "base/memory/unique_pointer.h"
#include "base/strings/format.h"
#include "base/strings/xstring.h"
#include "base/threading/lock_guard.h"
#include "base/threading/mutex.h"
#include "base/threading/thread.h"
#include "gpu/gpu_check.h"
#include "gpu/gpu_perf.h"
#include "gpu/vulkan/vk_rhi_internal.h"
#include "gpu/rhi/write_journal.h"
#include "profile/profile.h"
#include "ui/shader_activity.h"

namespace {
// NVML counts what the VRAM budget extension does not (the driver's
// reservation for shader private arrays, its own allocations), and it is what
// nvidia-smi and the watchdogs see: the budget compares against the larger.
struct NvmlProcess {
  unsigned pid;
  unsigned long long used;
  unsigned gpu_instance, compute_instance;
};
using NvmlProcesses = int (*)(void*, unsigned*, NvmlProcess*);
struct NvmlMemory {
  unsigned long long total, free, used;
};
using NvmlMemoryInfo = int (*)(void*, NvmlMemory*);
struct Nvml {
  void* device = nullptr;
  NvmlProcesses compute = nullptr, graphics = nullptr;
  NvmlMemoryInfo memory_info = nullptr;
  base::Mutex mutex;
  u64 used = 0, device_used = 0, at_ns = 0;
};
Nvml g_nvml;

void OpenNvml(const u8 (&uuid)[VK_UUID_SIZE]) {
  void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  // NixOS keeps the driver's libraries off the default search path.
  if (!lib)
    lib = dlopen("/run/opengl-driver/lib/libnvidia-ml.so.1",
                 RTLD_NOW | RTLD_LOCAL);
  if (!lib)
    return;
  using Init = int (*)();
  using ByUuid = int (*)(const char*, void**);
  const auto init = reinterpret_cast<Init>(dlsym(lib, "nvmlInit_v2"));
  const auto by_uuid =
      reinterpret_cast<ByUuid>(dlsym(lib, "nvmlDeviceGetHandleByUUID"));
  g_nvml.compute = reinterpret_cast<NvmlProcesses>(
      dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
  g_nvml.graphics = reinterpret_cast<NvmlProcesses>(
      dlsym(lib, "nvmlDeviceGetGraphicsRunningProcesses_v3"));
  g_nvml.memory_info =
      reinterpret_cast<NvmlMemoryInfo>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
  char name[64];
  std::snprintf(name, sizeof(name),
                "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
                "%02x%02x%02x%02x%02x%02x",
                uuid[0], uuid[1], uuid[2], uuid[3], uuid[4], uuid[5], uuid[6],
                uuid[7], uuid[8], uuid[9], uuid[10], uuid[11], uuid[12],
                uuid[13], uuid[14], uuid[15]);
  if (!init || !by_uuid || !g_nvml.compute || !g_nvml.graphics || init() ||
      by_uuid(name, &g_nvml.device)) {
    g_nvml.device = nullptr;
    return;
  }
  BASE_LOGI("gpumem", "VRAM budget also counts this process as NVML sees it");
}

// This process's VRAM per NVML, refreshed at most every 250 ms; 0 without it.
u64 NvmlProcessUsage(bool fresh = false) {
  if (!g_nvml.device)
    return 0;
  base::LockGuard<base::Mutex> lock(g_nvml.mutex);
  const u64 now = gpu::NowNs();
  if (!fresh && g_nvml.at_ns && now - g_nvml.at_ns < 250'000'000)
    return g_nvml.used;
  g_nvml.at_ns = now;
  const unsigned pid = static_cast<unsigned>(::getpid());
  u64 used = 0;
  for (NvmlProcesses list : {g_nvml.compute, g_nvml.graphics}) {
    NvmlProcess procs[64];
    unsigned n = 64;
    if (list(g_nvml.device, &n, procs))
      continue;
    for (unsigned i = 0; i < n && i < 64; i++)
      if (procs[i].pid == pid && procs[i].used != ~0ull)
        used = base::Max<u64>(used, procs[i].used);
  }
  g_nvml.used = used;
  NvmlMemory memory;
  if (g_nvml.memory_info && !g_nvml.memory_info(g_nvml.device, &memory))
    g_nvml.device_used = memory.used;
  return used;
}

// VRAM every process on the GPU holds, as of the last NvmlProcessUsage; 0
// without NVML.
u64 NvmlDeviceUsage() {
  base::LockGuard<base::Mutex> lock(g_nvml.mutex);
  return g_nvml.device_used;
}
}  // namespace

namespace gpu::vk {

using namespace rhi_impl;

namespace rhi_impl {

namespace {

constexpr VkDeviceSize kImageBlockSize = 256ull * 1024 * 1024;
constexpr u32 kSetsPerPool = 1024;

VKAPI_ATTR VkBool32 VKAPI_CALL
MessageCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                VkDebugUtilsMessageTypeFlagsEXT,
                const VkDebugUtilsMessengerCallbackDataEXT* data,
                void* user) {
  using Sink = void (*)(const char*, const char*, const char*, const char*);
  const char* level =
      severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT     ? "error"
      : severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT ? "warning"
                                                                   : "info";
  base::String labels;
  for (u32 i = 0; i < data->cmdBufLabelCount; i++) {
    if (!labels.empty())
      labels += " > ";
    labels += data->pCmdBufLabels[i].pLabelName;
  }
  reinterpret_cast<Sink>(user)(
      level, data->pMessageIdName ? data->pMessageIdName : "?", labels.c_str(),
      data->pMessage ? data->pMessage : "");
  return VK_FALSE;
}

bool HasExtension(const base::Vector<VkExtensionProperties>& exts,
                  const char* name) {
  for (const auto& e : exts)
    if (!std::strcmp(e.extensionName, name))
      return true;
  return false;
}

base::Vector<u8> ReadFile(const base::String& path) {
  base::Vector<u8> out;
  if (path.empty())
    return out;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f)
    return out;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (n > 0) {
    out.resize(static_cast<size_t>(n));
    if (std::fread(out.data(), 1, out.size(), f) != out.size())
      out.clear();
  }
  std::fclose(f);
  return out;
}

VkFilter ToVkFilter(rhi::Filter f) {
  return f == rhi::Filter::kLinear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
}

VkSamplerAddressMode ToVkAddress(rhi::AddressMode m) {
  switch (m) {
    case rhi::AddressMode::kRepeat:
      return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case rhi::AddressMode::kMirroredRepeat:
      return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case rhi::AddressMode::kClampToEdge:
      return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case rhi::AddressMode::kClampToBorder:
      return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    case rhi::AddressMode::kMirrorClampToEdge:
      return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
  }
  return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
}

VkComponentSwizzle ToVkSwizzle(rhi::Swizzle s) {
  switch (s) {
    case rhi::Swizzle::kIdentity:
      return VK_COMPONENT_SWIZZLE_IDENTITY;
    case rhi::Swizzle::kZero:
      return VK_COMPONENT_SWIZZLE_ZERO;
    case rhi::Swizzle::kOne:
      return VK_COMPONENT_SWIZZLE_ONE;
    case rhi::Swizzle::kR:
      return VK_COMPONENT_SWIZZLE_R;
    case rhi::Swizzle::kG:
      return VK_COMPONENT_SWIZZLE_G;
    case rhi::Swizzle::kB:
      return VK_COMPONENT_SWIZZLE_B;
    case rhi::Swizzle::kA:
      return VK_COMPONENT_SWIZZLE_A;
  }
  return VK_COMPONENT_SWIZZLE_IDENTITY;
}

VkImageViewType ToVkViewType(rhi::ViewDim dim) {
  switch (dim) {
    case rhi::ViewDim::k1D:
      return VK_IMAGE_VIEW_TYPE_1D;
    case rhi::ViewDim::k1DArray:
      return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case rhi::ViewDim::k2D:
      return VK_IMAGE_VIEW_TYPE_2D;
    case rhi::ViewDim::k2DArray:
      return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case rhi::ViewDim::kCube:
      return VK_IMAGE_VIEW_TYPE_CUBE;
    case rhi::ViewDim::kCubeArray:
      return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case rhi::ViewDim::k3D:
      return VK_IMAGE_VIEW_TYPE_3D;
  }
  return VK_IMAGE_VIEW_TYPE_2D;
}

VkCompareOp ToVkCompare(rhi::CompareOp op) {
  return static_cast<VkCompareOp>(op);
}

VkBlendFactor ToVkBlendFactor(rhi::BlendFactor f) {
  switch (f) {
    case rhi::BlendFactor::kZero:
      return VK_BLEND_FACTOR_ZERO;
    case rhi::BlendFactor::kOne:
      return VK_BLEND_FACTOR_ONE;
    case rhi::BlendFactor::kSrcColor:
      return VK_BLEND_FACTOR_SRC_COLOR;
    case rhi::BlendFactor::kOneMinusSrcColor:
      return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case rhi::BlendFactor::kDstColor:
      return VK_BLEND_FACTOR_DST_COLOR;
    case rhi::BlendFactor::kOneMinusDstColor:
      return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case rhi::BlendFactor::kSrcAlpha:
      return VK_BLEND_FACTOR_SRC_ALPHA;
    case rhi::BlendFactor::kOneMinusSrcAlpha:
      return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case rhi::BlendFactor::kDstAlpha:
      return VK_BLEND_FACTOR_DST_ALPHA;
    case rhi::BlendFactor::kOneMinusDstAlpha:
      return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case rhi::BlendFactor::kConstantColor:
      return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case rhi::BlendFactor::kOneMinusConstantColor:
      return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case rhi::BlendFactor::kConstantAlpha:
      return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case rhi::BlendFactor::kOneMinusConstantAlpha:
      return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    case rhi::BlendFactor::kSrcAlphaSaturate:
      return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case rhi::BlendFactor::kSrc1Color:
      return VK_BLEND_FACTOR_SRC1_COLOR;
    case rhi::BlendFactor::kOneMinusSrc1Color:
      return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case rhi::BlendFactor::kSrc1Alpha:
      return VK_BLEND_FACTOR_SRC1_ALPHA;
    case rhi::BlendFactor::kOneMinusSrc1Alpha:
      return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
  }
  return VK_BLEND_FACTOR_ONE;
}

VkBlendOp ToVkBlendOp(rhi::BlendOp op) {
  switch (op) {
    case rhi::BlendOp::kAdd:
      return VK_BLEND_OP_ADD;
    case rhi::BlendOp::kSubtract:
      return VK_BLEND_OP_SUBTRACT;
    case rhi::BlendOp::kReverseSubtract:
      return VK_BLEND_OP_REVERSE_SUBTRACT;
    case rhi::BlendOp::kMin:
      return VK_BLEND_OP_MIN;
    case rhi::BlendOp::kMax:
      return VK_BLEND_OP_MAX;
  }
  return VK_BLEND_OP_ADD;
}

VkStencilOp ToVkStencilOp(rhi::StencilOp op) {
  return static_cast<VkStencilOp>(op);
}

VkStencilOpState ToVkStencil(const rhi::StencilFace& f) {
  VkStencilOpState s{};
  s.failOp = ToVkStencilOp(f.fail);
  s.passOp = ToVkStencilOp(f.pass);
  s.depthFailOp = ToVkStencilOp(f.depth_fail);
  s.compareOp = ToVkCompare(f.compare);
  s.compareMask = f.compare_mask;
  s.writeMask = f.write_mask;
  s.reference = f.reference;
  return s;
}

VkPrimitiveTopology ToVkTopology(rhi::Topology t) {
  switch (t) {
    case rhi::Topology::kPointList:
      return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case rhi::Topology::kLineList:
      return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case rhi::Topology::kLineStrip:
      return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case rhi::Topology::kTriangleList:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case rhi::Topology::kTriangleStrip:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    case rhi::Topology::kTriangleFan:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case rhi::Topology::kLineListAdjacency:
      return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
    case rhi::Topology::kTriangleListAdjacency:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
  }
  return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

// DELTA_GPU_PIPE_TRACE=<dir>: every shader module is written there as
// <fnv64>.spv and every pipeline build is bracketed by BEGIN/END lines in
// <dir>/pipes.log (plain write(2), so a crash inside the driver's compiler
// leaves the culprit as the last BEGIN without its END).
const char* PipeTraceDir() {
  static const char* kDir = [] {
    const char* d = std::getenv("DELTA_GPU_PIPE_TRACE");
    return d && *d ? d : nullptr;
  }();
  return kDir;
}
thread_local base::String t_pipe_modules;

void PipeTraceLine(const base::String& line) {
  static const int kFd = [] {
    const base::String path = base::String(PipeTraceDir()) + "/pipes.log";
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
  }();
  if (kFd >= 0)
    (void)!::write(kFd, line.data(), line.size());
}

void PipeTraceModule(const rhi::ShaderCode& code) {
  u64 h = 1469598103934665603ull;
  for (u32 i = 0; i < code.count; i++)
    h = hash::Fnv1a64Mix(h, code.words[i]);
  char name[32];
  std::snprintf(name, sizeof(name), "%016llx", (unsigned long long)h);
  const base::String path = base::String(PipeTraceDir()) + "/" + name + ".spv";
  if (::access(path.c_str(), F_OK) != 0)
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
      std::fwrite(code.words, 4, code.count, f);
      std::fclose(f);
    }
  t_pipe_modules += ' ';
  t_pipe_modules += name;
}

struct PipeTraceScope {
  PipeTraceScope(const char* kind) {
    if (!PipeTraceDir())
      return;
    char head[64];
    std::snprintf(head, sizeof(head), "BEGIN %ld %s", (long)::gettid(), kind);
    PipeTraceLine(base::String(head) + t_pipe_modules + "\n");
  }
  ~PipeTraceScope() {
    if (!PipeTraceDir())
      return;
    char tail[48];
    std::snprintf(tail, sizeof(tail), "END %ld\n", (long)::gettid());
    PipeTraceLine(tail);
    t_pipe_modules.clear();
  }
};

// Bytes per invocation of the module's Private and Function arrays: the
// driver keeps dynamically indexed arrays in local memory. `largest` gets the
// debug name of the biggest one.
u64 PrivateArrayBytes(const rhi::ShaderCode& code, const char** largest) {
  enum : u32 {
    kName = 5, kConstantComposite = 44, kConstantNull = 46, kTypeBool = 20, kTypeInt = 21, kTypeFloat = 22, kTypeVector = 23,
    kTypeMatrix = 24, kTypeArray = 28, kTypeStruct = 30, kTypePointer = 32,
    kConstant = 43, kSpecConstant = 50, kVariable = 59,
  };
  constexpr u32 kPrivate = 6, kFunction = 7;
  base::HashMap<u32, u64> size, constant;
  base::HashMap<u32, bool> has_array;
  base::HashMap<u32, base::Pair<u32, u32>> pointer;
  base::HashMap<u32, const char*> names;
  base::HashMap<u32, u32> kinds;
  u64 total = 0, biggest = 0;
  *largest = "";
  for (u32 at = 5; at < code.count;) {
    const u32* w = code.words + at;
    const u32 n = w[0] >> 16, op = w[0] & 0xffff;
    if (!n || at + n > code.count)
      break;
    switch (op) {
      case kName:
        if (n > 2)
          names[w[1]] = reinterpret_cast<const char*>(w + 2);
        break;
      case kTypeBool:
        size[w[1]] = 4;
        break;
      case kTypeInt:
      case kTypeFloat:
        size[w[1]] = w[2] / 8;
        break;
      case kTypeVector:
      case kTypeMatrix:
        size[w[1]] = size[w[2]] * w[3];
        has_array[w[1]] = has_array[w[2]];
        break;
      case kTypeArray:
        size[w[1]] = size[w[2]] * constant[w[3]];
        has_array[w[1]] = true;
        break;
      case kTypeStruct: {
        u64 bytes = 0;
        bool arrays = false;
        for (u32 k = 2; k < n; k++) {
          bytes += size[w[k]];
          arrays |= has_array[w[k]];
        }
        size[w[1]] = bytes;
        has_array[w[1]] = arrays;
        break;
      }
      case kTypePointer:
        pointer[w[1]] = {w[2], w[3]};
        break;
      case kConstant:
      case kSpecConstant:
        if (n >= 4)
          constant[w[2]] = w[3];
        break;
      case kConstantComposite:
      case kConstantNull:
        kinds[w[2]] = op;
        break;
      case kVariable: {
        const auto p = pointer.find(w[1]);
        if (p != pointer.end() &&
            (p->second.first == kPrivate || p->second.first == kFunction) &&
            has_array[p->second.second]) {
          const u64 bytes = size[p->second.second];
          total += bytes;
          if (bytes > biggest) {
            biggest = bytes;
            const auto name = names.find(w[2]);
            const auto init = n > 4 ? kinds.find(w[4]) : kinds.end();
            *largest = name != names.end() ? name->second
                       : init == kinds.end() ? "uninitialised"
                       : init->second == kConstantNull ? "zero-initialised"
                                                       : "constant table";
          }
        }
        break;
      }
      default:
        break;
    }
    at += n;
  }
  return total;
}

VkShaderModule MakeModule(VkDevice device, const rhi::ShaderCode& code) {
  if (PipeTraceDir())
    PipeTraceModule(code);
  VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  ci.codeSize = code.count * 4;
  ci.pCode = code.words;
  VkShaderModule m = VK_NULL_HANDLE;
  vkCreateShaderModule(device, &ci, nullptr, &m);
  return m;
}

}  // namespace

VkShaderStageFlags ToVkStages(u32 stages) {
  VkShaderStageFlags out = 0;
  if (stages & rhi::kStageVertex)
    out |= VK_SHADER_STAGE_VERTEX_BIT;
  if (stages & rhi::kStageGeometry)
    out |= VK_SHADER_STAGE_GEOMETRY_BIT;
  if (stages & rhi::kStageFragment)
    out |= VK_SHADER_STAGE_FRAGMENT_BIT;
  if (stages & rhi::kStageCompute)
    out |= VK_SHADER_STAGE_COMPUTE_BIT;
  if (stages & rhi::kStageMesh)
    out |= VK_SHADER_STAGE_MESH_BIT_EXT;
  return out;
}

VkDescriptorType ToVkDescriptorType(rhi::BindingType type) {
  switch (type) {
    case rhi::BindingType::kSampledTexture:
      return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    case rhi::BindingType::kStorageTexture:
      return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    case rhi::BindingType::kUniformBuffer:
      return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case rhi::BindingType::kStorageBuffer:
      return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case rhi::BindingType::kUniformBufferDynamic:
      return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    case rhi::BindingType::kStorageBufferDynamic:
      return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    case rhi::BindingType::kTexture:
      return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    case rhi::BindingType::kSampler:
      return VK_DESCRIPTOR_TYPE_SAMPLER;
  }
  return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
}

VkImageAspectFlags ToVkAspect(u8 aspect) {
  VkImageAspectFlags out = 0;
  if (aspect & rhi::kAspectColor)
    out |= VK_IMAGE_ASPECT_COLOR_BIT;
  if (aspect & rhi::kAspectDepth)
    out |= VK_IMAGE_ASPECT_DEPTH_BIT;
  if (aspect & rhi::kAspectStencil)
    out |= VK_IMAGE_ASPECT_STENCIL_BIT;
  return out;
}

bool ImageAllocator::Allocate(VulkanDevice& device,
                              VkImage image,
                              Allocation& out) {
  VkDevice dev = device.native.device;
  VkMemoryDedicatedRequirements dedicated{
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
  VkMemoryRequirements2 req{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
  req.pNext = &dedicated;
  VkImageMemoryRequirementsInfo2 info{
      VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
  info.image = image;
  vkGetImageMemoryRequirements2(dev, &info, &req);
  const VkMemoryRequirements& mr = req.memoryRequirements;
  GPU_BUGCHECK(mr.memoryTypeBits != 0, "image reports no memory types");
  u32 type = UINT32_MAX;
  const bool refused = !device.VramFits(mr.size);
  if (!refused)
    type = device.FindMemoryType(mr.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  else
    // VRAM nearly spent: system memory keeps the driver's own room.
    type = device.FindSystemMemoryType(mr.memoryTypeBits, 0);
  if (type == UINT32_MAX)
    type = device.FindMemoryType(mr.memoryTypeBits, 0);
  const bool dedicated_only = dedicated.requiresDedicatedAllocation;
  if (AllocateIn(device, image, mr, dedicated_only, type, out)) {
    out.refused = refused;
    return true;
  }
  if (!device.IsVram(type))
    return false;
  // Some drivers (NVIDIA on Linux) fail the allocation instead of paging VRAM
  // out, so the image goes to system memory.
  const u32 system = device.FindSystemMemoryType(mr.memoryTypeBits, 0);
  if (system == UINT32_MAX)
    return false;
  device.NoteVramExhausted("image", mr.size);
  return AllocateIn(device, image, mr, dedicated_only, system, out);
}

bool ImageAllocator::AllocateIn(VulkanDevice& device,
                                VkImage image,
                                const VkMemoryRequirements& mr,
                                bool dedicated,
                                u32 type,
                                Allocation& out) {
  VkDevice dev = device.native.device;
  if (!dedicated && mr.size <= kImageBlockSize / 2) {
    base::LockGuard<base::Mutex> lock(mutex_);
    auto try_block = [&](Block& block) {
      u64 offset = 0;
      if (block.type != type ||
          !block.spans.Allocate(mr.size, mr.alignment, offset))
        return false;
      if (vkBindImageMemory(dev, image, block.memory, offset) != VK_SUCCESS) {
        block.spans.Free(offset, mr.size);
        return false;
      }
      ChargeSlack(device, block);
      out = {block.memory, offset, mr.size, type, false};
      return true;
    };
    for (auto& block : blocks_)
      if (try_block(block))
        return true;
    // A new block takes its whole size from the budget; when that does not
    // fit, the image gets memory of its own size instead.
    Block block;
    block.type = type;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = kImageBlockSize;
    ai.memoryTypeIndex = type;
    if ((!device.IsVram(type) || device.VramFits(kImageBlockSize)) &&
        vkAllocateMemory(dev, &ai, nullptr, &block.memory) == VK_SUCCESS) {
      block.debug_backing.Set(memory_debug::Bucket::kImagePool, 0,
                              kImageBlockSize);
      block.spans.Reset(kImageBlockSize);
      blocks_.push_back(base::move(block));
      ChargeSlack(device, blocks_.back());
      if (try_block(blocks_.back()))
        return true;
    }
  }

  VkMemoryDedicatedAllocateInfo di{
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  di.image = image;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &di;
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = type;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  if (vkAllocateMemory(dev, &ai, nullptr, &memory) != VK_SUCCESS)
    return false;
  if (vkBindImageMemory(dev, image, memory, 0) != VK_SUCCESS) {
    vkFreeMemory(dev, memory, nullptr);
    return false;
  }
  out = {memory, 0, mr.size, type, true};
  out.debug_backing.Set(memory_debug::Bucket::kImagePool, 0, mr.size);
  return true;
}

void ImageAllocator::Free(VulkanDevice& device, Allocation& allocation) {
  if (!allocation.memory)
    return;
  if (allocation.dedicated) {
    vkFreeMemory(device.native.device, allocation.memory, nullptr);
  } else {
    base::LockGuard<base::Mutex> lock(mutex_);
    bool found = false;
    for (size_t i = 0; i < blocks_.size(); i++) {
      Block& block = blocks_[i];
      if (block.memory != allocation.memory)
        continue;
      block.spans.Free(allocation.offset, allocation.size);
      found = true;
      // An empty block goes back to the driver, so trims free real VRAM.
      if (block.spans.FreeBytes() == kImageBlockSize) {
        device.ChargeTo(block.slack, false, 0);
        vkFreeMemory(device.native.device, block.memory, nullptr);
        blocks_.erase(blocks_.begin() + i);
      } else {
        ChargeSlack(device, block);
      }
      break;
    }
    GPU_BUGCHECK(found, "image allocation freed against an unknown block");
  }
  allocation = {};
}

void ImageAllocator::Release(VulkanDevice& device) {
  base::LockGuard lock(mutex_);
  for (auto& block : blocks_) {
    device.ChargeTo(block.slack, false, 0);
    vkFreeMemory(device.native.device, block.memory, nullptr);
  }
  blocks_ = {};
}

void ImageAllocator::ChargeSlack(VulkanDevice& device, Block& block) {
  device.ChargeTo(block.slack, device.IsVram(block.type),
                  block.spans.FreeBytes());
}

void VulkanDevice::ReleaseSessionObjects() {
  vkDeviceWaitIdle(native.device);
  ReleaseObjects();
  images_.Release(*this);
  for (auto pool : set_pools_)
    vkDestroyDescriptorPool(native.device, pool, nullptr);
  set_pools_ = {};
  vkResetCommandPool(native.device, command_pool,
                     VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT);
  if (side_pool_)
    vkResetCommandPool(native.device, side_pool_,
                       VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT);
  SavePipelineCache(true);
  vkDestroyPipelineCache(native.device, native.pipeline_cache, nullptr);
  VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  vkCreatePipelineCache(native.device, &info, nullptr, &native.pipeline_cache);
  last_cache_size_ = 0;
  last_pipeline_build_ns_.store(0);
}

namespace {
// A compute shader with a private array of `N` (specialisation constant 0)
// dwords per invocation, indexed at run time so it stays in local memory:
//   layout(local_size_x = 64) in;
//   layout(constant_id = 0) const uint N = 1024;
//   layout(push_constant) uniform P { uint k; } p;
//   layout(set = 0, binding = 0) buffer B { uint data[]; };
//   uint s[N];
//   for (uint i = 0; i < N; i++) s[(i * p.k + gl_LocalInvocationIndex) % N] = i;
//   data[gl_LocalInvocationIndex] = s[p.k % N];
constexpr u32 kLocalReserveSpirv[] = {
0x07230203, 0x00010300, 0x000d000b, 0x0000003b, 0x00000000, 0x00020011,
0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005,
0x00000004, 0x6e69616d, 0x00000000, 0x00000021, 0x00060010, 0x00000004,
0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00040047, 0x00000010,
0x00000001, 0x00000000, 0x00030047, 0x00000017, 0x00000002, 0x00050048,
0x00000017, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000021,
0x0000000b, 0x0000001d, 0x00040047, 0x0000002a, 0x00000006, 0x00000004,
0x00030047, 0x0000002b, 0x00000002, 0x00050048, 0x0000002b, 0x00000000,
0x00000023, 0x00000000, 0x00040047, 0x0000002d, 0x00000021, 0x00000000,
0x00040047, 0x0000002d, 0x00000022, 0x00000000, 0x00040047, 0x00000039,
0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040020,
0x00000007, 0x00000007, 0x00000006, 0x0004002b, 0x00000006, 0x00000009,
0x00000000, 0x00040032, 0x00000006, 0x00000010, 0x00000400, 0x00020014,
0x00000011, 0x0004001c, 0x00000013, 0x00000006, 0x00000010, 0x00040020,
0x00000014, 0x00000007, 0x00000013, 0x0003001e, 0x00000017, 0x00000006,
0x00040020, 0x00000018, 0x00000009, 0x00000017, 0x0004003b, 0x00000018,
0x00000019, 0x00000009, 0x00040015, 0x0000001a, 0x00000020, 0x00000001,
0x0004002b, 0x0000001a, 0x0000001b, 0x00000000, 0x00040020, 0x0000001c,
0x00000009, 0x00000006, 0x00040020, 0x00000020, 0x00000001, 0x00000006,
0x0004003b, 0x00000020, 0x00000021, 0x00000001, 0x0004002b, 0x0000001a,
0x00000028, 0x00000001, 0x0003001d, 0x0000002a, 0x00000006, 0x0003001e,
0x0000002b, 0x0000002a, 0x00040020, 0x0000002c, 0x0000000c, 0x0000002b,
0x0004003b, 0x0000002c, 0x0000002d, 0x0000000c, 0x00040020, 0x00000034,
0x0000000c, 0x00000006, 0x00040017, 0x00000036, 0x00000006, 0x00000003,
0x0004002b, 0x00000006, 0x00000037, 0x00000040, 0x0004002b, 0x00000006,
0x00000038, 0x00000001, 0x0006002c, 0x00000036, 0x00000039, 0x00000037,
0x00000038, 0x00000038, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000014, 0x00000015,
0x00000007, 0x000200f9, 0x0000000a, 0x000200f8, 0x0000000a, 0x000700f5,
0x00000006, 0x0000003a, 0x00000009, 0x00000005, 0x00000029, 0x0000000b,
0x000500b0, 0x00000011, 0x00000012, 0x0000003a, 0x00000010, 0x000400f6,
0x0000000c, 0x0000000b, 0x00000000, 0x000400fa, 0x00000012, 0x0000000b,
0x0000000c, 0x000200f8, 0x0000000b, 0x00050041, 0x0000001c, 0x0000001d,
0x00000019, 0x0000001b, 0x0004003d, 0x00000006, 0x0000001e, 0x0000001d,
0x00050084, 0x00000006, 0x0000001f, 0x0000003a, 0x0000001e, 0x0004003d,
0x00000006, 0x00000022, 0x00000021, 0x00050080, 0x00000006, 0x00000023,
0x0000001f, 0x00000022, 0x00050089, 0x00000006, 0x00000024, 0x00000023,
0x00000010, 0x00050041, 0x00000007, 0x00000026, 0x00000015, 0x00000024,
0x0003003e, 0x00000026, 0x0000003a, 0x00050080, 0x00000006, 0x00000029,
0x0000003a, 0x00000028, 0x000200f9, 0x0000000a, 0x000200f8, 0x0000000c,
0x0004003d, 0x00000006, 0x0000002e, 0x00000021, 0x00050041, 0x0000001c,
0x0000002f, 0x00000019, 0x0000001b, 0x0004003d, 0x00000006, 0x00000030,
0x0000002f, 0x00050089, 0x00000006, 0x00000031, 0x00000030, 0x00000010,
0x00050041, 0x00000007, 0x00000032, 0x00000015, 0x00000031, 0x0004003d,
0x00000006, 0x00000033, 0x00000032, 0x00060041, 0x00000034, 0x00000035,
0x0000002d, 0x0000001b, 0x0000002e, 0x0003003e, 0x00000035, 0x00000033,
0x000100fd, 0x00010038};
}  // namespace

// The driver backs local memory with a pool sized for the largest need seen
// so far and, when a pipeline needs more, adds a pool rather than replacing
// it: a run of pipelines with growing spills stacks many pools. Taking the
// largest one first makes every later pipeline fit in it.
void VulkanDevice::ReserveLocalMemory(u64 bytes) {
  VkDevice dev = native.device;
  VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo li{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 1;
  li.pBindings = &binding;
  VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &reserve_set_layout_;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &push;
  VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  mi.codeSize = sizeof(kLocalReserveSpirv);
  mi.pCode = kLocalReserveSpirv;
  VkShaderModule module = VK_NULL_HANDLE;
  if (vkCreateDescriptorSetLayout(dev, &li, nullptr, &reserve_set_layout_) ||
      vkCreatePipelineLayout(dev, &pli, nullptr, &reserve_layout_) ||
      vkCreateShaderModule(dev, &mi, nullptr, &module))
    return;
  const u32 dwords = static_cast<u32>(bytes / 4);
  VkSpecializationMapEntry entry{0, 0, 4};
  VkSpecializationInfo spec{1, &entry, 4, &dwords};
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  ci.stage.module = module;
  ci.stage.pName = "main";
  ci.stage.pSpecializationInfo = &spec;
  ci.layout = reserve_layout_;
  const u64 before = NvmlProcessUsage(true);
  if (vkCreateComputePipelines(dev, native.pipeline_cache, 1, &ci, nullptr,
                               &reserve_pipeline_) == VK_SUCCESS) {
    const u64 after = NvmlProcessUsage(true);
    BASE_LOGI("gpuvk",
              "reserved {} bytes of local memory per invocation up front: "
              "process VRAM {} -> {} MiB",
              bytes, before >> 20, after >> 20);
    ChargeLocalMemory(bytes, "reserved");
  }
  vkDestroyShaderModule(dev, module, nullptr);
}

VulkanDevice::~VulkanDevice() {
  if (native.device) {
    vkDeviceWaitIdle(native.device);
    SavePipelineCache(true);
    for (VkDescriptorPool pool : set_pools_)
      vkDestroyDescriptorPool(native.device, pool, nullptr);
    for (VkDescriptorPool pool : free_descriptor_pools_)
      vkDestroyDescriptorPool(native.device, pool, nullptr);
    if (timeline_)
      vkDestroySemaphore(native.device, timeline_, nullptr);
    FreeRetiredSparse(true);
    if (sparse_timeline_)
      vkDestroySemaphore(native.device, sparse_timeline_, nullptr);
    if (command_pool)
      vkDestroyCommandPool(native.device, command_pool, nullptr);
    if (side_fence_)
      vkDestroyFence(native.device, side_fence_, nullptr);
    if (side_pool_)
      vkDestroyCommandPool(native.device, side_pool_, nullptr);
    if (reserve_pipeline_)
      vkDestroyPipeline(native.device, reserve_pipeline_, nullptr);
    if (reserve_layout_)
      vkDestroyPipelineLayout(native.device, reserve_layout_, nullptr);
    if (reserve_set_layout_)
      vkDestroyDescriptorSetLayout(native.device, reserve_set_layout_,
                                   nullptr);
    if (native.pipeline_cache)
      vkDestroyPipelineCache(native.device, native.pipeline_cache, nullptr);
    images_.Release(*this);
    vkDestroyDevice(native.device, nullptr);
  }
  if (messenger_) {
    auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(native.instance,
                              "vkDestroyDebugUtilsMessengerEXT"));
    if (destroy)
      destroy(native.instance, messenger_, nullptr);
  }
  if (native.instance)
    vkDestroyInstance(native.instance, nullptr);
}

u32 VulkanDevice::FindMemoryType(u32 bits, VkMemoryPropertyFlags want) const {
  for (u32 i = 0; i < memory_properties.memoryTypeCount; i++)
    if ((bits & (1u << i)) &&
        (memory_properties.memoryTypes[i].propertyFlags & want) == want)
      return i;
  return UINT32_MAX;
}

// The first type outside VRAM with the wanted properties.
u32 VulkanDevice::FindSystemMemoryType(u32 bits,
                                       VkMemoryPropertyFlags want) const {
  for (u32 i = 0; i < memory_properties.memoryTypeCount; i++) {
    const VkMemoryPropertyFlags flags =
        memory_properties.memoryTypes[i].propertyFlags;
    if ((bits & (1u << i)) && (flags & want) == want &&
        !(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
      return i;
  }
  return UINT32_MAX;
}

void VulkanDevice::NoteVramExhausted(const char* name, u64 bytes) const {
  static base::Atomic<u32> logged{0};
  const u32 n = logged.fetch_add(1);
  if (n < 8 || n % 1024 == 0) {
    u64 used = 0, budget = 0;
    QueryMemoryBudget(&used, &budget);
    BASE_LOGI("gpuvk",
              "{} ({} KiB): VRAM allocation failed with {} of {} MiB in "
              "use; retrying in system memory",
              name, bytes >> 10, used >> 20, budget >> 20);
  }
}

// CPU-writable VRAM, but only through resizable BAR: the type's heap must be
// as large as the biggest device-local heap. Without ReBAR the host-visible
// device-local type sits in a ~256 MiB window the driver shares, too small
// for our rings, so callers fall back to system RAM instead.
u32 VulkanDevice::FindRebarMemoryType(u32 bits) const {
  constexpr VkMemoryPropertyFlags kWant = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  VkDeviceSize vram = 0;
  for (u32 i = 0; i < memory_properties.memoryHeapCount; i++)
    if (memory_properties.memoryHeaps[i].flags &
        VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      vram = base::Max(vram, memory_properties.memoryHeaps[i].size);
  for (u32 i = 0; i < memory_properties.memoryTypeCount; i++) {
    const VkMemoryType& type = memory_properties.memoryTypes[i];
    if ((bits & (1u << i)) && (type.propertyFlags & kWant) == kWant &&
        memory_properties.memoryHeaps[type.heapIndex].size >= vram)
      return i;
  }
  return UINT32_MAX;
}

bool VulkanDevice::Init(const VulkanOptions& options) {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  app.pApplicationName = "prosperity-gpu";
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ic.pApplicationInfo = &app;
  bool debug_utils = false;
  if (options.debug_utils || options.validation_layer) {
    u32 n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    base::Vector<VkExtensionProperties> exts(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, exts.data());
    debug_utils = HasExtension(exts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  }
  const char* instance_exts[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
  if (debug_utils) {
    ic.enabledExtensionCount = 1;
    ic.ppEnabledExtensionNames = instance_exts;
  }
  const char* layer = options.validation_layer;
  VkValidationFeaturesEXT vf{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
  static const VkValidationFeatureEnableEXT kSyncFeature =
      VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
  if (layer) {
    u32 n = 0;
    vkEnumerateInstanceLayerProperties(&n, nullptr);
    base::Vector<VkLayerProperties> layers(n);
    vkEnumerateInstanceLayerProperties(&n, layers.data());
    bool found = false;
    for (const auto& l : layers)
      found |= !std::strcmp(l.layerName, layer);
    if (found) {
      ic.enabledLayerCount = 1;
      ic.ppEnabledLayerNames = &layer;
      if (options.sync_validation) {
        vf.enabledValidationFeatureCount = 1;
        vf.pEnabledValidationFeatures = &kSyncFeature;
        ic.pNext = &vf;
      }
    } else {
      BASE_LOGI("vkval", "{} not available on this loader", layer);
    }
  }
  if (vkCreateInstance(&ic, nullptr, &native.instance) != VK_SUCCESS) {
    BASE_LOGI("gpuvk", "vkCreateInstance failed");
    return false;
  }
  if (debug_utils && options.debug_utils) {
    VkInstance inst = native.instance;
    set_object_name = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
        vkGetInstanceProcAddr(inst, "vkSetDebugUtilsObjectNameEXT"));
    cmd_begin_label = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
        vkGetInstanceProcAddr(inst, "vkCmdBeginDebugUtilsLabelEXT"));
    cmd_end_label = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
        vkGetInstanceProcAddr(inst, "vkCmdEndDebugUtilsLabelEXT"));
    cmd_insert_label = reinterpret_cast<PFN_vkCmdInsertDebugUtilsLabelEXT>(
        vkGetInstanceProcAddr(inst, "vkCmdInsertDebugUtilsLabelEXT"));
    caps_.debug_labels = set_object_name != nullptr;
  }
  if (options.on_message && ic.enabledLayerCount && debug_utils) {
    auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(native.instance,
                              "vkCreateDebugUtilsMessengerEXT"));
    VkDebugUtilsMessengerCreateInfoEXT mi{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    mi.pfnUserCallback = MessageCallback;
    mi.pUserData = reinterpret_cast<void*>(options.on_message);
    if (create)
      create(native.instance, &mi, nullptr, &messenger_);
  }

  u32 n = 0;
  vkEnumeratePhysicalDevices(native.instance, &n, nullptr);
  base::Vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(native.instance, &n, devs.data());
  int best = -1;
  for (VkPhysicalDevice d : devs) {
    u32 qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, nullptr);
    base::Vector<VkQueueFamilyProperties> qs(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, qs.data());
    int family = -1;
    for (u32 i = 0; i < qn && family < 0; i++)
      if (qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
        family = static_cast<int>(i);
    if (family < 0)
      continue;
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(d, &p);
    int score = 1;
    switch (p.deviceType) {
      case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        score = 4;
        break;
      case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        score = 3;
        break;
      case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        score = 2;
        break;
      case VK_PHYSICAL_DEVICE_TYPE_CPU:
        score = 0;
        break;
      default:
        break;
    }
    if (options.gpu_filter && std::strstr(p.deviceName, options.gpu_filter))
      score = 100;
    if (score > best) {
      best = score;
      native.phys = d;
      native.queue_family = static_cast<u32>(family);
      native.timestamp_valid_bits = qs[family].timestampValidBits;
    }
  }
  if (!native.phys) {
    BASE_LOGI("gpuvk", "no gfx device");
    return false;
  }
  VkPhysicalDevice phys = native.phys;
  vkGetPhysicalDeviceMemoryProperties(phys, &memory_properties);

  VkPhysicalDeviceVulkan13Features avail13{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan11Features avail11{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  avail11.pNext = &avail13;
  VkPhysicalDeviceVulkan12Features avail12{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  avail12.pNext = &avail11;
  VkPhysicalDeviceFeatures2 avail{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  avail.pNext = &avail12;
  vkGetPhysicalDeviceFeatures2(phys, &avail);

  u32 en = 0;
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, nullptr);
  base::Vector<VkExtensionProperties> exts(en);
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, exts.data());

  VkPhysicalDeviceVulkan12Features f12{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  f12.samplerMirrorClampToEdge = avail12.samplerMirrorClampToEdge;
  f12.separateDepthStencilLayouts = avail12.separateDepthStencilLayouts;
  f12.timelineSemaphore = VK_TRUE;
  f12.bufferDeviceAddress =
      avail12.bufferDeviceAddress && avail.features.shaderInt64;
  // 64-bit buffer atomics (buffer/flat *_x2); without them the translator
  // serialises the two dwords under a lock instead.
  f12.shaderBufferInt64Atomics =
      f12.bufferDeviceAddress && avail12.shaderBufferInt64Atomics;
  const bool bindless = avail12.descriptorIndexing &&
                        avail12.runtimeDescriptorArray &&
                        avail12.descriptorBindingPartiallyBound &&
                        avail12.descriptorBindingSampledImageUpdateAfterBind &&
                        avail12.descriptorBindingUpdateUnusedWhilePending &&
                        avail12.shaderSampledImageArrayNonUniformIndexing;
  if (bindless) {
    f12.descriptorIndexing = VK_TRUE;
    f12.runtimeDescriptorArray = VK_TRUE;
    f12.descriptorBindingPartiallyBound = VK_TRUE;
    f12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    f12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
    f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
  }
  VkPhysicalDeviceVulkan11Features f11{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  f11.shaderDrawParameters = avail11.shaderDrawParameters;
  f12.pNext = &f11;
  VkPhysicalDeviceVulkan13Features f13{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  f13.pNext = &f12;
  f13.dynamicRendering = VK_TRUE;
  f13.subgroupSizeControl = avail13.subgroupSizeControl;
  void** chain = &f13.pNext;
  (void)chain;

  base::Vector<const char*> dev_exts;
  auto want_ext = [&](const char* name) {
    if (!HasExtension(exts, name))
      return false;
    dev_exts.push_back(name);
    return true;
  };
  native.checkpoints =
      options.checkpoints &&
      want_ext(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
  native.push_descriptor = want_ext(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
  caps_.host_import = want_ext(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
  caps_.memory_export = want_ext(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
  memory_budget_ = want_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  VkPhysicalDeviceMapMemoryPlacedFeaturesEXT placed{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
  map_placed_ = unmap_reserve_ = false;
  // A dma-buf maps from its first byte; an opaque fd may not (lavapipe's
  // has a header).
  const bool dma_buf =
      caps_.memory_export &&
      want_ext(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
  if (HasExtension(exts, VK_KHR_MAP_MEMORY_2_EXTENSION_NAME) &&
      HasExtension(exts, VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME)) {
    VkPhysicalDeviceFeatures2 query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    query.pNext = &placed;
    vkGetPhysicalDeviceFeatures2(phys, &query);
    if (placed.memoryMapPlaced && placed.memoryMapRangePlaced) {
      want_ext(VK_KHR_MAP_MEMORY_2_EXTENSION_NAME);
      want_ext(VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME);
      placed.pNext = f13.pNext;
      f13.pNext = &placed;
      map_placed_ = true;
      unmap_reserve_ = placed.memoryUnmapReserve;
    }
  }
  VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
  if (want_ext(VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME)) {
    caps_.conditional = true;
    conditional.conditionalRendering = VK_TRUE;
    conditional.pNext = f13.pNext;
    f13.pNext = &conditional;
  }

  VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR unified{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR};
  g_unified_layouts = false;
  if (options.unified_layouts &&
      HasExtension(exts, VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME)) {
    VkPhysicalDeviceFeatures2 query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    query.pNext = &unified;
    vkGetPhysicalDeviceFeatures2(phys, &query);
    if (unified.unifiedImageLayouts) {
      unified.unifiedImageLayoutsVideo = VK_FALSE;
      unified.pNext = f13.pNext;
      f13.pNext = &unified;
      dev_exts.push_back(VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME);
      g_unified_layouts = true;
    }
  }
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executable{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
  // Capturing statistics makes the driver compile pipelines again instead of
  // taking them from its cache, seconds each for large shaders.
  const bool pipeline_stats =
      options.pipeline_stats &&
      want_ext(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
  if (pipeline_stats) {
    executable.pipelineExecutableInfo = VK_TRUE;
    executable.pNext = f13.pNext;
    f13.pNext = &executable;
  }
  VkPhysicalDeviceFaultFeaturesEXT fault{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
  if (want_ext(VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
    native.device_fault = true;
    fault.deviceFault = VK_TRUE;
    fault.pNext = f13.pNext;
    f13.pNext = &fault;
  }
  VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
  if (want_ext(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME)) {
    caps_.fragment_barycentric = true;
    bary.fragmentShaderBarycentric = VK_TRUE;
    bary.pNext = f13.pNext;
    f13.pNext = &bary;
  }
  VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT image_int64{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
  if (HasExtension(exts, VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME)) {
    VkPhysicalDeviceFeatures2 query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    query.pNext = &image_int64;
    vkGetPhysicalDeviceFeatures2(phys, &query);
    if (image_int64.shaderImageInt64Atomics) {
      image_int64 = {
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
      image_int64.shaderImageInt64Atomics = VK_TRUE;
      image_int64.pNext = f13.pNext;
      f13.pNext = &image_int64;
      dev_exts.push_back(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
      caps_.image_int64_atomics = true;
    }
  }
  VkPhysicalDeviceMeshShaderFeaturesEXT mesh{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
  if (HasExtension(exts, VK_EXT_MESH_SHADER_EXTENSION_NAME)) {
    VkPhysicalDeviceFeatures2 query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    query.pNext = &mesh;
    vkGetPhysicalDeviceFeatures2(phys, &query);
    if (mesh.meshShader) {
      mesh = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
      mesh.meshShader = VK_TRUE;
      mesh.pNext = f13.pNext;
      f13.pNext = &mesh;
      dev_exts.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
      caps_.mesh_shader = true;
      VkPhysicalDeviceProperties2 props{
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      props.pNext = &native.mesh_limits;
      vkGetPhysicalDeviceProperties2(phys, &props);
      const auto& ml = native.mesh_limits;
      caps_.mesh.max_threads = ml.maxMeshWorkGroupInvocations;
      caps_.mesh.max_threads_x = ml.maxMeshWorkGroupSize[0];
      caps_.mesh.max_shared_bytes = ml.maxMeshSharedMemorySize;
      caps_.mesh.max_output_vertices = ml.maxMeshOutputVertices;
      caps_.mesh.max_output_primitives = ml.maxMeshOutputPrimitives;
      caps_.mesh.max_groups[0] = ml.maxMeshWorkGroupCount[0];
      caps_.mesh.max_groups[1] = ml.maxMeshWorkGroupCount[1];
      caps_.mesh.max_total_groups = ml.maxMeshWorkGroupTotalCount;
    }
  }

  VkPhysicalDeviceFeatures f{};
  const VkPhysicalDeviceFeatures& a = avail.features;
  f.shaderInt64 = f12.bufferDeviceAddress;
  f.shaderFloat64 = a.shaderFloat64;
  f.textureCompressionBC = a.textureCompressionBC;
  f.robustBufferAccess = a.robustBufferAccess;
  f.depthClamp = a.depthClamp;
  f.samplerAnisotropy = a.samplerAnisotropy;
  f.geometryShader = a.geometryShader;
  f.independentBlend = a.independentBlend;
  f.drawIndirectFirstInstance = a.drawIndirectFirstInstance;
  f.dualSrcBlend = a.dualSrcBlend;
  f.shaderStorageImageWriteWithoutFormat =
      a.shaderStorageImageWriteWithoutFormat;
  f.vertexPipelineStoresAndAtomics = a.vertexPipelineStoresAndAtomics;
  {
    u32 qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
    base::Vector<VkQueueFamilyProperties> qs(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qs.data());
    caps_.sparse_buffer =
        a.sparseBinding && a.sparseResidencyBuffer &&
        native.queue_family < qn &&
        (qs[native.queue_family].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);
    f.sparseBinding = caps_.sparse_buffer;
    f.sparseResidencyBuffer = caps_.sparse_buffer;
  }
  f.fragmentStoresAndAtomics = a.fragmentStoresAndAtomics;

  const float prios[2] = {1.0f, 1.0f};
  u32 family_queues = 1;
  {
    u32 qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
    base::Vector<VkQueueFamilyProperties> qs(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qs.data());
    if (native.queue_family < qn)
      family_queues = qs[native.queue_family].queueCount;
  }
  VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qc.queueFamilyIndex = native.queue_family;
  qc.queueCount = family_queues >= 2 ? 2 : 1;
  qc.pQueuePriorities = prios;
  VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dc.pNext = &f13;
  dc.queueCreateInfoCount = 1;
  dc.pQueueCreateInfos = &qc;
  dc.enabledExtensionCount = static_cast<u32>(dev_exts.size());
  dc.ppEnabledExtensionNames = dev_exts.data();
  dc.pEnabledFeatures = &f;
  // The driver refuses with INITIALIZATION_FAILED while other processes are
  // claiming the GPU; it succeeds a moment later.
  VkResult r = VK_ERROR_INITIALIZATION_FAILED;
  for (int attempt = 0; attempt < 5; attempt++) {
    r = vkCreateDevice(phys, &dc, nullptr, &native.device);
    if (r != VK_ERROR_INITIALIZATION_FAILED)
      break;
    base::SleepForMilliseconds(200 << attempt);
  }
  if (r != VK_SUCCESS) {
    BASE_LOGI("gpuvk", "vkCreateDevice failed: VkResult {}", (int)r);
    return false;
  }
  VkDevice dev = native.device;
  vkGetDeviceQueue(dev, native.queue_family, 0, &native.queue);
  if (qc.queueCount == 2)
    vkGetDeviceQueue(dev, native.queue_family, 1, &side_queue_);

  cmd_begin_rendering = reinterpret_cast<PFN_vkCmdBeginRenderingKHR>(
      vkGetDeviceProcAddr(dev, "vkCmdBeginRendering"));
  cmd_end_rendering = reinterpret_cast<PFN_vkCmdEndRenderingKHR>(
      vkGetDeviceProcAddr(dev, "vkCmdEndRendering"));
  if (!cmd_begin_rendering) {
    cmd_begin_rendering = reinterpret_cast<PFN_vkCmdBeginRenderingKHR>(
        vkGetDeviceProcAddr(dev, "vkCmdBeginRenderingKHR"));
    cmd_end_rendering = reinterpret_cast<PFN_vkCmdEndRenderingKHR>(
        vkGetDeviceProcAddr(dev, "vkCmdEndRenderingKHR"));
  }
  if (caps_.memory_export)
    get_memory_fd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
        vkGetDeviceProcAddr(dev, "vkGetMemoryFdKHR"));
  if (pipeline_stats) {
    get_executable_properties =
        reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
            vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR"));
    get_executable_statistics =
        reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
            vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR"));
  }
  if (caps_.conditional) {
    cmd_begin_conditional =
        reinterpret_cast<PFN_vkCmdBeginConditionalRenderingEXT>(
            vkGetDeviceProcAddr(dev, "vkCmdBeginConditionalRenderingEXT"));
    cmd_end_conditional = reinterpret_cast<PFN_vkCmdEndConditionalRenderingEXT>(
        vkGetDeviceProcAddr(dev, "vkCmdEndConditionalRenderingEXT"));
    caps_.conditional = cmd_begin_conditional && cmd_end_conditional;
  }
  caps_.memory_export = get_memory_fd != nullptr;
  vram_trace_ = options.vram_trace;
  full_barriers_ = options.full_barriers;
  checkpoint_lists_ = options.checkpoint_lists;
  describe_checkpoint_ = options.describe_checkpoint;
  // Without the extension, an exported dma-buf is mapped over the address
  // instead (Mesa drivers; NVIDIA's exports cannot be mapped).
  bool dma_buf_buffers = false;
  if (dma_buf && caps_.memory_export) {
    VkPhysicalDeviceExternalBufferInfo query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
    query.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    query.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkExternalBufferProperties props{
        VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
    vkGetPhysicalDeviceExternalBufferProperties(phys, &query, &props);
    dma_buf_buffers = props.externalMemoryProperties.externalMemoryFeatures &
                      VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
  }
  caps_.placed_buffer = map_placed_ || dma_buf_buffers;
  if (!cmd_begin_rendering) {
    BASE_LOGI("gpuvk", "no dynamic rendering");
    return false;
  }
  if (native.push_descriptor) {
    cmd_push_descriptor_set = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
        vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR"));
    native.push_descriptor = cmd_push_descriptor_set != nullptr;
  }
  if (caps_.mesh_shader) {
    cmd_draw_mesh_tasks = reinterpret_cast<PFN_vkCmdDrawMeshTasksEXT>(
        vkGetDeviceProcAddr(dev, "vkCmdDrawMeshTasksEXT"));
    cmd_draw_mesh_tasks_indirect =
        reinterpret_cast<PFN_vkCmdDrawMeshTasksIndirectEXT>(
            vkGetDeviceProcAddr(dev, "vkCmdDrawMeshTasksIndirectEXT"));
    caps_.mesh_shader = cmd_draw_mesh_tasks && cmd_draw_mesh_tasks_indirect;
  }
  if (native.checkpoints)
    cmd_set_checkpoint = reinterpret_cast<PFN_vkCmdSetCheckpointNV>(
        vkGetDeviceProcAddr(dev, "vkCmdSetCheckpointNV"));

  if (options.pipeline_cache_path)
    pipeline_cache_path_ = options.pipeline_cache_path;
  base::Vector<u8> blob = ReadFile(pipeline_cache_path_);
  VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  pci.initialDataSize = blob.size();
  pci.pInitialData = blob.empty() ? nullptr : blob.data();
  if (vkCreatePipelineCache(dev, &pci, nullptr, &native.pipeline_cache) !=
      VK_SUCCESS)
    native.pipeline_cache = VK_NULL_HANDLE;

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpi.queueFamilyIndex = native.queue_family;
  if (vkCreateCommandPool(dev, &cpi, nullptr, &command_pool) != VK_SUCCESS)
    return false;
  VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  sci.pNext = &sti;
  if (vkCreateSemaphore(dev, &sci, nullptr, &timeline_) != VK_SUCCESS ||
      vkCreateSemaphore(dev, &sci, nullptr, &sparse_timeline_) != VK_SUCCESS)
    return false;
  if (side_queue_) {
    VkCommandBufferAllocateInfo cai{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateCommandPool(dev, &cpi, nullptr, &side_pool_) != VK_SUCCESS ||
        (cai.commandPool = side_pool_, cai.commandBufferCount = 1,
         vkAllocateCommandBuffers(dev, &cai, &side_cmd_) != VK_SUCCESS) ||
        vkCreateFence(dev, &fci, nullptr, &side_fence_) != VK_SUCCESS)
      side_queue_ = VK_NULL_HANDLE;
    caps_.copy_after = side_queue_ != VK_NULL_HANDLE;
  }

  VkPhysicalDeviceSubgroupProperties subgroup{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceSubgroupSizeControlProperties size_control{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
  subgroup.pNext = &size_control;
  size_control.pNext = caps_.host_import ? &host : nullptr;
  VkPhysicalDeviceIDProperties id{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  id.pNext = &subgroup;
  VkPhysicalDeviceMapMemoryPlacedPropertiesEXT placed_props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT};
  if (map_placed_) {
    placed_props.pNext = id.pNext;
    id.pNext = &placed_props;
  }
  VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
  const bool sm_known =
      HasExtension(exts, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME);
  if (sm_known) {
    sm.pNext = id.pNext;
    id.pNext = &sm;
  }
  VkPhysicalDeviceProperties2 props2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &id;
  vkGetPhysicalDeviceProperties2(phys, &props2);
  if (sm_known)
    resident_threads_ =
        u64(sm.shaderSMCount) * sm.shaderWarpsPerSM * subgroup.subgroupSize;
  caps_.placed_alignment =
      map_placed_ ? base::Max<u64>(placed_props.minPlacedMemoryMapAlignment,
                                   sysconf(_SC_PAGESIZE))
                  : static_cast<u64>(sysconf(_SC_PAGESIZE));
  std::memcpy(caps_.device_uuid, id.deviceUUID, VK_UUID_SIZE);
  OpenNvml(id.deviceUUID);
  const VkPhysicalDeviceLimits& lim = props2.properties.limits;
  device_name_ = props2.properties.deviceName;

  caps_.backend = rhi::Backend::kVulkan;
  caps_.device_name = device_name_.c_str();
  caps_.geometry_shader = f.geometryShader;
  caps_.independent_blend = f.independentBlend;
  caps_.sampler_anisotropy = f.samplerAnisotropy;
  caps_.sampler_mirror_clamp = f12.samplerMirrorClampToEdge;
  caps_.storage_image_write_without_format =
      f.shaderStorageImageWriteWithoutFormat;
  caps_.buffer_address = f12.bufferDeviceAddress;
  caps_.buffer_int64_atomics = f12.shaderBufferInt64Atomics;
  caps_.bindless = bindless;
  caps_.max_bindless_textures =
      bindless ? base::Min<u32>(lim.maxPerStageDescriptorSampledImages, 65536)
               : 0;
  caps_.host_import_alignment = host.minImportedHostPointerAlignment;
  caps_.texture_blit = true;
  caps_.dispatch_base = true;
  caps_.dispatch_indirect = true;
  caps_.draw_indirect = f.drawIndirectFirstInstance;
  caps_.draw_parameters = f11.shaderDrawParameters;
  caps_.timestamps =
      lim.timestampComputeAndGraphics && native.timestamp_valid_bits != 0;
  caps_.timestamp_period_ns = lim.timestampPeriod;
  caps_.timestamp_bits = native.timestamp_valid_bits;
  caps_.subgroup_size = subgroup.subgroupSize ? subgroup.subgroupSize : 32;
  caps_.shader_float64 = f.shaderFloat64;
  if (f13.subgroupSizeControl &&
      caps_.subgroup_size >= size_control.minSubgroupSize &&
      caps_.subgroup_size <= size_control.maxSubgroupSize)
    pinned_subgroup_stages_ = size_control.requiredSubgroupSizeStages;
  const VkShaderStageFlags lockstep =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_MESH_BIT_EXT;
  caps_.subgroup_size_fixed =
      (size_control.minSubgroupSize == caps_.subgroup_size &&
       size_control.maxSubgroupSize == caps_.subgroup_size) ||
      (pinned_subgroup_stages_ & lockstep) == lockstep;
  caps_.max_dynamic_uniform_buffers = lim.maxDescriptorSetUniformBuffersDynamic;
  caps_.max_dynamic_storage_buffers = lim.maxDescriptorSetStorageBuffersDynamic;
  caps_.max_storage_buffers_per_stage = lim.maxPerStageDescriptorStorageBuffers;
  caps_.max_push_constant_bytes = lim.maxPushConstantsSize;
  caps_.max_storage_buffer_range = lim.maxStorageBufferRange;
  caps_.uniform_offset_alignment =
      static_cast<u32>(lim.minUniformBufferOffsetAlignment);
  caps_.storage_offset_alignment =
      static_cast<u32>(lim.minStorageBufferOffsetAlignment);
  if (!caps_.storage_offset_alignment)
    caps_.storage_offset_alignment = 1;
  caps_.max_texture_size = lim.maxImageDimension2D;
  caps_.max_texture_size_3d = lim.maxImageDimension3D;
  max_lod_bias_ = lim.maxSamplerLodBias;
  max_anisotropy_ = lim.maxSamplerAnisotropy;
  caps_.max_compute_resources =
      base::Min(lim.maxPerStageDescriptorStorageBuffers,
                lim.maxDescriptorSetStorageBuffers);
  constexpr VkMemoryPropertyFlags kUnified =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  caps_.unified_memory = FindMemoryType(~0u, kUnified) != UINT32_MAX;
  caps_.rebar = FindRebarMemoryType(~0u) != UINT32_MAX;
  caps_.memory_accounting = true;
  for (u32 i = 0; i < memory_properties.memoryHeapCount; i++)
    if (memory_properties.memoryHeaps[i].flags &
        VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      caps_.vram_bytes = base::Max<u64>(caps_.vram_bytes,
                                        memory_properties.memoryHeaps[i].size);

  shader_stages_ = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  if (caps_.geometry_shader)
    shader_stages_ |= VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT;
  if (caps_.mesh_shader)
    shader_stages_ |= VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT;
  if (options.local_memory_reserve && resident_threads_)
    ReserveLocalMemory(options.local_memory_reserve);
  BASE_LOGI("gpuvk", "device: {}{}", device_name_.c_str(),
            g_unified_layouts ? " (unified image layouts)" : "");
  return true;
}

rhi::Buffer* VulkanDevice::CreateBuffer(const rhi::BufferDesc& desc) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  auto buffer = base::MakeUnique<VulkanBuffer>(desc);
  VkDevice dev = native.device;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = desc.size;
  if (desc.sparse) {
    if (!caps_.sparse_buffer || desc.host_pointer)
      return nullptr;
    bi.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
               VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
  }
  // Without the driver placing it, the memory is exported and the export
  // mapped over the address.
  const bool place_by_fd = desc.place_at && !map_placed_;
  if (desc.place_at) {
    const u64 align = caps_.placed_alignment;
    if (!caps_.placed_buffer || desc.memory != rhi::MemoryKind::kUploadDevice ||
        desc.host_pointer || desc.sparse || !align || !desc.size ||
        (reinterpret_cast<u64>(desc.place_at) | desc.size) & (align - 1))
      return nullptr;
  }
  if (desc.usage & rhi::kBufferVertex)
    bi.usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
  if (desc.usage & rhi::kBufferIndex)
    bi.usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
  if (desc.usage & rhi::kBufferUniform)
    bi.usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
  if (desc.usage & rhi::kBufferStorage)
    bi.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  if (desc.usage & rhi::kBufferPredicate)
    bi.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
  if (desc.usage & rhi::kBufferIndirect)
    bi.usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  if (desc.usage & rhi::kBufferCopySrc)
    bi.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  if (desc.usage & rhi::kBufferCopyDst)
    bi.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  const bool address =
      (desc.usage & rhi::kBufferAddress) && caps_.buffer_address;
  if (address)
    bi.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  // A host pointer inside placed memory binds that memory: the mapping there
  // cannot be imported.
  PlacedMemory* const alias =
      desc.host_pointer && !desc.sparse
          ? AcquirePlaced(static_cast<u8*>(desc.host_pointer), desc.size)
          : nullptr;
  VkExternalMemoryBufferCreateInfo ext{
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  if (place_by_fd || (alias && !alias->by_driver)) {
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    bi.pNext = &ext;
  } else if (desc.host_pointer && !alias) {
    if (!caps_.host_import)
      return nullptr;
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    bi.pNext = &ext;
  }
  if (vkCreateBuffer(dev, &bi, nullptr, &buffer->buffer) != VK_SUCCESS) {
    if (alias)
      ReleasePlaced(alias);
    return nullptr;
  }
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, buffer->buffer, &mr);
  if (alias) {
    const u64 offset = static_cast<u8*>(desc.host_pointer) - alias->at;
    if (!(mr.memoryTypeBits & (1u << alias->type)) || offset % mr.alignment ||
        vkBindBufferMemory(dev, buffer->buffer, alias->memory, offset) !=
            VK_SUCCESS) {
      vkDestroyBuffer(dev, buffer->buffer, nullptr);
      ReleasePlaced(alias);
      return nullptr;
    }
    buffer->placed = alias;
    buffer->memory_type = alias->type;
    buffer->SetInVram(IsVram(alias->type));
    buffer->SetMapped(static_cast<u8*>(desc.host_pointer));
    if (address) {
      VkBufferDeviceAddressInfo info{
          VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
      info.buffer = buffer->buffer;
      buffer->SetAddress(vkGetBufferDeviceAddress(dev, &info));
    }
    if (desc.name)
      SetName(&*buffer, desc.name);
    return gpu::rhi::Release(buffer, this);
  }
  if (desc.sparse) {
    buffer->memory_type =
        FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    caps_.sparse_page = mr.alignment;
    if (buffer->memory_type == UINT32_MAX) {
      vkDestroyBuffer(dev, buffer->buffer, nullptr);
      return nullptr;
    }
    buffer->SetInVram(IsVram(buffer->memory_type));
    if (address) {
      VkBufferDeviceAddressInfo info{
          VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
      info.buffer = buffer->buffer;
      buffer->SetAddress(vkGetBufferDeviceAddress(dev, &info));
    }
    if (desc.name)
      SetName(&*buffer, desc.name);
    buffer->debug_memory.Set(memory_debug::Bucket::kBufferMirror, 0, 0);
    return gpu::rhi::Release(buffer, this);
  }

  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  if (address) {
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    ai.pNext = &flags;
  }
  VkImportMemoryHostPointerInfoEXT import{
      VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
  VkExportMemoryAllocateInfo exported{
      VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  if (place_by_fd) {
    exported.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    exported.pNext = ai.pNext;
    ai.pNext = &exported;
  }
  u32 type = UINT32_MAX;
  // The limits refused VRAM for this buffer.
  bool refused = false;
  constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  if (desc.host_pointer) {
    static PFN_vkGetMemoryHostPointerPropertiesEXT get_props =
        reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
            vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT"));
    VkMemoryHostPointerPropertiesEXT hp{
        VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    u32 bits = mr.memoryTypeBits;
    if (get_props &&
        get_props(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                  desc.host_pointer, &hp) == VK_SUCCESS)
      bits &= hp.memoryTypeBits;
    type = FindMemoryType(bits, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import.pHostPointer = desc.host_pointer;
    import.pNext = ai.pNext;
    ai.pNext = &import;
    ai.allocationSize = desc.size;
  } else {
    switch (desc.memory) {
      case rhi::MemoryKind::kDevice:
        refused = !VramFits(mr.size);
        if (!refused) {
          type = FindMemoryType(mr.memoryTypeBits,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
          break;
        }
        // VRAM nearly spent: system memory, so the driver keeps room for
        // its own allocations.
        type = FindSystemMemoryType(mr.memoryTypeBits, kHost);
        break;
      case rhi::MemoryKind::kUpload:
        type = FindMemoryType(mr.memoryTypeBits, kHost);
        break;
      case rhi::MemoryKind::kUploadDevice: {
        // Host-visible VRAM up to the renderer's cap; past it the buffer
        // lives in system RAM.
        type = FindRebarMemoryType(mr.memoryTypeBits);
        if (type != UINT32_MAX) {
          const u64 cap = limits_.rebar_cap ? limits_.rebar_cap : ~0ull;
          if (rebar_used_.fetch_add(mr.size) + mr.size > cap ||
              !VramFits(mr.size)) {
            rebar_used_.fetch_sub(mr.size);
            type = UINT32_MAX;
            refused = true;
          } else {
            buffer->rebar_bytes = mr.size;
          }
        }
        if (type == UINT32_MAX)
          type = FindMemoryType(mr.memoryTypeBits, kHost);
        break;
      }
      case rhi::MemoryKind::kReadback: {
        int best = -1;
        for (u32 i = 0; i < memory_properties.memoryTypeCount; i++) {
          const VkMemoryPropertyFlags fl =
              memory_properties.memoryTypes[i].propertyFlags;
          if (!(mr.memoryTypeBits & (1u << i)) || (fl & kHost) != kHost)
            continue;
          // The CPU reads these: uncached device-local memory is a BAR
          // window, where every read crosses PCIe, so it ranks last.
          const bool cached = fl & VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
          const bool local = fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
          const int score = cached ? 4 + (local ? 2 : 0) : local ? 0 : 1;
          if (score > best) {
            best = score;
            type = i;
          }
        }
        break;
      }
    }
    if (type == UINT32_MAX)
      type = FindMemoryType(mr.memoryTypeBits, 0);
  }
  ai.memoryTypeIndex = type;
  VkResult allocated =
      type == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT
                         : vkAllocateMemory(dev, &ai, nullptr, &buffer->memory);
  if (allocated != VK_SUCCESS && !desc.host_pointer &&
      desc.memory == rhi::MemoryKind::kDevice && IsVram(type)) {
    // Some drivers (NVIDIA on Linux) fail the allocation instead of paging
    // VRAM out, so the buffer goes to system memory.
    const u32 system = FindSystemMemoryType(mr.memoryTypeBits, kHost);
    if (system != UINT32_MAX) {
      NoteVramExhausted(desc.name ? desc.name : "buffer", mr.size);
      ai.memoryTypeIndex = type = system;
      allocated = vkAllocateMemory(dev, &ai, nullptr, &buffer->memory);
    }
  }
  if (allocated != VK_SUCCESS && buffer->rebar_bytes) {
    rebar_used_.fetch_sub(buffer->rebar_bytes);
    buffer->rebar_bytes = 0;
    // VRAM is full: the CPU can still write the buffer, the GPU just reads it
    // over PCIe.
    const u32 host = FindMemoryType(mr.memoryTypeBits, kHost);
    if (host != UINT32_MAX && host != type) {
      ai.memoryTypeIndex = type = host;
      allocated = vkAllocateMemory(dev, &ai, nullptr, &buffer->memory);
    }
  }
  if (allocated == VK_SUCCESS && !desc.host_pointer &&
      desc.memory == rhi::MemoryKind::kUploadDevice && desc.name &&
      desc.size >= (16ull << 20)) {
    const bool vram = memory_properties.memoryTypes[type].propertyFlags &
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    BASE_LOGI("gpuvk", "{}: {} MiB in {}", desc.name, desc.size >> 20,
              vram ? "VRAM (ReBAR)" : "system RAM");
  }
  if (allocated == VK_SUCCESS && desc.host_pointer) {
    static u64 total = 0, count = 0;
    total += desc.size;
    if (++count <= 400 || count % 1000 == 0)
      BASE_LOGI("gpuvk", "host import #{} {:p}+{:#x} (total created {} MiB)",
                count, desc.host_pointer, desc.size, total >> 20);
  }
  if (allocated != VK_SUCCESS && desc.host_pointer) {
    static int n = 0;
    if (n++ < 8)
      BASE_LOGI("gpuvk", "host import {:p}+{:#x} failed: VkResult {} type {}",
                desc.host_pointer, desc.size, static_cast<int>(allocated),
                type);
  }
  if (allocated != VK_SUCCESS ||
      vkBindBufferMemory(dev, buffer->buffer, buffer->memory, 0) !=
          VK_SUCCESS) {
    if (buffer->memory)
      vkFreeMemory(dev, buffer->memory, nullptr);
    vkDestroyBuffer(dev, buffer->buffer, nullptr);
    rebar_used_.fetch_sub(buffer->rebar_bytes);
    return nullptr;
  }
  if (desc.memory == rhi::MemoryKind::kUploadDevice && !buffer->rebar_bytes) {
    static int n = 0;
    if (n++ < 8)
      BASE_LOGI("gpuvk", "{} ({} MiB) placed in system memory: VRAM upload "
                "budget spent", desc.name ? desc.name : "upload buffer",
                desc.size >> 20);
  }
  if (desc.place_at) {
    if (!PlaceMemory(&*buffer, desc.place_at, desc.size)) {
      static int n = 0;
      if (n++ < 4)
        BASE_LOGI("gpuvk", "placing {:#x} bytes at {:p} failed", desc.size,
                  desc.place_at);
      vkFreeMemory(dev, buffer->memory, nullptr);
      vkDestroyBuffer(dev, buffer->buffer, nullptr);
      rebar_used_.fetch_sub(buffer->rebar_bytes);
      return nullptr;
    }
  } else if (desc.host_pointer) {
    buffer->SetMapped(static_cast<u8*>(desc.host_pointer));
    host_memory::NotePinned(desc.host_pointer, desc.size);
  } else if (desc.memory != rhi::MemoryKind::kDevice) {
    void* p = nullptr;
    if (vkMapMemory(dev, buffer->memory, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS)
      buffer->SetMapped(static_cast<u8*>(p));
  }
  if (address) {
    VkBufferDeviceAddressInfo info{
        VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = buffer->buffer;
    buffer->SetAddress(vkGetBufferDeviceAddress(dev, &info));
  }
  if (desc.name)
    SetName(&*buffer, desc.name);
  if (desc.host_pointer) {
    memory_debug::ChangeImported(desc.size);
  } else {
    buffer->SetInVram(CountsAsVram(type, refused));
    Count(buffer->charge, desc.pool, buffer->in_vram(), ai.allocationSize,
          desc.memory == rhi::MemoryKind::kDevice);
    const auto bucket = desc.memory == rhi::MemoryKind::kReadback
                            ? memory_debug::Bucket::kReadback
                        : desc.memory == rhi::MemoryKind::kDevice
                            ? memory_debug::Bucket::kBufferMirror
                            : memory_debug::Bucket::kUpload;
    buffer->debug_memory.Set(bucket, desc.size, ai.allocationSize);
  }
  if (buffer->placed) {
    // The memory outlives the buffer while host pointers bind it.
    buffer->placed->charge = buffer->charge;
    buffer->placed->rebar_bytes = buffer->rebar_bytes;
    buffer->charge = {};
    buffer->rebar_bytes = 0;
  }
  return gpu::rhi::Release(buffer, this);
}

// Maps the buffer's memory at `address` in place of what is mapped there,
// copying those bytes in first.
bool VulkanDevice::PlaceMemory(VulkanBuffer* b, void* address, u64 bytes) {
  VkDevice dev = native.device;
  if (map_placed_) {
    const auto map2 = reinterpret_cast<PFN_vkMapMemory2KHR>(
        vkGetDeviceProcAddr(dev, "vkMapMemory2KHR"));
    void* staging = nullptr;
    if (!map2 ||
        vkMapMemory(dev, b->memory, 0, bytes, 0, &staging) != VK_SUCCESS)
      return false;
    std::memcpy(staging, address, bytes);
    vkUnmapMemory(dev, b->memory);
    VkMemoryMapPlacedInfoEXT placed{
        VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT};
    placed.pPlacedAddress = address;
    VkMemoryMapInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR};
    info.pNext = &placed;
    info.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
    info.memory = b->memory;
    info.size = bytes;
    void* mapped = nullptr;
    if (map2(dev, &info, &mapped) != VK_SUCCESS || mapped != address)
      return false;
  } else {
    VkMemoryGetFdInfoKHR fd_info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    fd_info.memory = b->memory;
    fd_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    int fd = -1;
    if (!get_memory_fd || get_memory_fd(dev, &fd_info, &fd) != VK_SUCCESS)
      return false;
    void* staging =
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (staging == MAP_FAILED)
      return false;
    std::memcpy(staging, address, bytes);
    // Moves the new mapping over the old one in one step.
    if (mremap(staging, bytes, bytes, MREMAP_MAYMOVE | MREMAP_FIXED,
               address) == MAP_FAILED) {
      munmap(staging, bytes);
      return false;
    }
  }
  auto* placed = new PlacedMemory;
  placed->memory = b->memory;
  placed->at = static_cast<u8*>(address);
  placed->size = bytes;
  placed->type = b->memory_type;
  placed->by_driver = map_placed_;
  b->placed = placed;
  b->SetMapped(placed->at);
  base::LockGuard lock(placed_mutex_);
  placed_[reinterpret_cast<u64>(address)] = placed;
  return true;
}

PlacedMemory* VulkanDevice::AcquirePlaced(u8* at, u64 bytes) {
  base::LockGuard lock(placed_mutex_);
  if (placed_.empty())
    return nullptr;
  auto it = placed_.upper_bound(reinterpret_cast<u64>(at));
  if (it == placed_.begin())
    return nullptr;
  PlacedMemory* placed = (--it)->second;
  if (placed->lost || at + bytes > placed->at + placed->size)
    return nullptr;
  placed->refs++;
  return placed;
}

void VulkanDevice::PlacedAddressLost(rhi::Buffer* buffer) {
  auto* b = static_cast<VulkanBuffer*>(buffer);
  if (!b || !b->placed)
    return;
  base::LockGuard lock(placed_mutex_);
  if (b->placed->lost)
    return;
  b->placed->lost = true;
  placed_.erase(reinterpret_cast<u64>(b->placed->at));
}

void VulkanDevice::ReleasePlaced(PlacedMemory* placed) {
  {
    base::LockGuard lock(placed_mutex_);
    if (--placed->refs)
      return;
    if (!placed->lost)
      placed_.erase(reinterpret_cast<u64>(placed->at));
  }
  rebar_used_.fetch_sub(placed->rebar_bytes);
  Uncount(placed->charge);
  if (!placed->lost) {
    UnplaceMemory(placed);
  } else if (placed->by_driver) {
    // The driver would unmap whatever is at the address now.
    static u64 orphaned = 0;
    orphaned += placed->size;
    BASE_LOGI("gpuvk", "placed memory at {:p} lost its address: {} MiB kept",
              static_cast<void*>(placed->at), orphaned >> 20);
    delete placed;
    return;
  }
  vkFreeMemory(native.device, placed->memory, nullptr);
  delete placed;
}

// Leaves the range reserved, so nothing else maps there before the owner
// maps its memory back.
void VulkanDevice::UnplaceMemory(PlacedMemory* placed) {
  VkDevice dev = native.device;
  void* const at = placed->at;
  const u64 bytes = placed->size;
  if (placed->by_driver && unmap_reserve_) {
    const auto unmap2 = reinterpret_cast<PFN_vkUnmapMemory2KHR>(
        vkGetDeviceProcAddr(dev, "vkUnmapMemory2KHR"));
    VkMemoryUnmapInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR};
    info.flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT;
    info.memory = placed->memory;
    if (unmap2 && unmap2(dev, &info) == VK_SUCCESS)
      return;
  }
  constexpr int kReserve = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
  if (placed->by_driver) {
    vkUnmapMemory(dev, placed->memory);
    if (mmap(at, bytes, PROT_NONE, kReserve | MAP_FIXED_NOREPLACE, -1, 0) ==
        MAP_FAILED)
      BASE_LOGI("gpuvk", "placed range {:p} taken before it was reserved", at);
    return;
  }
  // Replaces the export's mapping in one step.
  mmap(at, bytes, PROT_NONE, kReserve | MAP_FIXED, -1, 0);
}

bool VulkanDevice::AllocateExported(VkImage image, Allocation& out) {
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(native.device, image, &mr);
  u32 type =
      FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (type == UINT32_MAX)
    return false;
  VkMemoryDedicatedAllocateInfo dedicated{
      VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  dedicated.image = image;
  VkExportMemoryAllocateInfo exported{
      VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exported.pNext = &dedicated;
  exported.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &exported;
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = type;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  if (vkAllocateMemory(native.device, &ai, nullptr, &memory) != VK_SUCCESS)
    return false;
  if (vkBindImageMemory(native.device, image, memory, 0) != VK_SUCCESS) {
    vkFreeMemory(native.device, memory, nullptr);
    return false;
  }
  out.memory = memory;
  out.size = mr.size;
  out.type = type;
  out.dedicated = true;
  return true;
}

int VulkanDevice::ExportFd(rhi::Texture* texture, u64* bytes) {
  auto* t = static_cast<VulkanTexture*>(texture);
  if (!get_memory_fd || !t || !(t->desc().usage & rhi::kTextureExportable))
    return -1;
  VkMemoryGetFdInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  info.memory = t->allocation.memory;
  info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  int fd = -1;
  if (get_memory_fd(native.device, &info, &fd) != VK_SUCCESS)
    return -1;
  *bytes = t->allocation.size;
  return fd;
}

rhi::Texture* VulkanDevice::CreateTexture(const rhi::TextureDesc& desc) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  auto texture = base::MakeUnique<VulkanTexture>(desc);
  const rhi::FormatInfo& fi = rhi::GetFormatInfo(desc.format);
  VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ii.imageType = desc.dim == rhi::TextureDim::k1D   ? VK_IMAGE_TYPE_1D
                 : desc.dim == rhi::TextureDim::k3D ? VK_IMAGE_TYPE_3D
                                                    : VK_IMAGE_TYPE_2D;
  ii.format = ToVkFormat(desc.format);
  ii.extent = {desc.width, desc.height,
               desc.dim == rhi::TextureDim::k3D ? desc.depth : 1u};
  ii.mipLevels = desc.mips;
  ii.arrayLayers = desc.dim == rhi::TextureDim::k3D ? 1u : desc.layers;
  ii.samples = VK_SAMPLE_COUNT_1_BIT;
  ii.tiling = VK_IMAGE_TILING_OPTIMAL;
  ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (desc.usage & rhi::kTextureSampled)
    ii.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
  if (desc.usage & rhi::kTextureStorage)
    ii.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
  if (desc.usage & rhi::kTextureColorTarget)
    ii.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  if (desc.usage & rhi::kTextureDepthTarget)
    ii.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  if (desc.usage & rhi::kTextureCopySrc)
    ii.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  if (desc.usage & rhi::kTextureCopyDst)
    ii.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  if (desc.usage & rhi::kTextureMutableFormat)
    ii.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  if (desc.usage & rhi::kTextureCubeCompatible)
    ii.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
  if (desc.usage & rhi::kTextureArrayCompatible)
    ii.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
  const bool exported = desc.usage & rhi::kTextureExportable;
  if (exported && !caps_.memory_export)
    return nullptr;
  VkExternalMemoryImageCreateInfo external{
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
  external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  if (exported)
    ii.pNext = &external;
  if (vkCreateImage(native.device, &ii, nullptr, &texture->image) != VK_SUCCESS)
    return nullptr;
  if (exported
          ? !AllocateExported(texture->image, texture->allocation)
          : !images_.Allocate(*this, texture->image, texture->allocation)) {
    vkDestroyImage(native.device, texture->image, nullptr);
    return nullptr;
  }
  texture->aspects = fi.is_depth || fi.is_stencil
                         ? (fi.is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
                               (fi.is_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)
                         : VK_IMAGE_ASPECT_COLOR_BIT;
  if (desc.name)
    SetName(&*texture, desc.name);
  texture->SetInVram(CountsAsVram(texture->allocation.type,
                                  texture->allocation.refused));
  Count(texture->charge, desc.pool, texture->in_vram(),
        texture->allocation.size, /*spilled=*/true);
  const bool target =
      desc.usage & (rhi::kTextureColorTarget | rhi::kTextureDepthTarget);
  texture->debug_memory.Set(target ? memory_debug::Bucket::kRenderTargets
                                   : memory_debug::Bucket::kTextures,
                            texture->allocation.size, 0);
  return gpu::rhi::Release(texture, this);
}

rhi::TextureView* VulkanDevice::CreateView(rhi::Texture* texture,
                                           const rhi::TextureViewDesc& desc) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  auto* tex = static_cast<VulkanTexture*>(texture);
  auto view = base::MakeUnique<VulkanView>(texture, desc);
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = tex->image;
  vi.viewType = ToVkViewType(desc.dim);
  const rhi::Format format = desc.format == rhi::Format::kUndefined
                                 ? texture->desc().format
                                 : desc.format;
  vi.format = ToVkFormat(format);
  vi.components = {ToVkSwizzle(desc.swizzle[0]), ToVkSwizzle(desc.swizzle[1]),
                   ToVkSwizzle(desc.swizzle[2]), ToVkSwizzle(desc.swizzle[3])};
  vi.subresourceRange = {ToVkAspect(desc.aspect), desc.base_mip, desc.mips,
                         desc.base_layer, desc.layers};
  VkImageViewUsageCreateInfo usage{
      VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
  if ((texture->desc().usage & rhi::kTextureStorage) &&
      rhi::GetFormatInfo(format).is_srgb) {
    if (texture->desc().usage & rhi::kTextureSampled)
      usage.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (texture->desc().usage & rhi::kTextureColorTarget)
      usage.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (texture->desc().usage & rhi::kTextureCopySrc)
      usage.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (texture->desc().usage & rhi::kTextureCopyDst)
      usage.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    vi.pNext = &usage;
  }
  if (vkCreateImageView(native.device, &vi, nullptr, &view->view) != VK_SUCCESS)
    return nullptr;
  return gpu::rhi::Release(view, this);
}

rhi::Sampler* VulkanDevice::CreateSampler(const rhi::SamplerDesc& desc) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  auto sampler = base::MakeUnique<VulkanSampler>();
  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = ToVkFilter(desc.mag);
  si.minFilter = ToVkFilter(desc.min);
  si.mipmapMode = desc.mip == rhi::Filter::kLinear
                      ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                      : VK_SAMPLER_MIPMAP_MODE_NEAREST;
  auto address = [&](rhi::AddressMode m) {
    if (m == rhi::AddressMode::kMirrorClampToEdge &&
        !caps_.sampler_mirror_clamp)
      return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    return ToVkAddress(m);
  };
  si.addressModeU = address(desc.address_u);
  si.addressModeV = address(desc.address_v);
  si.addressModeW = address(desc.address_w);
  si.mipLodBias = base::Clamp(desc.lod_bias, -max_lod_bias_, max_lod_bias_);
  si.minLod = desc.min_lod;
  si.maxLod = desc.max_lod;
  si.anisotropyEnable = desc.max_anisotropy > 1.0f && caps_.sampler_anisotropy
                            ? VK_TRUE
                            : VK_FALSE;
  si.maxAnisotropy = base::Min(desc.max_anisotropy, max_anisotropy_);
  si.compareEnable = desc.compare_enable ? VK_TRUE : VK_FALSE;
  si.compareOp = ToVkCompare(desc.compare);
  switch (desc.border) {
    case rhi::BorderColor::kTransparentBlack:
      si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      break;
    case rhi::BorderColor::kOpaqueBlack:
      si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
      break;
    case rhi::BorderColor::kOpaqueWhite:
      si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
      break;
  }
  if (vkCreateSampler(native.device, &si, nullptr, &sampler->sampler) !=
      VK_SUCCESS)
    return nullptr;
  return gpu::rhi::Release(sampler, this);
}

rhi::BindGroupLayout* VulkanDevice::CreateBindGroupLayout(
    const rhi::BindGroupLayoutDesc& desc) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  auto layout = base::MakeUnique<VulkanBindGroupLayout>(desc);
  base::Vector<VkDescriptorSetLayoutBinding> bindings;
  base::Vector<VkDescriptorBindingFlags> binding_flags;
  for (const auto& b : desc.bindings) {
    VkDescriptorType type = ToVkDescriptorType(b.type);
    layout->types.push_back(type);
    if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
        type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
      layout->dynamic_count++;
    bindings.push_back(
        {b.binding, type, b.count, ToVkStages(b.stages), nullptr});
    binding_flags.push_back(
        b.bindless ? VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                         VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT
                   : 0);
    layout->bindless |= b.bindless;
  }
  VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
  flags_info.bindingCount = static_cast<u32>(binding_flags.size());
  flags_info.pBindingFlags = binding_flags.data();
  VkDescriptorSetLayoutCreateInfo li{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = static_cast<u32>(bindings.size());
  li.pBindings = bindings.data();
  if (layout->bindless) {
    li.pNext = &flags_info;
    li.flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
  }
  if (desc.push && native.push_descriptor)
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
  if (vkCreateDescriptorSetLayout(native.device, &li, nullptr,
                                  &layout->layout) != VK_SUCCESS)
    return nullptr;
  return gpu::rhi::Release(layout, this);
}

VkDescriptorPool VulkanDevice::GrowSetPool() {
  const VkDescriptorPoolSize sizes[] = {
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSetsPerPool * 16},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSetsPerPool * 2},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSetsPerPool},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSetsPerPool * 8},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 256},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 256},
  };
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
  pi.maxSets = kSetsPerPool;
  pi.poolSizeCount = sizeof(sizes) / sizeof(sizes[0]);
  pi.pPoolSizes = sizes;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  if (vkCreateDescriptorPool(native.device, &pi, nullptr, &pool) != VK_SUCCESS)
    return VK_NULL_HANDLE;
  set_pools_.push_back(pool);
  return pool;
}

void VulkanDevice::FillWrite(VkDescriptorType type,
                             const rhi::BindingWrite& in,
                             VkWriteDescriptorSet& write,
                             VkDescriptorImageInfo& image,
                             VkDescriptorBufferInfo& buffer) const {
  write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstBinding = in.binding;
  write.dstArrayElement = in.array_index;
  write.descriptorCount = 1;
  write.descriptorType = type;
  switch (type) {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
      image.sampler = in.sampler
                          ? static_cast<VulkanSampler*>(in.sampler)->sampler
                          : VK_NULL_HANDLE;
      write.pImageInfo = &image;
      break;
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
      auto* view = static_cast<VulkanView*>(in.view);
      image.imageView = view ? view->view : VK_NULL_HANDLE;
      image.sampler = in.sampler
                          ? static_cast<VulkanSampler*>(in.sampler)->sampler
                          : VK_NULL_HANDLE;
      image.imageLayout =
          type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
              ? VK_IMAGE_LAYOUT_GENERAL
              : ToVkLayout(in.view_state,
                           view ? view->desc().aspect : rhi::kAspectColor,
                           view && Exported(view->texture()));
      write.pImageInfo = &image;
      break;
    }
    default:
      buffer.buffer = in.buffer ? static_cast<VulkanBuffer*>(in.buffer)->buffer
                                : VK_NULL_HANDLE;
      buffer.offset = in.offset;
      buffer.range = in.range ? in.range : VK_WHOLE_SIZE;
      write.pBufferInfo = &buffer;
      break;
  }
}

rhi::BindGroup* VulkanDevice::CreateBindGroup(const rhi::BindGroupDesc& desc) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  auto* layout = static_cast<VulkanBindGroupLayout*>(desc.layout);
  auto group = base::MakeUnique<VulkanBindGroup>();
  group->layout = layout;
  if (layout->bindless) {
    base::Vector<VkDescriptorPoolSize> sizes;
    for (size_t b = 0; b < layout->types.size(); b++)
      sizes.push_back({layout->types[b], layout->desc().bindings[b].count});
    VkDescriptorPoolCreateInfo pi{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    pi.maxSets = 1;
    pi.poolSizeCount = static_cast<u32>(sizes.size());
    pi.pPoolSizes = sizes.data();
    if (vkCreateDescriptorPool(native.device, &pi, nullptr, &group->pool) !=
        VK_SUCCESS)
      return nullptr;
    group->owns_pool = true;
    VkDescriptorSetAllocateInfo ai{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = group->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout->layout;
    if (vkAllocateDescriptorSets(native.device, &ai, &group->set) != VK_SUCCESS)
      return nullptr;
  } else {
    base::LockGuard<base::Mutex> lock(set_pool_mutex_);
    VkDescriptorSetAllocateInfo ai{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout->layout;
    for (VkDescriptorPool pool : set_pools_) {
      ai.descriptorPool = pool;
      if (vkAllocateDescriptorSets(native.device, &ai, &group->set) ==
          VK_SUCCESS) {
        group->pool = pool;
        break;
      }
    }
    if (!group->set) {
      ai.descriptorPool = GrowSetPool();
      if (!ai.descriptorPool ||
          vkAllocateDescriptorSets(native.device, &ai, &group->set) !=
              VK_SUCCESS)
        return nullptr;
      group->pool = ai.descriptorPool;
    }
  }
  UpdateBindGroup(&*group, desc.writes.data(),
                  static_cast<u32>(desc.writes.size()));
  return gpu::rhi::Release(group, this);
}

void VulkanDevice::UpdateBindGroup(rhi::BindGroup* group,
                                   const rhi::BindingWrite* writes,
                                   u32 count) {
  auto* g = static_cast<VulkanBindGroup*>(group);
  const auto& bindings = g->layout->desc().bindings;
  base::Vector<VkWriteDescriptorSet> vk_writes(count);
  base::Vector<VkDescriptorImageInfo> images(count);
  base::Vector<VkDescriptorBufferInfo> buffers(count);
  u32 n = 0;
  for (u32 i = 0; i < count; i++) {
    for (size_t b = 0; b < bindings.size(); b++) {
      if (bindings[b].binding != writes[i].binding)
        continue;
      FillWrite(g->layout->types[b], writes[i], vk_writes[n], images[n],
                buffers[n]);
      vk_writes[n].dstSet = g->set;
      n++;
      break;
    }
  }
  if (n)
    vkUpdateDescriptorSets(native.device, n, vk_writes.data(), 0, nullptr);
}

rhi::PipelineLayout* VulkanDevice::CreatePipelineLayout(
    const rhi::PipelineLayoutDesc& desc) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kShaderCache);
  auto layout = base::MakeUnique<VulkanPipelineLayout>(desc);
  base::Vector<VkDescriptorSetLayout> sets;
  for (rhi::BindGroupLayout* g : desc.groups)
    sets.push_back(g ? static_cast<VulkanBindGroupLayout*>(g)->layout
                     : VK_NULL_HANDLE);
  layout->push_stages = ToVkStages(desc.push_constant_stages);
  VkPushConstantRange range{layout->push_stages, 0, desc.push_constant_bytes};
  VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  li.setLayoutCount = static_cast<u32>(sets.size());
  li.pSetLayouts = sets.data();
  li.pushConstantRangeCount = desc.push_constant_bytes ? 1 : 0;
  li.pPushConstantRanges = &range;
  if (vkCreatePipelineLayout(native.device, &li, nullptr, &layout->layout) !=
      VK_SUCCESS)
    return nullptr;
  return gpu::rhi::Release(layout, this);
}

rhi::Pipeline* VulkanDevice::CreateGraphicsPipeline(
    const rhi::GraphicsPipelineDesc& desc) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kShaderCache);
  DELTA_ZONE("vk.create_graphics_pipeline");
  const ui::ShaderCompilation compilation;
  auto* layout = static_cast<VulkanPipelineLayout*>(desc.layout);
  VkDevice dev = native.device;
  VkShaderModule modules[3] = {};
  VkPipelineShaderStageCreateInfo stages[3]{};
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required[3]{};
  u32 stage_count = 0;
  auto add_stage = [&](const rhi::ShaderCode& code,
                       VkShaderStageFlagBits stage) {
    if (code.empty())
      return true;
    VkShaderModule m = MakeModule(dev, code);
    if (!m)
      return false;
    NoteLocalMemory(code);
    modules[stage_count] = m;
    stages[stage_count] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[stage_count].stage = stage;
    stages[stage_count].module = m;
    stages[stage_count].pName = "main";
    PinSubgroupSize(stages[stage_count], required[stage_count]);
    stage_count++;
    return true;
  };
  bool ok = add_stage(desc.vertex, desc.mesh ? VK_SHADER_STAGE_MESH_BIT_EXT
                                             : VK_SHADER_STAGE_VERTEX_BIT) &&
            add_stage(desc.geometry, VK_SHADER_STAGE_GEOMETRY_BIT) &&
            add_stage(desc.fragment, VK_SHADER_STAGE_FRAGMENT_BIT);

  base::Vector<VkVertexInputBindingDescription> binds;
  for (size_t i = 0; i < desc.vertex_buffers.size(); i++)
    binds.push_back({static_cast<u32>(i), desc.vertex_buffers[i].stride,
                     desc.vertex_buffers[i].per_instance
                         ? VK_VERTEX_INPUT_RATE_INSTANCE
                         : VK_VERTEX_INPUT_RATE_VERTEX});
  base::Vector<VkVertexInputAttributeDescription> attrs;
  for (const auto& a : desc.vertex_attributes)
    attrs.push_back({a.location, a.buffer, ToVkFormat(a.format), a.offset});
  VkPipelineVertexInputStateCreateInfo vi{
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  vi.vertexBindingDescriptionCount = static_cast<u32>(binds.size());
  vi.pVertexBindingDescriptions = binds.data();
  vi.vertexAttributeDescriptionCount = static_cast<u32>(attrs.size());
  vi.pVertexAttributeDescriptions = attrs.data();
  VkPipelineInputAssemblyStateCreateInfo ia{
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  ia.topology = ToVkTopology(desc.topology);
  ia.primitiveRestartEnable = desc.primitive_restart ? VK_TRUE : VK_FALSE;
  VkPipelineViewportStateCreateInfo vp{
      VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  vp.viewportCount = 1;
  vp.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rs{
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rs.polygonMode = VK_POLYGON_MODE_FILL;
  rs.cullMode = static_cast<VkCullModeFlags>(desc.cull);
  rs.frontFace = desc.front_ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                                : VK_FRONT_FACE_CLOCKWISE;
  rs.lineWidth = 1.0f;
  rs.depthClampEnable = desc.depth_clamp ? VK_TRUE : VK_FALSE;
  rs.depthBiasEnable = desc.depth_bias_constant != 0 ||
                       desc.depth_bias_slope != 0;
  rs.depthBiasConstantFactor = desc.depth_bias_constant;
  rs.depthBiasSlopeFactor = desc.depth_bias_slope;
  rs.depthBiasClamp = desc.depth_bias_clamp;
  VkPipelineMultisampleStateCreateInfo ms{
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineDepthStencilStateCreateInfo ds{
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  ds.depthTestEnable = desc.depth_test ? VK_TRUE : VK_FALSE;
  ds.depthWriteEnable = desc.depth_write ? VK_TRUE : VK_FALSE;
  ds.depthCompareOp = ToVkCompare(desc.depth_compare);
  ds.stencilTestEnable = desc.stencil_test ? VK_TRUE : VK_FALSE;
  ds.front = ToVkStencil(desc.stencil_front);
  ds.back = ToVkStencil(desc.stencil_back);
  VkPipelineColorBlendAttachmentState att[8]{};
  for (u32 i = 0; i < desc.color_count && i < 8; i++) {
    const rhi::BlendAttachment& b = desc.blend[i];
    att[i].blendEnable = b.enable ? VK_TRUE : VK_FALSE;
    att[i].srcColorBlendFactor = ToVkBlendFactor(b.src_color);
    att[i].dstColorBlendFactor = ToVkBlendFactor(b.dst_color);
    att[i].colorBlendOp = ToVkBlendOp(b.color_op);
    att[i].srcAlphaBlendFactor = ToVkBlendFactor(b.src_alpha);
    att[i].dstAlphaBlendFactor = ToVkBlendFactor(b.dst_alpha);
    att[i].alphaBlendOp = ToVkBlendOp(b.alpha_op);
    att[i].colorWriteMask = b.write_mask;
  }
  VkPipelineColorBlendStateCreateInfo cb{
      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  cb.attachmentCount = desc.color_count;
  cb.pAttachments = att;
  const VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                VK_DYNAMIC_STATE_SCISSOR,
                                VK_DYNAMIC_STATE_BLEND_CONSTANTS};
  VkPipelineDynamicStateCreateInfo dy{
      VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dy.dynamicStateCount = 3;
  dy.pDynamicStates = dyn;
  VkFormat formats[8];
  for (u32 i = 0; i < desc.color_count && i < 8; i++)
    formats[i] = ToVkFormat(desc.color_formats[i]);
  VkPipelineRenderingCreateInfo rci{
      VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  rci.colorAttachmentCount = desc.color_count;
  rci.pColorAttachmentFormats = formats;
  rci.depthAttachmentFormat = ToVkFormat(desc.depth_format);
  rci.stencilAttachmentFormat = ToVkFormat(desc.stencil_format);
  VkGraphicsPipelineCreateInfo pi{
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  pi.pNext = &rci;
  pi.stageCount = stage_count;
  pi.pStages = stages;
  pi.pVertexInputState = desc.mesh ? nullptr : &vi;
  pi.pInputAssemblyState = desc.mesh ? nullptr : &ia;
  pi.pViewportState = &vp;
  pi.pRasterizationState = &rs;
  pi.pMultisampleState = &ms;
  pi.pDepthStencilState = &ds;
  pi.pColorBlendState = &cb;
  pi.pDynamicState = &dy;
  pi.layout = layout->layout;
  if (get_executable_statistics)
    pi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
  auto pipeline = base::MakeUnique<VulkanPipeline>();
  pipeline->layout = layout;
  pipeline->bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
  VkResult r = VK_ERROR_UNKNOWN;
  const u64 started = NowNs();
  u64 vram_before = 0;
  if (ok) {
    ScopeNs t(&g_stats.ns_pipe_build);
    const PipeTraceScope trace("graphics");
    vram_before = vram_trace_ ? NvmlProcessUsage(true) : 0;
    r = vkCreateGraphicsPipelines(dev, native.pipeline_cache, 1, &pi, nullptr,
                                  &pipeline->pipeline);
    g_stats.pipe_build_n++;
  }
  for (u32 i = 0; i < stage_count; i++)
    vkDestroyShaderModule(dev, modules[i], nullptr);
  if (r != VK_SUCCESS) {
    BASE_LOGI("gpuvk", "graphics pipeline failed: {}", (int)r);
    return nullptr;
  }
  if (vram_trace_) {
    const u64 id = hash::Fnv1a64(desc.vertex.words, desc.vertex.count * 4);
    const char* what = desc.mesh ? "mesh pipeline" : "graphics pipeline";
    TraceVramGrowth(what, vram_before, id);
    TraceUntrackedVram(what, id);
  }
  if (get_executable_statistics)
    ReadPipelineStats(pipeline->pipeline,
                     hash::Fnv1a64(desc.vertex.words, desc.vertex.count * 4),
                     desc.vertex.count);
  last_pipeline_build_ns_ = NowNs();
  SaveAfterSlowBuild(started);
  if (desc.name)
    SetName(&*pipeline, desc.name);
  return gpu::rhi::Release(pipeline, this);
}

rhi::Pipeline* VulkanDevice::CreateComputePipeline(
    const rhi::ComputePipelineDesc& desc) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kShaderCache);
  DELTA_ZONE("vk.create_compute_pipeline");
  const ui::ShaderCompilation compilation;
  auto* layout = static_cast<VulkanPipelineLayout*>(desc.layout);
  VkShaderModule module = MakeModule(native.device, desc.code);
  if (!module)
    return nullptr;
  NoteLocalMemory(desc.code);
  VkComputePipelineCreateInfo ci{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  ci.stage.module = module;
  ci.stage.pName = "main";
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required{};
  PinSubgroupSize(ci.stage, required);
  ci.layout = layout->layout;
  if (desc.dispatch_base)
    ci.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
  if (get_executable_statistics)
    ci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
  auto pipeline = base::MakeUnique<VulkanPipeline>();
  pipeline->layout = layout;
  pipeline->bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
  const u64 started = NowNs();
  VkResult r;
  u64 vram_before = 0;
  {
    const PipeTraceScope trace("compute");
    vram_before = vram_trace_ ? NvmlProcessUsage(true) : 0;
    r = vkCreateComputePipelines(native.device, native.pipeline_cache, 1, &ci,
                                 nullptr, &pipeline->pipeline);
  }
  vkDestroyShaderModule(native.device, module, nullptr);
  if (r != VK_SUCCESS) {
    BASE_LOGI("gpuvk", "compute pipeline failed: {}", (int)r);
    return nullptr;
  }
  TraceVramGrowth("compute pipeline", vram_before,
                  hash::Fnv1a64(desc.code.words, desc.code.count * 4));
  TraceUntrackedVram("compute pipeline", desc.code.count);
  if (get_executable_statistics)
    ReadPipelineStats(pipeline->pipeline,
                     hash::Fnv1a64(desc.code.words, desc.code.count * 4),
                     desc.code.count);
  last_pipeline_build_ns_ = NowNs();
  SaveAfterSlowBuild(started);
  if (desc.name)
    SetName(&*pipeline, desc.name);
  return gpu::rhi::Release(pipeline, this);
}

rhi::TimestampPool* VulkanDevice::CreateTimestampPool(u32 count) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  auto pool = base::MakeUnique<VulkanTimestampPool>();
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = count;
  if (vkCreateQueryPool(native.device, &qi, nullptr, &pool->pool) != VK_SUCCESS)
    return nullptr;
  pool->count = count;
  return gpu::rhi::Release(pool, this);
}

rhi::CommandList* VulkanDevice::CreateCommandList() {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kCommands);
  auto list = base::MakeUnique<VulkanCommandList>(*this);
  VkCommandBufferAllocateInfo ai{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = command_pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  if (vkAllocateCommandBuffers(native.device, &ai, &list->cmd) != VK_SUCCESS)
    return nullptr;
  return gpu::rhi::Release(list, this);
}

void VulkanDevice::Destroy(rhi::Object* object) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  Forget(object);
  if (!object)
    return;
  VkDevice dev = native.device;
  if (auto* b = dynamic_cast<VulkanBuffer*>(object)) {
    if (b->desc().host_pointer && !b->placed) {
      memory_debug::ChangeImported(-static_cast<i64>(b->desc().size));
      host_memory::ForgetPinned(b->desc().host_pointer, b->desc().size);
    }
    rebar_used_.fetch_sub(b->rebar_bytes);
    Uncount(b->charge);
    vkDestroyBuffer(dev, b->buffer, nullptr);
    if (b->placed)
      ReleasePlaced(b->placed);
    else
      vkFreeMemory(dev, b->memory, nullptr);
    for (const VulkanBuffer::SparseBlock& block : b->blocks)
      vkFreeMemory(dev, block.memory, nullptr);
  } else if (auto* t = dynamic_cast<VulkanTexture*>(object)) {
    Uncount(t->charge);
    vkDestroyImage(dev, t->image, nullptr);
    images_.Free(*this, t->allocation);
  } else if (auto* v = dynamic_cast<VulkanView*>(object)) {
    vkDestroyImageView(dev, v->view, nullptr);
  } else if (auto* s = dynamic_cast<VulkanSampler*>(object)) {
    vkDestroySampler(dev, s->sampler, nullptr);
  } else if (auto* l = dynamic_cast<VulkanBindGroupLayout*>(object)) {
    vkDestroyDescriptorSetLayout(dev, l->layout, nullptr);
  } else if (auto* g = dynamic_cast<VulkanBindGroup*>(object)) {
    if (g->owns_pool) {
      vkDestroyDescriptorPool(dev, g->pool, nullptr);
    } else {
      base::LockGuard<base::Mutex> lock(set_pool_mutex_);
      vkFreeDescriptorSets(dev, g->pool, 1, &g->set);
    }
  } else if (auto* pl = dynamic_cast<VulkanPipelineLayout*>(object)) {
    vkDestroyPipelineLayout(dev, pl->layout, nullptr);
  } else if (auto* p = dynamic_cast<VulkanPipeline*>(object)) {
    vkDestroyPipeline(dev, p->pipeline, nullptr);
  } else if (auto* q = dynamic_cast<VulkanTimestampPool*>(object)) {
    vkDestroyQueryPool(dev, q->pool, nullptr);
  }
  delete object;
}

bool VulkanDevice::CopyAfter(rhi::Buffer* src,
                             u64 src_offset,
                             rhi::Buffer* dst,
                             u64 dst_offset,
                             u64 bytes,
                             u64 after) {
  if (!side_queue_ || !src || !dst || !bytes)
    return false;
  rhi::write_journal::Record(dst, dst_offset, bytes, 'a');
  const base::LockGuard<base::Mutex> lock(side_mutex_);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkResetCommandBuffer(side_cmd_, 0);
  vkBeginCommandBuffer(side_cmd_, &bi);
  const VkBufferCopy region{src_offset, dst_offset, bytes};
  vkCmdCopyBuffer(side_cmd_, static_cast<VulkanBuffer*>(src)->buffer,
                  static_cast<VulkanBuffer*>(dst)->buffer, 1, &region);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(side_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                       nullptr);
  vkEndCommandBuffer(side_cmd_);
  const uint64_t wait_value = after;
  VkTimelineSemaphoreSubmitInfo ti{
      VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  ti.waitSemaphoreValueCount = 1;
  ti.pWaitSemaphoreValues = &wait_value;
  const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &ti;
  si.waitSemaphoreCount = 1;
  si.pWaitSemaphores = &timeline_;
  si.pWaitDstStageMask = &stage;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &side_cmd_;
  vkResetFences(native.device, 1, &side_fence_);
  VkResult r = vkQueueSubmit(side_queue_, 1, &si, side_fence_);
  if (r == VK_SUCCESS)
    r = vkWaitForFences(native.device, 1, &side_fence_, VK_TRUE, ~0ull);
  return r == VK_SUCCESS;
}

bool VulkanDevice::CommitSparse(rhi::Buffer* buffer, u64 offset, u64 bytes) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  auto* b = static_cast<VulkanBuffer*>(buffer);
  const u64 page = caps_.sparse_page;
  if (!b || !b->desc().sparse || !page || !bytes ||
      offset + bytes > b->desc().size)
    return false;
  FreeRetiredSparse();
  constexpr u64 kBlock = 64ull << 20;
  base::Vector<VkSparseMemoryBind> binds;
  bool complete = true;
  // Pages a decommit unbound are reused first, then the tail of a block.
  u32 at_block = 0;
  for (u64 at = offset & ~(page - 1); at < offset + bytes; at += page) {
    if (b->committed.find(at) != b->committed.end())
      continue;
    while (at_block < b->blocks.size()) {
      const VulkanBuffer::SparseBlock& k = b->blocks[at_block];
      if (k.memory && (!k.free.empty() || k.used + page <= kBlock))
        break;
      at_block++;
    }
    if (at_block == b->blocks.size()) {
      if (!VramFits(kBlock)) {
        static int n = 0;
        if (n++ < 4)
          BASE_LOGI("gpuvk", "sparse commit refused: VRAM budget nearly spent");
        complete = false;
        break;
      }
      VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      VkMemoryAllocateFlagsInfo flags{
          VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
      if (b->address()) {
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        ai.pNext = &flags;
      }
      ai.allocationSize = kBlock;
      ai.memoryTypeIndex = b->memory_type;
      VkDeviceMemory memory;
      if (vkAllocateMemory(native.device, &ai, nullptr, &memory) !=
          VK_SUCCESS) {
        complete = false;
        break;
      }
      // A slot a freed block left takes the new one.
      at_block = 0;
      while (at_block < b->blocks.size() && b->blocks[at_block].memory)
        at_block++;
      if (at_block == b->blocks.size())
        b->blocks.push_back({});
      b->blocks[at_block].memory = memory;
      Count(b->charge, b->desc().pool, IsVram(b->memory_type), kBlock);
      b->debug_memory.AddBacking(kBlock);
    }
    VulkanBuffer::SparseBlock& k = b->blocks[at_block];
    u64 memory_offset;
    if (!k.free.empty()) {
      memory_offset = k.free.back();
      k.free.pop_back();
    } else {
      memory_offset = k.used;
      k.used += page;
    }
    k.live++;
    VkSparseMemoryBind bind{};
    bind.resourceOffset = at;
    bind.size = page;
    bind.memory = k.memory;
    bind.memoryOffset = memory_offset;
    b->committed[at] = {at_block, memory_offset};
    b->debug_memory.AddLive(page);
    binds.push_back(bind);
  }
  if (binds.empty())
    return complete;
  return BindSparse(b, binds, false) && complete;
}

u64 VulkanDevice::DecommitSparse(rhi::Buffer* buffer, u64 offset, u64 bytes) {
  auto* b = static_cast<VulkanBuffer*>(buffer);
  const u64 page = caps_.sparse_page;
  if (!b || !b->desc().sparse || !page || offset + bytes > b->desc().size)
    return 0;
  base::Vector<VkSparseMemoryBind> binds;
  const u64 end = (offset + bytes) & ~(page - 1);
  for (u64 at = (offset + page - 1) & ~(page - 1); at < end; at += page) {
    const auto found = b->committed.find(at);
    if (found == b->committed.end())
      continue;
    VkSparseMemoryBind bind{};
    bind.resourceOffset = at;
    bind.size = page;
    binds.push_back(bind);
    VulkanBuffer::SparseBlock& k = b->blocks[found->second.block];
    k.free.push_back(found->second.offset);
    k.live--;
    b->committed.erase(found);
    b->debug_memory.SubLive(page);
  }
  if (binds.empty() || !BindSparse(b, binds, true))
    return 0;
  // An empty block is freed once the unbind has run; its pages are not
  // handed out again before then.
  constexpr u64 kBlock = 64ull << 20;
  for (VulkanBuffer::SparseBlock& k : b->blocks) {
    if (!k.memory || k.live)
      continue;
    sparse_frees_.push_back({k.memory, sparse_value_});
    Uncount(b->charge, kBlock);
    b->debug_memory.SubBacking(kBlock);
    k = {};
  }
  return binds.size() * page;
}

bool VulkanDevice::SparseBacking(rhi::Buffer* buffer,
                                 u64 offset,
                                 u32* block,
                                 u32* pages) {
  auto* b = static_cast<VulkanBuffer*>(buffer);
  if (!b || !b->desc().sparse)
    return false;
  const auto found = b->committed.find(offset);
  if (found == b->committed.end())
    return false;
  *block = found->second.block;
  *pages = b->blocks[found->second.block].live;
  return true;
}

// Binds in queue order after the earlier binds; `after_submitted` also waits
// for the work submitted so far, so an unbind never pulls memory from under
// it. The next submit waits for the bind.
bool VulkanDevice::BindSparse(VulkanBuffer* b,
                              const base::Vector<VkSparseMemoryBind>& binds,
                              bool after_submitted) {
  DELTA_ZONE("vk.bind_sparse");
  VkSparseBufferMemoryBindInfo buffer_binds{
      b->buffer, static_cast<u32>(binds.size()), binds.data()};
  base::LockGuard<base::Mutex> lock(queue_mutex);
  const VkSemaphore waits[2] = {sparse_timeline_, timeline_};
  const uint64_t wait_values[2] = {sparse_value_, submitted_};
  const uint64_t signal = sparse_value_ + 1;
  const u32 wait_count = after_submitted && submitted_ ? 2 : 1;
  VkTimelineSemaphoreSubmitInfo ti{
      VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  ti.waitSemaphoreValueCount = wait_count;
  ti.pWaitSemaphoreValues = wait_values;
  ti.signalSemaphoreValueCount = 1;
  ti.pSignalSemaphoreValues = &signal;
  VkBindSparseInfo info{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
  info.pNext = &ti;
  info.waitSemaphoreCount = wait_count;
  info.pWaitSemaphores = waits;
  info.signalSemaphoreCount = 1;
  info.pSignalSemaphores = &sparse_timeline_;
  info.bufferBindCount = 1;
  info.pBufferBinds = &buffer_binds;
  if (vkQueueBindSparse(native.queue, 1, &info, VK_NULL_HANDLE) != VK_SUCCESS)
    return false;
  sparse_value_ = signal;
  return true;
}

void VulkanDevice::FreeRetiredSparse(bool all) {
  if (sparse_frees_.empty())
    return;
  uint64_t done = ~0ull;
  if (!all)
    vkGetSemaphoreCounterValue(native.device, sparse_timeline_, &done);
  u32 kept = 0;
  for (const auto& [memory, value] : sparse_frees_) {
    if (value <= done)
      vkFreeMemory(native.device, memory, nullptr);
    else
      sparse_frees_[kept++] = {memory, value};
  }
  sparse_frees_.resize(kept);
}

void VulkanDevice::SetName(rhi::Object* object, const char* name) {
  if (!set_object_name || !object || !name)
    return;
  VkObjectType type = VK_OBJECT_TYPE_UNKNOWN;
  u64 handle = 0;
  if (auto* b = dynamic_cast<VulkanBuffer*>(object)) {
    type = VK_OBJECT_TYPE_BUFFER;
    handle = reinterpret_cast<u64>(b->buffer);
  } else if (auto* t = dynamic_cast<VulkanTexture*>(object)) {
    type = VK_OBJECT_TYPE_IMAGE;
    handle = reinterpret_cast<u64>(t->image);
  } else if (auto* p = dynamic_cast<VulkanPipeline*>(object)) {
    type = VK_OBJECT_TYPE_PIPELINE;
    handle = reinterpret_cast<u64>(p->pipeline);
  } else {
    return;
  }
  VkDebugUtilsObjectNameInfoEXT info{
      VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
  info.objectType = type;
  info.objectHandle = handle;
  info.pObjectName = name;
  set_object_name(native.device, &info);
}

bool VulkanDevice::SupportsFormat(rhi::Format format, u32 usage) const {
  VkFormatProperties props;
  vkGetPhysicalDeviceFormatProperties(native.phys, ToVkFormat(format), &props);
  const VkFormatFeatureFlags f = props.optimalTilingFeatures;
  if ((usage & rhi::kTextureSampled) &&
      !(f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
    return false;
  if ((usage & rhi::kTextureStorage) &&
      !(f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
    return false;
  if ((usage & rhi::kTextureColorTarget) &&
      !(f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))
    return false;
  if ((usage & rhi::kTextureDepthTarget) &&
      !(f & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))
    return false;
  if ((usage & rhi::kTextureCopySrc) && !(f & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
      !(f & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT))
    return false;
  return true;
}

bool VulkanDevice::SupportsBlit(rhi::Format src, rhi::Format dst) const {
  VkFormatProperties s, d;
  vkGetPhysicalDeviceFormatProperties(native.phys, ToVkFormat(src), &s);
  vkGetPhysicalDeviceFormatProperties(native.phys, ToVkFormat(dst), &d);
  return (s.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
         (d.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
}


void VulkanDevice::QueryMemoryBudget(u64* used, u64* budget) const {
  *used = *budget = 0;
  if (!memory_budget_)
    return;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT b{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &b};
  vkGetPhysicalDeviceMemoryProperties2(native.phys, &props);
  for (u32 i = 0; i < props.memoryProperties.memoryHeapCount; i++)
    if (props.memoryProperties.memoryHeaps[i].flags &
        VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      *used += b.heapUsage[i];
      *budget += b.heapBudget[i];
    }
  const u64 process = NvmlProcessUsage();
  *used = base::Max(*used, process);
  const u64 device = NvmlDeviceUsage();
  if (limits_.device_cap && device) {
    const u64 others = device > process ? device - process : 0;
    // 0 would read as "no budget known".
    *budget = base::Min(*budget, limits_.device_cap > others
                                     ? limits_.device_cap - others
                                     : 1);
  }
}

// Applies the renderer's limits. The driver's budget counts every process on
// the GPU; the headroom keeps room for the driver, because running VRAM dry
// can wedge the GPU for the whole machine.
bool VulkanDevice::VramFits(u64 bytes) const {
  if (limits_.vram_cap && VramHeld() + bytes > limits_.vram_cap)
    return false;
  // Emulating a split, the driver's figures are for the whole shared heap.
  if (limits_.emulate_split)
    return true;
  // Querying the driver costs about 10 us; between queries, this device's
  // own allocations move the figure.
  base::LockGuard<base::Mutex> lock(fits_mutex_);
  const u64 now = NowNs(), held = VramHeld();
  if (!fits_ns_ || now - fits_ns_ > 1'000'000) {
    QueryMemoryBudget(&fits_used_, &fits_budget_);
    fits_ns_ = now;
    fits_held_ = held;
  }
  const u64 used = fits_used_ + held > fits_held_
                       ? fits_used_ + held - fits_held_
                       : 0;
  return !fits_budget_ || used + bytes + limits_.vram_headroom <= fits_budget_;
}

void VulkanDevice::TraceVramGrowth(const char* what, u64 before, u64 id) {
  if (!vram_trace_)
    return;
  const u64 after = NvmlProcessUsage(true);
  if (after >= before + (16ull << 20))
    BASE_LOGI("vramtrace", "{} {:016x} grew process VRAM by {} MiB", what,
              (unsigned long long)id, (after - before) >> 20);
}

void VulkanDevice::TraceUntrackedVram(const char* what, u64 detail) {
  if (!vram_trace_)
    return;
  const u64 used = NvmlProcessUsage(true), held = VramHeld();
  const u64 untracked = used > held ? used - held : 0;
  if (untracked < untracked_seen_ + (32ull << 20)) {
    untracked_seen_ = base::Max(untracked_seen_, untracked);
    return;
  }
  BASE_LOGI("vramtrace", "untracked {} MiB (+{} MiB) after {} {:#x}",
            untracked >> 20, (untracked - untracked_seen_) >> 20, what, detail);
  untracked_seen_ = untracked;
}

void VulkanDevice::ReadPipelineStats(VkPipeline pipeline,
                                    u64 code_hash,
                                    u64 code_words) {
  VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
  info.pipeline = pipeline;
  VkPipelineExecutablePropertiesKHR props[4];
  for (auto& p : props)
    p = {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR};
  u32 n = 4;
  if (get_executable_properties(native.device, &info, &n, props) < 0)
    return;
  u64 local = 0;
  for (u32 e = 0; e < n; e++) {
    VkPipelineExecutableInfoKHR exe{
        VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
    exe.pipeline = pipeline;
    exe.executableIndex = e;
    u32 count = 0;
    get_executable_statistics(native.device, &exe, &count, nullptr);
    base::Vector<VkPipelineExecutableStatisticKHR> stats(count);
    for (auto& s : stats)
      s = {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR};
    if (get_executable_statistics(native.device, &exe, &count, stats.data()) <
        0)
      continue;
    for (const auto& s : stats)
      if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR &&
          !std::strcmp(s.name, "Local Memory Size"))
        // The driver sets bit 36; the low word is the bytes per thread.
        local = base::Max<u64>(local, s.value.u64 & 0xFFFFFFFF);
    base::String line;
    for (u32 i = 0; i < count; i++) {
      const auto& s = stats[i];
      switch (s.format) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
          base::FormatTo(line, " {}={}", s.name, (u32)s.value.b32);
          break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
          base::FormatTo(line, " {}={}", s.name, (long long)s.value.i64);
          break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
          base::FormatTo(line, " {}={}", s.name,
                         (unsigned long long)s.value.u64);
          break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
          base::FormatTo(line, " {}={:.2f}", s.name, s.value.f64);
          break;
        default:
          break;
      }
    }
    BASE_LOGI("pipestats", "{} {:016x} {} words:{}", props[e].name,
              (unsigned long long)code_hash, (unsigned long long)code_words,
              line.c_str());
  }
  ChargeLocalMemory(local, "spills and arrays");
}

void VulkanDevice::NoteLocalMemory(const rhi::ShaderCode& code) {
  if (!resident_threads_)
    return;
  const char* largest = "";
  const u64 bytes = PrivateArrayBytes(code, &largest);
  if (vram_trace_ && bytes >= 1024)
    BASE_LOGI("vramtrace",
              "module {:016x} ({} words): {} bytes of private arrays per "
              "invocation, largest '{}'",
              (unsigned long long)hash::Fnv1a64(code.words, code.count * 4),
              (unsigned long long)code.count, bytes, largest);
  ChargeLocalMemory(bytes, largest);
}

void VulkanDevice::ChargeLocalMemory(u64 bytes, const char* what) {
  if (!resident_threads_)
    return;
  base::LockGuard<base::Mutex> lock(local_mutex_);
  if (bytes <= local_bytes_)
    return;
  local_bytes_ = bytes;
  ChargeTo(local_charge_, true, bytes * resident_threads_);
  BASE_LOGI("gpuvk",
            "shader with {} bytes of local memory per invocation ({}): the "
            "driver reserves ~{} MiB of VRAM for it",
            bytes, what, (bytes * resident_threads_) >> 20);
}

void VulkanDevice::ChargeTo(rhi::MemoryCharge& charge, bool vram, u64 bytes) {
  if (charge.bytes > bytes) {
    Uncount(charge, charge.bytes - bytes);
  } else if (bytes > charge.bytes) {
    Count(charge, 0, vram, bytes - charge.bytes);
  }
}

bool VulkanDevice::CountsAsVram(u32 memory_type, bool refused) const {
  return IsVram(memory_type) && !(refused && limits_.emulate_split);
}

bool VulkanDevice::IsVram(u32 memory_type) const {
  return memory_type < memory_properties.memoryTypeCount &&
         (memory_properties.memoryTypes[memory_type].propertyFlags &
          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
}

u64 VulkanDevice::Submit(rhi::CommandList* const* lists, u32 count) {
  DELTA_ZONE("vk.submit");
  TraceUntrackedVram("submit", count);
  base::Vector<VkCommandBuffer> cmds(count);
  for (u32 i = 0; i < count; i++)
    cmds[i] = static_cast<VulkanCommandList*>(lists[i])->cmd;
  base::LockGuard<base::Mutex> lock(queue_mutex);
  const uint64_t value = submitted_ + 1;
  VkTimelineSemaphoreSubmitInfo ti{
      VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  ti.signalSemaphoreValueCount = 1;
  ti.pSignalSemaphoreValues = &value;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &ti;
  const uint64_t sparse = sparse_value_;
  const VkPipelineStageFlags sparse_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  if (sparse != sparse_waited_) {
    ti.waitSemaphoreValueCount = 1;
    ti.pWaitSemaphoreValues = &sparse;
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &sparse_timeline_;
    si.pWaitDstStageMask = &sparse_stage;
  }
  si.commandBufferCount = count;
  si.pCommandBuffers = cmds.data();
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &timeline_;
  const VkResult r = vkQueueSubmit(native.queue, 1, &si, VK_NULL_HANDLE);
  if (r != VK_SUCCESS) {
    BASE_LOGI("gpuvk", "vkQueueSubmit failed: {}", (int)r);
    ReportDeviceLoss();
    return submitted_;
  }
  sparse_waited_ = sparse;
  submitted_ = value;
  return value;
}

bool VulkanDevice::IsComplete(u64 submission) {
  uint64_t value = 0;
  if (vkGetSemaphoreCounterValue(native.device, timeline_, &value) !=
      VK_SUCCESS)
    return false;
  return value >= submission;
}

bool VulkanDevice::Wait(u64 submission, u64 timeout_ns) {
  DELTA_ZONE("vk.wait");
  if (submission > submitted_ && timeout_ns > 1'000'000'000ull) {
    static base::Atomic<u32> shown{0};
    if (shown.fetch_add(1) < 8)
      BASE_LOGW("gpuvk",
                "waiting for submission {} but only {} were submitted: "
                "nothing will signal it",
                (unsigned long long)submission,
                (unsigned long long)submitted_);
  }
  VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wi.semaphoreCount = 1;
  wi.pSemaphores = &timeline_;
  const uint64_t value = submission;
  wi.pValues = &value;
  const VkResult r = vkWaitSemaphores(native.device, &wi, timeout_ns);
  if (r == VK_ERROR_DEVICE_LOST)
    ReportDeviceLoss();
  return r == VK_SUCCESS;
}

void VulkanDevice::WaitIdle() {
  DELTA_ZONE("vk.wait_idle");
  base::LockGuard<base::Mutex> lock(queue_mutex);
  vkQueueWaitIdle(native.queue);
}

bool VulkanDevice::ReadTimestamps(rhi::TimestampPool* pool,
                                  u32 first,
                                  u32 count,
                                  u64* out) {
  auto* p = static_cast<VulkanTimestampPool*>(pool);
  return vkGetQueryPoolResults(native.device, p->pool, first, count,
                               count * sizeof(u64), out, sizeof(u64),
                               VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
}

void VulkanDevice::PinSubgroupSize(
    VkPipelineShaderStageCreateInfo& stage,
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo& required) const {
  if (!(pinned_subgroup_stages_ & stage.stage))
    return;
  required = {
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  required.requiredSubgroupSize = caps_.subgroup_size;
  stage.pNext = &required;
}

void VulkanDevice::SavePipelineCache(bool force) {
  if (pipeline_cache_path_.empty() || !native.pipeline_cache)
    return;
  if (force) {
    while (cache_saving_.load())
      base::YieldCurrentThread();
  } else if (cache_saving_.load()) {
    return;
  }
  const u64 now = NowNs();
  const u64 last_build = last_pipeline_build_ns_.load();
  if (!force && last_build <= last_cache_write_ns_)
    return;
  if (!force && now - last_build < 3000000000ull &&
      now - last_cache_write_ns_ < 60000000000ull)
    return;
  last_cache_write_ns_ = now;
  if (force) {
    WritePipelineCache(true);
    return;
  }
  cache_saving_.store(true);
  guest::SpawnThread("vk_rhi_device", [this] {
    WritePipelineCache(false);
    cache_saving_.store(false);
  });
}

void VulkanDevice::SaveAfterSlowBuild(u64 started) {
  const u64 now = NowNs();
  if (now - started < 1000000000ull || pipeline_cache_path_.empty() ||
      !native.pipeline_cache)
    return;
  save_requested_.store(true);
  if (cache_saving_.exchange(true))
    return;
  last_cache_write_ns_ = now;
  guest::SpawnThread("vk_rhi_device", [this] {
    for (;;) {
      while (save_requested_.exchange(false))
        WritePipelineCache(false);
      cache_saving_.store(false);
      if (!save_requested_.load() || cache_saving_.exchange(true))
        return;
    }
  });
}

void VulkanDevice::WritePipelineCache(bool force) {
  size_t size = 0;
  if (vkGetPipelineCacheData(native.device, native.pipeline_cache, &size,
                             nullptr) != VK_SUCCESS ||
      !size)
    return;
  if (!force && size == last_cache_size_)
    return;
  last_cache_size_ = size;
  base::Vector<u8> blob(size);
  if (vkGetPipelineCacheData(native.device, native.pipeline_cache, &size,
                             blob.data()) != VK_SUCCESS)
    return;
  // Write then rename: a SIGKILL must not leave a torn cache file.
  const base::String tmp =
      base::Format("{}.{}.tmp", pipeline_cache_path_, ::getpid());
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f)
    return;
  const bool ok = std::fwrite(blob.data(), 1, size, f) == size;
  std::fclose(f);
  if (ok)
    std::rename(tmp.c_str(), pipeline_cache_path_.c_str());
  else
    ::unlink(tmp.c_str());
}

void VulkanDevice::Maintain() {
  SavePipelineCache(false);
  FreeRetiredSparse();
}

void VulkanDevice::ReportDeviceLoss() {
  {
    uint64_t done = 0, sparse_done = 0;
    vkGetSemaphoreCounterValue(native.device, timeline_, &done);
    vkGetSemaphoreCounterValue(native.device, sparse_timeline_, &sparse_done);
    BASE_LOGW("gpuvk",
              "queue state: submissions {} done of {}, sparse binds {} done "
              "of {} (next submit waits for {})",
              (unsigned long long)done, (unsigned long long)submitted_,
              (unsigned long long)sparse_done,
              (unsigned long long)sparse_value_,
              (unsigned long long)sparse_value_);
  }
  if (fault_reported_)
    return;
  fault_reported_ = true;
  VkDevice dev = native.device;
  if (native.checkpoints) {
    auto get = reinterpret_cast<PFN_vkGetQueueCheckpointDataNV>(
        vkGetDeviceProcAddr(dev, "vkGetQueueCheckpointDataNV"));
    if (get) {
      u32 count = 0;
      get(native.queue, &count, nullptr);
      base::Vector<VkCheckpointDataNV> points(
          count, {VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
      get(native.queue, &count, points.data());
      for (const auto& p : points) {
        const u64 marker = reinterpret_cast<uintptr_t>(p.pCheckpointMarker);
        BASE_LOGI("gpuvk", "  checkpoint stage={:#x} marker={:#x}",
                  u32(p.stage), (unsigned long long)marker);
        if (describe_checkpoint_)
          describe_checkpoint_(marker);
      }
    }
  }
  if (!native.device_fault)
    return;
  auto get_fault = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(
      vkGetDeviceProcAddr(dev, "vkGetDeviceFaultInfoEXT"));
  if (!get_fault)
    return;
  VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
  if (get_fault(dev, &counts, nullptr) < 0)
    return;
  base::Vector<VkDeviceFaultAddressInfoEXT> addrs(counts.addressInfoCount);
  base::Vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
  VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
  info.pAddressInfos = addrs.data();
  info.pVendorInfos = vendors.data();
  counts.vendorBinarySize = 0;
  get_fault(dev, &counts, &info);
  BASE_LOGI("gpuvk", "device fault: '{}' addrs={} vendor={}", info.description,
            counts.addressInfoCount, counts.vendorInfoCount);
  for (const auto& a : addrs)
    BASE_LOGI("gpuvk", "  fault addr type={} va={:#x} prec={:#x}",
              (int)a.addressType, (unsigned long long)a.reportedAddress,
              (unsigned long long)a.addressPrecision);
  for (const auto& v : vendors)
    BASE_LOGI("gpuvk", "  vendor '{}' code={:#x} data={:#x}", v.description,
              (unsigned long long)v.vendorFaultCode,
              (unsigned long long)v.vendorFaultData);
}

}  // namespace rhi_impl

base::UniquePointer<rhi::Device> CreateVulkanDevice(
    const VulkanOptions& options) {
  auto device = base::MakeUnique<VulkanDevice>();
  if (!device->Init(options))
    return nullptr;
  return device;
}

const NativeDevice& Native(rhi::Device* device) {
  return Impl(device).native;
}
VkBuffer Native(rhi::Buffer* b) {
  return b ? static_cast<VulkanBuffer*>(b)->buffer : VK_NULL_HANDLE;
}
VkImage Native(rhi::Texture* t) {
  return t ? static_cast<VulkanTexture*>(t)->image : VK_NULL_HANDLE;
}
VkImageView Native(rhi::TextureView* v) {
  return v ? static_cast<VulkanView*>(v)->view : VK_NULL_HANDLE;
}
VkSampler Native(rhi::Sampler* s) {
  return s ? static_cast<VulkanSampler*>(s)->sampler : VK_NULL_HANDLE;
}
VkDescriptorSetLayout Native(rhi::BindGroupLayout* l) {
  return l ? static_cast<VulkanBindGroupLayout*>(l)->layout : VK_NULL_HANDLE;
}
VkDescriptorSet Native(rhi::BindGroup* g) {
  return g ? static_cast<VulkanBindGroup*>(g)->set : VK_NULL_HANDLE;
}
VkPipelineLayout Native(rhi::PipelineLayout* l) {
  return l ? static_cast<VulkanPipelineLayout*>(l)->layout : VK_NULL_HANDLE;
}
VkPipeline Native(rhi::Pipeline* p) {
  return p ? static_cast<VulkanPipeline*>(p)->pipeline : VK_NULL_HANDLE;
}
VkCommandBuffer Native(rhi::CommandList* c) {
  return c ? static_cast<VulkanCommandList*>(c)->cmd : VK_NULL_HANDLE;
}

}  // namespace gpu::vk
