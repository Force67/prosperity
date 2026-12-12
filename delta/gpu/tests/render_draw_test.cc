#include <gtest/gtest.h>
#include <signal.h>
#include <algorithm>
#include <cstring>
#include "options/options.h"

#include "base/algorithm.h"
#include "base/containers/array.h"
#include "base/containers/vector.h"
#include "base/math/value_bounds.h"
#include "base/memory/bit_cast.h"
#include "base/strings/xstring.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/gcn/spirv/spv_emit.h"
#include "gpu/gcn/spirv/spv_post.h"
#include "gpu/ps4/cmd_processor.h"
#include "gpu/ps4/compute_dispatch.h"
#include "gpu/ps4/draw_state.h"
#include "gpu/ps4/pm4.h"
#include "gpu/ps4/render_queue.h"
#include "gpu/ps5/compute_dispatch.h"
#include "gpu/ps5/draw_state.h"
#include "gpu/ps5/guest_address.h"
#include "gpu/ps5/rdna/rdna_decode.h"
#include "gpu/ps5/rdna/rdna_resource.h"
#include "gpu/ps5/rdna/rdna_translate.h"
#include "gpu/ps5/shader_cache.h"
#include "gpu/render/memory/buffer_cache.h"
#include "gpu/render/compute/compute.h"
#include "gpu/render/compute/internal.h"
#include "gpu/render/device.h"
#include "gpu/render/draw/draw_recomp.h"
#include "gpu/render/frame.h"
#include "gpu/render/draw/index_convert.h"
#include "gpu/render/draw/index_upload.h"
#include "gpu/render/draw/mesh_args.h"
#include "gpu/render/draw/pipeline_cache.h"
#include "gpu/render/image/render_target.h"
#include "gpu/render/renderer.h"
#include "gpu/render/image/texture_cache.h"
#include "gpu/render/memory/upload_ring.h"
#include "gpu/write_tracker.h"
#include "host_memory/host_memory.h"

// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" void prosperity_gpu_end_of_pipe() {}
// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" bool prosperity_ps5_is_display_buffer(u64) {
  return false;
}

static bool FlushCsWritesLanded(gpu::render::Renderer& renderer) {
  return gpu::render::FlushCsWrites(renderer) &&
         gpu::render::SettleGuestWrites(0, ~0ull >> 1, "test");
}

TEST(RTargetResolution, RejectsContainedTextureWithDifferentGeometry) {
  constexpr u64 target_base = 0x81bda00000;
  constexpr u64 texture_base = 0x81bf000000;
  constexpr u64 page = texture_base >> gpu::render::kRtPageShift;
  ASSERT_EQ(gpu::render::g_rts.count(target_base), 0u);
  ASSERT_EQ(gpu::render::g_rt_pages.count(page), 0u);
  gpu::render::RTarget target;
  target.w = 3840;
  target.h = 2160;
  target.fmt = gpu::rhi::Format::kRGBA16Float;
  target.ever_rendered = true;
  target.last_frame = 100;
  gpu::render::g_rts[target_base] = target;
  gpu::render::g_rt_pages[page].push_back(target_base);

  EXPECT_EQ(gpu::render::ResolveSampledRT(texture_base, 820, 1440), 0u);
  EXPECT_EQ(gpu::render::ResolveSampledRT(target_base, 3840, 2160),
            target_base);
  EXPECT_EQ(gpu::render::ResolveSampledRT(texture_base, 3840, 2160),
            target_base);

  gpu::render::g_rt_pages.erase(page);
  gpu::render::g_rts.erase(target_base);
}

TEST(VkDraw, ConstantBufferBudgetAppliesAfterDeviceInitialization) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  if (gpu::render::g_ring.ubo_buf)
    GTEST_SKIP() << "Run this initialization test in a fresh renderer";
  base::OptionBase* budget = nullptr;
  base::OptionBase::VisitAll([&](const base::OptionBase* option) {
    if (std::strcmp(option->name(), "DELTA_GPU_UBORING_MB") == 0)
      budget = const_cast<base::OptionBase*>(option);
  });
  ASSERT_NE(budget, nullptr);
  ASSERT_TRUE(budget->SetFromString("512"));
  gpu::render::BeginFrame(renderer);
  const auto capacity = gpu::render::UboRingBytes();
  EXPECT_EQ(capacity,
            base::Min<u64>(
                512ull << 20,
                gpu::render::Device().caps().max_storage_buffer_range * 2));
  EXPECT_EQ(gpu::render::g_ring.ubo_buf, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ubo_map, nullptr);
  gpu::render::EndFrame(renderer, 0);
  gpu::render::BeginFrame(renderer);
  EXPECT_EQ(gpu::render::g_ring.ubo_buf, nullptr);
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0x7e040280, 0x7e0602f2,
                        0xf800080f, 0x03020100, 0xbf810000};
  const u32 cb_ps[4096] = {0xf4000100, 0xfa000000, 0x7e000204,
                           0x7e020280, 0x7e040280, 0x7e0602f2,
                           0xf800080f, 0x03020100, 0xbf810000};
  alignas(65536) static float constants[4096] = {.5f};
  alignas(65536) static base::Array<u8, 65536> target{};
  const u64 base = reinterpret_cast<u64>(constants);
  u32 user_data[32] = {u32(base), u32(base >> 32)};
  static const auto plain = gpu::rdna::Recompile({.vs_code = vs,
                                                  .ps_code = ps,
                                                  .vs_user_data = user_data,
                                                  .ps_user_data = user_data,
                                                  .ps_input_ena = 0,
                                                  .gl_clip_space = false,
                                                  .vs_user_sgprs = 8,
                                                  .ps_user_sgprs = 8});
  static const auto cbuf = gpu::rdna::Recompile({.vs_code = vs,
                                                 .ps_code = cb_ps,
                                                 .vs_user_data = user_data,
                                                 .ps_user_data = user_data,
                                                 .ps_input_ena = 0,
                                                 .gl_clip_space = false,
                                                 .vs_user_sgprs = 8,
                                                 .ps_user_sgprs = 8});
  ASSERT_TRUE(plain.ok);
  ASSERT_FALSE(plain.indirect_cbufs);
  ASSERT_TRUE(plain.vs_cbufs.empty());
  ASSERT_TRUE(plain.ps_cbufs.empty());
  ASSERT_TRUE(cbuf.ok);
  ASSERT_EQ(cbuf.ps_cbufs.size(), 1u);
  gpu::render::DrawInfo draw;
  draw.recomp = &plain;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  draw.prim_type = draw.vertex_count = 1;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.viewport_x_scale = draw.viewport_y_scale = 8;
  draw.viewport_x_offset = 4.5f;
  draw.viewport_y_offset = 8.5f;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  const u64 start = gpu::render::g_ring.ubo_offset;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.ubo_buf, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ubo_offset, start);
  ASSERT_TRUE(budget->SetFromString("1024"));
  EXPECT_EQ(gpu::render::UboRingBytes(), capacity);
  draw.recomp = &cbuf;
  draw.ps_addr = reinterpret_cast<u64>(cb_ps);
  base::CopyN(user_data, 32, draw.ps_user_data);
  draw.cbufs[0] = {base, sizeof(float)};
  draw.num_cbufs = 1;
  draw.viewport_x_offset = 8.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  ASSERT_NE(gpu::render::g_ring.ubo_map, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ubo_buf->desc().size, capacity);
  const u64 staged = gpu::render::g_ring.ubo_offset;
  EXPECT_GT(staged, start);
  draw.recomp = &plain;
  draw.ps_addr = reinterpret_cast<u64>(ps);
  draw.viewport_x_offset = 12.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.ubo_offset, staged);
  budget->Reset();
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  for (u32 x : {4u, 8u, 12u}) {
    const auto* pixel = slot.readback->mapped() + (8 * 16 + x) * 4;
    EXPECT_NEAR(pixel[0], x == 8 ? 128 : 255, 1);
    EXPECT_EQ(pixel[1], 0);
    EXPECT_EQ(pixel[2], 0);
    EXPECT_EQ(pixel[3], 255);
  }
}

TEST(VkDraw, RenderTargetVariantCanExceedCacheBudget) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  constexpr u64 base = 0x81f6000000;
  constexpr auto format = gpu::rhi::Format::kRGBA16Float;
  gpu::render::BeginFrame(renderer);
  auto* small = gpu::render::GetRT(base, 1280, 720, format);
  ASSERT_NE(small, nullptr);
  auto* small_texture = small->texture;
  auto* large = gpu::render::GetRT(base, 3840, 2160, format);
  ASSERT_NE(large, nullptr);
  EXPECT_EQ(large->w, 3840u);
  EXPECT_EQ(large->h, 2160u);
  auto* large_texture = large->texture;
  ASSERT_NE(large_texture, small_texture);
  small = gpu::render::GetRT(base, 1280, 720, format);
  ASSERT_NE(small, nullptr);
  EXPECT_EQ(small->texture, small_texture);
  large = gpu::render::GetRT(base, 3840, 2160, format);
  ASSERT_NE(large, nullptr);
  EXPECT_EQ(large->texture, large_texture);
  gpu::render::EndFrame(renderer, 0);
}

TEST(RenderQueue, ExecutesAcrossIdleWakesAndCommandWraparound) {
  gpu::ps4::RenderQueue queue;
  queue.Start(gpu::render::DefaultRenderer());
  u32 completed = 0;
  for (u32 batch = 0; batch < 256; ++batch) {
    for (u32 i = 0; i < 65; ++i) {
      const u32 expected = batch * 65 + i;
      queue.PushCall([&, expected] {
        EXPECT_EQ(completed, expected);
        ++completed;
      });
    }
    queue.Drain();
    EXPECT_EQ(completed, (batch + 1) * 65);
  }
  queue.Stop();
}

TEST(GcnCompute, LockstepBranchSeesEitherHalfOfWave) {
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  alignas(65536) static u32 dest[5][64] = {};
  alignas(256) static u32 code[4096] = {};
  static gpu::gcn::RecompiledCs compiled_shaders[5];
  const u32 lanes[] = {0, 31, 32, 63, 64};
  for (u32 trial = 0; trial < 5; trial++) {
    const u32 shader[] = {0x34020082, 0xd8340000, 0x00000001,
                          0xd8d80000, 0x02000001, 0x7d840080u + lanes[trial],
                          0xbf860003, 0x7e020281, 0xe0702000,
                          0x80000100, 0xbf810000};
    std::memcpy(code, shader, sizeof(shader));
    const auto previous_isa = gpu::gcn::DefaultIsaMode();
    gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
    auto& compiled = compiled_shaders[trial];
    compiled = gpu::gcn::RecompileCompute({.cs_code = code,
                                           .num_thread_x = 64,
                                           .num_thread_y = 1,
                                           .num_thread_z = 1,
                                           .user_sgpr = 4,
                                           .tgid_enable = 0,
                                           .lds_dwords = 1});
    gpu::gcn::SetDefaultIsaMode(previous_isa);
    ASSERT_TRUE(compiled.ok);
    ASSERT_EQ(compiled.resources.size(), 1u);
    gpu::render::ComputeInfo ci;
    ci.cs_addr = reinterpret_cast<u64>(code);
    ci.recomp = &compiled;
    ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
    ci.num_res = 1;
    auto& resource = ci.res[0];
    resource.base = reinterpret_cast<u64>(dest[trial]);
    resource.size = resource.guest_size = sizeof(dest[trial]);
    resource.binding = compiled.resources[0].binding;
    resource.written = resource.shader_writes = true;
    ci.user_data[0] = static_cast<u32>(resource.base);
    ci.user_data[1] = (resource.base >> 32) | (4u << 16);
    ci.user_data[2] = 64;
    ci.user_data[3] = (4u << 15) | (4u << 12);
    ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
    ASSERT_TRUE(FlushCsWritesLanded(renderer));
    for (u32 lane = 0; lane < 64; lane++)
      EXPECT_EQ(dest[trial][lane], lanes[trial] < 64 ? 1u : 0u)
          << "predicate lane " << lanes[trial] << ", output lane " << lane;
  }
}

TEST(GcnCompute, MultiplyAddPreservesSeparateRounding) {
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  alignas(65536) static u32 dest[2][64] = {};
  alignas(256) static u32 code[2][4096] = {};
  static gpu::gcn::RecompiledCs programs[2];
  for (u32 trial = 0; trial < 2; ++trial) {
    const u32 shader[] = {0x7e020204,
                          0x7e040205,
                          0x7e0602f3,
                          trial ? 0xd2960001u : 0xd2820001u,
                          257u | (258u << 9) | (259u << 18),
                          0xe0702000,
                          0x80000100,
                          0xbf810000};
    std::memcpy(code[trial], shader, sizeof(shader));
    const auto previous_isa = gpu::gcn::DefaultIsaMode();
    gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
    programs[trial] = gpu::gcn::RecompileCompute({.cs_code = code[trial],
                                                  .num_thread_x = 64,
                                                  .num_thread_y = 1,
                                                  .num_thread_z = 1,
                                                  .user_sgpr = 6,
                                                  .tgid_enable = 0,
                                                  .lds_dwords = 0});
    gpu::gcn::SetDefaultIsaMode(previous_isa);
    ASSERT_TRUE(programs[trial].ok);
    ASSERT_EQ(programs[trial].resources.size(), 1u);
    gpu::render::ComputeInfo ci;
    ci.cs_addr = reinterpret_cast<u64>(code[trial]);
    ci.recomp = &programs[trial];
    ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
    ci.num_res = 1;
    auto& resource = ci.res[0];
    resource.base = reinterpret_cast<u64>(dest[trial]);
    resource.size = resource.guest_size = sizeof(dest[trial]);
    resource.binding = programs[trial].resources[0].binding;
    resource.written = resource.shader_writes = true;
    ci.user_data[0] = static_cast<u32>(resource.base);
    ci.user_data[1] = (resource.base >> 32) | (4u << 16);
    ci.user_data[2] = 64;
    ci.user_data[3] = (4u << 15) | (4u << 12);
    ci.user_data[4] = 0x3f800001;
    ci.user_data[5] = 0x3f7ffffe;
    ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
    ASSERT_TRUE(FlushCsWritesLanded(renderer));
    for (u32 value : dest[trial])
      EXPECT_EQ(value, trial ? 0xa8800000u : 0u) << "fused=" << trial;
  }
}

struct StagedComputeOnly {
  bool was = gpu::render::cs::kMirror;
  StagedComputeOnly() { gpu::render::cs::kMirror.set(false); }
  ~StagedComputeOnly() { gpu::render::cs::kMirror.set(was); }
};

static void EnableWriteTracking() {
  gpu::GuestWriteTracker().Enable();
  static u8 fault_stack[65536];
  stack_t stack{};
  stack.ss_sp = fault_stack;
  stack.ss_size = sizeof(fault_stack);
  sigaltstack(&stack, nullptr);
  struct sigaction fault {};
  fault.sa_flags = SA_SIGINFO | SA_ONSTACK;
  fault.sa_sigaction = [](int, siginfo_t* si, void*) {
    if (!host_memory::HandleWriteFault(
            reinterpret_cast<uintptr_t>(si->si_addr)))
      std::abort();
  };
  sigaction(SIGSEGV, &fault, nullptr);
}

TEST(VkDraw, ConstantBindingsFollowTheShaderPlan) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps_one[4096] = {0xf4000100, 0xfa000000, 0x7e000204,
                            0x7e020280, 0x7e040280, 0x7e0602f2,
                            0xf800080f, 0x03020100, 0xbf810000};
  const u32 ps_two[4096] = {0xf4000100, 0xfa000000, 0xf4000141, 0xfa000000,
                            0x7e000204, 0x7e020205, 0x7e040280, 0x7e0602f2,
                            0xf800080f, 0x03020100, 0xbf810000};
  alignas(65536) static float red[16384] = {.25f}, green[16384] = {.75f};
  alignas(65536) static base::Array<u8, 65536> target{};
  const u64 red_base = reinterpret_cast<u64>(red);
  const u64 green_base = reinterpret_cast<u64>(green);
  const u32 user_data[32] = {u32(red_base), u32(red_base >> 32),
                             u32(green_base), u32(green_base >> 32)};
  static const auto one = gpu::rdna::Recompile({.vs_code = vs,
                                                .ps_code = ps_one,
                                                .vs_user_data = user_data,
                                                .ps_user_data = user_data,
                                                .ps_input_ena = 0,
                                                .gl_clip_space = false,
                                                .vs_user_sgprs = 8,
                                                .ps_user_sgprs = 8});
  static const auto two = gpu::rdna::Recompile({.vs_code = vs,
                                                .ps_code = ps_two,
                                                .vs_user_data = user_data,
                                                .ps_user_data = user_data,
                                                .ps_input_ena = 0,
                                                .gl_clip_space = false,
                                                .vs_user_sgprs = 8,
                                                .ps_user_sgprs = 8});
  ASSERT_TRUE(one.ok);
  ASSERT_TRUE(two.ok);
  ASSERT_FALSE(one.indirect_cbufs);
  ASSERT_FALSE(two.indirect_cbufs);
  ASSERT_EQ(one.ps_cbufs.size(), 1u);
  ASSERT_EQ(two.ps_cbufs.size(), 2u);
  static auto sparse = one;
  sparse.ps_cbufs[0].binding = 2;
  for (size_t i = 5; i < sparse.fs_spirv.size();) {
    const u32 instruction = sparse.fs_spirv[i];
    if ((instruction & 0xffff) == u32(spv::Op::OpDecorate) &&
        sparse.fs_spirv[i + 2] == u32(spv::Decoration::Binding))
      sparse.fs_spirv[i + 3] = 2;
    i += instruction >> 16;
  }
  gpu::render::BeginFrame(renderer);
  gpu::render::DrawInfo draw;
  draw.recomp = &one;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps_one);
  base::CopyN(user_data, 32, draw.ps_user_data);
  draw.prim_type = draw.vertex_count = 1;
  draw.cbufs[0] = {red_base, sizeof(float)};
  draw.cbufs[1] = {green_base, sizeof(float)};
  draw.num_cbufs = 2;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.viewport_x_scale = draw.viewport_y_scale = 8;
  draw.viewport_x_offset = 4.5f;
  draw.viewport_y_offset = 8.5f;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  const u64 copied = gpu::g_stats.ring_cb_bytes;
  auto* pipeline = gpu::render::GetRecompPipe(draw);
  ASSERT_NE(pipeline, nullptr);
  EXPECT_EQ(pipeline->cbuf_count, 1u);
  EXPECT_EQ(pipeline->cbuf_mask, 1u);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::g_stats.ring_cb_bytes, copied + 4096);
  draw.recomp = &two;
  draw.ps_addr = reinterpret_cast<u64>(ps_two);
  draw.viewport_x_offset = 8.5f;
  pipeline = gpu::render::GetRecompPipe(draw);
  ASSERT_NE(pipeline, nullptr);
  EXPECT_EQ(pipeline->cbuf_count, 2u);
  EXPECT_EQ(pipeline->cbuf_mask, 3u);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::g_stats.ring_cb_bytes, copied + 8192);
  const u64 uploaded = gpu::render::g_ring.ubo_offset;
  draw.recomp = &sparse;
  draw.cbufs[0] = {};
  draw.cbufs[2] = {red_base, sizeof(float)};
  draw.num_cbufs = 3;
  draw.viewport_x_offset = 12.5f;
  pipeline = gpu::render::GetRecompPipe(draw);
  ASSERT_NE(pipeline, nullptr);
  EXPECT_EQ(pipeline->cbuf_count, 3u);
  EXPECT_EQ(pipeline->cbuf_mask, 4u);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.ubo_offset, uploaded);
  EXPECT_EQ(gpu::g_stats.ring_cb_bytes, copied + 8192);
  draw.recomp = &one;
  draw.ps_addr = reinterpret_cast<u64>(ps_one);
  draw.cbufs[0] = {red_base, sizeof(float)};
  draw.viewport_x_offset = 14.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.ubo_offset, uploaded);
  EXPECT_EQ(gpu::g_stats.ring_cb_bytes, copied + 8192);
  for (u32 count : {1u, 2u, 3u}) {
    const auto& groups = gpu::render::g_ring.cbuf_bindings[count];
    ASSERT_NE(groups.layout, nullptr);
    EXPECT_EQ(groups.layout->desc().bindings.size(), count);
    EXPECT_NE(groups.upload, nullptr);
  }
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  for (u32 x : {4u, 8u, 12u, 14u}) {
    SCOPED_TRACE(x);
    const auto* pixel = slot.readback->mapped() + (8 * 16 + x) * 4;
    EXPECT_NEAR(pixel[0], 64, 1);
    EXPECT_NEAR(pixel[1], x == 8 ? 191 : 0, 1);
    EXPECT_EQ(pixel[2], 0);
    EXPECT_EQ(pixel[3], 255);
  }
}

TEST(VkDraw, ResidentGeometryDefersUploadRingsUntilCpuStaging) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  if (gpu::render::g_frame.num)
    GTEST_SKIP() << "Run this initialization test in a fresh renderer";
  EXPECT_EQ(gpu::render::g_ring.vb, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ib, nullptr);
  const StagedComputeOnly staged;
  EnableWriteTracking();
  struct RestoreOptions {
    base::Option<bool>* options[2]{};
    bool values[2]{};
    ~RestoreOptions() {
      for (u32 i = 0; i < 2; ++i)
        if (options[i])
          options[i]->set(values[i]);
    }
  } restore;
  const char* names[] = {"DELTA_GPU_DIRECT_BIND", "DELTA_GPU_RING_DEDUP"};
  base::OptionBase::VisitAll([&](const base::OptionBase* option) {
    for (u32 i = 0; i < 2; ++i)
      if (std::strcmp(option->name(), names[i]) == 0) {
        restore.options[i] = static_cast<base::Option<bool>*>(
            const_cast<base::OptionBase*>(option));
        restore.values[i] = restore.options[i]->get();
        restore.options[i]->set(false);
      }
  });
  ASSERT_NE(restore.options[0], nullptr);
  ASSERT_NE(restore.options[1], nullptr);
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0x7e040280, 0x7e0602f2,
                        0xf800080f, 0x03020100, 0xbf810000};
  const u32 user_data[32]{};
  static auto program = gpu::rdna::Recompile({.vs_code = vs,
                                              .ps_code = ps,
                                              .vs_user_data = user_data,
                                              .ps_user_data = user_data,
                                              .ps_input_ena = 0,
                                              .gl_clip_space = false,
                                              .vs_user_sgprs = 8,
                                              .ps_user_sgprs = 8});
  ASSERT_TRUE(program.ok);
  using gpu::gcn::spirv::Id;
  gpu::gcn::spirv::Module m;
  const Id f = m.TypeFloat(), v4 = m.TypeVec(f, 4);
  const Id vertex = m.Variable(m.TypePointer(spv::StorageClass::Input, f),
                               spv::StorageClass::Input);
  m.Decorate(vertex, spv::Decoration::Location, {0});
  const Id position = m.Variable(m.TypePointer(spv::StorageClass::Output, v4),
                                 spv::StorageClass::Output);
  m.Decorate(position, spv::Decoration::BuiltIn,
             {static_cast<u32>(spv::BuiltIn::Position)});
  const Id point_size = m.Variable(m.TypePointer(spv::StorageClass::Output, f),
                                   spv::StorageClass::Output);
  m.Decorate(point_size, spv::Decoration::BuiltIn,
             {static_cast<u32>(spv::BuiltIn::PointSize)});
  const Id main =
      m.BeginFunction(m.TypeVoid(), m.TypeFunction(m.TypeVoid(), {}));
  m.Store(position, m.Emit(spv::Op::OpCompositeConstruct, v4,
                           {m.Load(f, vertex), m.ConstF32(0), m.ConstF32(0),
                            m.ConstF32(1)}));
  m.Store(point_size, m.ConstF32(1));
  m.ReturnVoid();
  m.EndFunction();
  m.EntryPoint(spv::ExecutionModel::Vertex, main, "main",
               {vertex, position, point_size});
  base::String error;
  ASSERT_TRUE(
      gpu::gcn::spirv::Finalize(m.Assemble(), &program.vs_spirv, &error))
      << error.c_str();
  alignas(256) static const u32 cs[4096] = {0x7e020204, 0xe0702000, 0x80000100,
                                            0xbf810000};
  alignas(65536) static u32 vertices[262144]{}, indices[16384]{};
  alignas(65536) static float cpu_vertices[262144] = {-.25f};
  alignas(65536) static u16 cpu_indices[32768]{};
  alignas(65536) static u32 high_indices[16384] = {200001};
  alignas(65536) static base::Array<u8, 65536> target{};
  vertices[200001] = 0x3e800000;
  cpu_vertices[200001] = -.25f;
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static const auto compute = gpu::gcn::RecompileCompute({.cs_code = cs,
                                                          .num_thread_x = 64,
                                                          .num_thread_y = 1,
                                                          .num_thread_z = 1,
                                                          .user_sgpr = 5,
                                                          .tgid_enable = 0,
                                                          .lds_dwords = 0});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(compute.ok);
  gpu::render::BeginFrame(renderer);
  gpu::render::EndFrame(renderer, 0);
  gpu::render::BeginFrame(renderer);
  gpu::render::ComputeInfo ci;
  ci.cs_addr = reinterpret_cast<u64>(cs);
  ci.recomp = &compute;
  ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
  ci.num_res = 1;
  auto& resource = ci.res[0];
  resource.binding = compute.resources[0].binding;
  resource.written = resource.shader_writes = true;
  ci.user_data[3] = (4u << 15) | (4u << 12);
  for (u32 i = 0; i < 2; ++i) {
    resource.size = resource.guest_size =
        i ? sizeof(indices) : sizeof(vertices);
    ci.user_data[2] = resource.size / 4;
    resource.base = reinterpret_cast<u64>(i ? indices : vertices);
    ci.user_data[0] = u32(resource.base);
    ci.user_data[1] = (resource.base >> 32) | (4u << 16);
    ci.user_data[4] = i ? 0 : 0x3e800000;
    ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
  }
  gpu::render::DrawInfo draw;
  draw.recomp = &program;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  draw.prim_type = draw.vertex_count = draw.index_count = 1;
  draw.vertex_data = vertices;
  draw.vertex_stride = 4;
  draw.num_vbufs = draw.num_vattrs = 1;
  draw.vbufs[0] = {vertices, 4, 64};
  draw.vattrs[0] = {0, 0, 0, 1, 4, 7};
  draw.index_data = indices;
  draw.index_type = 1;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.viewport_x_scale = draw.viewport_y_scale = 8;
  draw.viewport_x_offset = 8.5f;
  draw.viewport_y_offset = 8.5f;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  const u64 vb_start = gpu::render::g_ring.vb_offset;
  const u64 ib_start = gpu::render::g_ring.ib_offset;
  const u64 vb_copies = gpu::g_stats.ring_vb_bytes;
  const u64 ib_copies = gpu::g_stats.ring_ib_bytes;
  const u64 index_scans = gpu::g_stats.index_scan_n;
  const u64 writeback = gpu::render::cs::g_cs_stats.wb_why_bytes;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.vb, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ib, nullptr);
  EXPECT_EQ(gpu::render::g_ring.vb_offset, vb_start);
  EXPECT_EQ(gpu::render::g_ring.ib_offset, ib_start);
  draw.index_type = 2;
  draw.viewport_x_offset = 10.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.vb, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ib, nullptr);
  ASSERT_NE(gpu::render::g_ring.converted_ib, nullptr);
  EXPECT_EQ(gpu::render::g_ring.converted_ib->desc().memory,
            gpu::rhi::MemoryKind::kDevice);
  EXPECT_EQ(gpu::g_stats.ring_vb_bytes, vb_copies);
  EXPECT_EQ(gpu::g_stats.ring_ib_bytes, ib_copies);
  draw.index_type = 0;
  draw.vertex_data = cpu_vertices;
  draw.vbufs[0].data = cpu_vertices;
  draw.viewport_x_offset = 8.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  ASSERT_NE(gpu::render::g_ring.vb_map, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ib, nullptr);
  EXPECT_EQ(gpu::g_stats.ring_vb_bytes, vb_copies + 256);
  EXPECT_EQ(gpu::g_stats.ring_ib_bytes, ib_copies);
  EXPECT_EQ(gpu::render::g_ring.vb_offset, vb_start + 256);
  const u64 ib_converted_end = gpu::render::g_ring.ib_offset;
  draw.vertex_data = vertices;
  draw.vbufs[0].data = vertices;
  draw.index_data = cpu_indices;
  draw.viewport_x_offset = 12.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  ASSERT_NE(gpu::render::g_ring.ib_map, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ib_offset, ib_converted_end + sizeof(u16));
  EXPECT_EQ(gpu::render::g_ring.vb_offset, vb_start + 256);
  EXPECT_EQ(gpu::g_stats.ring_vb_bytes, vb_copies + 256);
  EXPECT_EQ(gpu::g_stats.ring_ib_bytes, ib_copies + sizeof(u16));
  draw.vbufs[0].num_records = 262144;
  draw.index_data = high_indices;
  draw.index_type = 1;
  draw.viewport_x_offset = 2.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.vb_offset, vb_start + 256);
  EXPECT_EQ(gpu::g_stats.ring_vb_bytes, vb_copies + 256);
  EXPECT_EQ(gpu::g_stats.ring_ib_bytes, ib_copies + sizeof(u16) + sizeof(u32));
  restore.options[1]->set(true);
  const u64 cpu_base = reinterpret_cast<u64>(cpu_vertices);
  ASSERT_TRUE(gpu::GuestWriteTracker().Arm(cpu_base, sizeof(cpu_vertices)));
  gpu::render::CachedBuffer cached;
  ASSERT_TRUE(
      gpu::render::CacheGuestBuffer(cpu_base, sizeof(cpu_vertices), cached));
  draw.vertex_data = cpu_vertices;
  draw.vbufs[0].data = cpu_vertices;
  draw.viewport_x_offset = 4.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.vb_offset, vb_start + 256);
  EXPECT_EQ(gpu::g_stats.ring_vb_bytes, vb_copies + 256);
  *reinterpret_cast<volatile float*>(cpu_vertices + 1) = -.5f;
  gpu::render::CollectGuestWrites();
  EXPECT_FALSE(
      gpu::render::FindCachedBuffer(cpu_base, sizeof(cpu_vertices), cached));
  EXPECT_EQ(gpu::g_stats.index_scan_n, index_scans);
  restore.options[1]->set(false);
  draw.index_data = cpu_indices;
  draw.index_type = 0;
  cpu_indices[0] = 1;
  draw.vbufs[0].num_records = 0x3fffffffu;
  draw.viewport_x_offset = 4.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.vb_offset, vb_start + 256 + 2 * sizeof(float));
  EXPECT_EQ(gpu::g_stats.ring_vb_bytes, vb_copies + 256 + 2 * sizeof(float));
  EXPECT_EQ(gpu::g_stats.index_scan_n, index_scans + 1);
  EXPECT_EQ(gpu::render::cs::g_cs_stats.wb_why_bytes, writeback);
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  for (u32 x : {0u, 2u, 4u, 6u, 10u, 12u, 14u}) {
    SCOPED_TRACE(x);
    const auto* pixel = slot.readback->mapped() + (8 * 16 + x) * 4;
    EXPECT_EQ(pixel[0], 255);
    EXPECT_EQ(pixel[1], 0);
    EXPECT_EQ(pixel[2], 0);
    EXPECT_EQ(pixel[3], 255);
  }
}

TEST(VkDraw, ResidentConstantsDeferUploadRingUntilCpuStaging) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  if (gpu::render::g_ring.ubo_buf)
    GTEST_SKIP() << "Run this initialization test in a fresh renderer";
  const StagedComputeOnly staged;
  EnableWriteTracking();
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0xf4000100, 0xfa000000, 0xf4000141, 0xfa000000,
                        0x7e000204, 0x7e020205, 0x7e040280, 0x7e0602f2,
                        0xf800080f, 0x03020100, 0xbf810000};
  alignas(256) static const u32 cs[4096] = {0x7e020204, 0xe0702100, 0x80000100,
                                            0xbf810000};
  alignas(65536) static u32 source[65536 / 4]{};
  alignas(65536) static float cpu[4096] = {.5f};
  alignas(65536) static base::Array<u8, 65536> target{};
  const u64 base = reinterpret_cast<u64>(source);
  const u64 cpu_base = reinterpret_cast<u64>(cpu);
  u32 user_data[32] = {u32(base + 256), u32((base + 256) >> 32), u32(cpu_base),
                       u32(cpu_base >> 32)};
  static const auto program = gpu::rdna::Recompile({.vs_code = vs,
                                                    .ps_code = ps,
                                                    .vs_user_data = user_data,
                                                    .ps_user_data = user_data,
                                                    .ps_input_ena = 0,
                                                    .gl_clip_space = false,
                                                    .vs_user_sgprs = 8,
                                                    .ps_user_sgprs = 8});
  ASSERT_TRUE(program.ok);
  ASSERT_FALSE(program.indirect_cbufs);
  ASSERT_EQ(program.ps_cbufs.size(), 2u);
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static const auto compute = gpu::gcn::RecompileCompute({.cs_code = cs,
                                                          .num_thread_x = 64,
                                                          .num_thread_y = 1,
                                                          .num_thread_z = 1,
                                                          .user_sgpr = 5,
                                                          .tgid_enable = 0,
                                                          .lds_dwords = 0});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(compute.ok);
  gpu::render::BeginFrame(renderer);
  gpu::render::EndFrame(renderer, 0);
  gpu::render::BeginFrame(renderer);
  gpu::render::ComputeInfo ci;
  ci.cs_addr = reinterpret_cast<u64>(cs);
  ci.recomp = &compute;
  ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
  ci.num_res = 1;
  auto& resource = ci.res[0];
  resource.base = base;
  resource.size = resource.guest_size = sizeof(source);
  resource.binding = compute.resources[0].binding;
  resource.written = resource.shader_writes = true;
  ci.user_data[0] = u32(base);
  ci.user_data[1] = (base >> 32) | (4u << 16);
  ci.user_data[2] = sizeof(source) / 4;
  ci.user_data[3] = (4u << 15) | (4u << 12);
  ci.user_data[4] = 0x3e800000;
  ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
  gpu::render::DrawInfo draw;
  draw.recomp = &program;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  base::CopyN(user_data, 32, draw.ps_user_data);
  draw.prim_type = draw.vertex_count = 1;
  draw.cbufs[0] = {base + 256, sizeof(float)};
  draw.num_cbufs = 1;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.viewport_x_scale = draw.viewport_y_scale = 8;
  draw.viewport_x_offset = 2.5f;
  draw.viewport_y_offset = 8.5f;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  const u64 cpu_copies = gpu::g_stats.ring_cb_bytes;
  const u64 writeback = gpu::render::cs::g_cs_stats.wb_why_bytes;
  const u64 ring = gpu::render::g_ring.ubo_offset;
  const u64 bound = gpu::g_stats.bind_bytes;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.ubo_buf, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ubo_map, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ubo_offset, ring);
  ASSERT_NE(gpu::render::g_ring.ubo_zero, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ubo_zero->desc().size,
            gpu::render::kCbufWindow);
  EXPECT_EQ(gpu::render::g_ring.ubo_zero->desc().memory,
            gpu::rhi::MemoryKind::kDevice);
  const auto* zero = gpu::render::g_ring.ubo_zero;
  ci.user_data[4] = 0x3f400000;
  ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
  draw.cbufs[0].size = gpu::render::kCbufWindow;
  draw.viewport_x_offset = 4.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.ubo_buf, nullptr);
  EXPECT_EQ(gpu::render::g_ring.ubo_offset, ring);
  EXPECT_EQ(gpu::g_stats.ring_cb_bytes, cpu_copies);
  draw.cbufs[0] = {cpu_base, sizeof(float)};
  draw.ps_user_data[0] = u32(cpu_base);
  draw.ps_user_data[1] = u32(cpu_base >> 32);
  draw.viewport_x_offset = 8.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  ASSERT_NE(gpu::render::g_ring.ubo_map, nullptr);
  EXPECT_EQ(gpu::g_stats.ring_cb_bytes, cpu_copies + 4096);
  const u64 uploaded = gpu::render::g_ring.ubo_offset;
  EXPECT_EQ(gpu::render::g_ring.ubo_zero, zero);
  draw.cbufs[0] = {base + 256, gpu::render::kCbufWindow};
  base::CopyN(user_data, 32, draw.ps_user_data);
  draw.viewport_x_offset = 12.5f;
  gpu::render::g_ring.ubo_offset = gpu::render::g_ring.ubo_end;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.ubo_offset, gpu::render::g_ring.ubo_end);
  gpu::render::g_ring.ubo_offset = uploaded;
  EXPECT_EQ(gpu::g_stats.bind_bytes, bound + 3 * gpu::render::kCbufWindow);
  draw.cbufs[0] = {};
  draw.mvp[0] = .125f;
  draw.viewport_x_offset = 14.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_GT(gpu::render::g_ring.ubo_offset, uploaded);
  EXPECT_EQ(gpu::g_stats.ring_cb_bytes, cpu_copies + 4096);
  EXPECT_EQ(gpu::render::cs::g_cs_stats.wb_why_bytes, writeback);
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const u32 xs[] = {2, 4, 8, 12, 14};
  const u32 red[] = {64, 191, 128, 191, 32};
  for (u32 i = 0; i < base::ArraySize(xs); ++i) {
    const auto* pixel = slot.readback->mapped() + (8 * 16 + xs[i]) * 4;
    EXPECT_NEAR(pixel[0], red[i], 1);
    EXPECT_EQ(pixel[1], 0);
    EXPECT_EQ(pixel[2], 0);
    EXPECT_EQ(pixel[3], 255);
  }
}

TEST(VkDraw, ResidentRawBuffersDeferUploadRingUntilCpuStaging) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  if (gpu::render::g_ring.sbo_buf)
    GTEST_SKIP() << "Run this initialization test in a fresh renderer";
  const bool had_constants = gpu::render::g_ring.ubo_buf != nullptr;
  const StagedComputeOnly staged;
  EnableWriteTracking();
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e000284, 0xe8001004 | (56u << 19) | (3u << 16),
                        0x88020000, 0x7e0602f2,
                        0xf800080f, 0x03020100,
                        0xbf810000};
  alignas(256) static const u32 cs[4096] = {0x7e020204, 0xe0702100, 0x80000100,
                                            0xbf810000};
  alignas(65536) static u32 source[65536 / 4]{};
  alignas(65536) static u32 cpu[65536 / 4]{};
  alignas(65536) static base::Array<u8, 65536> target{};
  std::fill_n(cpu, base::ArraySize(cpu), 0xff201008);
  constexpr u32 bytes = 16384;
  const u64 base = reinterpret_cast<u64>(source);
  u32 user_data[32] = {u32(base + 256), u32((base + 256) >> 32), bytes,
                       0x14fac};
  static const auto program = gpu::rdna::Recompile({.vs_code = vs,
                                                    .ps_code = ps,
                                                    .vs_user_data = user_data,
                                                    .ps_user_data = user_data,
                                                    .ps_input_ena = 0,
                                                    .gl_clip_space = false,
                                                    .vs_user_sgprs = 8,
                                                    .ps_user_sgprs = 8});
  ASSERT_TRUE(program.ok);
  ASSERT_FALSE(program.indirect_cbufs);
  ASSERT_EQ(program.ps_bufs.size(), 1u);
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static const auto compute = gpu::gcn::RecompileCompute({.cs_code = cs,
                                                          .num_thread_x = 64,
                                                          .num_thread_y = 1,
                                                          .num_thread_z = 1,
                                                          .user_sgpr = 5,
                                                          .tgid_enable = 0,
                                                          .lds_dwords = 0});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(compute.ok);
  gpu::render::BeginFrame(renderer);
  gpu::render::ComputeInfo ci;
  ci.cs_addr = reinterpret_cast<u64>(cs);
  ci.recomp = &compute;
  ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
  ci.num_res = 1;
  auto& resource = ci.res[0];
  resource.base = base;
  resource.size = resource.guest_size = sizeof(source);
  resource.binding = compute.resources[0].binding;
  resource.written = resource.shader_writes = true;
  ci.user_data[0] = u32(base);
  ci.user_data[1] = (base >> 32) | (4u << 16);
  ci.user_data[2] = sizeof(source) / 4;
  ci.user_data[3] = (4u << 15) | (4u << 12);
  ci.user_data[4] = 0xffff8040;
  ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
  gpu::render::DrawInfo draw;
  draw.recomp = &program;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  base::CopyN(user_data, 32, draw.ps_user_data);
  draw.prim_type = draw.vertex_count = 1;
  draw.bufs[0] = {base + 256, bytes};
  draw.bufs[1] = draw.bufs[0];
  draw.num_bufs = 2;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.viewport_x_scale = draw.viewport_y_scale = 8;
  draw.viewport_x_offset = 4.5f;
  draw.viewport_y_offset = 8.5f;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  const u64 constants_offset = gpu::render::g_ring.ubo_offset;
  const u64 cpu_copies = gpu::g_stats.ring_raw_bytes;
  const u64 copies = gpu::render::cs::g_cs_stats.buf_bridge_bytes;
  const u64 bound = gpu::g_stats.bind_bytes;
  const u64 writeback = gpu::render::cs::g_cs_stats.wb_why_bytes;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::cs::g_cs_stats.buf_bridge_bytes, copies);
  EXPECT_EQ(gpu::g_stats.bind_bytes, bound + bytes);
  EXPECT_EQ(gpu::render::g_ring.sbo_buf, nullptr);
  EXPECT_EQ(gpu::render::g_ring.sbo_map, nullptr);
  EXPECT_EQ(gpu::g_stats.ring_raw_bytes, cpu_copies);
  ASSERT_NE(gpu::render::g_ring.sbo_zero, nullptr);
  EXPECT_EQ(gpu::render::g_ring.sbo_zero->desc().size,
            gpu::render::kRawBufWindow);
  EXPECT_EQ(gpu::render::g_ring.sbo_zero->desc().memory,
            gpu::rhi::MemoryKind::kDevice);
  draw.bufs[0] = {};
  draw.viewport_x_offset = 2.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.sbo_buf, nullptr);
  const u64 cpu_base = reinterpret_cast<u64>(cpu) + 256;
  draw.bufs[0] = {cpu_base, bytes};
  draw.ps_user_data[0] = u32(cpu_base);
  draw.ps_user_data[1] = u32(cpu_base >> 32);
  draw.viewport_x_offset = 8.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  ASSERT_NE(gpu::render::g_ring.sbo_map, nullptr);
  EXPECT_EQ(gpu::g_stats.ring_raw_bytes, cpu_copies + bytes);
  draw.bufs[0] = {base + 256, bytes};
  base::CopyN(user_data, 32, draw.ps_user_data);
  draw.viewport_x_offset = 12.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::g_stats.ring_raw_bytes, cpu_copies + bytes);
  EXPECT_EQ(gpu::render::cs::g_cs_stats.wb_why_bytes, writeback);
  if (!had_constants) {
    EXPECT_EQ(gpu::render::g_ring.ubo_buf, nullptr);
    EXPECT_EQ(gpu::render::g_ring.ubo_offset, constants_offset);
  }
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const u32 locations[] = {8 * 16 + 2, 8 * 16 + 4, 8 * 16 + 8, 8 * 16 + 12};
  const u32 colors[] = {0xff000000, 0xffff8040, 0xff201008, 0xffff8040};
  for (u32 i = 0; i < base::ArraySize(locations); ++i)
    for (u32 channel = 0; channel < 4; ++channel)
      EXPECT_EQ(slot.readback->mapped()[locations[i] * 4 + channel],
                (colors[i] >> (channel * 8)) & 255);
}

TEST(VkDraw, RawBindingsFollowTheShaderPlan) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps_one[4096] = {0x7e080280, 0xe0302000, 0x80000004,
                            0x7e020280, 0x7e040280, 0x7e0602f2,
                            0xf800080f, 0x03020100, 0xbf810000};
  const u32 ps_two[4096] = {0x7e080280, 0xe0302000, 0x80000004, 0xe0302000,
                            0x80010104, 0x7e040280, 0x7e0602f2, 0xf800080f,
                            0x03020100, 0xbf810000};
  alignas(65536) static float red[16384] = {.25f}, green[16384] = {.75f};
  alignas(65536) static base::Array<u8, 65536> target{};
  const u64 red_base = reinterpret_cast<u64>(red);
  const u64 green_base = reinterpret_cast<u64>(green);
  const u32 user_data[32] = {u32(red_base),
                             u32(red_base >> 32) | (4u << 16),
                             1,
                             (4u << 15) | (7u << 12),
                             u32(green_base),
                             u32(green_base >> 32) | (4u << 16),
                             1,
                             (4u << 15) | (7u << 12)};
  static const auto one = gpu::rdna::Recompile({.vs_code = vs,
                                                .ps_code = ps_one,
                                                .vs_user_data = user_data,
                                                .ps_user_data = user_data,
                                                .ps_input_ena = 0,
                                                .gl_clip_space = false,
                                                .vs_user_sgprs = 8,
                                                .ps_user_sgprs = 8});
  static const auto two = gpu::rdna::Recompile({.vs_code = vs,
                                                .ps_code = ps_two,
                                                .vs_user_data = user_data,
                                                .ps_user_data = user_data,
                                                .ps_input_ena = 0,
                                                .gl_clip_space = false,
                                                .vs_user_sgprs = 8,
                                                .ps_user_sgprs = 8});
  ASSERT_TRUE(one.ok);
  ASSERT_TRUE(two.ok);
  ASSERT_EQ(one.ps_bufs.size(), 1u);
  ASSERT_EQ(two.ps_bufs.size(), 2u);
  static auto sparse = one;
  sparse.ps_bufs[0].binding = 2;
  for (size_t i = 5; i < sparse.fs_spirv.size();) {
    const u32 instruction = sparse.fs_spirv[i];
    if ((instruction & 0xffff) == u32(spv::Op::OpDecorate) &&
        sparse.fs_spirv[i + 2] == u32(spv::Decoration::Binding))
      sparse.fs_spirv[i + 3] = 2;
    i += instruction >> 16;
  }
  gpu::render::BeginFrame(renderer);
  gpu::render::DrawInfo draw;
  draw.recomp = &one;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps_one);
  base::CopyN(user_data, 32, draw.ps_user_data);
  draw.prim_type = draw.vertex_count = 1;
  draw.bufs[0] = {red_base, sizeof(float)};
  draw.bufs[1] = {green_base, sizeof(float)};
  draw.num_bufs = 2;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.viewport_x_scale = draw.viewport_y_scale = 8;
  draw.viewport_x_offset = 4.5f;
  draw.viewport_y_offset = 8.5f;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  const u64 copied = gpu::g_stats.ring_raw_bytes;
  auto* pipeline = gpu::render::GetRecompPipe(draw);
  ASSERT_NE(pipeline, nullptr);
  EXPECT_EQ(pipeline->raw_count, 1u);
  EXPECT_EQ(pipeline->raw_mask, 1u);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::g_stats.ring_raw_bytes, copied + sizeof(float));
  draw.recomp = &two;
  draw.ps_addr = reinterpret_cast<u64>(ps_two);
  draw.viewport_x_offset = 8.5f;
  pipeline = gpu::render::GetRecompPipe(draw);
  ASSERT_NE(pipeline, nullptr);
  EXPECT_EQ(pipeline->raw_count, 2u);
  EXPECT_EQ(pipeline->raw_mask, 3u);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::g_stats.ring_raw_bytes, copied + 2 * sizeof(float));
  const u64 uploaded = gpu::render::g_ring.sbo_offset;
  draw.recomp = &sparse;
  draw.bufs[0] = {};
  draw.bufs[2] = {red_base, sizeof(float)};
  draw.num_bufs = 3;
  draw.viewport_x_offset = 12.5f;
  pipeline = gpu::render::GetRecompPipe(draw);
  ASSERT_NE(pipeline, nullptr);
  EXPECT_EQ(pipeline->raw_count, 3u);
  EXPECT_EQ(pipeline->raw_mask, 4u);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.sbo_offset, uploaded);
  EXPECT_EQ(gpu::g_stats.ring_raw_bytes, copied + 2 * sizeof(float));
  draw.recomp = &one;
  draw.ps_addr = reinterpret_cast<u64>(ps_one);
  draw.bufs[0] = {red_base, sizeof(float)};
  draw.viewport_x_offset = 14.5f;
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  EXPECT_EQ(gpu::render::g_ring.sbo_offset, uploaded);
  for (u32 count : {1u, 2u, 3u}) {
    const auto& groups = gpu::render::g_ring.raw_bindings[count];
    ASSERT_NE(groups.layout, nullptr);
    EXPECT_EQ(groups.layout->desc().bindings.size(), count);
    EXPECT_NE(groups.upload, nullptr);
  }
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  for (u32 x : {4u, 8u, 12u, 14u}) {
    SCOPED_TRACE(x);
    const auto* pixel = slot.readback->mapped() + (8 * 16 + x) * 4;
    EXPECT_NEAR(pixel[0], 64, 1);
    EXPECT_NEAR(pixel[1], x == 8 ? 191 : 0, 1);
    EXPECT_EQ(pixel[2], 0);
    EXPECT_EQ(pixel[3], 255);
  }
}

TEST(VkDraw, LdsBindingsDoNotRequireRawBufferDescriptors) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0x7e040280, 0x7e0602f2,
                        0xf800080f, 0x03020100, 0xbf810000};
  const u32 user_data[32]{};
  static auto program = gpu::rdna::Recompile({.vs_code = vs,
                                              .ps_code = ps,
                                              .vs_user_data = user_data,
                                              .ps_user_data = user_data});
  ASSERT_TRUE(program.ok);
  ASSERT_TRUE(program.vs_bufs.empty());
  ASSERT_TRUE(program.ps_bufs.empty());
  program.shared_lds = true;
  using gpu::gcn::spirv::Id;
  gpu::gcn::spirv::Module module;
  const Id f = module.TypeFloat(), v4 = module.TypeVec(f, 4);
  const Id array = module.TypeRuntimeArray(f);
  module.Decorate(array, spv::Decoration::ArrayStride, {4});
  const Id block = module.TypeStruct({array});
  module.Decorate(block, spv::Decoration::Block);
  module.MemberDecorate(block, 0, spv::Decoration::Offset, {0});
  const Id buffer = module.Variable(
      module.TypePointer(spv::StorageClass::StorageBuffer, block),
      spv::StorageClass::StorageBuffer);
  module.Decorate(buffer, spv::Decoration::DescriptorSet, {3});
  module.Decorate(buffer, spv::Decoration::Binding, {0});
  const Id position =
      module.Variable(module.TypePointer(spv::StorageClass::Output, v4),
                      spv::StorageClass::Output);
  module.Decorate(position, spv::Decoration::BuiltIn,
                  {u32(spv::BuiltIn::Position)});
  const Id point_size =
      module.Variable(module.TypePointer(spv::StorageClass::Output, f),
                      spv::StorageClass::Output);
  module.Decorate(point_size, spv::Decoration::BuiltIn,
                  {u32(spv::BuiltIn::PointSize)});
  const Id main = module.BeginFunction(
      module.TypeVoid(), module.TypeFunction(module.TypeVoid(), {}));
  const Id first = module.AccessChain(
      module.TypePointer(spv::StorageClass::StorageBuffer, f), buffer,
      {module.ConstU32(0), module.ConstU32(0)});
  module.Store(position, module.Emit(spv::Op::OpCompositeConstruct, v4,
                                     {module.Load(f, first), module.ConstF32(0),
                                      module.ConstF32(0), module.ConstF32(1)}));
  module.Store(point_size, module.ConstF32(1));
  module.ReturnVoid();
  module.EndFunction();
  module.EntryPoint(spv::ExecutionModel::Vertex, main, "main",
                    {buffer, position, point_size});
  base::String error;
  ASSERT_TRUE(
      gpu::gcn::spirv::Finalize(module.Assemble(), &program.vs_spirv, &error))
      << error.c_str();
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::BeginFrame(renderer);
  gpu::render::DrawInfo draw;
  draw.recomp = &program;
  draw.prim_type = draw.vertex_count = 1;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.viewport_x_scale = draw.viewport_y_scale = 8;
  draw.viewport_x_offset = draw.viewport_y_offset = 8.5f;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  auto* pipeline = gpu::render::GetRecompPipe(draw);
  ASSERT_NE(pipeline, nullptr);
  EXPECT_EQ(pipeline->raw_count, 0u);
  EXPECT_EQ(pipeline->raw_mask, 0u);
  ASSERT_EQ(pipeline->layout->desc().groups.size(), 4u);
  EXPECT_EQ(pipeline->layout->desc().groups[2],
            gpu::render::g_ring.empty_layout);
  const float x = .25f;
  gpu::render::g_frame.list->UpdateBuffer(gpu::render::g_ring.lds_buf, 0,
                                          sizeof(x), &x);
  gpu::render::g_frame.list->Barrier(gpu::rhi::kAccessCopyWrite,
                                     gpu::rhi::kAccessShaderRead);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixel = slot.readback->mapped() + (8 * 16 + 10) * 4;
  EXPECT_EQ(pixel[0], 255);
  EXPECT_EQ(pixel[1], 0);
  EXPECT_EQ(pixel[2], 0);
  EXPECT_EQ(pixel[3], 255);
}

TEST(GcnCompute, Ps4CondExecSkipsItsBlockWhileTheFlagIsZero) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  EnableWriteTracking();
  auto* memory = static_cast<u32*>(
      host_memory::AllocMem(reinterpret_cast<void*>(0x1250000000ull), 65536,
                            host_memory::PageProtection::kW,
                            host_memory::AllocationType::kReservecommit));
  ASSERT_NE(memory, nullptr);
  const u64 flag = reinterpret_cast<u64>(memory);
  const u64 target = reinterpret_cast<u64>(memory + 64);
  for (u32 value : {0u, 1u}) {
    SCOPED_TRACE(value);
    memory[0] = value;
    memory[64] = 0;
    gpu::render::CollectGuestWrites();
    base::Vector<u32> packets;
    const auto packet = [&](u32 opcode, std::initializer_list<u32> body) {
      packets.push_back(0xc0000000u | ((body.size() - 1) << 16) |
                        (opcode << 8));
      packets.insert(packets.end(), body);
    };
    // The block is the WRITE_DATA packet: a header and four body dwords.
    packet(gpu::IT_COND_EXEC, {u32(flag), u32(flag >> 32), 0, 5});
    packet(gpu::IT_WRITE_DATA,
           {5u << 8, u32(target), u32(target >> 32), 0x12345678});
    gpu::render::BeginFrame(renderer);
    gpu::ps4::SubmitRingDcb(packets.data(), packets.size() * sizeof(u32));
    gpu::ps4::StopRenderQueue();
    gpu::render::EndFrame(renderer, 0);
    gpu::render::Device().WaitIdle();
    EXPECT_EQ(memory[64], value ? 0x12345678u : 0u);
  }
  host_memory::FreeMem(memory, 65536);
}

TEST(GcnCompute, Ps4IndirectPacketsKeepGroupCountsOnTheGpu) {
  const StagedComputeOnly staged;
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) ||
      !gpu::render::Device().caps().dispatch_indirect ||
      !gpu::render::Device().caps().dispatch_base ||
      !gpu::render::Device().caps().host_import)
    GTEST_SKIP()
        << "Indirect dispatch, dispatch base and host imports are required";
  EnableWriteTracking();
  auto* memory = static_cast<u32*>(
      host_memory::AllocMem(reinterpret_cast<void*>(0x1240000000ull), 1048576,
                            host_memory::PageProtection::kW,
                            host_memory::AllocationType::kReservecommit));
  ASSERT_NE(memory, nullptr);
  const u32 consumer[] = {0x7e000204, 0x7e0202ff, 0x12345678,
                          0xe0702000, 0x80000100, 0xbf810000};
  auto* producer = memory + 1024;
  std::memcpy(memory, consumer, sizeof(consumer));
  std::memcpy(producer, consumer, sizeof(consumer));
  producer[2] = 2;
  const bool previous_tracking = gpu::render::cs::kCsTrack;
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  for (u32 trial = 0; trial < 10; ++trial) {
    SCOPED_TRACE(trial);
    gpu::render::cs::kCsTrack.set(trial == 9 || previous_tracking);
    auto* arguments = memory + 16384 + trial * 1024;
    auto* output = memory + 32768 + trial * 16384;
    const bool gpu_counts = trial < 2 || trial == 5 || trial == 6 || trial == 9;
    arguments[0] = gpu_counts ? 0 : trial == 3 ? 0 : 3;
    arguments[1] = 1;
    arguments[2] = trial == 4 ? 0 : 1;
    std::fill_n(output, 16, 0u);
    gpu::render::CollectGuestWrites();
    const auto regs_for = [&](const u32* code, u32* buffer, u32 records) {
      gpu::Regs regs;
      const u64 pc = reinterpret_cast<u64>(code);
      const u64 base = reinterpret_cast<u64>(buffer);
      regs[gpu::mmCOMPUTE_PGM_LO] = pc >> 8;
      regs[gpu::mmCOMPUTE_PGM_HI] = pc >> 40;
      regs[gpu::mmCOMPUTE_NUM_THREAD_X] = 1;
      regs[gpu::mmCOMPUTE_NUM_THREAD_Y] = 1;
      regs[gpu::mmCOMPUTE_NUM_THREAD_Z] = 1;
      regs[gpu::mmCOMPUTE_PGM_RSRC2] = (4 << 1) | (1 << 7);
      regs[gpu::mmCOMPUTE_USER_DATA_0] = u32(base);
      regs[gpu::mmCOMPUTE_USER_DATA_0 + 1] = u32(base >> 32) | (4u << 16);
      regs[gpu::mmCOMPUTE_USER_DATA_0 + 2] = records;
      regs[gpu::mmCOMPUTE_USER_DATA_0 + 3] = (4u << 15) | (4u << 12);
      if (code == memory && (trial == 5 || trial == 6))
        regs[gpu::mmCOMPUTE_START_X] = 1;
      return regs;
    };
    gpu::render::BeginFrame(renderer);
    if (gpu_counts) {
      const u32 groups[] = {1, 1, 1, 5};
      gpu::ps4::DispatchCompute(renderer, regs_for(producer, arguments, 3),
                                groups, 4);
      ASSERT_TRUE(gpu::render::CsRangeDirtyOverlapping(
          reinterpret_cast<u64>(arguments), 12));
    }
    if (trial == 9)
      *reinterpret_cast<volatile u32*>(arguments) = 1;
    const u64 writeback = gpu::render::cs::g_cs_stats.wb_why_bytes;
    const u64 indirect = gpu::render::cs::g_cs_stats.indirect_n;
    const u64 staged_args = gpu::render::cs::g_cs_stats.indirect_staged_n;
    base::Vector<u32> packets;
    const auto packet = [&](u32 opcode, std::initializer_list<u32> body,
                            bool compute = false) {
      packets.push_back(0xc0000000u | ((body.size() - 1) << 16) |
                        (opcode << 8) | (compute ? 2u : 0));
      packets.insert(packets.end(), body);
    };
    const auto regs = regs_for(memory, output, 16);
    packet(gpu::IT_SET_SH_REG, {gpu::mmCOMPUTE_START_X - gpu::kShRegBase,
                                regs[gpu::mmCOMPUTE_START_X], 0, 0, 1, 1, 1});
    packet(gpu::IT_SET_SH_REG,
           {gpu::mmCOMPUTE_PGM_LO - gpu::kShRegBase,
            regs[gpu::mmCOMPUTE_PGM_LO], regs[gpu::mmCOMPUTE_PGM_HI]});
    packet(gpu::IT_SET_SH_REG, {gpu::mmCOMPUTE_PGM_RSRC2 - gpu::kShRegBase,
                                regs[gpu::mmCOMPUTE_PGM_RSRC2]});
    packet(gpu::IT_SET_SH_REG, {gpu::mmCOMPUTE_USER_DATA_0 - gpu::kShRegBase,
                                regs[gpu::mmCOMPUTE_USER_DATA_0],
                                regs[gpu::mmCOMPUTE_USER_DATA_0 + 1],
                                regs[gpu::mmCOMPUTE_USER_DATA_0 + 2],
                                regs[gpu::mmCOMPUTE_USER_DATA_0 + 3]});
    const u64 argument_base = reinterpret_cast<u64>(arguments) - 16;
    const u32 initiator = trial == 5 ? 1 : 5;
    if (trial == 1 || trial == 3 || trial == 7) {
      packet(gpu::IT_SET_BASE,
             {1, u32(argument_base), u32(argument_base >> 32)}, true);
      packet(gpu::IT_SET_BASE, {1, 0, 0});
      packet(gpu::IT_DISPATCH_INDIRECT, {trial == 7 ? 18u : 16u, initiator},
             true);
    } else if (trial == 8) {
      packet(gpu::IT_DISPATCH_INDIRECT,
             {u32(reinterpret_cast<u64>(arguments))});
    } else {
      const u64 args = reinterpret_cast<u64>(arguments);
      packet(gpu::IT_DISPATCH_INDIRECT,
             {u32(args), u32(args >> 32), initiator});
    }
    gpu::ps4::SubmitRingDcb(packets.data(), packets.size() * sizeof(u32));
    gpu::ps4::StopRenderQueue();
    if (gpu_counts && trial != 5 && trial != 9)
      EXPECT_EQ(gpu::render::cs::g_cs_stats.indirect_n, indirect + 1);
    if (!gpu_counts && trial < 7)
      EXPECT_EQ(gpu::render::cs::g_cs_stats.indirect_staged_n, staged_args + 1);
    if (trial != 5 && trial != 9)
      EXPECT_EQ(gpu::render::cs::g_cs_stats.wb_why_bytes, writeback);
    gpu::render::EndFrame(renderer, 0);
    ASSERT_TRUE(FlushCsWritesLanded(renderer));
    for (u32 i = 0; i < 16; ++i) {
      const bool written = trial < 2 || trial == 6 ? i < 2
                           : trial == 2            ? i < 3
                           : trial == 5            ? i == 1
                           : trial == 9            ? i == 0
                                                   : false;
      EXPECT_EQ(output[i], written ? 0x12345678u : 0u) << i;
    }
  }
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  gpu::render::cs::kCsTrack.set(previous_tracking);
  host_memory::FreeMem(memory, 1048576);
}

TEST(GcnCompute, BlockImageWritesSupplyCompressedTexturesWithoutWriteback) {
  const StagedComputeOnly staged;
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  EnableWriteTracking();
  auto* memory = static_cast<u8*>(
      host_memory::AllocMem(reinterpret_cast<void*>(0x1210000000ull), 1048576,
                            host_memory::PageProtection::kW,
                            host_memory::AllocationType::kReservecommit));
  ASSERT_NE(memory, nullptr);
  for (u32 trial = 0; trial < 3; ++trial) {
    const u32 elem = trial ? 16 : 8;
    const u32 width = trial == 2 ? 1 : trial == 1 ? 16 : 13;
    const u32 height = trial == 2 ? 1 : trial == 1 ? 8 : 9;
    const u32 layers = trial == 1 ? 2 : 1;
    const u32 block_w = (width + 3) / 4, block_h = (height + 3) / 4;
    const u32 dfmt = trial ? 14 : 11;
    const u32 words[] = {0x0000ffff, 0x12345678, 0x0000f800, 0x87654321};
    const u32 shader[] = {0x7e0802ff, words[0],
                          0x7e0a02ff, words[1],
                          0x7e0c02ff, words[2],
                          0x7e0e02ff, words[3],
                          0x4a080902, trial ? 0xf0205f00u : 0xf0204300u,
                          0x00000400, 0xbf810000};
    auto* code = memory + trial * 4096;
    std::memcpy(code, shader, sizeof(shader));
    gpu::gcn::TextureLayout32 tiled;
    ASSERT_TRUE(gpu::gcn::BuildTextureLayout32(tiled, block_w, block_h, 8,
                                               layers, 1, 14, false, elem));
    auto* guest = memory + 65536 + trial * 262144;
    std::memset(guest, 0xa5, 262144);
    const u64 base = reinterpret_cast<u64>(guest);
    const u64 pc = reinterpret_cast<u64>(code);
    gpu::Regs regs;
    regs[gpu::mmCOMPUTE_PGM_LO] = pc >> 8;
    regs[gpu::mmCOMPUTE_PGM_HI] = pc >> 40;
    regs[gpu::mmCOMPUTE_NUM_THREAD_X] = 8;
    regs[gpu::mmCOMPUTE_NUM_THREAD_Y] = 8;
    regs[gpu::mmCOMPUTE_NUM_THREAD_Z] = 2;
    regs[gpu::mmCOMPUTE_PGM_RSRC2] = 8 << 1;
    const u32 ud = gpu::mmCOMPUTE_USER_DATA_0;
    regs[ud] = base >> 8;
    regs[ud + 1] = ((base >> 40) & 0xff) | (dfmt << 20) | (4u << 26);
    regs[ud + 2] = (block_w - 1) | ((block_h - 1) << 14);
    regs[ud + 3] = 0xfac | (14u << 20) | (13u << 28);
    regs[ud + 4] = (7u << 13) | (layers - 1);
    regs[ud + 5] = (layers - 1) << 13;
    gpu::render::BeginFrame(renderer);
    const u32 groups[] = {1, 1, 1, 1};
    gpu::ps4::DispatchCompute(renderer, regs, groups, 4);
    ASSERT_TRUE(gpu::render::CsRangeDirtyOverlapping(base, tiled.size));
    ASSERT_TRUE(gpu::render::CsSupplyTexture(
        base, tiled, width, height, nullptr, gpu::rhi::TextureState::kUndefined,
        nullptr, true));
    EXPECT_FALSE(gpu::render::CsSupplyTexture(
        base, tiled, width + 4, height, nullptr,
        gpu::rhi::TextureState::kUndefined, nullptr, true));
    auto wrong_pitch = tiled;
    wrong_pitch.mips[0].pitch += 8;
    EXPECT_FALSE(gpu::render::CsSupplyTexture(
        base, wrong_pitch, width, height, nullptr,
        gpu::rhi::TextureState::kUndefined, nullptr, true));
    auto sampled = tiled;
    const u32 mips = trial == 0 ? 3 : 1;
    ASSERT_TRUE(gpu::gcn::BuildTextureLayout32(sampled, block_w, block_h, 8,
                                               layers, mips, 14, false, elem));
    u32 supplied_mips = 0;
    ASSERT_TRUE(gpu::render::CsSupplyTexture(
        base, sampled, width, height, nullptr,
        gpu::rhi::TextureState::kUndefined, nullptr, true, &supplied_mips));
    EXPECT_EQ(supplied_mips, 1u);
    if (mips > 1)
      EXPECT_FALSE(gpu::render::CsSupplyTexture(
          base, sampled, width, height, nullptr,
          gpu::rhi::TextureState::kUndefined, nullptr, true));
    gpu::rhi::TextureDesc desc;
    desc.width = width;
    desc.height = height;
    desc.layers = layers;
    desc.mips = mips;
    desc.format = trial == 0   ? gpu::rhi::Format::kBC1Unorm
                  : trial == 1 ? gpu::rhi::Format::kBC3Unorm
                               : gpu::rhi::Format::kBC3Srgb;
    desc.usage = gpu::rhi::kTextureSampled | gpu::rhi::kTextureCopyDst |
                 gpu::rhi::kTextureCopySrc;
    auto* image = gpu::render::Device().CreateTexture(desc);
    ASSERT_NE(image, nullptr);
    gpu::rhi::Buffer* tail = nullptr;
    if (mips > 1) {
      gpu::rhi::BufferDesc upload;
      upload.size = 32;
      upload.usage = gpu::rhi::kBufferCopySrc;
      upload.memory = gpu::rhi::MemoryKind::kUpload;
      tail = gpu::render::Device().CreateBuffer(upload);
      ASSERT_NE(tail, nullptr);
      std::memset(tail->mapped(), 0x3c, upload.size);
      gpu::rhi::TextureBarrier init{image, gpu::rhi::TextureState::kUndefined,
                                    gpu::rhi::TextureState::kCopyDst};
      init.range.mips = mips;
      init.range.layers = layers;
      gpu::render::g_frame.list->Barrier(gpu::rhi::kAccessHostWrite,
                                         gpu::rhi::kAccessCopyRead, &init, 1);
      gpu::rhi::BufferTextureCopy copies[2]{};
      for (u32 mip = 1, offset = 0; mip < mips; ++mip) {
        auto& copy = copies[mip - 1];
        copy.buffer_offset = offset;
        copy.region.mip = mip;
        copy.region.width = base::Max(width >> mip, 1u);
        copy.region.height = base::Max(height >> mip, 1u);
        offset += ((copy.region.width + 3) / 4) *
                  ((copy.region.height + 3) / 4) * elem;
      }
      gpu::render::g_frame.list->CopyBufferToTexture(image, tail, copies, 2);
      init.before = gpu::rhi::TextureState::kCopyDst;
      init.after = gpu::rhi::TextureState::kShaderRead;
      gpu::render::g_frame.list->Barrier(0, 0, &init, 1);
    }
    u64 seq = 0;
    ASSERT_TRUE(gpu::render::CsSupplyTexture(
        base, sampled, width, height, image,
        mips > 1 ? gpu::rhi::TextureState::kShaderRead
                 : gpu::rhi::TextureState::kUndefined,
        &seq, true, &supplied_mips));
    if (mips > 1) {
      const u32 raw_shader[] = {0x7e020204, 0xe0702000, 0x80000100, 0xbf810000};
      auto* tail_code = code + 256;
      std::memcpy(tail_code, raw_shader, sizeof(raw_shader));
      const u64 tail_pc = reinterpret_cast<u64>(tail_code);
      const u64 tail_base = base + sampled.mips[1].offset;
      const u64 tail_bytes = sampled.size - sampled.mips[1].offset;
      gpu::Regs raw;
      raw[gpu::mmCOMPUTE_PGM_LO] = tail_pc >> 8;
      raw[gpu::mmCOMPUTE_PGM_HI] = tail_pc >> 40;
      raw[gpu::mmCOMPUTE_NUM_THREAD_X] = tail_bytes / 4;
      raw[gpu::mmCOMPUTE_NUM_THREAD_Y] = 1;
      raw[gpu::mmCOMPUTE_NUM_THREAD_Z] = 1;
      raw[gpu::mmCOMPUTE_PGM_RSRC2] = 5 << 1;
      raw[ud] = tail_base;
      raw[ud + 1] = (tail_base >> 32) | (4u << 16);
      raw[ud + 2] = tail_bytes / 4;
      raw[ud + 3] = (4u << 15) | (4u << 12);
      raw[ud + 4] = 0x5a5a5a5a;
      const u32 raw_groups[] = {1, 1, 1, 1};
      gpu::ps4::DispatchCompute(renderer, raw, raw_groups, 4);
      ASSERT_TRUE(gpu::render::CsSupplyTexture(
          base, sampled, width, height, nullptr,
          gpu::rhi::TextureState::kShaderRead, nullptr, true, &supplied_mips));
      EXPECT_EQ(supplied_mips, mips);
      auto* tail_guest = reinterpret_cast<u8*>(tail_base);
      ASSERT_TRUE(gpu::render::CsSupplyTexture(
          base, sampled, width, height, image,
          gpu::rhi::TextureState::kShaderRead, &seq, true, &supplied_mips));
      EXPECT_EQ(tail_guest[0], 0xa5);
      tail_guest[0] = 0xa5;
      EXPECT_FALSE(gpu::render::CsSupplyTexture(
          base, sampled, width, height, nullptr,
          gpu::rhi::TextureState::kShaderRead, nullptr, true, &supplied_mips));
    }
    EXPECT_NE(seq, 0u);
    EXPECT_EQ(guest[0], 0xa5);
    gpu::rhi::BufferDesc bd;
    const u32 mip0_bytes = block_w * block_h * elem * layers;
    bd.size = mip0_bytes + (mips > 1 ? 24 : 0);
    bd.usage = gpu::rhi::kBufferCopyDst;
    bd.memory = gpu::rhi::MemoryKind::kReadback;
    auto* result = gpu::render::Device().CreateBuffer(bd);
    ASSERT_NE(result, nullptr);
    gpu::rhi::TextureBarrier barrier{image, gpu::rhi::TextureState::kShaderRead,
                                     gpu::rhi::TextureState::kCopySrc};
    barrier.range.mips = mips;
    barrier.range.layers = layers;
    gpu::render::g_frame.list->Barrier(0, 0, &barrier, 1);
    gpu::rhi::BufferTextureCopy copies[3]{};
    for (u32 mip = 0, offset = 0; mip < mips; ++mip) {
      auto& copy = copies[mip];
      copy.buffer_offset = offset;
      copy.region.mip = mip;
      copy.region.width = base::Max(width >> mip, 1u);
      copy.region.height = base::Max(height >> mip, 1u);
      copy.region.layers = layers;
      offset += ((copy.region.width + 3) / 4) * ((copy.region.height + 3) / 4) *
                elem * layers;
    }
    gpu::render::g_frame.list->CopyTextureToBuffer(result, image, copies, mips);
    gpu::render::g_frame.list->Barrier(gpu::rhi::kAccessCopyWrite,
                                       gpu::rhi::kAccessHostRead);
    const u32 slot = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, 0);
    ASSERT_TRUE(gpu::render::Device().Wait(
        gpu::render::g_frame.slots[slot].submission));
    const auto* data = reinterpret_cast<const u32*>(result->mapped());
    for (u32 i = 0; i < mip0_bytes / 4; ++i) {
      const u32 word = i % (elem / 4);
      const u32 layer = i / (block_w * block_h * elem / 4);
      EXPECT_EQ(data[i], words[word] + (word == 0 ? layer : 0))
          << "trial=" << trial << "layer=" << layer;
    }
    for (u32 i = mip0_bytes / 4; i < bd.size / 4; ++i)
      EXPECT_EQ(data[i], 0x5a5a5a5au) << "tail word=" << i;
    EXPECT_EQ(guest[0], 0xa5);
    gpu::render::Device().Destroy(tail);
    gpu::render::Device().Destroy(result);
    gpu::render::Device().Destroy(image);
  }
  ASSERT_TRUE(FlushCsWritesLanded(renderer));
  host_memory::FreeMem(memory, 1048576);
}

TEST(VkDraw, CachedTextureLayoutsPreserveMipsLayersAndVolumeUploads) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  auto* guest = static_cast<u8*>(
      host_memory::AllocMem(reinterpret_cast<void*>(0x1213000000ull), 1048576,
                            host_memory::PageProtection::kW,
                            host_memory::AllocationType::kReservecommit));
  ASSERT_NE(guest, nullptr);
  for (u32 trial = 0; trial < 3; ++trial) {
    const bool bc = trial == 1, volume = trial == 2;
    const u32 width = bc ? 100 : volume ? 16 : 32;
    const u32 height = bc ? 52 : volume ? 8 : 16;
    const u32 layers = volume ? 4 : bc ? 1 : 2;
    const u32 mips = volume ? 1 : bc ? 5 : 4;
    const u32 elem = bc ? 16 : 4;
    const u32 tiling = bc ? gpu::gcn::kGfx10TilingBase : volume ? 8 : 14;
    gpu::gcn::TextureLayout32 layout;
    ASSERT_TRUE(gpu::gcn::BuildTextureLayout32(
        layout, bc ? (width + 3) / 4 : width, bc ? (height + 3) / 4 : height,
        bc ? (width + 3) / 4 : width, layers, mips, tiling, false, elem));
    if (bc)
      for (u32 mip = 0; mip < mips; ++mip) {
        layout.mips[mip].width = (base::Max(width >> mip, 1u) + 3) / 4;
        layout.mips[mip].height = (base::Max(height >> mip, 1u) + 3) / 4;
      }
    ASSERT_LE(layout.size, 1048576u);
    const u64 base = reinterpret_cast<u64>(guest);
    gpu::render::DrawInfo::DrawTex texture;
    texture.base = base;
    texture.w = width;
    texture.h = height;
    texture.pitch = width;
    texture.dfmt = bc ? 37 : 10;
    texture.nfmt = 0;
    texture.tiling = tiling;
    texture.layers = volume ? 1 : layers;
    texture.depth = volume ? layers : 1;
    texture.is_3d = volume;
    texture.arrayed = !volume && layers > 1;
    texture.view_layers = texture.layers;
    texture.mip_levels = texture.view_mips = mips;
    texture.swizzle = 0xfac;
    gpu::rhi::Texture* cached_image = nullptr;
    for (u32 pass = 0; pass < 2; ++pass) {
      std::memset(guest, 0, layout.size);
      base::Vector<u8> expected;
      gpu::rhi::BufferTextureCopy copies[16]{};
      for (u32 mip = 0; mip < mips; ++mip) {
        const auto& level = layout.mips[mip];
        const u32 bytes = level.width * level.height * elem;
        auto& copy = copies[mip];
        copy.buffer_offset = expected.size();
        copy.region.mip = mip;
        copy.region.width = base::Max(width >> mip, 1u);
        copy.region.height = base::Max(height >> mip, 1u);
        copy.region.layers = volume ? 1 : layers;
        copy.region.depth = volume ? layers : 1;
        for (u32 layer = 0; layer < layers; ++layer) {
          base::Vector<u8> pixels(bytes);
          for (u32 i = 0; i < bytes; ++i)
            pixels[i] = static_cast<u8>(i + pass * 73 + mip * 17 + layer * 31);
          ASSERT_TRUE(gpu::gcn::RetileTextureMip32(pixels.data(), guest, layout,
                                                   mip, layer));
          expected.insert(expected.end(), pixels.begin(), pixels.end());
        }
      }
      gpu::render::InvalidateTexRange(base, layout.size);
      gpu::render::BeginFrame(renderer);
      auto* view = gpu::render::TexViewFor(texture);
      ASSERT_NE(view, nullptr);
      if (cached_image)
        EXPECT_EQ(view->texture(), cached_image);
      cached_image = view->texture();
      gpu::render::BumpTextureEpoch();
      EXPECT_EQ(gpu::render::TexViewFor(texture), view);
      gpu::rhi::BufferDesc bd;
      bd.size = expected.size();
      bd.usage = gpu::rhi::kBufferCopyDst;
      bd.memory = gpu::rhi::MemoryKind::kReadback;
      auto* result = gpu::render::Device().CreateBuffer(bd);
      ASSERT_NE(result, nullptr);
      gpu::rhi::TextureBarrier barrier{cached_image,
                                       gpu::rhi::TextureState::kShaderRead,
                                       gpu::rhi::TextureState::kCopySrc};
      barrier.range.mips = mips;
      barrier.range.layers = volume ? 1 : layers;
      gpu::render::g_frame.list->Barrier(
          gpu::rhi::kAccessShaderRead, gpu::rhi::kAccessCopyRead, &barrier, 1);
      gpu::render::g_frame.list->CopyTextureToBuffer(result, cached_image,
                                                     copies, mips);
      barrier.before = gpu::rhi::TextureState::kCopySrc;
      barrier.after = gpu::rhi::TextureState::kShaderRead;
      gpu::render::g_frame.list->Barrier(
          gpu::rhi::kAccessCopyRead, gpu::rhi::kAccessShaderRead, &barrier, 1);
      gpu::render::g_frame.list->Barrier(gpu::rhi::kAccessCopyWrite,
                                         gpu::rhi::kAccessHostRead);
      const u32 slot = gpu::render::g_frame.slot_idx;
      gpu::render::EndFrame(renderer, 0);
      ASSERT_TRUE(gpu::render::Device().Wait(
          gpu::render::g_frame.slots[slot].submission));
      EXPECT_EQ(std::memcmp(result->mapped(), expected.data(), expected.size()),
                0)
          << "trial " << trial << ", pass " << pass;
      gpu::render::Device().Destroy(result);
    }
  }
  host_memory::FreeMem(guest, 1048576);
}

TEST(GcnCompute, CpuReadSeesLatestOfTwoWrites) {
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  alignas(65536) static u32 dest[64] = {};
  alignas(256) static const u32 code[4096] = {0x7e020204, 0xe0702000,
                                              0x80000100, 0xbf810000};
  static gpu::gcn::RecompiledCs compiled;
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  compiled = gpu::gcn::RecompileCompute({.cs_code = code,
                                         .num_thread_x = 64,
                                         .num_thread_y = 1,
                                         .num_thread_z = 1,
                                         .user_sgpr = 5,
                                         .tgid_enable = 0,
                                         .lds_dwords = 0});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(compiled.ok);
  ASSERT_EQ(compiled.resources.size(), 1u);
  gpu::render::ComputeInfo ci;
  ci.cs_addr = reinterpret_cast<u64>(code);
  ci.recomp = &compiled;
  ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
  ci.num_res = 1;
  auto& resource = ci.res[0];
  resource.base = reinterpret_cast<u64>(dest);
  resource.size = resource.guest_size = sizeof(dest);
  resource.binding = compiled.resources[0].binding;
  resource.written = resource.shader_writes = true;
  ci.user_data[0] = static_cast<u32>(resource.base);
  ci.user_data[1] = (resource.base >> 32) | (4u << 16);
  ci.user_data[2] = 64;
  ci.user_data[3] = (4u << 15) | (4u << 12);
  for (u32 trial = 0; trial < 3; trial++) {
    ci.user_data[4] = trial * 2 + 1;
    ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
    ci.user_data[4]++;
    ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
    ASSERT_TRUE(gpu::render::FlushCsWritesRange(
        renderer, resource.base, resource.size, "test-readback"));
    for (u32 value : dest)
      EXPECT_EQ(value, ci.user_data[4]);
  }
}

TEST(GcnCompute, MergingChildInvalidatesParentReadback) {
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  base::OptionBase* merge = nullptr;
  base::OptionBase::VisitAll([&](const base::OptionBase* option) {
    if (std::strcmp(option->name(), "DELTA_GPU_CS_TRUTH") == 0)
      merge = const_cast<base::OptionBase*>(option);
  });
  ASSERT_NE(merge, nullptr);
  struct ResetOption {
    base::OptionBase* option;
    ~ResetOption() { option->Reset(); }
  } reset{merge};
  alignas(65536) static u32 dest[2][64] = {};
  alignas(256) static const u32 write_code[4096] = {0x7e020204, 0xe0702000,
                                                    0x80000100, 0xbf810000};
  alignas(256) static const u32 read_code[4096] = {0xe0302000, 0x80000100,
                                                   0xbf810000};
  static gpu::gcn::RecompiledCs writer, reader;
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  writer = gpu::gcn::RecompileCompute({.cs_code = write_code,
                                       .num_thread_x = 64,
                                       .num_thread_y = 1,
                                       .num_thread_z = 1,
                                       .user_sgpr = 5,
                                       .tgid_enable = 0,
                                       .lds_dwords = 0});
  reader = gpu::gcn::RecompileCompute({.cs_code = read_code,
                                       .num_thread_x = 64,
                                       .num_thread_y = 1,
                                       .num_thread_z = 1,
                                       .user_sgpr = 4,
                                       .tgid_enable = 0,
                                       .lds_dwords = 0});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(writer.ok);
  ASSERT_TRUE(reader.ok);
  ASSERT_EQ(writer.resources.size(), 1u);
  ASSERT_EQ(reader.resources.size(), 1u);
  for (u32 trial = 0; trial < 2; trial++) {
    const u64 parent = reinterpret_cast<u64>(dest[trial]);
    auto dispatch = [&](u64 base, u32 count, bool write, u32 value) {
      gpu::render::ComputeInfo ci;
      ci.cs_addr = reinterpret_cast<u64>(write ? write_code : read_code);
      ci.recomp = write ? &writer : &reader;
      ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
      ci.num_res = 1;
      auto& resource = ci.res[0];
      resource.base = base;
      resource.size = resource.guest_size = count * sizeof(u32);
      resource.binding = ci.recomp->resources[0].binding;
      resource.written = resource.shader_writes = write;
      resource.read = !write;
      ci.user_data[0] = static_cast<u32>(base);
      ci.user_data[1] = (base >> 32) | (4u << 16);
      ci.user_data[2] = count;
      ci.user_data[3] = (4u << 15) | (4u << 12);
      ci.user_data[4] = value;
      return gpu::render::Dispatch(renderer, ci);
    };
    ASSERT_TRUE(dispatch(parent, 64, true, 1));
    ASSERT_TRUE(
        gpu::render::FlushCsWritesRange(renderer, parent, 256, "test-merge"));
    ASSERT_TRUE(dispatch(parent, 64, true, 3));
    ASSERT_TRUE(merge->SetFromString("0"));
    ASSERT_TRUE(dispatch(parent + 64, 16, true, 2));
    ASSERT_TRUE(merge->SetFromString("1"));
    ASSERT_TRUE(dispatch(parent + (trial ? 64 : 0), trial ? 16 : 64, false, 0));
    ASSERT_TRUE(
        gpu::render::FlushCsWritesRange(renderer, parent, 256, "test-merge"));
    for (u32 lane = 0; lane < 64; lane++)
      EXPECT_EQ(dest[trial][lane], lane >= 16 && lane < 32 ? 2u : 3u)
          << "read path " << trial << ", lane " << lane;
  }
}

TEST(GcnCompute, DirtyExtentTracksStoresRatherThanStagingPadding) {
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  alignas(65536) static u32 dest[2][32768] = {};
  alignas(256) static const u32 code[2][4096] = {
      {0x7e020204, 0xe0702000, 0x80000100, 0xbf810000},
      {0x7e020204, 0xea242000, 0x80000100, 0xbf810000}};
  static gpu::gcn::RecompiledCs shaders[2];
  for (u32 trial = 0; trial < 2; trial++) {
    SCOPED_TRACE(trial);
    auto& compiled = shaders[trial];
    const auto previous_isa = gpu::gcn::DefaultIsaMode();
    gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
    compiled = gpu::gcn::RecompileCompute({.cs_code = code[trial],
                                           .num_thread_x = 64,
                                           .num_thread_y = 1,
                                           .num_thread_z = 1,
                                           .user_sgpr = 5,
                                           .tgid_enable = 0,
                                           .lds_dwords = 0});
    gpu::gcn::SetDefaultIsaMode(previous_isa);
    ASSERT_TRUE(compiled.ok);
    ASSERT_EQ(compiled.resources.size(), 1u);
    gpu::render::ComputeInfo ci;
    ci.cs_addr = reinterpret_cast<u64>(code[trial]);
    ci.recomp = &compiled;
    ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
    ci.num_res = 1;
    auto& resource = ci.res[0];
    const u64 base = resource.base = reinterpret_cast<u64>(dest[trial]);
    resource.size = resource.guest_size = sizeof(dest[trial]);
    resource.binding = compiled.resources[0].binding;
    resource.written = resource.shader_writes = true;
    ci.user_data[0] = static_cast<u32>(base);
    ci.user_data[1] = (base >> 32) | (4u << 16);
    ci.user_data[3] = (4u << 15) | (4u << 12);
    auto dispatch = [&](u32 records, u64 extent, u32 value) {
      ci.user_data[2] = records;
      ci.user_data[4] = value;
      resource.write_bytes = extent;
      return gpu::render::Dispatch(renderer, ci);
    };
    ASSERT_TRUE(dispatch(32, 128, 1));
    EXPECT_TRUE(gpu::render::CsRangeDirtyOverlapping(base + 127, 1));
    EXPECT_FALSE(gpu::render::CsRangeDirtyOverlapping(base + 128, 1));
    EXPECT_FALSE(gpu::render::CsRangeMaybeDirty(base + 65536, 4));
    dest[trial][16384] = 9;
    const u64 submitted = gpu::render::Device().LastSubmission();
    ASSERT_TRUE(gpu::render::FlushCsWritesRange(renderer, base + 65536, 4,
                                                "test-padding"));
    EXPECT_EQ(gpu::render::Device().LastSubmission(), submitted);
    EXPECT_EQ(dest[trial][0], 0u);
    ASSERT_TRUE(dispatch(64, 256, 2));
    ASSERT_TRUE(dispatch(32, 128, 3));
    EXPECT_TRUE(gpu::render::CsRangeDirtyOverlapping(base + 255, 1));
    EXPECT_FALSE(gpu::render::CsRangeDirtyOverlapping(base + 256, 1));
    ASSERT_TRUE(
        gpu::render::FlushCsWritesRange(renderer, base, 256, "test-extent"));
    for (u32 lane = 0; lane < 64; lane++)
      EXPECT_EQ(dest[trial][lane], lane < 32 ? 3u : 2u);
    gpu::render::BeginFrame(renderer);
    ASSERT_TRUE(dispatch(64, 0, 4));
    EXPECT_TRUE(gpu::render::CsHoldsGeometry(base, sizeof(dest[trial])));
    ASSERT_TRUE(dispatch(32, 128, 5));
    EXPECT_TRUE(gpu::render::CsRangeDirtyOverlapping(base + 65536, 4));
    EXPECT_TRUE(gpu::render::CsRangeMaybeDirty(base + 65536, 4));
    ASSERT_TRUE(FlushCsWritesLanded(renderer));
    EXPECT_FALSE(
        gpu::render::CsRangeDirtyOverlapping(base, sizeof(dest[trial])));
    EXPECT_FALSE(gpu::render::CsRangeMaybeDirty(base + 65536, 4));
    for (u32 lane = 0; lane < 64; lane++)
      EXPECT_EQ(dest[trial][lane], lane < 32 ? 5u : 4u);
    EXPECT_EQ(dest[trial][16384], 9u);
    gpu::render::EndFrame(renderer, 0);
    ASSERT_TRUE(dispatch(0, 128, 6));
    ASSERT_TRUE(FlushCsWritesLanded(renderer));
    for (u32 lane = 0; lane < 64; lane++)
      EXPECT_EQ(dest[trial][lane], lane < 32 ? 5u : 4u);
  }
}

TEST(RdnaResources, RepeatedDescriptorLoadsReuseTextureBindings) {
  base::Vector<u32> code;
  for (u32 i = 0; i < 32; ++i) {
    code.insert(code.end(), {0xf408040e, 0xfa000030, 0xf09c0108, 0x00040f05});
  }
  code.push_back(0xbf810000);
  const auto plan =
      gpu::rdna::RdnaPlanMimg(gpu::rdna::Decode(code.data(), code.size()));
  EXPECT_EQ(plan.binding_srsrc.size(), 1u);
  EXPECT_EQ(plan.binding_by_pc.size(), 32u);

  code.insert(code.begin() + 4, 0xbe9c0381);
  auto changed =
      gpu::rdna::RdnaPlanMimg(gpu::rdna::Decode(code.data(), code.size()));
  EXPECT_EQ(changed.binding_srsrc.size(), 2u);
  code[6] = 0xfa000040;
  changed =
      gpu::rdna::RdnaPlanMimg(gpu::rdna::Decode(code.data(), code.size()));
  EXPECT_EQ(changed.binding_srsrc.size(), 3u);

  code.insert(code.end() - 1, {0xf0200108, 0x00000400});
  changed =
      gpu::rdna::RdnaPlanMimg(gpu::rdna::Decode(code.data(), code.size()));
  EXPECT_EQ(changed.binding_srsrc.size(), 33u);
}

TEST(VkDraw, MeshWorkgroupsExpandInputPointsIntoTriangles) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) || !gpu::render::Device().caps().mesh_shader)
    GTEST_SKIP() << "Mesh shading is required";
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32]{};
  static auto program = gpu::rdna::Recompile({.vs_code = vs,
                                              .ps_code = ps,
                                              .vs_user_data = user_data,
                                              .ps_user_data = user_data});
  ASSERT_TRUE(program.ok);
  using gpu::gcn::spirv::Id;
  gpu::gcn::spirv::Module m;
  m.Capability(spv::Capability::MeshShadingEXT);
  m.Extension("SPV_EXT_mesh_shader");
  const Id u = m.TypeInt(), f = m.TypeFloat(), v4 = m.TypeVec(f, 4);
  const auto uc = [&](u32 v) { return m.ConstU32(v); };
  const auto fc = [&](float v) { return m.ConstF32(v); };
  const Id uv3 = m.TypeVec(u, 3);
  const Id group = m.Variable(m.TypePointer(spv::StorageClass::Input, uv3),
                              spv::StorageClass::Input);
  m.Decorate(group, spv::Decoration::BuiltIn,
             {static_cast<u32>(spv::BuiltIn::WorkgroupId)});
  const Id pos =
      m.Variable(m.TypePointer(spv::StorageClass::Output, m.TypeArray(v4, 3)),
                 spv::StorageClass::Output);
  m.Decorate(pos, spv::Decoration::BuiltIn,
             {static_cast<u32>(spv::BuiltIn::Position)});
  const Id prim =
      m.Variable(m.TypePointer(spv::StorageClass::Output, m.TypeArray(uv3, 1)),
                 spv::StorageClass::Output);
  m.Decorate(prim, spv::Decoration::BuiltIn,
             {static_cast<u32>(spv::BuiltIn::PrimitiveTriangleIndicesEXT)});
  const Id main =
      m.BeginFunction(m.TypeVoid(), m.TypeFunction(m.TypeVoid(), {}));
  const Id gx = m.CompositeExtract(u, m.Load(uv3, group), 0);
  const Id offset = m.Emit(spv::Op::OpFSub, f,
                           {m.Emit(spv::Op::OpConvertUToF, f, {gx}), fc(.5f)});
  m.EmitVoid(spv::Op::OpSetMeshOutputsEXT, {uc(3), uc(1)});
  for (u32 i = 0; i < 3; ++i) {
    const float x[] = {-.4f, .4f, 0.f}, y[] = {-.5f, -.5f, .5f};
    const Id p = m.CompositeConstruct(
        v4, {m.Emit(spv::Op::OpFAdd, f, {offset, fc(x[i])}), fc(y[i]), fc(0),
             fc(1)});
    m.Store(m.AccessChain(m.TypePointer(spv::StorageClass::Output, v4), pos,
                          {uc(i)}),
            p);
  }
  m.Store(m.AccessChain(m.TypePointer(spv::StorageClass::Output, uv3), prim,
                        {uc(0)}),
          m.CompositeConstruct(uv3, {uc(0), uc(1), uc(2)}));
  m.ReturnVoid();
  m.EndFunction();
  m.EntryPoint(spv::ExecutionModel::MeshEXT, main, "main", {group, pos, prim});
  m.ExecMode(main, spv::ExecutionMode::LocalSize, {1, 1, 1});
  m.ExecMode(main, spv::ExecutionMode::OutputVertices, {3});
  m.ExecMode(main, spv::ExecutionMode::OutputPrimitivesEXT, {1});
  m.ExecMode(main, spv::ExecutionMode::OutputTrianglesEXT, {});
  base::String error;
  ASSERT_TRUE(
      gpu::gcn::spirv::Finalize(m.Assemble(), &program.mesh_spirv, &error))
      << error.c_str();
  program.vs_spirv.clear();
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &program;
  draw.prim_type = 1;
  draw.vertex_count = 2;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  EXPECT_EQ(pixels[(8 * 16 + 4) * 4], 255);
  EXPECT_EQ(pixels[(8 * 16 + 12) * 4], 255);
  EXPECT_EQ(pixels[(8 * 16 + 8) * 4], 0);
}

TEST(VkDraw, SplitNggStagesTransferLdsAndExportConnectivity) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) || !gpu::render::Device().caps().mesh_shader)
    GTEST_SKIP() << "Mesh shading is required";
  if (std::strstr(gpu::render::Device().caps().device_name, "llvmpipe"))
    GTEST_SKIP() << "LLVMpipe crashes compiling the split NGG mesh shader";
  const u32 es[4096] = {0x34000a82, 0xd8340000, 0x00000500, 0xbe802006};
  const u32 gs[4096] = {
      0xd8d80000, 0x02000000, 0x7e000d02, 0x100000f0, 0x060000f1, 0x7e0202f1,
      0x7e0602f0, 0x7d840481, 0x02020701, 0x7e040280, 0x7e0602f2, 0xf80008cf,
      0x03020100, 0x7e0802ff, 0x00200400, 0xbefe0481, 0xf8000941, 0x00000004,
      0xbefe04c1, 0xbefc03ff, 0x00001003, 0xbf900009, 0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32]{};
  const gpu::rdna::NggConfig cfg{gs, 64, 3, 3, 1, 128};
  static const auto kProgram = gpu::rdna::Recompile({.vs_code = es,
                                                     .ps_code = ps,
                                                     .vs_user_data = user_data,
                                                     .ps_user_data = user_data,
                                                     .ps_input_ena = 0,
                                                     .gl_clip_space = false,
                                                     .vs_user_sgprs = 0,
                                                     .ps_user_sgprs = 0,
                                                     .ps_in_cntl = nullptr,
                                                     .ps_num_interp = 0,
                                                     .ngg = &cfg});
  ASSERT_TRUE(kProgram.ok);
  ASSERT_FALSE(kProgram.mesh_spirv.empty());
  ASSERT_TRUE(kProgram.vs_spirv.empty());
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.prim_type = 1;
  draw.vertex_count = 3;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  EXPECT_EQ(pixels[(8 * 16 + 8) * 4], 255);
  EXPECT_EQ(pixels[0], 0);
}

TEST(VkDraw, UnifiedNggProgramExportsTriangleConnectivity) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) || !gpu::render::Device().caps().mesh_shader)
    GTEST_SKIP() << "Mesh shading is required";
  if (std::strstr(gpu::render::Device().caps().device_name, "llvmpipe"))
    GTEST_SKIP() << "LLVMpipe crashes compiling the unified NGG mesh shader";
  alignas(16384) static const u32 gs[4096] = {
      0x7e040305, 0x7e000d02, 0x100000f0, 0x060000f1, 0x7e0202f1, 0x7e0602f0,
      0x7d840481, 0x02020701, 0x7e040280,
      0xbe821f00, 0x7e060202,  // s_getpc_b64 s[2:3], v_mov_b32 v3, s2
      0xf80008cf, 0x03020100,
      0x7e0802ff, 0x00200400, 0xbefe0481, 0xf8000941, 0x00000004, 0xbefe04c1,
      0xbefc03ff, 0x00001003, 0xbf900009, 0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32]{};
  const gpu::rdna::NggConfig cfg{gs, 64, 3, 3, 1, 128, 0, false};
  static const auto kProgram = gpu::rdna::Recompile({.vs_code = gs,
                                                     .ps_code = ps,
                                                     .vs_user_data = user_data,
                                                     .ps_user_data = user_data,
                                                     .ps_input_ena = 0,
                                                     .gl_clip_space = false,
                                                     .vs_user_sgprs = 0,
                                                     .ps_user_sgprs = 0,
                                                     .ps_in_cntl = nullptr,
                                                     .ps_num_interp = 0,
                                                     .ngg = &cfg});
  ASSERT_TRUE(kProgram.ok);
  EXPECT_TRUE(gpu::rdna::HasNggPrimitiveExports(gs));
  EXPECT_FALSE(gpu::rdna::HasNggTransfer(gs));
  ASSERT_FALSE(kProgram.mesh_spirv.empty());
  ASSERT_TRUE(kProgram.vs_spirv.empty());
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  // Position.w receives the low word of the PC after s_getpc, 1.0f.
  draw.vs_addr = 0x103f800000ull - 10 * sizeof(u32);
  draw.prim_type = 1;
  draw.vertex_count = 3;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  EXPECT_EQ(pixels[(8 * 16 + 8) * 4], 255);
  EXPECT_EQ(pixels[0], 0);
}

TEST(VkDraw, MeshProbeRecordsNggCountsAndPrimitives) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) || !gpu::render::Device().caps().mesh_shader)
    GTEST_SKIP() << "Mesh shading is required";
  if (std::strstr(gpu::render::Device().caps().device_name, "llvmpipe"))
    GTEST_SKIP() << "LLVMpipe crashes compiling the unified NGG mesh shader";
  if (!gpu::render::Device().caps().buffer_address)
    GTEST_SKIP() << "Buffer device addresses are required";
  alignas(16384) static const u32 gs[4096] = {
      0x7e040305, 0x7e000d02, 0x100000f0, 0x060000f1, 0x7e0202f1, 0x7e0602f0,
      0x7d840481, 0x02020701, 0x7e040280, 0x7e0602f2, 0xf80008cf, 0x03020100,
      0x7e0802ff, 0x00200400, 0xbefe0481, 0xf8000941, 0x00000004, 0xbefe04c1,
      0xbefc03ff, 0x00001003, 0xbf900009, 0xbf810000};
  base::OptionBase* shader = nullptr;
  base::OptionBase::VisitAll([&](const base::OptionBase* option) {
    if (std::strcmp(option->name(), "DELTA_GPU_RDNA_MESHPROBE_ES") == 0)
      shader = const_cast<base::OptionBase*>(option);
  });
  ASSERT_NE(shader, nullptr);
  char address[32];
  std::snprintf(address, sizeof address, "%#llx",
                static_cast<unsigned long long>(reinterpret_cast<u64>(gs)));
  ASSERT_TRUE(shader->SetFromString(address));
  ASSERT_EQ(gpu::rdna::MeshProbeShader(), reinterpret_cast<u64>(gs));
  gpu::rhi::BufferDesc desc;
  desc.size = u64(gpu::gcn::kMeshProbeSlots + 1) *
              gpu::gcn::kMeshProbeSlotWords * 4;
  desc.usage = gpu::rhi::kBufferStorage | gpu::rhi::kBufferAddress;
  desc.memory = gpu::rhi::MemoryKind::kReadback;
  auto* probe = gpu::render::Device().CreateBuffer(desc);
  ASSERT_NE(probe, nullptr);
  auto* words = reinterpret_cast<u32*>(probe->mapped());
  words[0] = 0;
  gpu::gcn::g_mesh_probe = probe->address();
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32]{};
  const gpu::rdna::NggConfig cfg{gs, 64, 3, 3, 1, 128, 0, false};
  static const auto kProgram = gpu::rdna::Recompile({.vs_code = gs,
                                                     .ps_code = ps,
                                                     .vs_user_data = user_data,
                                                     .ps_user_data = user_data,
                                                     .ps_input_ena = 0,
                                                     .gl_clip_space = false,
                                                     .vs_user_sgprs = 0,
                                                     .ps_user_sgprs = 0,
                                                     .ps_in_cntl = nullptr,
                                                     .ps_num_interp = 0,
                                                     .ngg = &cfg});
  gpu::gcn::g_mesh_probe = 0;
  ASSERT_TRUE(shader->SetFromString("0"));
  ASSERT_TRUE(kProgram.ok);
  ASSERT_FALSE(kProgram.mesh_spirv.empty());
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.prim_type = 1;
  draw.vertex_count = 3;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  ASSERT_TRUE(gpu::render::Device().Wait(
      gpu::render::g_frame.slots[slot_index].submission));
  ASSERT_EQ(words[0], 64u);
  constexpr u32 kWords = gpu::gcn::kMeshProbeSlotWords;
  base::Array<bool, 64> lanes{};
  for (u32 s = 0; s < 64; ++s) {
    SCOPED_TRACE(s);
    const u32* e = words + (s + 1) * kWords;
    u32 check = s;
    for (u32 i = 0; i < kWords - 1; ++i)
      check = check * 0x9E3779B1u + e[i];
    EXPECT_EQ(e[kWords - 1], check);
    EXPECT_EQ(e[0], gpu::gcn::kMeshProbeMark);
    EXPECT_EQ(e[1], 0u);
    ASSERT_LT(e[3], 64u);
    lanes[e[3]] = true;
    EXPECT_EQ(e[4], 3u);
    EXPECT_EQ(e[5], 1u);
    EXPECT_EQ(e[6], 3u | (1u << 16));
    EXPECT_EQ(e[13], 3u);
    EXPECT_EQ(e[26], 1u);
    if (e[3] == 0)
      EXPECT_EQ(e[8] & 0x80000000u, 0u);
  }
  for (bool seen : lanes)
    EXPECT_TRUE(seen);
}

TEST(VkDraw, NggPointBatchesPreserveEveryExpandedQuad) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) || !gpu::render::Device().caps().mesh_shader)
    GTEST_SKIP() << "Mesh shading is required";
  if (std::strstr(gpu::render::Device().caps().device_name, "llvmpipe"))
    GTEST_SKIP() << "LLVMpipe crashes compiling NGG mesh shaders";
  const StagedComputeOnly staged;
  EnableWriteTracking();
  base::Array<u32, 4096> code{};
  u32 pc = 0;
  const auto v1 = [&](u32 op, u32 dst, u32 src) {
    code[pc++] = 0x7e000000 | (dst << 17) | (op << 9) | src;
  };
  const auto v2 = [&](u32 op, u32 dst, u32 src, u32 other) {
    code[pc++] = (op << 25) | (dst << 17) | (other << 9) | src;
  };
  const auto literal = [&](u32 op, u32 dst, u32 value, u32 other) {
    v2(op, dst, 255, other);
    code[pc++] = value;
  };
  v2(0x16, 1, 130, 0);
  v2(0x16, 2, 130, 1);
  v2(0x26, 3, 261, 1);
  v2(0x25, 3, 258, 3);
  v2(0x1b, 4, 129, 1);
  v2(0x16, 5, 129, 1);
  v2(0x1b, 5, 129, 5);
  v1(6, 10, 259);
  literal(8, 10, 0x3e800000, 10);
  literal(3, 10, 0xbf400000, 10);
  v1(6, 4, 260);
  literal(8, 4, 0x3e000000, 4);
  v2(3, 10, 260, 10);
  v1(6, 11, 261);
  v2(8, 11, 240, 11);
  literal(3, 11, 0xbe800000, 11);
  v1(6, 14, 264);
  literal(8, 14, 0x3e000000, 14);
  v2(3, 11, 270, 11);
  v1(1, 12, 128);
  v1(1, 13, 242);
  code[pc++] = 0xf80008cf;
  code[pc++] = 0x0d0c0b0a;
  v2(0x16, 6, 129, 1);
  v2(0x1a, 6, 130, 6);
  v2(0x1b, 7, 129, 1);
  v2(0x1a, 8, 129, 7);
  v2(0x25, 8, 262, 8);
  v2(0x25, 8, 129, 8);
  v2(0x25, 9, 130, 6);
  v2(0x25, 6, 263, 6);
  v2(0x1a, 8, 138, 8);
  v2(0x1a, 9, 148, 9);
  v2(0x1c, 6, 264, 6);
  v2(0x1c, 6, 265, 6);
  code[pc++] = 0xf8000941;
  code[pc++] = 6;
  v1(1, 8, 3);
  literal(0x1b, 8, 255, 8);
  v2(0x1a, 9, 130, 8);
  v2(0x1a, 8, 141, 8);
  v2(0x1c, 9, 264, 9);
  v1(2, 0, 265);
  code[pc++] = 0xbefc0300;
  code[pc++] = 0xbf900009;
  code[pc++] = 0xbf810000;
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32]{};
  const u32 batches[] = {6, 2, 4};
  static base::Array<gpu::gcn::Recompiled, 3> programs;
  alignas(65536) static base::Array<base::Array<u8, 65536>, 30> targets{};
  alignas(65536) static u32 args[30][16384]{};
  alignas(256) static const u32 producer[2][4096] = {
      {0x7e020204, 0xe0702000, 0x80000100, 0xbf810000},
      {0x7e020204, 0x7e040204, 0xe0742000, 0x80000100, 0xbf810000}};
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static const gpu::gcn::RecompiledCs compiled[] = {
      gpu::gcn::RecompileCompute({.cs_code = producer[0],
                                  .num_thread_x = 1,
                                  .num_thread_y = 1,
                                  .num_thread_z = 1,
                                  .user_sgpr = 5,
                                  .tgid_enable = 0,
                                  .lds_dwords = 0}),
      gpu::gcn::RecompileCompute({.cs_code = producer[1],
                                  .num_thread_x = 1,
                                  .num_thread_y = 1,
                                  .num_thread_z = 1,
                                  .user_sgpr = 5,
                                  .tgid_enable = 0,
                                  .lds_dwords = 0})};
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(compiled[0].ok);
  ASSERT_TRUE(compiled[1].ok);
  base::Array<u8, 64 * 16 * 4> reference{};
  for (u32 i = 0; i < 3; ++i) {
    SCOPED_TRACE(batches[i]);
    const gpu::rdna::NggConfig cfg{
        code.data(),    64,  batches[i], batches[i] * 4,
        batches[i] * 2, 128, 0,          false};
    programs[i] = gpu::rdna::Recompile({.vs_code = code.data(),
                                        .ps_code = ps,
                                        .vs_user_data = user_data,
                                        .ps_user_data = user_data,
                                        .ps_input_ena = 0,
                                        .gl_clip_space = false,
                                        .vs_user_sgprs = 0,
                                        .ps_user_sgprs = 0,
                                        .ps_in_cntl = nullptr,
                                        .ps_num_interp = 0,
                                        .ngg = &cfg});
    ASSERT_TRUE(programs[i].ok);
    for (u32 mode = 0; mode < 10; ++mode) {
      SCOPED_TRACE(mode);
      const u32 target = i * 10 + mode;
      const u64 argument_base = reinterpret_cast<u64>(args[target]);
      args[target][0] = mode == 2 || mode == 5 ? 0
                        : mode == 3            ? 2
                        : mode == 8            ? ~0u
                                               : 6;
      args[target][1] = mode == 4 ? 0 : mode == 7 ? 2 : 1;
      args[target][2] = mode == 3 ? 2 : 0;
      args[target][3] = mode == 6 ? 2 : 0;
      gpu::render::CollectGuestWrites();
      gpu::render::DrawInfo draw;
      draw.recomp = &programs[i];
      draw.prim_type = 1;
      draw.vertex_count = mode ? 1 : 6;
      draw.indirect_args = mode ? argument_base : 0;
      draw.rt_base = draw.mrt_base[0] =
          reinterpret_cast<u64>(targets[target].data());
      draw.rt_w = 64;
      draw.rt_h = 16;
      draw.mrt_count = draw.mrt_bound_mask = 1;
      draw.mrt_info[0] = 10u << 2;
      gpu::render::BeginFrame(renderer);
      gpu::render::ComputeInfo ci;
      if (mode == 2 || mode == 9) {
        ci.cs_addr = reinterpret_cast<u64>(producer[0]);
        ci.recomp = &compiled[0];
        ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
        ci.num_res = 1;
        ci.res[0].base = argument_base;
        ci.res[0].size = ci.res[0].guest_size = 16;
        ci.res[0].binding = compiled[0].resources[0].binding;
        ci.res[0].written = ci.res[0].shader_writes = true;
        ci.user_data[0] = u32(argument_base);
        ci.user_data[1] = u32(argument_base >> 32) | (4u << 16);
        ci.user_data[2] = 4;
        ci.user_data[3] = (4u << 15) | (4u << 12);
        ci.user_data[4] = 6;
        ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
        EXPECT_EQ(args[target][0], mode == 2 ? 0u : 6u);
      }
      const u64 writeback = gpu::render::cs::g_cs_stats.wb_why_bytes;
      const u64 indirect = gpu::render::g_mesh_indirect_n;
      ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
      EXPECT_EQ(gpu::render::g_mesh_indirect_n, indirect + (mode != 0));
      if (mode == 2 || mode == 9) {
        if (mode == 9) {
          ci.cs_addr = reinterpret_cast<u64>(producer[1]);
          ci.recomp = &compiled[1];
          ci.res[0].base = argument_base - 4;
          ci.res[0].size = ci.res[0].guest_size = 8;
          ci.user_data[0] = u32(ci.res[0].base);
          ci.user_data[1] = u32(ci.res[0].base >> 32) | (8u << 16);
          ci.user_data[2] = 1;
        }
        ci.user_data[4] = 0;
        ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
        draw.viewport_x_scale = 32;
        draw.viewport_y_scale = 8;
        draw.viewport_x_offset = 32;
        draw.viewport_y_offset = 4;
        ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
        EXPECT_EQ(gpu::render::g_mesh_indirect_n, indirect + 2);
      }
      if (mode != 9)
        EXPECT_EQ(gpu::render::cs::g_cs_stats.wb_why_bytes, writeback);
      const u32 slot_index = gpu::render::g_frame.slot_idx;
      gpu::render::EndFrame(renderer, draw.rt_base);
      const auto& slot = gpu::render::g_frame.slots[slot_index];
      ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
      ASSERT_TRUE(slot.presentable);
      const auto* pixels = slot.readback->mapped();
      if (mode == 4 || mode == 5 || mode == 8) {
        for (u32 pixel = 0; pixel < 64 * 16; ++pixel)
          EXPECT_EQ(pixels[pixel * 4], 0);
        continue;
      }
      for (u32 q = 0; q < 6; ++q) {
        const bool visible = mode != 3 || (q >= 2 && q < 4);
        const u32 row = mode == 6 ? 6 : mode == 7 ? 5 : 8;
        EXPECT_EQ(pixels[(row * 64 + 10 + q * 8) * 4], visible ? 255 : 0);
        EXPECT_EQ(pixels[(row * 64 + 14 + q * 8) * 4], 0);
        if (mode == 6)
          EXPECT_EQ(pixels[(9 * 64 + 10 + q * 8) * 4], 0);
        if (mode == 2 || mode == 9)
          EXPECT_EQ(pixels[(4 * 64 + 10 + q * 8) * 4], 0);
      }
      if (!i && !mode)
        base::CopyN(pixels, reference.size(), reference.begin());
      else if (mode < 3 || mode == 9)
        EXPECT_TRUE(std::equal(reference.begin(), reference.end(), pixels));
    }
  }
}

TEST(VkDraw, MeshConstantWindowsExceedTheDynamicDescriptorLimit) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) || !gpu::render::Device().caps().mesh_shader)
    GTEST_SKIP() << "Mesh shading is required";
  if (std::strstr(gpu::render::Device().caps().device_name, "llvmpipe"))
    GTEST_SKIP()
        << "LLVMpipe crashes compiling the mesh constant-window shader";
  const u32 es[4096] = {0x34000a82, 0xd8340000, 0x00000500, 0xbe802006};
  base::Array<u32, 256> gs{};
  u32 pc = 0;
  for (u32 window = 0; window < 17; ++window) {
    gs[pc++] = 0xf4200004;
    gs[pc++] = 0xfa000000 | (window * gpu::gcn::kCbufDwords * 4);
  }
  const u32 body[] = {
      0xd8d80000, 0x02000000, 0x7e000d02, 0x100000f0, 0x060000f1, 0x06000000,
      0x7e0202f1, 0x7e0602f0, 0x7d840481, 0x02020701, 0x7e040280, 0x7e0602f2,
      0xf80008cf, 0x03020100, 0x7e0802ff, 0x00200400, 0xbefe0481, 0xf8000941,
      0x00000004, 0xbefe04c1, 0xbefc03ff, 0x00001003, 0xbf900009, 0xbf810000};
  base::Copy(body, body + base::ArraySize(body), gs.begin() + pc);
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32]{};
  const gpu::rdna::NggConfig cfg{gs.data(), 64, 3, 3, 1, 128};
  static const auto kProgram = gpu::rdna::Recompile({.vs_code = es,
                                                     .ps_code = ps,
                                                     .vs_user_data = user_data,
                                                     .ps_user_data = user_data,
                                                     .ps_input_ena = 0,
                                                     .gl_clip_space = false,
                                                     .vs_user_sgprs = 4,
                                                     .ps_user_sgprs = 0,
                                                     .ps_in_cntl = nullptr,
                                                     .ps_num_interp = 0,
                                                     .ngg = &cfg});
  ASSERT_TRUE(kProgram.ok);
  ASSERT_EQ(kProgram.vs_cbufs.size(), 17u);
  ASSERT_TRUE(kProgram.indirect_cbufs);
  static base::Array<float, 17 * gpu::gcn::kCbufDwords> constants{};
  alignas(65536) static base::Array<base::Array<u8, 65536>, 3> targets{};
  for (u32 frame = 0; frame < 3; ++frame) {
    constants[16 * gpu::gcn::kCbufDwords] = frame == 1 ? .5f : -.5f;
    gpu::render::DrawInfo draw;
    draw.recomp = &kProgram;
    draw.prim_type = 1;
    draw.vertex_count = 3;
    for (const auto& cb : kProgram.vs_cbufs) {
      draw.cbufs[cb.binding] = {
          reinterpret_cast<u64>(constants.data() + cb.first_dword),
          cb.num_dwords * 4};
      draw.num_cbufs = base::Max(draw.num_cbufs, cb.binding + 1);
    }
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[frame].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    gpu::render::BeginFrame(renderer);
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    const u32 expected_x = frame == 1 ? 12 : 4;
    EXPECT_EQ(pixels[(8 * 16 + expected_x) * 4], 255) << "frame " << frame;
    EXPECT_EQ(pixels[(8 * 16 + (16 - expected_x)) * 4], 0) << "frame " << frame;
  }
}

TEST(VkDraw, SplitNggUserWindowsAndHighPixelRegistersRemainDistinct) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) || !gpu::render::Device().caps().mesh_shader)
    GTEST_SKIP() << "Mesh shading is required";
  if (std::strstr(gpu::render::Device().caps().device_name, "llvmpipe"))
    GTEST_SKIP() << "LLVMpipe crashes compiling NGG mesh shaders";
  const u32 es[4096] = {0x34000a83, 0x7e0c0208, 0xd8340000, 0x00000500,
                        0xd8340004, 0x00000600, 0xbe802006};
  const u32 gs[4096] = {
      0x34000a83, 0xd8d80000, 0x02000000, 0xd8d80004, 0x06000000, 0x7e000d02,
      0x100000f0, 0x060000f1, 0x06000000, 0x06000106, 0x7e0202f1, 0x7e0602f0,
      0x7d840481, 0x02020701, 0x7e040280, 0x7e0602f2, 0xf80008cf, 0x03020100,
      0x7e0802ff, 0x00200400, 0xbefe0481, 0xf8000941, 0x00000004, 0xbefe04c1,
      0xbefc03ff, 0x00001003, 0xbf900009, 0xbf810000};
  const u32 ps[4096] = {0x7e00021d, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  u32 user_data[32]{};
  user_data[0] = 0x3e800000;
  const gpu::rdna::NggConfig cfg{gs, 64, 3, 3, 1, 128};
  static const auto kProgram = gpu::rdna::Recompile({.vs_code = es,
                                                     .ps_code = ps,
                                                     .vs_user_data = user_data,
                                                     .ps_user_data = user_data,
                                                     .ps_input_ena = 0,
                                                     .gl_clip_space = false,
                                                     .vs_user_sgprs = 4,
                                                     .ps_user_sgprs = 30,
                                                     .ps_in_cntl = nullptr,
                                                     .ps_num_interp = 0,
                                                     .ngg = &cfg});
  ASSERT_TRUE(kProgram.ok);
  alignas(65536) static base::Array<base::Array<u8, 65536>, 2> targets{};
  for (u32 frame = 0; frame < 2; ++frame) {
    gpu::render::DrawInfo draw;
    draw.recomp = &kProgram;
    draw.prim_type = 1;
    draw.vertex_count = 3;
    draw.vs_user_data[0] = user_data[0];
    draw.gs_user_data_addr = frame ? 0xbe800000 : 0x3e800000;
    draw.ps_user_data[29] = frame ? 0x3f000000 : 0x3f800000;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[frame].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    gpu::render::BeginFrame(renderer);
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    EXPECT_NEAR(pixels[(8 * 16 + (frame ? 8 : 12)) * 4], frame ? 128 : 255, 1);
    EXPECT_EQ(pixels[(8 * 16 + 4) * 4], 0);
  }
}

TEST(VkDraw, GeometryResourceReplayUsesSystemUserDataAddress) {
  const u32 code[64] = {0xf4080200, 0xfa000000, 0xf4200304, 0xfa000000,
                        0xbf810000};
  static const u32 kValues[2] = {0x12345678, 0x87654321};
  const u64 base = reinterpret_cast<u64>(kValues);
  const u32 descriptor[4] = {static_cast<u32>(base),
                             static_cast<u32>(base >> 32) | (4u << 16), 2,
                             0x0004dfac};
  const u32 user_data[4] = {0, 0, 0, 0};
  const auto resources = gpu::rdna::ResolveBuffers(
      code, user_data, 4, 8, 5, reinterpret_cast<u64>(descriptor));
  ASSERT_TRUE(resources.count(0));
  ASSERT_TRUE(resources.count(2));
  EXPECT_EQ(resources.at(0).base, reinterpret_cast<u64>(descriptor));
  EXPECT_EQ(resources.at(2).base, base);
  EXPECT_TRUE(resources.at(2).descriptor_valid);
}

TEST(VkDraw, VertexAndPixelUserDataPastSixteenDoNotOverlap) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0x7e00021f, 0x7e0202ff, 0x3d800000, 0x7e040280,
                        0x7e0602f2, 0xf80008cf, 0x03020100, 0xbf810000};
  const u32 ps[4096] = {0x7e00021d, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32]{};
  static const auto kProgram = gpu::rdna::Recompile({.vs_code = vs,
                                                     .ps_code = ps,
                                                     .vs_user_data = user_data,
                                                     .ps_user_data = user_data,
                                                     .ps_input_ena = 0,
                                                     .gl_clip_space = false,
                                                     .vs_user_sgprs = 24,
                                                     .ps_user_sgprs = 30});
  ASSERT_TRUE(kProgram.ok);
  ASSERT_TRUE(kProgram.indirect_cbufs);
  ASSERT_TRUE(kProgram.vs_cbufs.empty());
  ASSERT_TRUE(kProgram.ps_cbufs.empty());
  ASSERT_TRUE(kProgram.mesh_spirv.empty());
  alignas(65536) static base::Array<base::Array<u8, 65536>, 2> targets{};
  for (u32 frame = 0; frame < 2; ++frame) {
    gpu::render::DrawInfo draw;
    draw.recomp = &kProgram;
    draw.prim_type = 1;
    draw.vertex_count = 1;
    draw.vs_user_data[23] = frame ? 0xbee00000 : 0x3f100000;
    draw.ps_user_data[29] = frame ? 0x3f000000 : 0x3f800000;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[frame].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    gpu::render::BeginFrame(renderer);
    const u64 start = gpu::render::g_ring.ubo_offset;
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    const u64 alignment = gpu::render::g_ring.ubo_align;
    const u64 table_bytes =
        (gpu::gcn::kIndirectDrawDwords * sizeof(u32) + alignment - 1) &
        ~(alignment - 1);
    EXPECT_EQ(gpu::render::g_ring.ubo_offset - start, table_bytes);
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    const u32 x = frame ? 4 : 12;
    EXPECT_NEAR(pixels[(7 * 16 + x) * 4], frame ? 128 : 255, 1);
    EXPECT_EQ(pixels[(7 * 16 + (16 - x)) * 4], 0);
  }
}

TEST(VkDraw, PixelShaderUsesDppOperand) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0x7e0002ff, 0x3d800000, 0x7e040280, 0x7e0602f2,
                        0xf80008cf, 0x03020000, 0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e0002fa, 0xff00e400, 0x7e020280,
                        0xf800080f, 0x00010100, 0xbf810000};
  const u32 user_data[32]{};
  static const auto kProgram = gpu::rdna::Recompile({.vs_code = vs,
                                                     .ps_code = ps,
                                                     .vs_user_data = user_data,
                                                     .ps_user_data = user_data,
                                                     .ps_input_ena = 0,
                                                     .gl_clip_space = false,
                                                     .vs_user_sgprs = 0,
                                                     .ps_user_sgprs = 0});
  ASSERT_TRUE(kProgram.ok);
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.prim_type = 1;
  draw.vertex_count = 1;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  EXPECT_EQ(pixels[(7 * 16 + 8) * 4], 255);
}

TEST(VkDraw, SdwaAluWritesSelectedBytesAndPreservesOtherBits) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  struct Case {
    u32 select, unused, input, expected;
  };
  const Case cases[] = {
      {0, 0, 0x449a5800, 0x000000d2}, {1, 0, 0x449a5800, 0x0000d200},
      {2, 0, 0x449a5800, 0x00d20000}, {3, 0, 0x449a5800, 0xd2000000},
      {4, 0, 0x449a5800, 0x000004d2}, {5, 0, 0x449a5800, 0x04d20000},
      {0, 2, 0x449a5800, 0xabcdefd2}, {1, 2, 0x449a5800, 0xabcdd212},
      {2, 2, 0x449a5800, 0xabd2ef12}, {3, 2, 0x449a5800, 0xd2cdef12},
      {4, 2, 0x449a5800, 0xabcd04d2}, {5, 2, 0x449a5800, 0x04d2ef12},
      {0, 1, 0xbfe00000, 0xffffffff}, {1, 1, 0xbfe00000, 0xffffff00},
      {2, 1, 0xbfe00000, 0xffff0000}, {3, 1, 0xbfe00000, 0xff000000},
      {4, 1, 0xbfe00000, 0xffffffff}, {5, 1, 0xbfe00000, 0xffff0000},
      {0, 1, 0x4301c000, 0xffffff81}, {4, 1, 0x449a5800, 0x000004d2}};
  const u32 vs[4096] = {0x7e0002ff, 0x3d800000, 0x7e040280, 0x7e0602f2,
                        0xf80008cf, 0x03020000, 0xbf810000};
  static base::Array<gpu::gcn::Recompiled, base::ArraySize(cases) * 2> programs;
  alignas(65536) static base::Array<base::Array<u8, 65536>,
                                    base::ArraySize(cases) * 2>
      targets{};
  for (u32 i = 0; i < programs.size(); ++i) {
    const auto& c = cases[i % base::ArraySize(cases)];
    const bool binary = i >= base::ArraySize(cases);
    SCOPED_TRACE(i);
    u32 ps[4096] = {0x7e000200, 0x7e020201};
    u32 pc = 2;
    if (binary) {
      ps[pc++] = 0x7e021101;
      ps[pc++] = 0x7e040280;
    }
    ps[pc++] = binary ? 0x3a0004f9 : 0x7e0010f9;
    ps[pc++] = 0x00060001 | (c.select << 8) | (c.unused << 11) |
               (binary ? 0x06000000 : 0);
    const u32 tail[] = {0x7d840002, 0x7e0402f2, 0x02000480, 0x7e020280,
                        0xf800080f, 0x00010100, 0xbf810000};
    base::CopyN(tail, base::ArraySize(tail), ps + pc);
    const u32 user_data[32] = {0xabcdef12, c.input, c.expected};
    programs[i] = gpu::rdna::Recompile({.vs_code = vs,
                                        .ps_code = ps,
                                        .vs_user_data = user_data,
                                        .ps_user_data = user_data,
                                        .ps_input_ena = 0,
                                        .gl_clip_space = false,
                                        .vs_user_sgprs = 0,
                                        .ps_user_sgprs = 3});
    ASSERT_TRUE(programs[i].ok);
    gpu::render::DrawInfo draw;
    draw.recomp = &programs[i];
    draw.prim_type = 1;
    draw.vertex_count = 1;
    base::CopyN(user_data, 32, draw.ps_user_data);
    draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(targets[i].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    gpu::render::BeginFrame(renderer);
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    EXPECT_EQ(pixels[(7 * 16 + 8) * 4], 255);
  }
}

TEST(VkDraw, NggWavesKeepIndependentBranchesAndFullBallots) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) || !gpu::render::Device().caps().mesh_shader)
    GTEST_SKIP() << "Mesh shading is required";
  if (std::strstr(gpu::render::Device().caps().device_name, "llvmpipe"))
    GTEST_SKIP() << "LLVMpipe crashes compiling NGG mesh shaders";
  const u32 es[4096] = {0x34000a82, 0xd8340000, 0x00000500, 0xbe802006};
  const u32 gs[4096] = {
      0x9380ff03, 0x00040018, 0xbf068000, 0xbf850003, 0xbe8403f0, 0xbf820002,
      0xbf800000, 0xbe8403f1, 0xbf800000, 0xbf8a0000, 0xd8d80000, 0x02000000,
      0x360404ff, 63,         0x7d840481, 0xbe86046a, 0x7d8404a3, 0x88ea066a,
      0xd7650008, 0x0001006a, 0xd7660008, 0x0002106b, 0x7e100d08, 0x061010f3,
      0x7e000d02, 0x060000ff, 0xc2000000, 0x100000ff, 0x3ecccccd, 0x060000ff,
      0xbecccccd, 0x06000004, 0x06000108, 0x7e0202f1, 0x7e0602f0, 0x7d8404a1,
      0x02020701, 0x7e040280, 0x7e0602f2, 0xf80008cf, 0x03020100, 0x7e0802ff,
      0x02208420, 0x7e0c02ff, 0x06218460, 0x7d840a81, 0x02080d04, 0xf8000941,
      0x00000004, 0xbefc03ff, 0x00002063, 0xbf900009, 0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32]{};
  const gpu::rdna::NggConfig cfg{gs, 128, 99, 128, 2, 128};
  static const auto kProgram = gpu::rdna::Recompile({.vs_code = es,
                                                     .ps_code = ps,
                                                     .vs_user_data = user_data,
                                                     .ps_user_data = user_data,
                                                     .ps_input_ena = 0,
                                                     .gl_clip_space = false,
                                                     .vs_user_sgprs = 0,
                                                     .ps_user_sgprs = 0,
                                                     .ps_in_cntl = nullptr,
                                                     .ps_num_interp = 0,
                                                     .ngg = &cfg});
  ASSERT_TRUE(kProgram.ok);
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.prim_type = 1;
  draw.vertex_count = 99;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  EXPECT_EQ(pixels[(8 * 16 + 4) * 4], 255);
  EXPECT_EQ(pixels[(8 * 16 + 12) * 4], 255);
  EXPECT_EQ(pixels[(8 * 16 + 8) * 4], 0);
}

TEST(VkDraw, FetchedVerticesKeepNggVertexAndInstanceIds) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0x7e280d05, 0x7e2a0d08, 0xf4080404, 0,
                        0xe0002000, 0x80040505, 0x062828f1, 0x062a2af1,
                        0x7e2c0280, 0xf80008cf, 0x05161514, 0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const base::Array<float, 2> vertices = {1.f, 1.f};
  const u64 vb = reinterpret_cast<u64>(vertices.data());
  const u32 descriptor[4] = {u32(vb), u32(vb >> 32) | (4u << 16), 2,
                             0x21014fac};
  const u64 table = reinterpret_cast<u64>(descriptor);
  const u32 user_data[32] = {u32(table), u32(table >> 32)};
  static const auto kProgram =
      gpu::rdna::Recompile({.vs_code = vs,
                            .ps_code = ps,
                            .vs_user_data = user_data,
                            .ps_user_data = user_data});
  ASSERT_TRUE(kProgram.ok);
  ASSERT_EQ(kProgram.attrs.size(), 1u);
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  draw.prim_type = 1;
  draw.vertex_count = draw.instance_count = 2;
  draw.num_vbufs = draw.num_vattrs = 1;
  draw.vertex_data = vertices.data();
  draw.vertex_stride = 4;
  draw.vbufs[0] = {vertices.data(), 4, 2};
  draw.vattrs[0] = {0, 0, 0, 1, 4, 7};
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  base::Array<u32, 4> quadrants{};
  for (u32 y = 0; y < 16; ++y)
    for (u32 x = 0; x < 16; ++x)
      if (pixels[(y * 16 + x) * 4] == 255)
        ++quadrants[(y / 8) * 2 + x / 8];
  EXPECT_EQ(quadrants, (base::Array<u32, 4>{1, 1, 1, 1}));
}

TEST(VkDraw, Ps4SettledIndirectDrawsConsumeUpdatedArgumentsOnTheGpu) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) ||
      !gpu::render::Device().caps().draw_indirect)
    GTEST_SKIP() << "Indirect draws are required";
  auto* memory = static_cast<u32*>(
      host_memory::AllocMem(reinterpret_cast<void*>(0x1250000000ull), 1048576,
                            host_memory::PageProtection::kW,
                            host_memory::AllocationType::kReservecommit));
  ASSERT_NE(memory, nullptr);
  const u32 vs[] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000, 0xbf810000};
  const u32 ps[] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100, 0xbf810000};
  std::memcpy(memory, vs, sizeof(vs));
  std::memcpy(memory + 1024, ps, sizeof(ps));
  auto* arguments = memory + 16384;
  auto* indices = memory + 32768;
  std::fill_n(indices, 8, 0u);
  using namespace gpu::ps4;
  gpu::Regs regs;
  const u64 shader = reinterpret_cast<u64>(memory);
  regs[gpu::mmSPI_SHADER_PGM_LO_VS] = shader >> 8;
  regs[gpu::mmSPI_SHADER_PGM_HI_VS] = shader >> 40;
  regs[gpu::mmSPI_SHADER_PGM_LO_PS] = (shader + 4096) >> 8;
  regs[gpu::mmSPI_SHADER_PGM_HI_PS] = (shader + 4096) >> 40;
  regs[gpu::mmVGT_PRIMITIVE_TYPE] = 1;
  regs[gpu::mmCB_TARGET_MASK] = 15;
  regs[gpu::mmCB_SHADER_MASK] = 15;
  regs[gpu::mmCB_COLOR0_INFO] = 10u << 2;
  regs[gpu::mmCB_COLOR0_PITCH] = 1;
  regs[gpu::mmCB_COLOR0_SLICE] = 3;
  regs[gpu::mmPA_SC_SCREEN_SCISSOR_BR] = (16u << 16) | 16;
  regs[gpu::mmPA_CL_CLIP_CNTL] = 1u << 19;
  regs[gpu::mmPA_CL_VPORT_XSCALE] = regs[gpu::mmPA_CL_VPORT_XOFFSET] =
      base::BitCast<u32>(8.f);
  regs[gpu::mmPA_CL_VPORT_YSCALE] = base::BitCast<u32>(-8.f);
  regs[gpu::mmPA_CL_VPORT_YOFFSET] = base::BitCast<u32>(8.f);
  const u32 body[] = {0, 0, 0, 0};
  for (u32 trial = 0; trial < 8; ++trial) {
    SCOPED_TRACE(trial);
    const bool indexed = trial >= 4;
    const u64 target = shader + 196608 + trial * 65536;
    regs[gpu::mmCB_COLOR0_BASE] = target >> 8;
    arguments[0] = 7;
    arguments[1] = 3;
    arguments[2] = 2;
    arguments[3] = 0;
    arguments[4] = 1;
    DrawPacket packet;
    packet.op = indexed ? gpu::IT_DRAW_INDEX_INDIRECT : gpu::IT_DRAW_INDIRECT;
    packet.body = body;
    packet.count = 4;
    packet.indirect_base = reinterpret_cast<u64>(arguments);
    packet.index_base = reinterpret_cast<u64>(indices);
    packet.index_type = 1;
    packet.index_max = 8;
    gpu::render::DrawInfo draw;
    ASSERT_TRUE(BuildDrawInfo(renderer, regs, packet, draw));
    EXPECT_EQ(draw.indirect_args, reinterpret_cast<u64>(arguments));
    if (indexed) {
      EXPECT_EQ(draw.index_data, indices);
      EXPECT_EQ(draw.index_count, 8u);
    }
    arguments[0] = (trial & 3) == 1 ? 0 : 1;
    arguments[1] = (trial & 3) == 2 ? 0 : 1;
    arguments[2] = indexed ? 3 : 5;
    arguments[3] = indexed ? 0 : 7;
    arguments[4] = 7;
    gpu::render::BeginFrame(renderer);
    const u64 staged = gpu::render::cs::g_cs_stats.indirect_staged_n;
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    EXPECT_EQ(gpu::render::cs::g_cs_stats.indirect_staged_n, staged + 1);
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    u32 red = 0;
    for (u32 i = 0; i < 16 * 16; ++i)
      red += pixels[i * 4] == 255;
    EXPECT_EQ(red, (trial & 3) == 1 || (trial & 3) == 2 ? 0u : 1u);
  }
  host_memory::FreeMem(memory, 1048576);
}

TEST(VkDraw, IndirectGeometryKeepsDescriptorBoundsAndGpuIndices) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) ||
      !gpu::render::Device().caps().draw_indirect ||
      !gpu::render::Device().caps().host_import)
    GTEST_SKIP() << "Indirect draws and host imports are required";
  EnableWriteTracking();
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32]{};
  static auto program = gpu::rdna::Recompile({.vs_code = vs,
                                              .ps_code = ps,
                                              .vs_user_data = user_data,
                                              .ps_user_data = user_data});
  ASSERT_TRUE(program.ok);
  using gpu::gcn::spirv::Id;
  gpu::gcn::spirv::Module m;
  const Id f = m.TypeFloat(), v4 = m.TypeVec(f, 4);
  const Id input = m.TypePointer(spv::StorageClass::Input, v4);
  const Id vertex = m.Variable(input, spv::StorageClass::Input);
  const Id instance = m.Variable(input, spv::StorageClass::Input);
  m.Decorate(vertex, spv::Decoration::Location, {0});
  m.Decorate(instance, spv::Decoration::Location, {1});
  const Id position = m.Variable(m.TypePointer(spv::StorageClass::Output, v4),
                                 spv::StorageClass::Output);
  m.Decorate(position, spv::Decoration::BuiltIn,
             {static_cast<u32>(spv::BuiltIn::Position)});
  const Id point_size = m.Variable(m.TypePointer(spv::StorageClass::Output, f),
                                   spv::StorageClass::Output);
  m.Decorate(point_size, spv::Decoration::BuiltIn,
             {static_cast<u32>(spv::BuiltIn::PointSize)});
  const Id main =
      m.BeginFunction(m.TypeVoid(), m.TypeFunction(m.TypeVoid(), {}));
  m.Store(position, m.Emit(spv::Op::OpFAdd, v4,
                           {m.Load(v4, vertex), m.Load(v4, instance)}));
  m.Store(point_size, m.ConstF32(1));
  m.ReturnVoid();
  m.EndFunction();
  m.EntryPoint(spv::ExecutionModel::Vertex, main, "main",
               {vertex, instance, position, point_size});
  base::String error;
  ASSERT_TRUE(
      gpu::gcn::spirv::Finalize(m.Assemble(), &program.vs_spirv, &error))
      << error.c_str();
  const base::Array<float, 4> vertices[] = {
      {4, 0, 0, 1}, {-.5f, 0, 0, 1}, {.5f, 0, 0, 1}};
  const base::Array<float, 4> instances[] = {
      {0, 4, 0, 0}, {0, -.5f, 0, 0}, {0, .5f, 0, 0}};
  alignas(65536) static u32 indices[11][262144]{};
  alignas(65536) static u32 args[2][16384] = {{2, 2, 1, 1}, {2, 2, 1, 0, 1}};
  alignas(65536) static u32 quad_args[3][16384] = {
      {0, 1, 1, u32(-1), 1}, {0, 1, 1, 0, 1}, {0, 1, 1, 0, 1}};
  alignas(65536) static base::Array<base::Array<u8, 65536>, 12> targets{};
  alignas(256) static const u32 cs[4096] = {0xe0702000, 0x80000000, 0xbf810000};
  alignas(256) static const u32 packed_cs[4096] = {
      0x7e0202ff, 0x03020100, 0xe0702000, 0x80000100, 0xbf810000};
  const base::Array<float, 4> quad_vertices[] = {{-.5f, -.5f, 0, 1},
                                                 {.5f, -.5f, 0, 1},
                                                 {.5f, .5f, 0, 1},
                                                 {-.5f, .5f, 0, 1}};
  static gpu::gcn::RecompiledCs compiled, packed_compiled;
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  compiled = gpu::gcn::RecompileCompute({.cs_code = cs,
                                         .num_thread_x = 64,
                                         .num_thread_y = 1,
                                         .num_thread_z = 1,
                                         .user_sgpr = 4,
                                         .tgid_enable = 0,
                                         .lds_dwords = 0});
  packed_compiled = gpu::gcn::RecompileCompute({.cs_code = packed_cs,
                                                .num_thread_x = 64,
                                                .num_thread_y = 1,
                                                .num_thread_z = 1,
                                                .user_sgpr = 4,
                                                .tgid_enable = 0,
                                                .lds_dwords = 0});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(compiled.ok);
  ASSERT_EQ(compiled.resources.size(), 1u);
  ASSERT_TRUE(packed_compiled.ok);
  ASSERT_EQ(packed_compiled.resources.size(), 1u);
  for (u32 trial = 0; trial < 12; ++trial) {
    SCOPED_TRACE(trial);
    const bool indexed = trial != 0;
    const bool quads = trial >= 5;
    const bool indirect_quads = trial >= 9;
    const bool direct = trial == 2 || trial == 3 || (quads && !indirect_quads);
    const bool narrow =
        trial == 3 || trial == 4 || trial == 6 || trial == 7 || trial == 10;
    const bool cpu_source = trial == 7 || trial == 8 || trial == 11;
    const bool packed_source = trial == 6 || trial == 10;
    gpu::render::BeginFrame(renderer);
    const u64 index_base =
        reinterpret_cast<u64>(indices[trial ? trial - 1 : 0]);
    gpu::render::ComputeInfo ci;
    if (cpu_source) {
      for (u32 i = 0; i < 64; i++)
        indices[trial - 1][i] = narrow    ? 0x03020100
                                : (i & 1) ? 0x00030002
                                          : 0x00010000;
    } else if (indexed) {
      std::fill_n(indices[trial - 1], 64, 0xdeadbeefu);
      ci.cs_addr = reinterpret_cast<u64>(packed_source ? packed_cs : cs);
      ci.recomp = packed_source ? &packed_compiled : &compiled;
      ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
      ci.num_res = 1;
      auto& resource = ci.res[0];
      resource.base = index_base;
      resource.size = resource.guest_size = trial == 9 ? 200000 * 4 : 256;
      resource.binding = ci.recomp->resources[0].binding;
      resource.written = resource.shader_writes = true;
      ci.user_data[0] = static_cast<u32>(index_base);
      ci.user_data[1] = (index_base >> 32) | (4u << 16);
      ci.user_data[2] = trial == 9 ? 200000 : 64;
      ci.user_data[3] = (4u << 15) | (4u << 12);
      ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
      ASSERT_TRUE(gpu::render::CsHoldsGeometry(index_base, 256));
    }
    gpu::render::DrawInfo draw;
    draw.recomp = &program;
    draw.prim_type = quads ? 19 : 1;
    draw.vertex_count = direct ? 3 : 1;
    draw.instance_count = direct ? 2 : 1;
    draw.vertex_data = quads ? quad_vertices : vertices;
    draw.vertex_stride = 16;
    draw.num_vbufs = draw.num_vattrs = 2;
    draw.vbufs[0] = {draw.vertex_data, 16, quads ? 4u : 3u};
    draw.vbufs[1] = {instances, 16, 3, true};
    draw.vattrs[0] = {0, 0, 0, 4, 14, 7};
    draw.vattrs[1] = {1, 1, 0, 4, 14, 7};
    if (!direct)
      draw.indirect_args = reinterpret_cast<u64>(
          indirect_quads ? quad_args[trial - 9] : args[indexed]);
    if (indirect_quads)
      gpu::render::ApplyMemoryFill(renderer, draw.indirect_args, 4, 7);
    if (indexed) {
      draw.index_data = reinterpret_cast<const void*>(
          index_base + (narrow && !quads ? 3 : 0));
      draw.index_count = trial == 9       ? 200000
                         : indirect_quads ? 9
                         : quads          ? 7
                         : direct         ? 3
                                          : 64;
      draw.index_type = trial == 8 || trial == 11 ? 0 : narrow ? 2 : 1;
    }
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[trial].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    const u64 writeback = gpu::render::cs::g_cs_stats.wb_why_bytes;
    const u32 draws = gpu::render::g_frame.draws;
    const u64 conversions = gpu::g_stats.index_convert_n;
    const u64 copied_indices = gpu::g_stats.index_convert_copy_bytes;
    const u64 cpu_indices = gpu::g_stats.ring_ib_bytes;
    gpu::render::Draw(renderer, draw);
    EXPECT_EQ(gpu::render::g_frame.draws, draws + 1);
    if (narrow || quads) {
      EXPECT_EQ(gpu::g_stats.index_convert_n, conversions + 1);
      EXPECT_EQ(gpu::g_stats.ring_ib_bytes, cpu_indices);
      if (cpu_source)
        EXPECT_GT(gpu::g_stats.index_convert_copy_bytes, copied_indices);
      else
        EXPECT_EQ(gpu::g_stats.index_convert_copy_bytes, copied_indices);
      gpu::render::Draw(renderer, draw);
      EXPECT_EQ(gpu::render::g_frame.draws, draws + 2);
      EXPECT_EQ(gpu::g_stats.index_convert_n,
                conversions + (indirect_quads ? 2 : 1));
      if (cpu_source) {
        *reinterpret_cast<volatile u32*>(indices[trial - 1]) =
            narrow ? 0x03020100 : 0x00010000;
        gpu::render::CollectGuestWrites();
      } else {
        ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
      }
      gpu::render::Draw(renderer, draw);
      EXPECT_EQ(gpu::render::g_frame.draws, draws + 3);
      EXPECT_EQ(gpu::g_stats.index_convert_n,
                conversions + (indirect_quads ? 3 : 2));
    }
    EXPECT_EQ(gpu::render::cs::g_cs_stats.wb_why_bytes, writeback);
    if (indexed && !cpu_source)
      EXPECT_TRUE(gpu::render::CsRangeDirtyOverlapping(index_base, 256));
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    base::Array<u32, 4> quadrants{};
    for (u32 y = 0; y < 16; ++y)
      for (u32 x = 0; x < 16; ++x)
        if (pixels[(y * 16 + x) * 4] == 255)
          ++quadrants[(y / 8) * 2 + x / 8];
    if (quads) {
      EXPECT_EQ(quadrants[0] + quadrants[1] + quadrants[2] + quadrants[3], 64u);
    } else if (trial == 3) {
      EXPECT_EQ(quadrants[0] + quadrants[2], 1u);
      EXPECT_EQ(quadrants[1] + quadrants[3], 0u);
    } else if (trial == 4) {
      EXPECT_EQ(quadrants, (base::Array<u32, 4>{1, 0, 1, 0}));
    } else if (trial == 2) {
      EXPECT_EQ(quadrants[0] + quadrants[2], 1u);
      EXPECT_EQ(quadrants[1] + quadrants[3], 1u);
    } else
      EXPECT_EQ(quadrants, (base::Array<u32, 4>{1, 1, 1, 1}));
  }
}

TEST(VkDraw, IndexConversionReadsResidentSubrangesAndStagesMisalignedInputs) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  EnableWriteTracking();
  alignas(65536) static u32 source[16384]{};
  const u64 base = reinterpret_cast<u64>(source);
  const u32 cs[4096] = {0x7e0202ff, 0x03020100, 0xe0702000, 0x80000100,
                        0xbf810000};
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static gpu::gcn::RecompiledCs compiled;
  compiled = gpu::gcn::RecompileCompute({.cs_code = cs,
                                         .num_thread_x = 128,
                                         .num_thread_y = 1,
                                         .num_thread_z = 1,
                                         .user_sgpr = 4,
                                         .tgid_enable = 0,
                                         .lds_dwords = 0});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(compiled.ok);
  ASSERT_EQ(compiled.resources.size(), 1u);
  gpu::render::BeginFrame(renderer);
  gpu::render::ComputeInfo ci;
  ci.cs_addr = reinterpret_cast<u64>(cs);
  ci.recomp = &compiled;
  ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
  ci.num_res = 1;
  ci.res[0].base = base;
  ci.res[0].size = ci.res[0].guest_size = 512;
  ci.res[0].binding = compiled.resources[0].binding;
  ci.res[0].written = ci.res[0].shader_writes = true;
  ci.user_data[0] = u32(base);
  ci.user_data[1] = u32(base >> 32) | (4u << 16);
  ci.user_data[2] = 128;
  ci.user_data[3] = (4u << 15) | (4u << 12);
  ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
  constexpr u32 types[] = {2, 0, 1, 0, 1};
  constexpr u32 offsets[] = {259, 258, 260, 257, 257};
  constexpr u32 count = 7, stride = 64;
  const u64 output_base = gpu::render::g_ring.ib_offset;
  const u64 writeback = gpu::render::cs::g_cs_stats.wb_why_bytes;
  const u64 copied = gpu::g_stats.index_convert_copy_bytes;
  u64 expected_copies = copied;
  for (u32 trial = 0; trial < base::ArraySize(types); ++trial) {
    SCOPED_TRACE(trial);
    ASSERT_TRUE(gpu::render::ConvertGuestIndices(
        renderer, base + offsets[trial], count, types[trial], false,
        output_base + trial * stride));
    if (trial >= 3)
      expected_copies +=
          count * gpu::render::GuestIndexElementBytes(types[trial]);
    EXPECT_EQ(gpu::g_stats.index_convert_copy_bytes, expected_copies);
  }
  EXPECT_EQ(gpu::render::cs::g_cs_stats.wb_why_bytes, writeback);
  gpu::rhi::BufferDesc desc;
  desc.size = base::ArraySize(types) * stride;
  desc.usage = gpu::rhi::kBufferCopyDst;
  desc.memory = gpu::rhi::MemoryKind::kReadback;
  auto* readback = gpu::render::Device().CreateBuffer(desc);
  ASSERT_NE(readback, nullptr);
  auto* list = gpu::render::g_frame.list;
  list->Barrier(gpu::rhi::kAccessComputeWrite, gpu::rhi::kAccessCopyRead);
  list->CopyBuffer(readback, 0, gpu::render::g_ring.converted_ib, output_base,
                   desc.size);
  list->Barrier(gpu::rhi::kAccessCopyWrite, gpu::rhi::kAccessHostRead);
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, 0);
  ASSERT_TRUE(gpu::render::Device().Wait(
      gpu::render::g_frame.slots[slot_index].submission));
  for (u32 trial = 0; trial < base::ArraySize(types); ++trial) {
    SCOPED_TRACE(trial);
    const u32 bytes = gpu::render::GuestIndexElementBytes(types[trial]);
    const auto* result =
        reinterpret_cast<const u32*>(readback->mapped() + trial * stride);
    for (u32 i = 0; i < count; ++i) {
      u32 expected = 0;
      for (u32 byte = 0; byte < bytes; ++byte)
        expected |= ((offsets[trial] + i * bytes + byte) & 3) << (byte * 8);
      EXPECT_EQ(result[i], expected) << i;
    }
  }
  gpu::render::Device().Destroy(readback);
  gpu::render::Device().WaitIdle();
}

TEST(VkDraw, IndexedRawVerticesUseLoadedDescriptorStride) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0xf4080404, 0xfa000000, 0xe0302000, 0x80040005,
                        0x7e020280, 0x7e040280, 0x7e0602f2, 0xf80008cf,
                        0x03020100, 0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const base::Array<float, 4> vertices = {-.5f, 99.f, .5f, 99.f};
  const u64 vb = reinterpret_cast<u64>(vertices.data());
  const u32 descriptor[4] = {u32(vb), u32(vb >> 32) | (8u << 16), 2,
                             0x21014fac};
  const u64 table = reinterpret_cast<u64>(descriptor);
  const u32 user_data[32] = {u32(table), u32(table >> 32)};
  gpu::rdna::NextProgramGeneration();
  static const auto kProgram =
      gpu::rdna::Recompile({.vs_code = vs,
                            .ps_code = ps,
                            .vs_user_data = user_data,
                            .ps_user_data = user_data});
  ASSERT_TRUE(kProgram.ok);
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  base::CopyN(user_data, 32, draw.vs_user_data);
  draw.prim_type = 1;
  draw.vertex_count = 2;
  draw.bufs[0] = {vb, sizeof(vertices)};
  draw.num_bufs = 1;
  draw.cbufs[0] = {table, sizeof(descriptor)};
  draw.num_cbufs = 1;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  base::Array<u32, 2> halves{};
  for (u32 y = 0; y < 16; ++y)
    for (u32 x = 0; x < 16; ++x)
      if (pixels[(y * 16 + x) * 4] == 255)
        ++halves[x / 8];
  EXPECT_EQ(halves, (base::Array<u32, 2>{1, 1}));
}

// A PS5 draw cache key does not cover descriptor contents, so the translator
// must report every descriptor field it compiles in: the draw path compares
// them and takes a variant when they differ.
TEST(VkDraw, RdnaReportsTheDescriptorStrideAndFormatItBakes) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0x7e020280, 0x7e040280, 0x7e0602f2,
                        0xf80008cf, 0x03020100, 0xbf810000};
  // A pixel shader buffer_load_format_xy; a vertex shader fetch would become
  // a vertex input instead, which takes its stride from each draw.
  const u32 ps[4096] = {0xf4080400, 0xfa000000, 0xe0042000,
                        0x80040000, 0x7e0002f2, 0x7e020280,
                        0xf800080f, 0x00010100, 0xbf810000};
  const base::Array<float, 4> vertices = {-.5f, 99.f, .5f, 99.f};
  const u64 vb = reinterpret_cast<u64>(vertices.data());
  constexpr u32 kWord3 = 0x21014fac;
  for (u32 stride : {8u, 16u}) {
    SCOPED_TRACE(stride);
    const u32 descriptor[4] = {u32(vb), u32(vb >> 32) | (stride << 16), 2,
                               kWord3};
    const u64 table = reinterpret_cast<u64>(descriptor);
    const u32 user_data[32] = {u32(table), u32(table >> 32)};
    gpu::rdna::NextProgramGeneration();
    const auto program = gpu::rdna::Recompile({.vs_code = vs,
                                               .ps_code = ps,
                                               .vs_user_data = user_data,
                                               .ps_user_data = user_data});
    ASSERT_TRUE(program.ok);
    // Direct guest memory reads the descriptor at run time.
    if (program.direct) {
      EXPECT_TRUE(program.baked_buffers.empty());
      continue;
    }
    ASSERT_EQ(program.baked_buffers.size(), 1u);
    const gpu::gcn::BakedBuffer& baked = program.baked_buffers[0];
    EXPECT_EQ(baked.stage, 1u);
    EXPECT_EQ(baked.format_stride, ((kWord3 >> 12) & 0x7F) | stride << 8);
  }
}

TEST(VkDraw, Ps5DepthClearUsesRegisterValueInsteadOfVertexDepth) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  alignas(256) static const u32 kVs[4096] = {0x7e000280, 0x7e020280, 0x7e0402ff,
                                             0x3f400000, 0x7e0602f2, 0xf80008cf,
                                             0x03020100, 0xbf810000};
  alignas(256) static const u32 kPs[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f,
                                             0x00010100, 0xbf810000};
  alignas(65536) static base::Array<u8, 65536> target{}, depth{};
  using namespace gpu::ps5;
  Regs regs;
  const auto address = [&](u32 reg, const void* ptr) {
    const u64 value = reinterpret_cast<u64>(ptr);
    regs[reg] = u32(value >> 8);
    regs[reg + 1] = u32(value >> 40);
  };
  address(mmSPI_SHADER_PGM_LO_ES, kVs);
  address(mmSPI_SHADER_PGM_LO_PS, kPs);
  regs[mmVGT_PRIMITIVE_TYPE] = 1;
  regs[mmCB_TARGET_MASK] = 15;
  regs[mmCB_COLOR0_BASE] = u32(reinterpret_cast<u64>(target.data()) >> 8);
  regs[mmCB_COLOR0_BASE_EXT] = u32(reinterpret_cast<u64>(target.data()) >> 40);
  regs[mmCB_COLOR0_INFO] = 10u << 2;
  regs[mmCB_COLOR0_ATTRIB2] = (15u << 14) | 15;
  regs[mmPA_CL_CLIP_CNTL] = 1u << 19;
  regs[mmPA_CL_VPORT_XSCALE] = regs[mmPA_CL_VPORT_XOFFSET] =
      base::BitCast<u32>(8.f);
  regs[mmPA_CL_VPORT_YSCALE] = base::BitCast<u32>(-8.f);
  regs[mmPA_CL_VPORT_YOFFSET] = base::BitCast<u32>(8.f);
  regs[mmDB_Z_INFO] = 3;
  regs[mmDB_Z_WRITE_BASE] = u32(reinterpret_cast<u64>(depth.data()) >> 8);
  regs[mmDB_Z_WRITE_BASE_HI] = u32(reinterpret_cast<u64>(depth.data()) >> 40);
  regs[mmDB_DEPTH_CLEAR] = base::BitCast<u32>(1.f);
  regs[mmDB_DEPTH_CONTROL] = (7u << 4) | 6;
  regs[mmDB_RENDER_CONTROL] = 1;
  const u32 body[] = {1, 0};
  const DrawPacket packet{0x2d, body, 2};
  gpu::render::DrawInfo clear;
  ASSERT_TRUE(BuildDrawInfo(regs, packet, clear));
  ASSERT_TRUE(clear.depth_clear_draw);
  clear.tex_base = clear.depth_base;
  clear.num_texs = 1;
  clear.texs[0].base = clear.depth_base;
  regs[mmDB_RENDER_CONTROL] = 0;
  gpu::render::DrawInfo previous;
  ASSERT_TRUE(BuildDrawInfo(regs, packet, previous));
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, previous));
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, clear));
  regs[mmDB_RENDER_CONTROL] = 0;
  regs[mmDB_DEPTH_CONTROL] = (1u << 4) | 6;
  gpu::render::DrawInfo point;
  ASSERT_TRUE(BuildDrawInfo(regs, packet, point));
  ASSERT_FALSE(point.depth_clear_draw);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, point));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, point.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  u32 red = 0;
  for (u32 i = 0; i < 16 * 16; ++i)
    red += pixels[i * 4] == 255;
  EXPECT_EQ(red, 1u);
}

TEST(VkDraw, IndexedTypedLoadUsesLiveStrideAndInstructionFormat) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0xea6b2000, 0x80020005, 0xf80008cf, 0x03020100,
                        0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  base::Array<float, 32> vertices;
  const u64 vb = reinterpret_cast<u64>(vertices.data());
  u32 user_data[32] = {u32(vb), u32(vb >> 32) | (32u << 16), 2, 0x21014fac};
  gpu::rdna::NextProgramGeneration();
  static const auto kProgram =
      gpu::rdna::Recompile({.vs_code = vs,
                            .ps_code = ps,
                            .vs_user_data = user_data,
                            .ps_user_data = user_data});
  ASSERT_TRUE(kProgram.ok);
  ASSERT_TRUE(kProgram.attrs.empty());
  ASSERT_EQ(kProgram.vs_bufs.size(), 1u);
  alignas(65536) static base::Array<base::Array<u8, 65536>, 2> targets{};
  for (u32 pass = 0; pass < 2; ++pass) {
    const u32 stride = pass ? 48 : 32;
    SCOPED_TRACE(stride);
    vertices.fill(99.f);
    const base::Array<float, 4> left = {-.5f, 0.f, 0.f, 1.f};
    const base::Array<float, 4> right = {.5f, 0.f, 0.f, 1.f};
    base::Copy(left.begin(), left.end(), vertices.begin());
    base::Copy(right.begin(), right.end(), vertices.begin() + stride / 4);
    user_data[1] = u32(vb >> 32) | (stride << 16);
    gpu::render::DrawInfo draw;
    draw.recomp = &kProgram;
    draw.vs_addr = reinterpret_cast<u64>(vs);
    draw.ps_addr = reinterpret_cast<u64>(ps);
    base::CopyN(user_data, 32, draw.vs_user_data);
    draw.prim_type = 1;
    draw.vertex_count = 2;
    draw.bufs[0] = {vb, sizeof(vertices)};
    draw.num_bufs = 1;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[pass].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    gpu::render::BeginFrame(renderer);
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    base::Array<u32, 2> halves{};
    for (u32 y = 0; y < 16; ++y)
      for (u32 x = 0; x < 16; ++x)
        if (pixels[(y * 16 + x) * 4] == 255)
          ++halves[x / 8];
    EXPECT_EQ(halves, (base::Array<u32, 2>{1, 1}));
  }
}

TEST(VkDraw, BulkDescriptorLoadPreservesInteriorBufferStride) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0xf4100204, 0xfa000000, 0xf4200804, 0xfa000000,
                        0xe0302000, 0x80040005, 0x7e020280, 0x7e040280,
                        0x7e0602f2, 0xf80008cf, 0x03020100, 0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const base::Array<float, 4> vertices = {-.5f, 99.f, .5f, 99.f};
  const u64 vb = reinterpret_cast<u64>(vertices.data());
  const u32 descriptor[16] = {
      u32(vb), u32(vb >> 32) | (8u << 16), 2, 0x21014fac, 0, 0, 0, 0,
      u32(vb), u32(vb >> 32) | (8u << 16), 2, 0x21014fac};
  const u64 table = reinterpret_cast<u64>(descriptor);
  const u32 user_data[32] = {u32(table), u32(table >> 32)};
  gpu::rdna::NextProgramGeneration();
  static const auto kProgram =
      gpu::rdna::Recompile({.vs_code = vs,
                            .ps_code = ps,
                            .vs_user_data = user_data,
                            .ps_user_data = user_data});
  ASSERT_TRUE(kProgram.ok);
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  base::CopyN(user_data, 32, draw.vs_user_data);
  draw.prim_type = 1;
  draw.vertex_count = 2;
  draw.bufs[0] = {vb, sizeof(vertices)};
  draw.num_bufs = 1;
  const auto resources = gpu::rdna::ResolveBuffers(vs, user_data, 32, 8);
  for (const auto& cb : kProgram.vs_cbufs) {
    ASSERT_TRUE(resources.count(cb.use_pc));
    draw.cbufs[cb.binding] = {resources.at(cb.use_pc).base + cb.first_dword * 4,
                              cb.num_dwords * 4};
    draw.num_cbufs = base::Max(draw.num_cbufs, cb.binding + 1);
  }
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  base::Array<u32, 2> halves{};
  for (u32 y = 0; y < 16; ++y)
    for (u32 x = 0; x < 16; ++x)
      if (pixels[(y * 16 + x) * 4] == 255)
        ++halves[x / 8];
  EXPECT_EQ(halves, (base::Array<u32, 2>{1, 1}));
}

TEST(VkDraw, PassthroughInterpolationPreservesPackedVertexValues) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer) ||
      !gpu::render::Device().caps().fragment_barycentric)
    GTEST_SKIP() << "Fragment barycentrics are required";
  static const u32 kVs[4096] = {0xe0382000, 0x80020005, 0x7e0802f2, 0xf80008cf,
                                0x04020100, 0xf8000201, 0x00000003, 0xbf810000};
  static const u32 kPs[4096] = {0xc8020002, 0xc8060000, 0xc80a0001, 0x7e0602f2,
                                0x7e0e0280, 0x7d840000, 0x02080680, 0x7d840201,
                                0x020a0680, 0x7d840402, 0x020c0680, 0xf800080f,
                                0x03060504, 0xbf810000};
  struct Vertex {
    float x, y, z;
    u32 packed;
  };
  const Vertex vertices[] = {{-.75f, -.75f, 0, 0x3f800123},
                             {.75f, -.75f, 0, 0x7fc0ffff},
                             {0, .75f, 0, 0xabcdef12}};
  const u64 vb = reinterpret_cast<u64>(vertices);
  const u32 vs_ud[32] = {u32(vb), u32(vb >> 32) | (16u << 16), 3, 0x21014fac};
  const u32 ps_ud[32] = {vertices[0].packed, vertices[1].packed,
                         vertices[2].packed};
  alignas(65536) static base::Array<base::Array<u8, 65536>, 2> targets{};
  const gpu::gcn::Recompiled* previous = nullptr;
  for (u32 passthrough = 0; passthrough < 2; ++passthrough) {
    const u32 input_control[32] = {passthrough ? 0x420u : 0u};
    const auto& program =
        gpu::ps5::GetGraphicsShader({.vs_addr = reinterpret_cast<u64>(kVs),
                                     .ps_addr = reinterpret_cast<u64>(kPs),
                                     .vs_user_sgprs = 4,
                                     .ps_user_sgprs = 3,
                                     .ps_in_cntl = input_control,
                                     .ps_num_interp = 1,
                                     .vs_user_data = vs_ud,
                                     .ps_user_data = ps_ud});
    ASSERT_TRUE(program.ok);
    if (previous)
      EXPECT_NE(&program, previous) << "Interpolation mode changes the shader";
    previous = &program;
    gpu::render::DrawInfo draw;
    draw.recomp = &program;
    draw.vs_addr = reinterpret_cast<u64>(kVs);
    draw.ps_addr = reinterpret_cast<u64>(kPs);
    base::CopyN(vs_ud, 32, draw.vs_user_data);
    base::CopyN(ps_ud, 32, draw.ps_user_data);
    draw.prim_type = 4;
    draw.vertex_count = 3;
    draw.bufs[0] = {vb, sizeof(vertices)};
    draw.num_bufs = 1;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[passthrough].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    gpu::render::BeginFrame(renderer);
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    EXPECT_EQ(pixels[(8 * 16 + 8) * 4 + 3], 255);
    EXPECT_EQ(pixels[(8 * 16 + 8) * 4], 255);
    EXPECT_EQ(pixels[(8 * 16 + 8) * 4 + 1], passthrough ? 255 : 0);
    EXPECT_EQ(pixels[(8 * 16 + 8) * 4 + 2], passthrough ? 255 : 0);
  }
}

TEST(VkDraw, ConstantBuffersReadResidentComputeOutputInPlace) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  StagedComputeOnly staged;
  EnableWriteTracking();
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0xf4000100, 0xfa000000, 0xf4000141, 0xfa000000,
                        0x7e000204, 0x7e020205, 0x7e040280, 0x7e0602f2,
                        0xf800080f, 0x03020100, 0xbf810000};
  alignas(256) static const u32 cs[4096] = {0x7e020204, 0xe0702100, 0x80000100,
                                            0xbf810000};
  alignas(65536) static u32 source[65536 / 4]{};
  alignas(65536) static float green[4096] = {.5f};
  alignas(65536) static base::Array<u8, 65536> targets[5]{};
  const u64 base = reinterpret_cast<u64>(source);
  const u64 green_base = reinterpret_cast<u64>(green);
  u32 user_data[32] = {u32(base + 256), u32((base + 256) >> 32),
                       u32(green_base), u32(green_base >> 32)};
  static const auto program = gpu::rdna::Recompile({.vs_code = vs,
                                                    .ps_code = ps,
                                                    .vs_user_data = user_data,
                                                    .ps_user_data = user_data,
                                                    .ps_input_ena = 0,
                                                    .gl_clip_space = false,
                                                    .vs_user_sgprs = 8,
                                                    .ps_user_sgprs = 8});
  ASSERT_TRUE(program.ok);
  ASSERT_EQ(program.ps_cbufs.size(), 2u);
  ASSERT_FALSE(program.indirect_cbufs);
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static auto compute = gpu::gcn::RecompileCompute({.cs_code = cs,
                                                    .num_thread_x = 64,
                                                    .num_thread_y = 1,
                                                    .num_thread_z = 1,
                                                    .user_sgpr = 5,
                                                    .tgid_enable = 0,
                                                    .lds_dwords = 0});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(compute.ok);
  ASSERT_EQ(compute.resources.size(), 1u);
  base::OptionBase* cbuf_bind = nullptr;
  base::OptionBase::VisitAll([&](const base::OptionBase* option) {
    if (std::strcmp(option->name(), "DELTA_GPU_CBUF_BIND") == 0)
      cbuf_bind = const_cast<base::OptionBase*>(option);
  });
  ASSERT_NE(cbuf_bind, nullptr);
  for (u32 trial = 0; trial < 5; ++trial) {
    SCOPED_TRACE(trial);
    const u32 offset = trial == 2 ? 260 : 256;
    const u32 bytes = trial == 3 ? 4096 : gpu::render::kCbufWindow;
    const bool bind = trial != 0;
    const bool aligned =
        !(offset % gpu::render::Device().caps().uniform_offset_alignment);
    const bool copy = !aligned || bytes < gpu::render::kCbufWindow;
    ASSERT_TRUE(cbuf_bind->SetFromString(trial ? "1" : "0"));
    gpu::render::BeginFrame(renderer);
    gpu::render::ComputeInfo ci;
    ci.cs_addr = reinterpret_cast<u64>(cs);
    ci.recomp = &compute;
    ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
    ci.num_res = 1;
    auto& resource = ci.res[0];
    resource.base = base;
    resource.size = resource.guest_size = sizeof(source);
    resource.binding = compute.resources[0].binding;
    resource.written = resource.shader_writes = true;
    ci.user_data[0] = u32(base);
    ci.user_data[1] = (base >> 32) | (4u << 16);
    ci.user_data[2] = sizeof(source) / 4;
    ci.user_data[3] = (4u << 15) | (4u << 12);
    ci.user_data[4] = 0x3e800000;
    ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
    gpu::render::DrawInfo draw;
    draw.recomp = &program;
    draw.vs_addr = reinterpret_cast<u64>(vs);
    draw.ps_addr = reinterpret_cast<u64>(ps);
    base::CopyN(user_data, 32, draw.ps_user_data);
    draw.prim_type = draw.vertex_count = 1;
    draw.cbufs[0] = {base + offset, bytes};
    draw.cbufs[1] = {green_base, sizeof(float)};
    draw.num_cbufs = 2;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[trial].data());
    draw.rt_w = draw.rt_h = 16;
    draw.viewport_x_scale = draw.viewport_y_scale = 8;
    draw.viewport_x_offset = 4;
    draw.viewport_y_offset = 8;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    const u64 writeback = gpu::render::cs::g_cs_stats.wb_why_bytes;
    const u64 copies = gpu::render::cs::g_cs_stats.buf_bridge_bytes;
    const u64 cpu_copies = gpu::g_stats.ring_cb_bytes;
    const u64 bound = gpu::g_stats.bind_bytes;
    const u64 ring = gpu::render::g_ring.ubo_offset;
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    if (bind && copy) {
      const u64 copied = gpu::render::cs::g_cs_stats.buf_bridge_bytes;
      ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
      EXPECT_EQ(gpu::render::cs::g_cs_stats.buf_bridge_bytes, copied);
    }
    ci.user_data[4] = 0x3f400000;
    draw.viewport_x_offset = 12;
    ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    EXPECT_GE(gpu::g_stats.ring_cb_bytes, cpu_copies + 4096);
    EXPECT_LE(gpu::g_stats.ring_cb_bytes, cpu_copies + 8192);
    EXPECT_EQ(gpu::render::cs::g_cs_stats.wb_why_bytes, writeback);
    if (bind) {
      EXPECT_LE(gpu::render::g_ring.ubo_offset, ring + 8192);
      if (!copy)
        EXPECT_EQ(gpu::render::cs::g_cs_stats.buf_bridge_bytes, copies);
      else
        EXPECT_EQ(gpu::render::cs::g_cs_stats.buf_bridge_bytes,
                  copies + 2 * bytes);
      EXPECT_EQ(gpu::g_stats.bind_bytes,
                bound + (copy ? 3 : 2) * gpu::render::kCbufWindow);
    } else {
      EXPECT_GT(gpu::render::cs::g_cs_stats.buf_bridge_bytes, copies);
      EXPECT_EQ(gpu::g_stats.bind_bytes, bound);
    }
    gpu::rhi::Buffer* padding = nullptr;
    if (bind && bytes < gpu::render::kCbufWindow) {
      gpu::rhi::Buffer* buffer = nullptr;
      u64 buffer_offset = 0;
      const u64 copied = gpu::render::cs::g_cs_stats.buf_bridge_bytes;
      ASSERT_TRUE(gpu::render::CsStorageBuffer(
          draw.cbufs[0].base, bytes, &buffer, &buffer_offset,
          gpu::render::g_ring.ubo_align, gpu::render::kCbufWindow));
      EXPECT_EQ(gpu::render::cs::g_cs_stats.buf_bridge_bytes, copied);
      gpu::rhi::BufferDesc desc;
      desc.size = gpu::render::kCbufWindow;
      desc.usage = gpu::rhi::kBufferCopyDst;
      desc.memory = gpu::rhi::MemoryKind::kReadback;
      padding = gpu::render::Device().CreateBuffer(desc);
      ASSERT_NE(padding, nullptr);
      gpu::render::EndRegion();
      auto* list = gpu::render::g_frame.list;
      list->Barrier(gpu::rhi::kAccessAllWrite, gpu::rhi::kAccessCopyRead);
      list->CopyBuffer(padding, 0, buffer, buffer_offset, desc.size);
      list->Barrier(gpu::rhi::kAccessCopyWrite, gpu::rhi::kAccessHostRead);
    }
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    if (padding) {
      const auto* words = reinterpret_cast<const u32*>(padding->mapped());
      EXPECT_EQ(words[0], 0x3f400000u);
      for (u32 i = bytes / 4; i < gpu::render::kCbufWindow / 4; ++i)
        EXPECT_EQ(words[i], 0u) << i;
      gpu::render::Device().Destroy(padding);
    }
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    u32 colored = 0;
    for (u32 i = 0; i < 256; ++i) {
      if (!pixels[i * 4])
        continue;
      ++colored;
      EXPECT_EQ(pixels[i * 4], i % 16 < 8 ? 64 : 191);
      EXPECT_NEAR(pixels[i * 4 + 1], 128, 1);
      EXPECT_EQ(pixels[i * 4 + 2], 0);
      EXPECT_EQ(pixels[i * 4 + 3], 255);
    }
    EXPECT_EQ(colored, 2u);
  }
  cbuf_bind->Reset();
}

TEST(VkDraw, RawBuffersReadResidentComputeOutputInPlace) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  StagedComputeOnly staged;
  EnableWriteTracking();
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e000284, 0xe8001004 | (56u << 19) | (3u << 16),
                        0x88020000, 0xf800080f,
                        0x03020100, 0xbf810000};
  alignas(256) static const u32 cs[4096] = {0x7e020204, 0xe0702100, 0x80000100,
                                            0xbf810000};
  alignas(65536) static u32 source[(gpu::render::kRawBufWindow + 65536) / 4]{};
  alignas(65536) static base::Array<u8, 65536> targets[6]{};
  const u64 base = reinterpret_cast<u64>(source);
  u32 user_data[32] = {u32(base + 256), u32((base + 256) >> 32),
                       gpu::render::kRawBufWindow, 0x14fac};
  static const auto program = gpu::rdna::Recompile({.vs_code = vs,
                                                    .ps_code = ps,
                                                    .vs_user_data = user_data,
                                                    .ps_user_data = user_data});
  ASSERT_TRUE(program.ok);
  ASSERT_EQ(program.ps_bufs.size(), 1u);
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static auto compute = gpu::gcn::RecompileCompute({.cs_code = cs,
                                                    .num_thread_x = 64,
                                                    .num_thread_y = 1,
                                                    .num_thread_z = 1,
                                                    .user_sgpr = 5,
                                                    .tgid_enable = 0,
                                                    .lds_dwords = 0});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(compute.ok);
  ASSERT_EQ(compute.resources.size(), 1u);
  base::OptionBase* raw_bind = nullptr;
  base::OptionBase::VisitAll([&](const base::OptionBase* option) {
    if (std::strcmp(option->name(), "DELTA_GPU_RAW_BIND") == 0)
      raw_bind = const_cast<base::OptionBase*>(option);
  });
  ASSERT_NE(raw_bind, nullptr);
  for (u32 trial = 0; trial < 6; ++trial) {
    SCOPED_TRACE(trial);
    const u32 offset = trial == 3 ? 260 : 256;
    const u32 bytes = trial == 2   ? 16
                      : trial == 4 ? gpu::render::kRawBufWindow
                                   : 4u * 1024 * 1024;
    const bool bind = trial != 0;
    const bool aligned =
        !(offset % gpu::render::Device().caps().storage_offset_alignment);
    ASSERT_TRUE(raw_bind->SetFromString(trial ? "1" : "0"));
    gpu::render::BeginFrame(renderer);
    gpu::render::ComputeInfo ci;
    ci.cs_addr = reinterpret_cast<u64>(cs);
    ci.recomp = &compute;
    ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
    ci.num_res = 1;
    auto& resource = ci.res[0];
    resource.base = base;
    resource.size = resource.guest_size = sizeof(source);
    resource.binding = compute.resources[0].binding;
    resource.written = resource.shader_writes = true;
    ci.user_data[0] = u32(base);
    ci.user_data[1] = (base >> 32) | (4u << 16);
    ci.user_data[2] = sizeof(source) / 4;
    ci.user_data[3] = (4u << 15) | (4u << 12);
    ci.user_data[4] = 0xffff8040;
    ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
    gpu::render::DrawInfo draw;
    draw.recomp = &program;
    draw.vs_addr = reinterpret_cast<u64>(vs);
    draw.ps_addr = reinterpret_cast<u64>(ps);
    base::CopyN(user_data, 32, draw.ps_user_data);
    draw.prim_type = draw.vertex_count = 1;
    draw.bufs[0] = {base + offset, bytes};
    draw.num_bufs = 1;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[trial].data());
    draw.rt_w = draw.rt_h = 16;
    draw.viewport_x_scale = draw.viewport_y_scale = 8;
    draw.viewport_x_offset = 4;
    draw.viewport_y_offset = 8;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    const u64 writeback = gpu::render::cs::g_cs_stats.wb_why_bytes;
    const u64 copies = gpu::render::cs::g_cs_stats.buf_bridge_bytes;
    const u64 cpu_copies = gpu::g_stats.ring_raw_bytes;
    const u64 bound = gpu::g_stats.bind_bytes;
    const u64 ring = gpu::render::g_ring.sbo_offset;
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    if (bind && !aligned) {
      const u64 copied = gpu::render::cs::g_cs_stats.buf_bridge_bytes;
      ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
      EXPECT_EQ(gpu::render::cs::g_cs_stats.buf_bridge_bytes, copied);
    }
    ci.user_data[4] = 0xff804020;
    draw.viewport_x_offset = 12;
    ASSERT_TRUE(gpu::render::Dispatch(renderer, ci));
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    EXPECT_EQ(gpu::g_stats.ring_raw_bytes, cpu_copies);
    EXPECT_EQ(gpu::render::cs::g_cs_stats.wb_why_bytes, writeback);
    if (bind) {
      EXPECT_EQ(gpu::render::g_ring.sbo_offset, ring);
      if (aligned)
        EXPECT_EQ(gpu::render::cs::g_cs_stats.buf_bridge_bytes, copies);
      else
        EXPECT_EQ(gpu::render::cs::g_cs_stats.buf_bridge_bytes,
                  copies + 2 * bytes);
      EXPECT_EQ(gpu::g_stats.bind_bytes, bound + (aligned ? 2 : 3) * bytes);
    } else {
      EXPECT_GT(gpu::render::cs::g_cs_stats.buf_bridge_bytes, copies);
      EXPECT_EQ(gpu::g_stats.bind_bytes, bound);
    }
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    u32 colored = 0;
    for (u32 i = 0; i < 256; ++i) {
      if (!pixels[i * 4 + 2])
        continue;
      ++colored;
      const bool first = i % 16 < 8;
      EXPECT_EQ(pixels[i * 4], first ? 64 : 32);
      EXPECT_EQ(pixels[i * 4 + 1], first ? 128 : 64);
      EXPECT_EQ(pixels[i * 4 + 2], first ? 255 : 128);
      EXPECT_EQ(pixels[i * 4 + 3], 255);
    }
    EXPECT_EQ(colored, trial == 2 ? 0u : 2u);
  }
  raw_bind->Reset();
}

TEST(VkDraw, PixelTypedLoadConvertsPackedDataWithByteOffsets) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e000284, 0xe8001004 | (56u << 19) | (3u << 16),
                        0x88020000, 0xf800080f,
                        0x03020100, 0xbf810000};
  const u32 data[8] = {0, 0, 0, 0, 0xffff8040, 0, 0, 0};
  const u64 base = reinterpret_cast<u64>(data);
  const u32 user_data[32] = {u32(base), u32(base >> 32), sizeof(data), 0x14fac};
  static const auto kProgram =
      gpu::rdna::Recompile({.vs_code = vs,
                            .ps_code = ps,
                            .vs_user_data = user_data,
                            .ps_user_data = user_data});
  ASSERT_TRUE(kProgram.ok);
  ASSERT_EQ(kProgram.ps_bufs.size(), 1u);
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  base::CopyN(user_data, 32, draw.ps_user_data);
  draw.prim_type = draw.vertex_count = 1;
  draw.bufs[0] = {base, sizeof(data)};
  draw.num_bufs = 1;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  u32 colored = 0;
  for (u32 i = 0; i < 256; ++i) {
    if (!pixels[i * 4 + 2])
      continue;
    ++colored;
    EXPECT_EQ(pixels[i * 4], 64);
    EXPECT_EQ(pixels[i * 4 + 1], 128);
    EXPECT_EQ(pixels[i * 4 + 2], 255);
    EXPECT_EQ(pixels[i * 4 + 3], 255);
  }
  EXPECT_EQ(colored, 1u);
}

TEST(VkDraw, SingleLayerArraySamplesRenderedImage) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  alignas(65536) static base::Array<u8, 65536> source{}, targets[2]{};
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 shaders[2][4096] = {
      {0x7e0002f0, 0x7e0202f0, 0x7e040280, 0xf09c0f28, 0x00400400, 0xf800080f,
       0x07060504, 0xbf810000},
      {0x7e0002f0, 0x7e0202f0, 0x7e040280, 0xf09c0f28, 0x00400400, 0xf09c0f28,
       0x00420900, 0xf800080f, 0x07060504, 0xbf810000}};
  const u64 address = reinterpret_cast<u64>(source.data());
  u32 user_data[32]{};
  user_data[0] = address >> 8;
  user_data[1] = ((address >> 40) & 0xff) | (56u << 20) | (3u << 30);
  user_data[2] = 15 | (15u << 14);
  user_data[3] = 0xd0000fac;
  base::CopyN(user_data, 4, user_data + 8);
  for (u32 trial = 0; trial < 2; ++trial) {
    SCOPED_TRACE(trial);
    const u32* ps = shaders[trial];
    const auto program = gpu::rdna::Recompile({.vs_code = vs,
                                               .ps_code = ps,
                                               .vs_user_data = user_data,
                                               .ps_user_data = user_data});
    ASSERT_TRUE(program.ok);
    gpu::render::BeginFrame(renderer);
    auto* rt =
        gpu::render::GetRT(address, 16, 16, gpu::rhi::Format::kRGBA8Unorm);
    ASSERT_NE(rt, nullptr);
    gpu::render::TransitionImage(gpu::render::g_frame.list, rt->texture,
                                 rt->layout, gpu::rhi::TextureState::kCopyDst);
    gpu::render::g_frame.list->ClearTexture(rt->texture, rt->layout, {},
                                            gpu::rhi::ClearColor{{0, 0, 1, 1}});
    rt->ever_rendered = true;
    gpu::render::DrawInfo draw;
    draw.recomp = &program;
    draw.vs_addr = reinterpret_cast<u64>(vs);
    draw.ps_addr = reinterpret_cast<u64>(ps);
    base::CopyN(user_data, 32, draw.ps_user_data);
    draw.prim_type = draw.vertex_count = 1;
    draw.num_texs = trial + 1;
    auto& tex = draw.texs[0];
    tex.base = address;
    tex.w = tex.h = tex.pitch = 16;
    tex.dfmt = 10;
    tex.tiling = 256;
    tex.arrayed = true;
    draw.texs[1] = tex;
    draw.tex_base = address;
    draw.tex_w = draw.tex_h = draw.tex_pitch = 16;
    draw.tex_dfmt = 10;
    draw.tex_tiling = 256;
    draw.tex_arrayed = true;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[trial].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    u32 blue = 0;
    for (u32 i = 0; i < 256; ++i)
      blue += pixels[i * 4] == 0 && pixels[i * 4 + 1] == 0 &&
              pixels[i * 4 + 2] == 255 && pixels[i * 4 + 3] == 255;
    EXPECT_EQ(blue, 1u);
    EXPECT_TRUE(
        std::all_of(source.begin(), source.end(), [](u8 v) { return v == 0; }));
  }
}

TEST(VkDraw, PixelOneDimensionalSampleSurvivesAddtidSpill) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e0002f0, 0xf09c0f00, 0x00400400, 0xbefc03ff,
                        256,        0xdac00000, 0x00000400, 0xbefc0380,
                        0xdac40100, 0x00000000, 0xf800080f, 0x07060500,
                        0xbf810000};
  const u32 user_data[32]{};
  static const auto kProgram =
      gpu::rdna::Recompile({.vs_code = vs,
                            .ps_code = ps,
                            .vs_user_data = user_data,
                            .ps_user_data = user_data});
  ASSERT_TRUE(kProgram.ok);
  alignas(65536) static base::Array<u8, 65536> texture{64, 128, 255, 255},
      target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  draw.prim_type = draw.vertex_count = 1;
  draw.num_texs = 1;
  auto& tex = draw.texs[0];
  tex.base = reinterpret_cast<u64>(texture.data());
  tex.w = tex.h = tex.pitch = 1;
  tex.dfmt = 10;
  tex.tiling = 256;
  tex.is_1d = true;
  draw.tex_base = tex.base;
  draw.tex_w = draw.tex_h = draw.tex_pitch = 1;
  draw.tex_dfmt = 10;
  draw.tex_tiling = 256;
  draw.tex_is_1d = true;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  u32 colored = 0;
  for (u32 i = 0; i < 256; ++i) {
    if (!pixels[i * 4 + 2])
      continue;
    ++colored;
    EXPECT_EQ(pixels[i * 4], 64);
    EXPECT_EQ(pixels[i * 4 + 1], 128);
    EXPECT_EQ(pixels[i * 4 + 2], 255);
  }
  EXPECT_EQ(colored, 1u);
}

TEST(VkDraw, RawVertexBufferReadsPastOneMiB) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0xd5690000, 0x00020aff, 0x001fffff, 0x4a000081,
                        0xe0302000, 0x80020000, 0x7e020280, 0x7e040280,
                        0x7e0602f2, 0xf80008cf, 0x03020100, 0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  base::Vector<float> vertices(4 * 1024 * 1024);
  const u32 indices[] = {1, 2 * 1024 * 1024, u32(vertices.size() - 1)};
  const float positions[] = {-.5625f, .0625f, .5625f};
  for (u32 i = 0; i < 3; ++i)
    vertices[indices[i]] = positions[i];
  const u64 vb = reinterpret_cast<u64>(vertices.data());
  const u32 user_data[32] = {u32(vb), u32(vb >> 32) | (4u << 16),
                             u32(vertices.size()), 0x21014fac};
  gpu::rdna::NextProgramGeneration();
  static const auto kProgram =
      gpu::rdna::Recompile({.vs_code = vs,
                            .ps_code = ps,
                            .vs_user_data = user_data,
                            .ps_user_data = user_data});
  ASSERT_TRUE(kProgram.ok);
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &kProgram;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  base::CopyN(user_data, 32, draw.vs_user_data);
  draw.prim_type = 1;
  draw.vertex_count = 3;
  draw.bufs[0] = {vb, u32(vertices.size() * sizeof(float))};
  draw.num_bufs = 1;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& slot = gpu::render::g_frame.slots[slot_index];
  ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
  ASSERT_TRUE(slot.presentable);
  const auto* pixels = slot.readback->mapped();
  for (u32 x : {3u, 8u, 12u}) {
    u32 colored = 0;
    for (u32 y = 0; y < 16; ++y)
      colored += pixels[(y * 16 + x) * 4] == 255;
    EXPECT_EQ(colored, 1u) << "vertex at pixel x=" << x;
  }
}

TEST(VkDraw, SrgbScanoutPreservesEncodedBytes) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  static const u32 kVs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                                0xbf810000};
  static const u32 kPs[4096] = {0x7e0002ff, 0x3e800000, 0x7e020280, 0x7e0402f2,
                                0xf800080f, 0x02010100, 0xbf810000};
  static const u32 kGreen[4096] = {0x7e0002ff, 0x3e800000, 0x7e0202f2,
                                   0x7e0402f2, 0xf800080f, 0x02010100,
                                   0xbf810000};
  const u32 user_data[32]{};
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static const auto program = gpu::gcn::Recompile({.vs_code = kVs,
                                                   .ps_code = kPs,
                                                   .vs_user_data = user_data,
                                                   .ps_user_data = user_data});
  static const auto green = gpu::gcn::Recompile({.vs_code = kVs,
                                                 .ps_code = kGreen,
                                                 .vs_user_data = user_data,
                                                 .ps_user_data = user_data});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(program.ok);
  ASSERT_TRUE(green.ok);
  alignas(65536) static base::Array<base::Array<u8, 65536>, 4> targets{};
  alignas(65536) static base::Array<base::Array<u8, 65536>, 4> metadata{};
  for (u32 trial = 0; trial < 4; ++trial) {
    const u32 bgra = trial & 1;
    const bool alias = trial >= 2;
    SCOPED_TRACE(alias);
    SCOPED_TRACE(bgra);
    gpu::render::DrawInfo draw;
    draw.recomp = &program;
    draw.vs_addr = reinterpret_cast<u64>(kVs);
    draw.ps_addr = reinterpret_cast<u64>(kPs);
    draw.prim_type = 1;
    draw.vertex_count = 1;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[trial].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = (10u << 2) | (6u << 8) | (bgra << 11);
    gpu::render::BeginFrame(renderer);
    if (alias) {
      draw.mrt_meta_cmask = true;
      draw.mrt_dcc_base[0] = reinterpret_cast<u64>(metadata[trial].data());
      auto* parked = gpu::render::GetRT(
          draw.rt_base, 16, 16,
          bgra ? gpu::rhi::Format::kBGRA8Unorm : gpu::rhi::Format::kRGBA8Unorm);
      ASSERT_TRUE(parked);
      parked->dcc_base = draw.mrt_dcc_base[0];
      gpu::render::NoteMetadataBase(parked->dcc_base);
      const u32 clear = 0;
      gpu::render::NoteDccWrite(draw.mrt_dcc_base[0], 4, &clear);
    }
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    if (alias) {
      draw.recomp = &green;
      draw.ps_addr = reinterpret_cast<u64>(kGreen);
      draw.mrt_info[0] = (10u << 2) | (bgra << 11);
      draw.target_mask = 2;
      ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
      gpu::render::EndRegion();
      ASSERT_TRUE(gpu::render::GetRT(
          draw.rt_base, 16, 16,
          bgra ? gpu::rhi::Format::kBGRA8Srgb : gpu::rhi::Format::kRGBA8Srgb));
    }
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    EXPECT_EQ(slot.fmt, bgra ? gpu::rhi::Format::kBGRA8Srgb
                             : gpu::rhi::Format::kRGBA8Srgb);
    const auto* pixels = slot.readback->mapped();
    u32 colored = 0;
    for (u32 i = 0; i < 16 * 16; ++i)
      if (pixels[i * 4 + 3] == 255) {
        EXPECT_NEAR(pixels[i * 4 + (bgra ? 2 : 0)], 137, 1);
        EXPECT_EQ(pixels[i * 4 + 1], alias ? 255 : 0);
        EXPECT_EQ(pixels[i * 4 + (bgra ? 0 : 2)], 0);
        ++colored;
      }
    EXPECT_EQ(colored, 1u);
  }
}

TEST(VkDraw, GcnPixelExportsRespectExec) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  static const u32 kVs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                                0xbf810000};
  static const u32 kPs[4][4096] = {
      {0x7e0002f2, 0x7e020280, 0x7e0402f2, 0xf800080f, 0x00010201, 0xbf810000},
      {0x7e0002f2, 0x7e020280, 0x7e0402f2, 0xf800000f, 0x00010201, 0xbefe0480,
       0xf800080f, 0x00010100, 0xbf810000},
      {0x7e0002f2, 0x7e020280, 0xbefe0480, 0xf800080f, 0x00010100, 0xbf810000},
      {0x7e0002f2, 0x7e020280, 0x7e0402f2, 0xf800000f, 0x00010201, 0xbefe0480,
       0xf800180f, 0x00010100, 0xbf810000}};
  const u32 user_data[32]{};
  static base::Array<gpu::gcn::Recompiled, 4> programs;
  alignas(65536) static base::Array<base::Array<u8, 65536>, 4> targets{};
  for (u32 trial = 0; trial < 4; ++trial) {
    SCOPED_TRACE(trial);
    const auto previous_isa = gpu::gcn::DefaultIsaMode();
    gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
    programs[trial] = gpu::gcn::Recompile({.vs_code = kVs,
                                           .ps_code = kPs[trial],
                                           .vs_user_data = user_data,
                                           .ps_user_data = user_data});
    gpu::gcn::SetDefaultIsaMode(previous_isa);
    ASSERT_TRUE(programs[trial].ok);
    gpu::render::DrawInfo draw;
    draw.recomp = &programs[trial];
    draw.vs_addr = reinterpret_cast<u64>(kVs);
    draw.ps_addr = reinterpret_cast<u64>(kPs[trial]);
    draw.prim_type = 1;
    draw.vertex_count = 1;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[trial].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    gpu::render::BeginFrame(renderer);
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    const auto* pixels = slot.readback->mapped();
    u32 green = 0;
    for (u32 i = 0; i < 16 * 16; ++i) {
      EXPECT_EQ(pixels[i * 4], 0);
      EXPECT_EQ(pixels[i * 4 + 2], 0);
      green += pixels[i * 4 + 1] == 255;
    }
    EXPECT_EQ(green, trial < 2 ? 1u : 0u);
  }
}

TEST(VkDraw, SinglePointRendersWithAndWithoutIndices) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32] = {};
  static const auto kProgram =
      gpu::rdna::Recompile({.vs_code = vs,
                            .ps_code = ps,
                            .vs_user_data = user_data,
                            .ps_user_data = user_data});
  ASSERT_TRUE(kProgram.ok);
  alignas(65536) static base::Array<base::Array<u8, 65536>, 2> targets{};
  const u16 index = 0;
  for (u32 indexed = 0; indexed < 2; ++indexed) {
    base::Fill(targets[indexed].begin(), targets[indexed].end(), u8{0xA5});
    gpu::render::DrawInfo draw;
    draw.recomp = &kProgram;
    draw.vs_addr = reinterpret_cast<u64>(vs);
    draw.ps_addr = reinterpret_cast<u64>(ps);
    draw.prim_type = 1;
    draw.vertex_count = indexed ? 0 : 1;
    draw.index_data = indexed ? &index : nullptr;
    draw.index_count = indexed ? 1 : 0;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[indexed].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    gpu::render::BeginFrame(renderer);
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw))
        << "indexed=" << indexed;
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    ASSERT_NE(slot.readback, nullptr);
    const auto* pixels = slot.readback->mapped();
    u32 colored = 0;
    for (u32 i = 0; i < 16 * 16; ++i)
      if (pixels[i * 4] || pixels[i * 4 + 1] || pixels[i * 4 + 2])
        ++colored;
    EXPECT_EQ(colored, 1u) << "indexed=" << indexed;

    alignas(256) static base::Array<u32, 4096> cs{};
    const base::Array<u32, 10> code = {
        0x7e020287, 0xf0000f08, 0x00000400, 0x7e100304, 0x7e080305,
        0x7e0a0308, 0xf0200f08, 0x00000400, 0xbf810000, 0};
    base::Copy(code.begin(), code.end(), cs.begin());
    gpu::rdna::NextProgramGeneration();
    gpu::ps5::NoteGpuPool(draw.rt_base, targets[indexed].size());
    gpu::ps5::Regs regs;
    const u64 pc = reinterpret_cast<u64>(cs.data());
    regs[gpu::ps5::mmCOMPUTE_PGM_LO] = pc >> 8;
    regs[gpu::ps5::mmCOMPUTE_PGM_HI] = pc >> 40;
    regs[gpu::ps5::mmCOMPUTE_NUM_THREAD_X] = 16;
    regs[gpu::ps5::mmCOMPUTE_NUM_THREAD_Y] = 1;
    regs[gpu::ps5::mmCOMPUTE_NUM_THREAD_Z] = 1;
    regs[gpu::ps5::mmCOMPUTE_PGM_RSRC2] = 8 << 1;
    const u32 ud = gpu::ps5::mmCOMPUTE_USER_DATA_0;
    regs[ud] = draw.rt_base >> 8;
    regs[ud + 1] = ((draw.rt_base >> 40) & 0xff) | (56u << 20) | (3u << 30);
    regs[ud + 2] = 3 | (15u << 14);
    regs[ud + 3] = 0x90000fac;
    gpu::render::BeginFrame(renderer);
    const u32 dispatch[] = {1, 1, 1, 1};
    alignas(256) static const u32 kReader[4096] = {0x7e020287, 0xf0000f08,
                                                   0x00000400, 0xbf810000};
    const u64 reader_pc = reinterpret_cast<u64>(kReader);
    regs[gpu::ps5::mmCOMPUTE_PGM_LO] = reader_pc >> 8;
    regs[gpu::ps5::mmCOMPUTE_PGM_HI] = reader_pc >> 40;
    gpu::ps5::DispatchCompute(renderer, regs, dispatch, 4);
    regs[gpu::ps5::mmCOMPUTE_PGM_LO] = pc >> 8;
    regs[gpu::ps5::mmCOMPUTE_PGM_HI] = pc >> 40;
    gpu::ps5::DispatchCompute(renderer, regs, dispatch, 4);
    ASSERT_TRUE(FlushCsWritesLanded(renderer));
    const u32 compute_slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& compute_slot = gpu::render::g_frame.slots[compute_slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(compute_slot.submission));
    ASSERT_TRUE(compute_slot.presentable);
    const auto* result = compute_slot.readback->mapped();
    u32 green = 0;
    for (u32 i = 0; i < 16 * 16; ++i)
      if (result[i * 4 + 1] == 255 && result[i * 4] == 0 &&
          result[i * 4 + 2] == 0)
        ++green;
    EXPECT_EQ(green, 1u) << "indexed=" << indexed;
  }
}

TEST(VkDraw, NarrowRenderTargetsRoundTripThroughCompute) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  const u32 vs[4096] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                        0xbf810000};
  const u32 ps[4096] = {0x7e0002f0, 0x7e020280, 0xf800080f, 0x00010100,
                        0xbf810000};
  const u32 user_data[32] = {};
  static const auto kProgram =
      gpu::rdna::Recompile({.vs_code = vs,
                            .ps_code = ps,
                            .vs_user_data = user_data,
                            .ps_user_data = user_data});
  ASSERT_TRUE(kProgram.ok);
  alignas(65536) static base::Array<base::Array<u8, 65536>, 3> targets{};
  for (u32 format_index = 0; format_index < 3; ++format_index) {
    gpu::render::DrawInfo draw;
    draw.recomp = &kProgram;
    draw.vs_addr = reinterpret_cast<u64>(vs);
    draw.ps_addr = reinterpret_cast<u64>(ps);
    draw.prim_type = 1;
    draw.vertex_count = 1;
    draw.index_data = nullptr;
    draw.index_count = 0;
    draw.rt_base = draw.mrt_base[0] =
        reinterpret_cast<u64>(targets[format_index].data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] =
        ((format_index ? 2u : 1u) << 2) | (format_index == 2 ? 7u << 8 : 0);
    gpu::render::BeginFrame(renderer);
    ASSERT_TRUE(gpu::render::DrawRecomp(renderer, draw))
        << "format=" << format_index;
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& slot = gpu::render::g_frame.slots[slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(slot.submission));
    ASSERT_TRUE(slot.presentable);
    ASSERT_NE(slot.readback, nullptr);
    const auto* pixels = slot.readback->mapped();
    ASSERT_EQ(slot.fmt, gpu::rhi::Format::kBGRA8Unorm);
    const auto red = [](const u8* data, u32 i) -> u32 {
      return data[i * 4 + 2];
    };
    const u32 half = 128, quarter = 64;
    u32 colored = 0;
    for (u32 i = 0; i < 16 * 16; ++i)
      if (red(pixels, i) >= half - 1 && red(pixels, i) <= half)
        ++colored;
    EXPECT_EQ(colored, 1u) << "format=" << format_index;

    alignas(256) static base::Array<u32, 4096> cs{};
    const base::Array<u32, 7> code = {0x7e020287, 0xf0000108, 0x00000400,
                                      0x100808f0, 0xf0200108, 0x00000400,
                                      0xbf810000};
    base::Copy(code.begin(), code.end(), cs.begin());
    gpu::rdna::NextProgramGeneration();
    gpu::ps5::NoteGpuPool(draw.rt_base, targets[format_index].size());
    gpu::ps5::Regs regs;
    const u64 pc = reinterpret_cast<u64>(cs.data());
    regs[gpu::ps5::mmCOMPUTE_PGM_LO] = pc >> 8;
    regs[gpu::ps5::mmCOMPUTE_PGM_HI] = pc >> 40;
    regs[gpu::ps5::mmCOMPUTE_NUM_THREAD_X] = 16;
    regs[gpu::ps5::mmCOMPUTE_NUM_THREAD_Y] = 1;
    regs[gpu::ps5::mmCOMPUTE_NUM_THREAD_Z] = 1;
    regs[gpu::ps5::mmCOMPUTE_PGM_RSRC2] = 8 << 1;
    const u32 ud = gpu::ps5::mmCOMPUTE_USER_DATA_0;
    regs[ud] = draw.rt_base >> 8;
    regs[ud + 1] = ((draw.rt_base >> 40) & 0xff) |
                   ((format_index == 2 ? 13u
                     : format_index    ? 7u
                                       : 1u)
                    << 20) |
                   (3u << 30);
    regs[ud + 2] = 3 | (15u << 14);
    regs[ud + 3] = 0x90000fac;
    gpu::render::BeginFrame(renderer);
    const u32 dispatch[] = {1, 1, 1, 1};
    gpu::ps5::DispatchCompute(renderer, regs, dispatch, 4);
    ASSERT_TRUE(FlushCsWritesLanded(renderer));
    const u32 compute_slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    const auto& compute_slot = gpu::render::g_frame.slots[compute_slot_index];
    ASSERT_TRUE(gpu::render::Device().Wait(compute_slot.submission));
    ASSERT_TRUE(compute_slot.presentable);
    const auto* result = compute_slot.readback->mapped();
    u32 quarter_red = 0;
    for (u32 i = 0; i < 16 * 16; ++i)
      if (red(result, i) >= quarter - 1 && red(result, i) <= quarter)
        ++quarter_red;
    EXPECT_EQ(quarter_red, 1u) << "format=" << format_index;
  }
}

TEST(GcnCompute, ExpandedHtileAvoidsReadbackAndRejectsChangedKernel) {
  options::Init();
  const StagedComputeOnly staged;
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  auto* memory = static_cast<u32*>(
      host_memory::AllocMem(reinterpret_cast<void*>(0x1212000000ull), 1048576,
                            host_memory::PageProtection::kW,
                            host_memory::AllocationType::kReservecommit));
  ASSERT_NE(memory, nullptr);
  const u32 shader[] = {
      0xbeeb03ff, 0x00000092, 0x8f008310, 0x8f018311, 0x4a000000, 0x4a020201,
      0xc2800d04, 0xc2880d00, 0xbf8c007f, 0x90008200, 0x81148700, 0x90148314,
      0xb780003f, 0xb7940001, 0xd2d20002, 0x00002100, 0xd2d20003, 0x00002101,
      0x90008600, 0x8714c214, 0xb0150000, 0x7e080280, 0x7e0a02c1, 0xbf0b1510,
      0xbf85008d, 0x4a0c0415, 0x2c0e0c86, 0x2c100c82, 0xd2900009, 0x02110506,
      0x36140c83, 0x2c141481, 0x36160c82, 0x2c180c81, 0x2c1a0c83, 0x361c0c87,
      0xb0160000, 0xbf0b1610, 0xbf85007d, 0x4a1e0616, 0xb7960001, 0xbf008013,
      0xbf85000d, 0x2c201e83, 0xd2d20010, 0x00002910, 0x4a20210d, 0x36222087,
      0x361e1e87, 0x362020c8, 0x34222283, 0x4a1e210f, 0x4a20230e, 0x341e1e86,
      0x4a1e1f10, 0xbf820027, 0xd2900010, 0x0211050f, 0x34202084, 0x2c221e86,
      0x4a202109, 0x2c241e81, 0xd2d20011, 0x00000111, 0x2c261e82, 0x34202081,
      0x3a28150f, 0x3a1e1f06, 0x3a24250c, 0x4a222307, 0x362020c4, 0xd2940014,
      0x042e2881, 0x3a1e1f0c, 0x36242481, 0x3a262708, 0x34222289, 0x38202910,
      0x361e1e81, 0x34242481, 0x36262681, 0x4a202111, 0x34222682, 0x381e250f,
      0x34242082, 0x381e1f11, 0x362224ff, 0x000000ff, 0x341e1e88, 0xd2900010,
      0x02610d10, 0x4a1e1f11, 0x3420208b, 0x4a1e210f, 0x2c1e1e82, 0xe0002000,
      0x80010f0f, 0xbf8c0f70, 0x36201e8f, 0xd10a0018, 0x00011b10, 0x7d0a208f,
      0x87ea6a18, 0xbe98246a, 0x8afe7e18, 0xbf880038, 0xbf008011, 0xbf850030,
      0xd2900010, 0x0239250f, 0xd2900011, 0x0219190f, 0x7d882290, 0xbe9a246a,
      0x8afe7e1a, 0x362422a0, 0xbf88001b, 0x7d0a2480, 0xbe9c246a, 0xd290000f,
      0x02111d0f, 0xbf880009, 0x36222283, 0x4a241ec4, 0x4a1e1ec2, 0x32222511,
      0x321e1e81, 0x381e1f11, 0xd23c0011, 0x00010112, 0x3822230f, 0x8afe7e1c,
      0xd290000f, 0x020d1f0f, 0xbf880009, 0x36222287, 0x4a241ec1, 0x4a1e1e82,
      0x32222511, 0x321e1e81, 0x381e1f11, 0xd23c0011, 0x00010112, 0x3822230f,
      0xbefe041a, 0xbf008012, 0xbf850003, 0x4c1e2310, 0x24221e80, 0xbf82000a,
      0x4a1e2310, 0x221e1eff, 0x00003fff, 0x7e220310, 0x7e20030f, 0xbf820004,
      0xd2900011, 0x0239090f, 0xd2900010, 0x0239250f, 0x260a2305, 0x28082104,
      0xbefe0418, 0xbf82ff81, 0xb7950001, 0xbf82ff71, 0xbf008001, 0xbf850023,
      0x4c040b04, 0x7d860490, 0xbe80246a, 0x7e067302, 0xbf880014, 0x4c06069f,
      0x7d0a0480, 0x000606c1, 0xd1820004, 0x00010d03, 0x4a0c06c2, 0xbe842404,
      0x340c0c83, 0xbf880004, 0x4a0606c3, 0x2a040702, 0x36040487, 0x38040506,
      0x8afe7e04, 0x34060682, 0xbf880004, 0x4a060688, 0x2a040d02, 0x36040483,
      0x38040503, 0xbefe0400, 0xd10a006a, 0x00010002, 0x00060905, 0x34060692,
      0x360404bf, 0x3404048c, 0x38040503, 0x3804048f, 0xbf820006, 0x34040892,
      0x36060aff, 0x00003fff, 0x34060684, 0x38040702, 0x3804048f, 0xbf008003,
      0xbf850017, 0xc2000d08, 0xbf8c007f, 0x90008200, 0xb7800007, 0x90008300,
      0xb7800001, 0x2c060283, 0x90008100, 0xd2d20003, 0x00000103, 0x2c080083,
      0x34060681, 0x4a060704, 0x36080687, 0x36020287, 0x360606c8, 0x36000087,
      0x34080883, 0x4a020701, 0x4a000900, 0x34020286, 0x4a000300, 0xbf820034,
      0xc2000d08, 0xbf8c007f, 0x90008200, 0xd2900003, 0x02110501, 0x36080083,
      0xb780003f, 0xd2900005, 0x02110500, 0x34060684, 0x2c080881, 0x2c0c0286,
      0x90008600, 0x4a060705, 0x3a080901, 0x2c0a0081, 0x2c0e0281, 0x2c100086,
      0xd2d20006, 0x00000106, 0x2c120082, 0x2c140282, 0x34060681, 0x36080881,
      0x3a020300, 0x3a0e0f05, 0x4a0c0d08, 0x360606c4, 0xd2940000, 0x04120082,
      0x3a020b01, 0x36080e81, 0x3a0a1509, 0x340c0c89, 0x38000103, 0x36020281,
      0x34060881, 0x36080a81, 0x4a000106, 0x34080882, 0x38020701, 0x34060082,
      0x38020304, 0x360606ff, 0x000000ff, 0x34020288, 0xd2900000, 0x02610d00,
      0x4a020303, 0x3400008b, 0x4a000101, 0x2c000082, 0x7d88000a, 0xbe80246a,
      0xeba42000, 0x80020200, 0xbf810000,
  };
  for (u32 trial = 0; trial < 3; ++trial) {
    u32* code = memory + trial * 1024;
    std::memcpy(code, shader, sizeof(shader));
    if (trial == 2) {
      code[0xc9] = 0x38040480;
      code[0xd0] = 0x38040480;
    }
    u32* params = memory + 4096 + trial * 64;
    const u32 config[] = {2, 1, 0, 0, 1024, 1, 0, trial & 1, 512};
    std::memcpy(params, config, sizeof(config));
    u32* source = memory + 16384 + trial * 16384;
    std::fill(source, source + 16384, 0xfffffff0);
    u32* output = memory + 131072 + trial * 16384;
    std::fill(output, output + 16384, 0xa5a5a5a5);
    const u64 base = reinterpret_cast<u64>(output);
    auto* depth = gpu::render::GetDepthRT(
        reinterpret_cast<u64>(memory + 204800 + trial * 4096), 8, 8);
    ASSERT_NE(depth, nullptr);
    depth->htile_base = base;
    gpu::render::NoteMetadataBase(base);
    depth->clear_pending = false;
    gpu::Regs regs;
    const u64 pc = reinterpret_cast<u64>(code);
    regs[gpu::mmCOMPUTE_PGM_LO] = pc >> 8;
    regs[gpu::mmCOMPUTE_PGM_HI] = pc >> 40;
    regs[gpu::mmCOMPUTE_NUM_THREAD_X] = 8;
    regs[gpu::mmCOMPUTE_NUM_THREAD_Y] = 8;
    regs[gpu::mmCOMPUTE_NUM_THREAD_Z] = 1;
    regs[gpu::mmCOMPUTE_PGM_RSRC2] = (16 << 1) | (3 << 7);
    const auto descriptor = [&](u32 offset, u32* data, u32 stride, u32 records,
                                u32 format) {
      const u64 addr = reinterpret_cast<u64>(data);
      regs[gpu::mmCOMPUTE_USER_DATA_0 + offset] = addr;
      regs[gpu::mmCOMPUTE_USER_DATA_0 + offset + 1] =
          (addr >> 32) | (stride << 16);
      regs[gpu::mmCOMPUTE_USER_DATA_0 + offset + 2] = records;
      regs[gpu::mmCOMPUTE_USER_DATA_0 + offset + 3] = format;
    };
    descriptor(4, source, 4, 16384, 0x20024004);
    descriptor(8, output, 4, 16384, 0x18024004);
    descriptor(12, params, 16, 3, 0x20077fac);
    const u32 groups[] = {1, 1, 1, 1};
    gpu::render::BeginFrame(renderer);
    gpu::ps4::DispatchCompute(renderer, regs, groups, 4);
    EXPECT_EQ(depth->htile_clear_pending, trial == 2);
    EXPECT_FALSE(depth->clear_pending);
    EXPECT_EQ(output[0], 0xa5a5a5a5u);
    EXPECT_TRUE(gpu::render::CsRangeDirtyOverlapping(base, 4));
    ASSERT_TRUE(
        gpu::render::FlushCsWritesRange(renderer, base, 4, "test-htile"));
    EXPECT_EQ(output[0] & 15, trial == 2 ? 0u : 15u);
    gpu::render::NoteDccWrite(base, 4, nullptr);
    EXPECT_TRUE(depth->htile_clear_pending);
    gpu::render::EndFrame(renderer, 0);
  }
  host_memory::FreeMem(memory, 1048576);
}

TEST(GcnCompute, RepeatFillMatchesGpuAndClearsRenderTargetVariants) {
  options::Init();
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    GTEST_SKIP() << "A Vulkan device is required";
  base::OptionBase* fill_kernels = nullptr;
  base::OptionBase::VisitAll([&](const base::OptionBase* option) {
    if (std::strcmp(option->name(), "DELTA_GPU_FILL_KERNELS") == 0)
      fill_kernels = const_cast<base::OptionBase*>(option);
  });
  ASSERT_NE(fill_kernels, nullptr);
  auto* memory = static_cast<u32*>(
      host_memory::AllocMem(reinterpret_cast<void*>(0x1200000000ull), 65536,
                            host_memory::PageProtection::kW,
                            host_memory::AllocationType::kReservecommit));
  ASSERT_NE(memory, nullptr);
  const u32 code[] = {
      0xbeeb03ff, 0x0000001c, 0x8f008610, 0x4a000000, 0xc2400d00, 0xbf8c007f,
      0x7d880000, 0xbe82246a, 0x7e020c01, 0xbf88002c, 0x7e025501, 0x100202ff,
      0x4f800000, 0x7e020f01, 0xd2d20002, 0x00020201, 0xd2d40003, 0x00020201,
      0x4c080480, 0xd10a0002, 0x00020680, 0xd2000002, 0x000a0504, 0xd2d40002,
      0x00020302, 0x4c060501, 0x4a020501, 0xd2000001, 0x000a0701, 0xd2d40001,
      0x00020101, 0xd2d20001, 0x00000301, 0x4c040300, 0xd18c0002, 0x00020300,
      0xd18c000c, 0x00000302, 0x4e020401, 0x87ea0c02, 0x00020302, 0x4a040201,
      0xd2000001, 0x000a0302, 0xd10a006a, 0x00000280, 0x000202c1, 0xe0002000,
      0x80010101, 0x7d88000a, 0xbe80246a, 0xbf8c0f70, 0xe0102000, 0x80020100,
      0xbf810000,
  };
  std::memcpy(memory, code, sizeof(code));
  u32* source = memory + 256;
  u32* params = memory + 512;
  u32* result = memory + 1024;
  source[0] = 0x12345678;
  source[1] = 0x87654321;
  params[1] = 1;
  gpu::Regs regs;
  const u64 address = reinterpret_cast<u64>(memory);
  regs[gpu::mmCOMPUTE_PGM_LO] = static_cast<u32>(address >> 8);
  regs[gpu::mmCOMPUTE_PGM_HI] = static_cast<u32>(address >> 40);
  regs[gpu::mmCOMPUTE_NUM_THREAD_X] = 64;
  regs[gpu::mmCOMPUTE_NUM_THREAD_Y] = 1;
  regs[gpu::mmCOMPUTE_NUM_THREAD_Z] = 1;
  regs[gpu::mmCOMPUTE_PGM_RSRC2] = (16 << 1) | (1 << 7);
  auto descriptor = [&](u32 offset, u32* base, u32 stride, u32 count) {
    const u64 addr = reinterpret_cast<u64>(base);
    regs[gpu::mmCOMPUTE_USER_DATA_0 + offset] = static_cast<u32>(addr);
    regs[gpu::mmCOMPUTE_USER_DATA_0 + offset + 1] =
        static_cast<u32>(addr >> 32) | (stride << 16);
    regs[gpu::mmCOMPUTE_USER_DATA_0 + offset + 2] = count;
    regs[gpu::mmCOMPUTE_USER_DATA_0 + offset + 3] = 0x20024004;
  };
  descriptor(4, source, 4, 1);
  descriptor(8, result, 4, 103);
  descriptor(12, params, 16, 1);
  const u32 groups[] = {2, 1, 1, 1};
  struct Case {
    u32 limit, records, pattern;
  };
  const Case cases[] = {
      {97, 103, 1}, {200, 103, 1}, {200, 160, 1}, {97, 103, 2}};
  u32 trial = 0;
  u32 case_index = 0;
  for (const auto& c : cases) {
    params = memory + 512 + case_index++ * 16;
    descriptor(12, params, 16, 1);
    params[0] = c.limit;
    params[1] = c.pattern;
    descriptor(4, source, 4, c.pattern);
    descriptor(8, result, 4, c.records);
    for (const char* enabled : {"0", "1"}) {
      result = memory + 1024 + trial++ * 512;
      descriptor(8, result, 4, c.records);
      ASSERT_TRUE(fill_kernels->SetFromString(enabled));
      std::fill(result, result + 256, 0xfeedface);
      gpu::render::BeginFrame(renderer);
      gpu::ps4::DispatchCompute(renderer, regs, groups, 4);
      ASSERT_TRUE(gpu::render::FlushCsWritesRange(
          renderer, reinterpret_cast<u64>(result), 1024, "test-fill"));
      gpu::render::EndFrame(renderer, 0);
      for (u32 i = 0; i < 256; i++) {
        const u32 count = std::min(std::min(c.limit, c.records), 128u);
        EXPECT_EQ(result[i], i < count ? source[i % c.pattern] : 0xfeedface)
            << "limit=" << c.limit << " kernels=" << enabled << " i=" << i;
      }
    }
  }
  result = memory + 8192;
  const u64 target_base = reinterpret_cast<u64>(result);
  source[0] = 0x38003400;
  source[1] = 0x3c003a00;
  params = memory + 768;
  params[0] = 256;
  params[1] = 2;
  descriptor(4, source, 4, 2);
  descriptor(8, result, 4, 256);
  descriptor(12, params, 16, 1);
  ASSERT_TRUE(fill_kernels->SetFromString("1"));
  gpu::render::BeginFrame(renderer);
  for (u32 width : {32u, 16u}) {
    auto* rt = gpu::render::GetRT(target_base, width, 4,
                                  gpu::rhi::Format::kRGBA16Float);
    ASSERT_NE(rt, nullptr);
    rt->cb_info = (12u << 2) | (7u << 8);
  }
  ASSERT_TRUE(gpu::render::CanClearMemoryFill64(target_base, 1024));
  EXPECT_FALSE(gpu::render::CanClearMemoryFill64(target_base, 512));
  EXPECT_FALSE(gpu::render::CanClearMemoryFill64(target_base + 4, 1024));
  const u32 wide_groups[] = {4, 1, 1, 1};
  gpu::ps4::DispatchCompute(renderer, regs, wide_groups, 4);
  ASSERT_TRUE(gpu::render::FlushCsWritesRange(renderer, target_base, 1024,
                                              "test-fill"));
  for (u32 i = 0; i < 256; i++)
    EXPECT_EQ(result[i], source[i & 1]);
  gpu::rhi::BufferDesc readback_desc;
  readback_desc.size = 1536;
  readback_desc.usage = gpu::rhi::kBufferCopyDst;
  readback_desc.memory = gpu::rhi::MemoryKind::kReadback;
  auto* readback = gpu::render::Device().CreateBuffer(readback_desc);
  ASSERT_NE(readback, nullptr);
  u64 offset = 0;
  for (u32 width : {32u, 16u}) {
    ASSERT_TRUE(gpu::render::ActivateRtVariantAs(
        target_base, width, 4, gpu::rhi::Format::kRGBA16Float));
    auto& rt = gpu::render::g_rts[target_base];
    gpu::rhi::TextureBarrier barrier{rt.texture, rt.layout,
                                     gpu::rhi::TextureState::kCopySrc};
    gpu::render::g_frame.list->Barrier(0, 0, &barrier, 1);
    rt.layout = gpu::rhi::TextureState::kCopySrc;
    gpu::rhi::BufferTextureCopy copy;
    copy.buffer_offset = offset;
    copy.region.width = width;
    copy.region.height = 4;
    gpu::render::g_frame.list->CopyTextureToBuffer(readback, rt.texture, &copy,
                                                   1);
    offset += u64(width) * 4 * 8;
  }
  gpu::render::g_frame.list->Barrier(gpu::rhi::kAccessCopyWrite,
                                     gpu::rhi::kAccessHostRead);
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, 0);
  ASSERT_TRUE(gpu::render::Device().Wait(
      gpu::render::g_frame.slots[slot_index].submission));
  const auto* pixels = reinterpret_cast<const u32*>(readback->mapped());
  for (u32 i = 0; i < 1536 / 4; i++)
    EXPECT_EQ(pixels[i], source[i & 1]) << "word=" << i;
  gpu::render::Device().Destroy(readback);
  fill_kernels->Reset();
  host_memory::FreeMem(memory, 65536);
}
