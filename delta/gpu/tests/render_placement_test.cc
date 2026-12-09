#include "gpu/render/memory/placement.h"

#include <gtest/gtest.h>

#include "gpu/render/frame.h"
#include "gpu/render/renderer.h"
#include "options/options.h"

// delta_gpu's command processors call into the kernel, which this test does
// not link.
extern "C" void prosperity_gpu_end_of_pipe() {}
extern "C" bool prosperity_ps5_is_display_buffer(u64) {
  return false;
}

namespace gpu::render {
namespace {

TEST(Placement, ClassifiesHostMemory) {
  rhi::Caps caps;
  EXPECT_EQ(ClassifyHostMemory(caps), HostMemoryModel::kDiscrete);
  caps.rebar = true;
  EXPECT_EQ(ClassifyHostMemory(caps), HostMemoryModel::kDiscreteRebar);
  // A unified device also reports a full-size host-visible VRAM type.
  caps.unified_memory = true;
  EXPECT_EQ(ClassifyHostMemory(caps), HostMemoryModel::kUnified);
}

TEST(Placement, ParsesOverride) {
  HostMemoryModel model = HostMemoryModel::kUnified;
  EXPECT_TRUE(ParseHostMemoryModel("discrete", model));
  EXPECT_EQ(model, HostMemoryModel::kDiscrete);
  EXPECT_TRUE(ParseHostMemoryModel("rebar", model));
  EXPECT_EQ(model, HostMemoryModel::kDiscreteRebar);
  EXPECT_FALSE(ParseHostMemoryModel("uma", model));
  EXPECT_EQ(model, HostMemoryModel::kDiscreteRebar);
}

TEST(Placement, UnifiedKeepsOneCachedCopy) {
  constexpr auto kModel = HostMemoryModel::kUnified;
  EXPECT_EQ(PlaceFor(kModel, Traffic::kGpuOnly), rhi::MemoryKind::kDevice);
  EXPECT_EQ(PlaceFor(kModel, Traffic::kGpuWorkingSet),
            rhi::MemoryKind::kReadback);
  EXPECT_EQ(PlaceFor(kModel, Traffic::kGpuAtomics), rhi::MemoryKind::kReadback);
}

TEST(Placement, DiscreteKeepsGpuDataInVram) {
  for (auto model :
       {HostMemoryModel::kDiscrete, HostMemoryModel::kDiscreteRebar}) {
    EXPECT_EQ(PlaceFor(model, Traffic::kGpuOnly), rhi::MemoryKind::kDevice);
    EXPECT_EQ(PlaceFor(model, Traffic::kGpuWorkingSet),
              rhi::MemoryKind::kDevice);
    EXPECT_EQ(PlaceFor(model, Traffic::kGpuAtomics),
              rhi::MemoryKind::kUploadDevice);
    EXPECT_EQ(PlaceFor(model, Traffic::kCpuWrite),
              rhi::MemoryKind::kUploadDevice);
    EXPECT_EQ(PlaceFor(model, Traffic::kCpuRead), rhi::MemoryKind::kReadback);
  }
}

TEST(Placement, LimitsComeFromOneBudget) {
  rhi::Caps caps;
  caps.vram_bytes = 16ull << 30;
  const rhi::MemoryLimits none = MemoryLimitsFor(caps, 0, 5120);
  EXPECT_EQ(none.vram_cap, 0u);
  EXPECT_EQ(none.vram_headroom, 5120ull << 20);
  EXPECT_EQ(none.rebar_cap, 1ull << 30);
  const rhi::MemoryLimits capped = MemoryLimitsFor(caps, 6144, 1);
  EXPECT_EQ(capped.vram_cap, 6144ull << 20);
  EXPECT_EQ(capped.vram_headroom, 1ull << 20);
}

TEST(Placement, DefaultHeadroomScalesWithVram) {
  rhi::Caps caps;
  const auto headroom = [&](u64 vram_gib) {
    caps.vram_bytes = vram_gib << 30;
    return MemoryLimitsFor(caps, 0, 0).vram_headroom >> 20;
  };
  EXPECT_EQ(headroom(4), 1024u);
  EXPECT_EQ(headroom(8), 1024u);
  EXPECT_EQ(headroom(16), 2048u);
  EXPECT_EQ(headroom(24), 3072u);
  EXPECT_EQ(headroom(128), 5120u);
}

TEST(Placement, TrimsOnlyPastFifteenSixteenths) {
  rhi::MemoryLimits limits;
  limits.vram_headroom = 0;
  const u64 budget = 1600;
  EXPECT_EQ(TrimBytes(limits, 1500, budget, 0), 0u);
  // Past 1500 it trims down to 7/8 of the budget.
  EXPECT_EQ(TrimBytes(limits, 1501, budget, 0), 1501u - 1400u);
  limits.vram_headroom = 600;
  EXPECT_EQ(TrimBytes(limits, 1000, budget, 0), 1000u - 875u);
  // No driver budget: only the cap applies.
  limits.vram_cap = 800;
  EXPECT_EQ(TrimBytes(limits, 0, 0, 750), 0u);
  EXPECT_EQ(TrimBytes(limits, 0, 0, 800), 800u - 700u);
  // A headroom past the whole budget trims everything.
  limits = {};
  limits.vram_headroom = 2000;
  EXPECT_EQ(TrimBytes(limits, 300, budget, 0), 300u);
}

TEST(Placement, SoftPressurePacesLongIdleReleases) {
  rhi::MemoryLimits limits;
  limits.vram_cap = 8ull << 30;
  // Between 15/16 and the cap: soft, idle a while, one step per frame.
  const u64 held = limits.vram_cap - (256ull << 20);
  const TrimRequest soft = PlanTrim(limits, 0, 0, held, 0, 0);
  EXPECT_FALSE(soft.hard);
  EXPECT_EQ(soft.min_idle_frames, kSoftIdleFrames);
  EXPECT_EQ(soft.bytes, limits.vram_cap / 64);
  // What earlier frames released and the driver has not freed yet counts.
  const u64 want = TrimBytes(limits, 0, 0, held);
  EXPECT_EQ(PlanTrim(limits, 0, 0, held, 0, want).bytes, 0u);
  // Past the cap: hard, everything at once.
  const TrimRequest past =
      PlanTrim(limits, 0, 0, limits.vram_cap + (1ull << 30), 0, 0);
  EXPECT_TRUE(past.hard);
  EXPECT_EQ(past.min_idle_frames, kHardIdleFrames);
  EXPECT_EQ(past.bytes, (1ull << 30) + limits.vram_cap / 8);
  // A spill is hard pressure even below the budget.
  const TrimRequest spill = PlanTrim(limits, 0, 0, 0, 48ull << 20, 0);
  EXPECT_TRUE(spill.hard);
  EXPECT_EQ(spill.bytes, 48ull << 20);
  EXPECT_EQ(PlanTrim(limits, 0, 0, 0, 0, 0).bytes, 0u);
}

TEST(Placement, PromotesOnlyWellBelowTheBudget) {
  rhi::MemoryLimits limits;
  EXPECT_EQ(PromotionRoom(limits, 0, 0, 0), ~0ull);
  limits.vram_cap = 1600;
  // Up to 13/16 of the cap: 1300.
  EXPECT_EQ(PromotionRoom(limits, 0, 0, 1000), 300u);
  EXPECT_EQ(PromotionRoom(limits, 0, 0, 1300), 0u);
  EXPECT_EQ(PromotionRoom(limits, 0, 0, 1500), 0u);
  // The driver's budget less the headroom limits it too.
  limits.vram_headroom = 400;
  EXPECT_EQ(PromotionRoom(limits, 1100, 2000, 0), 200u);
  EXPECT_EQ(PromotionRoom(limits, 1100, 2000, 1250), 50u);
}

TEST(Placement, SwapsIdleDataForSpilledDataAboveThePromotionLine) {
  rhi::MemoryLimits limits;
  limits.vram_cap = 16ull << 30;
  const u64 line = limits.vram_cap / 16 * 13;
  // Below the line promotion has room, so nothing needs to go.
  EXPECT_EQ(SwapBytes(limits, 0, 0, line - 1, 1ull << 30), 0u);
  // Above it, up to what is spilled and one soft step a frame.
  EXPECT_EQ(SwapBytes(limits, 0, 0, line + (8ull << 20), 1ull << 30),
            8ull << 20);
  EXPECT_EQ(SwapBytes(limits, 0, 0, line + (8ull << 20), 1ull << 20),
            1ull << 20);
  EXPECT_EQ(SwapBytes(limits, 0, 0, line + (2ull << 30), 4ull << 30),
            limits.vram_cap / 64);
  EXPECT_EQ(SwapBytes(limits, 0, 0, line + (8ull << 20), 0), 0u);
}

TEST(Placement, EveryPoolHasAName) {
  for (u32 i = 0; i < static_cast<u32>(Pool::kCount); i++)
    EXPECT_STRNE(PoolName(static_cast<Pool>(i)), "?");
}

TEST(Placement, DiscretePoolsStartSmaller) {
  for (auto pool : {Pool::kTextures, Pool::kComputeScratch})
    EXPECT_LT(DefaultPoolBytes(HostMemoryModel::kDiscrete, pool),
              DefaultPoolBytes(HostMemoryModel::kUnified, pool));
}

u64 g_trim_asked = 0;
u32 g_trim_calls = 0;
TrimRequest g_trim_last;
bool g_trim_releases = true;
u64 FakeTrim(const TrimRequest& request) {
  g_trim_last = request;
  g_trim_asked += request.bytes;
  g_trim_calls++;
  return g_trim_releases ? request.bytes : 0;
}
const VramTrimmer g_fake_trimmer(Pool::kOther, 0, FakeTrim);

TEST(Placement, TrimsTowardTheBudgetOncePerRelease) {
  options::Init();
  Renderer& renderer = DefaultRenderer();
  if (!Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  rhi::Device& device = Device();
  if (!device.caps().memory_accounting)
    GTEST_SKIP() << "the backend does not count memory";
  const rhi::MemoryLimits saved = device.memory_limits();
  rhi::BufferDesc desc;
  desc.size = 64ull << 20;
  desc.usage = rhi::kBufferStorage;
  rhi::Buffer* held = CreateBuffer(Pool::kOther, desc);
  ASSERT_NE(held, nullptr);
  ASSERT_GE(device.VramHeld(), desc.size);
  rhi::MemoryLimits capped = saved;
  capped.vram_cap = device.VramHeld() / 2;
  device.SetMemoryLimits(capped);
  u64 used = 0, budget = 0;
  device.QueryMemoryBudget(&used, &budget);
  const u64 need = TrimBytes(capped, used, budget, device.VramHeld());
  ASSERT_GT(need, 0u);
  g_trim_asked = g_trim_calls = 0;
  TrimToBudget();
  EXPECT_EQ(g_trim_calls, 1u);
  EXPECT_LE(g_trim_asked, need);
  EXPECT_GT(g_trim_asked, 0u);
  // Past the cap: hard pressure releases what the last frames left idle.
  EXPECT_TRUE(g_trim_last.hard);
  EXPECT_EQ(g_trim_last.min_idle_frames, kHardIdleFrames);
  // The released bytes are pending until the frames using them retire, so
  // the next frame does not ask for them again.
  TrimToBudget();
  EXPECT_EQ(g_trim_calls, 1u);

  // Nothing left to release: after one empty trim the caches are left alone
  // for kTrimBackoffFrames frames.
  g_trim_releases = false;
  g_trim_calls = 0;
  for (u32 i = 0; i < 8 && !g_trim_calls; i++)
    TrimToBudget();
  ASSERT_EQ(g_trim_calls, 1u);
  for (u32 i = 0; i < kTrimBackoffFrames; i++)
    TrimToBudget();
  EXPECT_EQ(g_trim_calls, 1u);
  TrimToBudget();
  EXPECT_EQ(g_trim_calls, 2u);
  g_trim_releases = true;
  device.SetMemoryLimits(saved);
  device.Destroy(held);
}

TEST(Placement, SpilledResourcesMoveBackOnceVramFrees) {
  options::Init();
  Renderer& renderer = DefaultRenderer();
  if (!Init(renderer))
    GTEST_SKIP() << "A graphics device is required";
  rhi::Device& device = Device();
  if (!device.caps().memory_accounting || !SplitsMemory())
    GTEST_SKIP() << "needs split memory, real or emulated";
  const rhi::MemoryLimits saved = device.memory_limits();
  rhi::MemoryLimits capped = saved;
  capped.vram_cap = device.VramHeld() + 1;
  device.SetMemoryLimits(capped);
  rhi::BufferDesc desc;
  desc.size = 1ull << 20;
  desc.usage = rhi::kBufferStorage;
  rhi::Buffer* spilled = CreateBuffer(Pool::kOther, desc);
  ASSERT_NE(spilled, nullptr);
  EXPECT_FALSE(spilled->in_vram());
  // The spill is hard pressure, and nothing moves back while VRAM is short.
  TrimToBudget();
  EXPECT_FALSE(TakePromotion(1));
  device.SetMemoryLimits(saved);
  // With room again, promotion resumes once the spill has settled.
  u32 frames = 0;
  for (; frames < 2 * kTrimBackoffFrames; frames++) {
    TrimToBudget();
    if (TakePromotion(desc.size))
      break;
  }
  EXPECT_GE(frames, kTrimBackoffFrames - 1);
  EXPECT_LT(frames, 2 * kTrimBackoffFrames);
  // At most kPromoteBytesPerFrame a frame.
  EXPECT_TRUE(TakePromotion(kPromoteBytesPerFrame - desc.size));
  EXPECT_FALSE(TakePromotion(1));
  rhi::Buffer* rebuilt = CreateBuffer(Pool::kOther, desc);
  ASSERT_NE(rebuilt, nullptr);
  EXPECT_TRUE(rebuilt->in_vram());
  device.Destroy(rebuilt);
  device.Destroy(spilled);
}

}  // namespace
}  // namespace gpu::render
