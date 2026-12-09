#include "gpu/render/memory/placement.h"

#include <gtest/gtest.h>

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
  EXPECT_EQ(PlaceFor(kModel, Traffic::kGpuWorkingSet),
            rhi::MemoryKind::kReadback);
  EXPECT_EQ(PlaceFor(kModel, Traffic::kGpuAtomics), rhi::MemoryKind::kReadback);
}

TEST(Placement, DiscreteKeepsGpuDataInVram) {
  for (auto model :
       {HostMemoryModel::kDiscrete, HostMemoryModel::kDiscreteRebar}) {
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
  const rhi::MemoryLimits capped = MemoryLimitsFor(caps, 6144, 0);
  EXPECT_EQ(capped.vram_cap, 6144ull << 20);
  EXPECT_EQ(capped.vram_headroom, 0u);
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

}  // namespace
}  // namespace gpu::render
