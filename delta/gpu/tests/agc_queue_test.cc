#include <atomic>
#include <cstring>

#include <gtest/gtest.h>

#include "base/containers/array.h"
#include "base/containers/vector.h"
#include "base/option.h"
#include "base/threading/thread.h"
#include "gpu/ps4/pm4.h"
#include "gpu/ps5/cmd_processor.h"
#include "gpu/ps5/compute_dispatch.h"
#include "gpu/ps5/draw_state.h"
#include "gpu/write_tracker.h"
#include "guest/session.h"

namespace {
base::Vector<u32> g_dispatch_values;
base::Vector<u64> g_dispatch_arguments;
bool g_gpu_dispatch_args = false;
base::Vector<base::Array<u32, 3>> g_dispatch_groups;
base::Vector<u32> g_draw_instances;
base::Vector<u64> g_draw_arguments;
bool g_gpu_draw_args = false;
bool g_gpu_mesh_args = false;
base::Vector<u32> g_draw_index_types;
base::Array<u8, 65536> g_gds{};
u64 g_pending_address = 0;
base::Array<u32, 3> g_pending_groups{};
bool g_flush_succeeds = true;
bool g_accept_draw = false;
u64 g_presented = 0;
u64 g_eop_context = 0;
u64* g_eop_label = nullptr;
constexpr u64 kDrawTarget = 0x500000000;
using Words = base::Vector<u32>;

void Packet(Words& words, u32 op, std::initializer_list<u32> body) {
  words.push_back(0xc0000000u | ((body.size() - 1) << 16) | (op << 8));
  words.insert(words.end(), body);
}
u32 Lo(const void* p) {
  return static_cast<u32>(reinterpret_cast<u64>(p));
}
u32 Hi(const void* p) {
  return static_cast<u32>(reinterpret_cast<u64>(p) >> 32);
}
void Wait(Words& w, const u32* label, u32 reference = 1, u32 mask = ~0u) {
  Packet(w, 0x3c, {0x13, Lo(label), Hi(label), reference, mask, 0x19});
}
void Add(Words& w, u32* label) {
  Packet(w, 0x1e, {79, Lo(label), Hi(label), 1, 0, 0, 0, 0});
}
Words Indirect(const Words& words) {
  Words out;
  Packet(out, 0x3f,
         {Lo(words.data()), Hi(words.data()), static_cast<u32>(words.size())});
  return out;
}
u32 Submit(const Words& words, u32 queue) {
  return gpu::ps5::SubmitDcbRing(words.data(), words.size() * 4, queue);
}

class AgcGraphics : public testing::Test {
 protected:
  void SetUp() override { guest::BeginSession(); }
  void TearDown() override {
    guest::RequestStop();
    guest::JoinThreads();
    guest::ResetSessionResources();
    guest::BeginSession();
  }
};

TEST_F(AgcGraphics, EopFlipPresentsBeforeReleasingBufferForLaterPackets) {
  u64 label = 0;
  g_presented = 0;
  g_eop_context = 91;
  g_eop_label = &label;
  g_accept_draw = true;
  Words words;
  Packet(words, 0x2d, {3, 0});
  Packet(words, 0x49,
         {0, (2u << 29) | (2u << 24), Lo(&label), Hi(&label), 1, 0, 91});
  Packet(words, 0x93, {0x13, Lo(&label), Hi(&label), 0, 0, ~0u, ~0u, 0x40});
  EXPECT_EQ(Submit(words, 202), words.size());
  EXPECT_EQ(g_presented, kDrawTarget);
  EXPECT_EQ(label, 0u);
  EXPECT_EQ(g_eop_context, 0u);
  g_eop_label = nullptr;
  g_eop_context = 0;
  g_accept_draw = false;
}

TEST_F(AgcGraphics, FenceValueMatchingAFlipContextDoesNotFlip) {
  u64 label = 1, fence = 0;
  g_presented = 0;
  g_eop_context = 5;
  g_eop_label = &label;
  Words words;
  Packet(words, 0x49,
         {0, (2u << 29) | (2u << 24), Lo(&fence), Hi(&fence), 5, 0, 0});
  EXPECT_EQ(Submit(words, 203), words.size());
  EXPECT_EQ(g_presented, 0u);
  EXPECT_EQ(g_eop_context, 5u);
  EXPECT_EQ(label, 1u);
  g_eop_label = nullptr;
  g_eop_context = 0;
}

TEST_F(AgcGraphics, WaitsForComputeBeforeLaterSubmitsAndFlip) {
  u32 ready = 0, count = 0;
  Words first, second, check;
  g_dispatch_values.clear();
  Add(first, &count);
  Packet(first, 0x76, {gpu::ps5::mmCOMPUTE_USER_DATA_0 - gpu::kShRegBase, 11});
  Wait(first, &ready);
  Packet(first, 0x15, {1, 1, 1, 1});
  Add(first, &count);
  Add(second, &count);
  Packet(second, 0x76, {gpu::ps5::mmCOMPUTE_USER_DATA_0 - gpu::kShRegBase, 33});
  Packet(second, 0x15, {1, 1, 1, 1});
  Wait(check, &count);
  gpu::ps5::SubmitDcb(first.data(), first.size() * 4);
  gpu::ps5::SubmitDcb(second.data(), second.size() * 4);
  first.assign(first.size(), 0);
  bool entered = false;
  for (int i = 0; i < 200 && !entered; ++i) {
    entered = Submit(check, 201) == check.size();
    if (!entered)
      base::SleepForMilliseconds(1);
  }
  if (!entered) {
    guest::RequestStop();
    guest::JoinThreads();
  }
  ASSERT_TRUE(entered);
  std::atomic<bool> flipped{false};
  const bool spawned = guest::SpawnThread("agc-test-flip", [&] {
    gpu::ps5::EndFrame(0);
    flipped.store(true);
  });
  if (!spawned) {
    guest::RequestStop();
    guest::JoinThreads();
  }
  ASSERT_TRUE(spawned);
  base::SleepForMilliseconds(300);
  EXPECT_FALSE(flipped.load());
  EXPECT_EQ(Submit(check, 201), check.size());
  Words producer;
  Packet(producer, 0x76,
         {gpu::ps5::mmCOMPUTE_USER_DATA_0 - gpu::kShRegBase, 22});
  Packet(producer, 0x15, {1, 1, 1, 1});
  Packet(producer, 0x37, {0x500, Lo(&ready), Hi(&ready), 1});
  Packet(producer, 0x37, {0x500, Lo(&ready), Hi(&ready), 0});
  EXPECT_EQ(Submit(producer, 202), producer.size());
  for (int i = 0; i < 2000 && !flipped.load(); ++i)
    base::SleepForMilliseconds(1);
  const bool completed = flipped.load();
  guest::RequestStop();
  guest::JoinThreads();
  EXPECT_TRUE(completed);
  EXPECT_EQ(count, 3u);
  EXPECT_EQ(g_dispatch_values, (base::Vector<u32>{22, 11, 33}));
}

TEST_F(AgcGraphics, StopCancelsAnUnsatisfiedGraphicsWait) {
  u32 ready = 0, count = 0;
  Words words;
  Wait(words, &ready);
  Add(words, &count);
  gpu::ps5::SubmitDcb(words.data(), words.size() * 4);
  base::SleepForMilliseconds(10);
  guest::RequestStop();
  guest::JoinThreads();
  EXPECT_EQ(count, 0u);
}

TEST(AgcQueue, NestedWaitsResumeEachQueueWithoutReplayingWrites) {
  u32 ready_a = 0, ready_b = 0, count_a = 0, count_b = 0;
  Words a, b;
  Add(a, &count_a);
  Wait(a, &ready_a);
  Add(a, &count_a);
  Add(b, &count_b);
  Wait(b, &ready_b);
  Add(b, &count_b);
  const Words inner_a = Indirect(a), inner_b = Indirect(b);
  const Words ring_a = Indirect(inner_a), ring_b = Indirect(inner_b);
  EXPECT_EQ(Submit(ring_a, 101), 0u);
  EXPECT_EQ(Submit(ring_b, 102), 0u);
  EXPECT_EQ(count_a, 1u);
  EXPECT_EQ(count_b, 1u);
  ready_a = 1;
  EXPECT_EQ(Submit(ring_a, 101), ring_a.size());
  EXPECT_EQ(count_a, 2u);
  EXPECT_EQ(Submit(ring_b, 102), 0u);
  EXPECT_EQ(count_b, 1u);
  ready_b = 1;
  EXPECT_EQ(Submit(ring_b, 102), ring_b.size());
  EXPECT_EQ(count_b, 2u);
}

TEST(AgcQueue, RegistersSurviveAnotherQueueRunningWhileSuspended) {
  u32 ready = 0;
  Words a, b;
  Packet(a, 0x76, {gpu::ps5::mmCOMPUTE_USER_DATA_0 - gpu::kShRegBase, 11});
  Wait(a, &ready);
  Packet(a, 0x15, {1, 1, 1, 1});
  Packet(b, 0x76, {gpu::ps5::mmCOMPUTE_USER_DATA_0 - gpu::kShRegBase, 22});
  Packet(b, 0x15, {1, 1, 1, 1});
  const Words ring = Indirect(a);
  g_dispatch_values.clear();
  EXPECT_EQ(Submit(ring, 103), 0u);
  EXPECT_EQ(Submit(b, 104), b.size());
  ready = 1;
  EXPECT_EQ(Submit(ring, 103), ring.size());
  EXPECT_EQ(g_dispatch_values, (base::Vector<u32>{22, 11}));
}

TEST(AgcQueue, ElapsedTimeDoesNotCompleteAWait) {
  u32 ready = 0, count = 0;
  Words w;
  Wait(w, &ready);
  Add(w, &count);
  EXPECT_EQ(Submit(w, 105), 0u);
  base::SleepForMilliseconds(300);
  EXPECT_EQ(Submit(w, 105), 0u);
  EXPECT_EQ(count, 0u);
  ready = 1;
  EXPECT_EQ(Submit(w, 105), w.size());
  EXPECT_EQ(count, 1u);
}

TEST(AgcQueue, MaskAppliesToMemoryAndNotReference) {
  u32 ready = 1;
  Words w;
  Wait(w, &ready, 0x101, 0xff);
  EXPECT_EQ(Submit(w, 106), 0u);
}

TEST(AgcQueue, IndirectDispatchReadsCompletedGpuArguments) {
  base::Array<u32, 3> args{};
  g_pending_address = reinterpret_cast<u64>(args.data());
  g_pending_groups = {3, 2, 1};
  g_dispatch_groups.clear();
  Words w;
  Packet(w, 0x16, {Lo(args.data()), Hi(args.data()), 1});
  EXPECT_EQ(Submit(w, 107), w.size());
  ASSERT_EQ(g_dispatch_groups.size(), 1u);
  EXPECT_EQ(g_dispatch_groups[0], g_pending_groups);
  EXPECT_EQ(g_pending_address, 0u);
}

TEST(AgcQueue, IndirectOffsetDispatchReadsCompletedGpuArguments) {
  base::Array<u32, 4> args{};
  g_pending_address = reinterpret_cast<u64>(&args[1]);
  g_pending_groups = {4, 5, 6};
  g_dispatch_groups.clear();
  Words w;
  Packet(w, 0x11, {1, Lo(args.data()), Hi(args.data())});
  w[0] |= 2;
  Packet(w, 0x16, {4, 1});
  EXPECT_EQ(Submit(w, 108), w.size());
  ASSERT_EQ(g_dispatch_groups.size(), 1u);
  EXPECT_EQ(g_dispatch_groups[0], g_pending_groups);
  EXPECT_EQ(g_pending_address, 0u);
}

TEST(AgcQueue,
     IndirectDispatchDoesNotReadCpuDimensionsWhenGpuConsumptionIsAvailable) {
  base::Array<u32, 3> args{0, 0, 0};
  g_dispatch_groups.clear();
  g_dispatch_arguments.clear();
  g_gpu_dispatch_args = true;
  g_flush_succeeds = false;
  Words w;
  Packet(w, 0x16, {Lo(args.data()), Hi(args.data()), 5});
  EXPECT_EQ(Submit(w, 112), w.size());
  g_gpu_dispatch_args = false;
  g_flush_succeeds = true;
  EXPECT_EQ(g_dispatch_groups, (base::Vector<base::Array<u32, 3>>{{1, 1, 1}}));
  EXPECT_EQ(g_dispatch_arguments,
            (base::Vector<u64>{reinterpret_cast<u64>(args.data())}));
}

TEST(AgcQueue, SettledIndirectDispatchChecksCompletedCounts) {
  base::OptionBase* settle = nullptr;
  base::OptionBase::VisitAll([&](const base::OptionBase* option) {
    if (std::strcmp(option->name(), "DELTA_GPU_SETTLE_INDIRECT") == 0)
      settle = const_cast<base::OptionBase*>(option);
  });
  ASSERT_NE(settle, nullptr);
  ASSERT_TRUE(settle->SetFromString("1"));
  g_gpu_dispatch_args = true;
  g_dispatch_groups.clear();
  base::Array<u32, 3> args{};
  Words w;
  Packet(w, 0x16, {Lo(args.data()), Hi(args.data()), 5});
  for (const auto& groups : {base::Array<u32, 3>{3, 2, 1},
                             base::Array<u32, 3>{0, 0, 1}}) {
    g_pending_address = reinterpret_cast<u64>(args.data());
    g_pending_groups = groups;
    EXPECT_EQ(Submit(w, 113), w.size());
    EXPECT_EQ(g_pending_address, 0u);
  }
  g_gpu_dispatch_args = false;
  settle->Reset();
  EXPECT_EQ(g_dispatch_groups, (base::Vector<base::Array<u32, 3>>{{3, 2, 1}}));
}

TEST(AgcQueue, FailedArgumentWritebackDoesNotDispatchStaleDimensions) {
  base::Array<u32, 3> args{1, 1, 1};
  g_dispatch_groups.clear();
  g_flush_succeeds = false;
  Words w;
  Packet(w, 0x16, {Lo(args.data()), Hi(args.data()), 1});
  EXPECT_EQ(Submit(w, 109), w.size());
  g_flush_succeeds = true;
  EXPECT_TRUE(g_dispatch_groups.empty());
}

TEST(AgcQueue, PresentsTheRequestedBufferRatherThanTheLastDrawTarget) {
  g_accept_draw = true;
  g_presented = 0;
  Words w;
  Packet(w, 0x2d, {3, 0});
  EXPECT_EQ(Submit(w, 110), w.size());
  g_accept_draw = false;
  constexpr u64 kRequested = 0x510000000;
  gpu::ps5::EndFrame(kRequested);
  EXPECT_EQ(g_presented, kRequested);
}

TEST(AgcQueue, ZeroInstanceIndirectDrawDoesNotReusePreviousInstanceCount) {
  base::Array<u32, 4> args{3, 0, 0, 0};
  g_draw_instances.clear();
  Words w;
  Packet(w, 0x11, {1, Lo(args.data()), Hi(args.data())});
  Packet(w, 0x2f, {7});
  Packet(w, 0x24, {0, 0, 0, 0});
  EXPECT_EQ(Submit(w, 111), w.size());
  EXPECT_TRUE(g_draw_instances.empty());
  args[1] = 2;
  EXPECT_EQ(Submit(w, 111), w.size());
  EXPECT_EQ(g_draw_instances, (base::Vector<u32>{2}));
}

TEST(AgcQueue, SettledIndirectDrawArgumentsRemainGpuInputs) {
  base::Array<u32, 5> args{0, 0, 7, 0, 9};
  base::Array<u32, 8> indices{};
  for (bool indexed : {false, true}) {
    g_draw_arguments.clear();
    g_draw_instances.clear();
    g_gpu_draw_args = true;
    g_flush_succeeds = false;
    Words w;
    Packet(w, 0x11, {1, Lo(args.data()), Hi(args.data())});
    Packet(w, 0x26, {Lo(indices.data()), Hi(indices.data())});
    Packet(w, 0x13, {8});
    Packet(w, 0x2f, {7});
    Packet(w, indexed ? 0x25 : 0x24, {0, 0, 0, 0});
    Packet(w, 0x2d, {3, 0});
    EXPECT_EQ(Submit(w, 121 + indexed), w.size());
    g_gpu_draw_args = false;
    g_flush_succeeds = true;
    EXPECT_EQ(g_draw_arguments,
              (base::Vector<u64>{reinterpret_cast<u64>(args.data()), 0}));
    EXPECT_EQ(g_draw_instances, (base::Vector<u32>{7, 7}));
  }
}

TEST(AgcQueue, NggPointDrawsKeepArgumentsOnTheGpu) {
  base::Array<u32, 4> args{0, 0, 5, 7};
  g_draw_arguments.clear();
  g_gpu_mesh_args = true;
  g_flush_succeeds = false;
  Words w;
  Packet(w, 0x69,
         {gpu::ps5::mmVGT_SHADER_STAGES_EN - gpu::kContextRegBase, 1u << 7});
  Packet(w, 0x79, {gpu::ps5::mmVGT_PRIMITIVE_TYPE - gpu::kUConfigRegBase, 1});
  Packet(w, 0x11, {1, Lo(args.data()), Hi(args.data())});
  Packet(w, 0x24, {0, 0, 0, 0});
  Packet(w, 0x2d, {3, 0});
  EXPECT_EQ(Submit(w, 123), w.size());
  g_gpu_mesh_args = false;
  g_flush_succeeds = true;
  EXPECT_EQ(g_draw_arguments,
            (base::Vector<u64>{reinterpret_cast<u64>(args.data()), 0}));
}

TEST(AgcQueue, IndexTypePacketsAndRegisterWritesShareState) {
  g_draw_index_types.clear();
  Words w;
  Packet(w, 0x2a, {0});
  Packet(w, 0x2d, {3, 0});
  Packet(
      w, 0x7a,
      {0x20000000u | (gpu::ps5::mmVGT_INDEX_TYPE - gpu::kUConfigRegBase), 1});
  Packet(w, 0x2d, {3, 0});
  Packet(w, 0x2a, {2});
  Packet(w, 0x2d, {3, 0});
  EXPECT_EQ(Submit(w, 112), w.size());
  EXPECT_EQ(g_draw_index_types, (base::Vector<u32>{0, 1, 2}));
}

TEST(AgcQueue, DmaDataCopiesAndClearsGdsCounters) {
  base::Array<u32, 2> input{17, 29}, output{};
  Words w;
  Packet(w, 0x50, {1u << 20, Lo(input.data()), Hi(input.data()), 0xc70, 0, 8});
  Packet(w, 0x50,
         {1u << 29, 0xc70, 0, Lo(output.data()), Hi(output.data()), 8});
  EXPECT_EQ(Submit(w, 113), w.size());
  EXPECT_EQ(output, input);
  w.clear();
  Packet(w, 0x50, {0x46106000, 0, 0, 0xc70, 0, 4});
  Packet(w, 0x50,
         {0x24306000, 0xc70, 0, Lo(output.data()), Hi(output.data()), 8});
  EXPECT_EQ(Submit(w, 113), w.size());
  EXPECT_EQ(output, (base::Array<u32, 2>{0, 29}));
}
}  // namespace

namespace gpu::ps5 {
void InstallWriteTrackerPolicy() {}
bool BuildDrawInfo(const Regs&,
                   const DrawPacket& packet,
                   render::DrawInfo& draw) {
  g_draw_arguments.push_back(packet.indirect_args);
  g_draw_instances.push_back(packet.num_instances);
  g_draw_index_types.push_back(packet.index_type);
  draw.rt_base = kDrawTarget;
  return g_accept_draw;
}
void PrefetchComputeDispatch(const Regs&, u32) {}
void DispatchCompute(render::Renderer&,
                     const Regs& regs,
                     const u32* body,
                     u32,
                     u64 arguments) {
  g_dispatch_arguments.push_back(arguments);
  g_dispatch_values.push_back(regs[mmCOMPUTE_USER_DATA_0]);
  g_dispatch_groups.push_back({body[0], body[1], body[2]});
}
}  // namespace gpu::ps5

namespace gpu::rdna {
u64 MeshProbeShader() {
  return 0;
}
}  // namespace gpu::rdna

namespace gpu::render::trace {
void InitMeshProbe() {}
}  // namespace gpu::render::trace

namespace gpu::render {
struct BackendState {};
u32 g_submit_queue = 0;
u32 g_dcb_n = 0;
Renderer& DefaultRenderer() {
  static Renderer renderer;
  return renderer;
}
bool Init(Renderer& renderer) {
  static BackendState state;
  renderer.state = &state;
  return true;
}
void DeferLabelsToGpu() {}
void RecordComputeInFrame() {}
void SyncGuestDirect() {}
bool CanDispatchIndirect(u64) {
  return g_gpu_dispatch_args;
}
bool GpuIndirectArgs(u64, u64) {
  return false;
}
u64 GuestWritePublishBatch() {
  return 0;
}
bool SpeculateGuestRead(u64, u64) {
  return false;
}
bool GpuIdle() {
  return true;
}
bool FlushCsWritesForGpu(Renderer&, u64, u64, const char*) {
  return true;
}
bool WaitBatch(u64) {
  return true;
}
void SubmitForPublishedLabels() {}
void ReportBatchState() {}
void BeginFrame(Renderer&) {}
void EndFrame(Renderer&, u64 base) {
  g_presented = base;
}
void Draw(Renderer&, const DrawInfo&) {}
bool FlushCsWrites(Renderer&, const char*) {
  return true;
}
bool FlushCsWritesForReaders(Renderer&, const char*) {
  return true;
}
bool ReadGds(Renderer&, u32 offset, void* data, u32 bytes) {
  std::memcpy(data, g_gds.data() + offset, bytes);
  return true;
}
bool CopyGdsToGuest(u32 offset, u64 address, u32 bytes) {
  std::memcpy(reinterpret_cast<void*>(address), g_gds.data() + offset, bytes);
  return true;
}
bool CopyGuestToGds(Renderer&, u64, u32, u32) {
  return false;
}
bool WriteGds(Renderer&, u32 offset, const void* data, u32 bytes) {
  std::memcpy(g_gds.data() + offset, data, bytes);
  return true;
}
bool FillGds(Renderer&, u32 offset, u32 bytes, u32 value) {
  for (u32 i = 0; i < bytes; i++)
    g_gds[offset + i] = static_cast<u8>(value >> ((i & 3u) * 8));
  return true;
}
bool FlushCsWritesRange(Renderer&, u64 base, u64 bytes, const char*) {
  if (!g_flush_succeeds)
    return false;
  if (g_pending_address == base && bytes == sizeof(g_pending_groups)) {
    std::memcpy(reinterpret_cast<void*>(base), g_pending_groups.data(), bytes);
    g_pending_address = 0;
  }
  return true;
}
void NoteMemoryFill(Renderer&, u64, u64, u32) {}
bool GuestBytesSettled(u64, u64) {
  return true;
}
bool CanDrawIndirect(u32, bool) {
  return g_gpu_draw_args;
}
bool CanDrawMeshIndirect() {
  return g_gpu_mesh_args;
}
bool BeginGuestPredicate(u64) {
  return false;
}
void EndGuestPredicate() {}
bool ApplyMemoryCopy(Renderer&, u64 dst, u64 src, u64 bytes) {
  std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src),
              bytes);
  return true;
}
void ApplyMemoryFill(Renderer&, u64 base, u64 bytes, u32 value) {
  u32* words = reinterpret_cast<u32*>(base);
  for (u64 i = 0; i < bytes / 4; i++)
    words[i] = value;
}
}  // namespace gpu::render

namespace gpu {
WriteTracker& GuestWriteTracker() {
  static WriteTracker tracker;
  return tracker;
}
bool WriteTracker::Enable() {
  return false;
}
}  // namespace gpu

namespace gpu::gcn {
void (*g_flush_guest_range)(u64, u64) = nullptr;
const char* g_replay_reader = "srt";
}  // namespace gpu::gcn

// NOLINTBEGIN(readability-identifier-naming): C-linkage bridge
extern "C" bool prosperity_ps5_is_display_buffer(u64 base) {
  return base == kDrawTarget;
}
// NOLINTEND(readability-identifier-naming)
// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" void prosperity_gpu_end_of_pipe() {}
// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" void prosperity_gpu_end_of_pipe_ctx(u64) {}
extern "C" bool prosperity_ps5_begin_eop_flip(u64 context, u64* scanout) {
  if (!g_eop_label || context != g_eop_context)
    return false;
  *scanout = kDrawTarget;
  return true;
}
extern "C" void prosperity_ps5_complete_eop_flip(u64 context) {
  ASSERT_EQ(context, g_eop_context);
  EXPECT_EQ(g_presented, kDrawTarget);
  ASSERT_NE(g_eop_label, nullptr);
  EXPECT_EQ(*g_eop_label, 1u);
  *g_eop_label = 0;
  g_eop_context = 0;
}
