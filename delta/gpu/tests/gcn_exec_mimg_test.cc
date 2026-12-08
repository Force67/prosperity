// GPU execution tests for the GCN image (MIMG) instructions: each runs one
// instruction in a 64-lane compute shader over per-lane addresses, against a
// CPU reference of the GFX7 semantics.
//
// Every shader is the same frame: v1 = lane * 32; v[2:9] = 8 input dwords of
// the lane from the I/O buffer (V# s[0:3]); v[10:14] = 0, or for data-taking
// ops v[10:13] = v[6:9] (input dwords 4..7); the MIMG under test
// with vaddr v2, vdata v10, T# s[4:11], S# s[12:15]; then v[10:14] back to the
// I/O buffer at 2048 + lane * 32.

#include <gtest/gtest.h>
#include <signal.h>

#include <cmath>
#include <cstring>

#include "base/containers/vector.h"
#include "base/memory/bit_cast.h"
#include "gpu/gcn/gcn_decode.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/ps4/compute_dispatch.h"
#include "gpu/ps4/liverpool.h"
#include "gpu/render/compute/compute.h"
#include "gpu/render/compute/internal.h"
#include "gpu/render/device.h"
#include "gpu/render/draw/draw_recomp.h"
#include "gpu/render/frame.h"
#include "gpu/render/renderer.h"
#include "gpu/write_tracker.h"
#include "host_memory/host_memory.h"
#include "options/options.h"

// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" void prosperity_gpu_end_of_pipe() {}
// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" bool prosperity_ps5_is_display_buffer(u64) {
  return false;
}

namespace {

constexpr u32 kLanes = 64;
constexpr u32 kSlotBytes = 65536;
constexpr u32 kSlots = 128;
constexpr u32 kImageOffset = 8192;

// MIMG words for `op` with vaddr v2, vdata v10, T# s[4:11], S# s[12:15].
struct Mimg {
  u32 op;
  u32 dmask = 0xf;
  bool glc = false, da = false, tfe = false, unorm = false;
};

u32 F(float f) {
  return base::BitCast<u32>(f);
}
float AsF(u32 u) {
  return base::BitCast<float>(u);
}

struct Image {
  u32 dfmt = 4, nfmt = 7;  // R32 float
  u32 width = 8, height = 8, levels = 1, type = 9, layers = 1;
  u32 dst_sel = 0xfac;
  base::Vector<u32> words;
};

struct Sampler {
  u32 clamp = 2;  // clamp to the last texel
  u32 compare = 0;
  u32 xy_filter = 0, mip_filter = 1;  // point, nearest level
  u32 min_lod = 0, max_lod = 15 << 8;
  i32 bias = 0;  // 1/256ths
};

struct ImageRun {
  Mimg mimg;
  bool data_from_input = false;  // v[10:13] = input dwords 4..7
  Image image;
  Sampler sampler;
  u32 in[kLanes][8] = {};
  u32 out[kLanes][5] = {};
  base::Vector<u32> image_after;
};

class StagedComputeOnly {
 public:
  StagedComputeOnly() : was_(gpu::render::cs::kMirror) {
    gpu::render::cs::kMirror.set(false);
  }
  ~StagedComputeOnly() { gpu::render::cs::kMirror.set(was_); }

 private:
  bool was_;
};

u8* Memory() {
  static u8* memory = [] {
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
    return static_cast<u8*>(host_memory::AllocMem(
        reinterpret_cast<void*>(0x1350000000ull), kSlotBytes * kSlots,
        host_memory::PageProtection::kW,
        host_memory::AllocationType::kReservecommit));
  }();
  return memory;
}

u32 g_next_slot = 0;

// Texels of a linear-general (tiling 31) image: pitch = width, levels
// packed back to back, each level all its layers.
u32 LevelOffset(const Image& im, u32 level) {
  u32 offset = 0;
  for (u32 l = 0; l < level; l++)
    offset += std::max(im.width >> l, 1u) * std::max(im.height >> l, 1u) *
              im.layers;
  return offset;
}

bool Execute(ImageRun& r) {
  auto& renderer = gpu::render::DefaultRenderer();
  u8* memory = Memory();
  if (!memory || g_next_slot >= kSlots)
    return false;
  u8* slot = memory + kSlotBytes * g_next_slot++;
  auto* code = reinterpret_cast<u32*>(slot);
  auto* io = reinterpret_cast<u32*>(slot + 4096);
  u8* image = slot + kImageOffset;
  std::memcpy(image, r.image.words.data(), r.image.words.size() * 4);
  for (u32 lane = 0; lane < kLanes; lane++)
    std::memcpy(io + lane * 8, r.in[lane], 32);
  std::memset(io + 512, 0xcd, 2048);

  const Mimg& m = r.mimg;
  const u32 mimg0 = (0x3cu << 26) | (m.op << 18) | (m.dmask << 8) |
                    (m.unorm ? 1u << 12 : 0u) | (m.glc ? 1u << 13 : 0u) |
                    (m.da ? 1u << 14 : 0u) | (m.tfe ? 1u << 16 : 0u);
  const u32 mimg1 = 2u | (10u << 8) | (1u << 16) | (3u << 21);
  const u32 program[] = {
      0x34020085,              // v_lshlrev_b32 v1, 5, v0
      0xe0381000, 0x80000201,  // buffer_load_dwordx4 v[2:5], v1, s[0:3] offen
      0xe0381010, 0x80000601,  // ... v[6:9] offset:16
      0xbf8c0f70,              // s_waitcnt vmcnt(0)
      r.data_from_input ? 0x7e140306u : 0x7e140280u,  // v10 = v6 or 0
      r.data_from_input ? 0x7e160307u : 0x7e160280u,
      r.data_from_input ? 0x7e180308u : 0x7e180280u,
      r.data_from_input ? 0x7e1a0309u : 0x7e1a0280u,
      0x7e1c0280,  // v14 = 0
      mimg0,      mimg1,
      0xbf8c0f70,
      0xe0781800, 0x80000a01,  // buffer_store_dwordx4 v[10:13] offset:2048
      0xe0701810, 0x80000e01,  // buffer_store_dword v14 offset:2064
      0xbf810000,              // s_endpgm
  };
  std::memset(code, 0, 4096);
  std::memcpy(code, program, sizeof(program));

  const u64 io_base = reinterpret_cast<u64>(io);
  const u64 image_base = reinterpret_cast<u64>(image);
  const Image& im = r.image;
  const Sampler& s = r.sampler;
  u32 ud[16] = {};
  ud[0] = static_cast<u32>(io_base);
  ud[1] = static_cast<u32>(io_base >> 32);
  ud[2] = 4096;
  ud[3] = (4u << 15) | (4u << 12) | 0xfac;
  ud[4] = static_cast<u32>(image_base >> 8);
  ud[5] = static_cast<u32>((image_base >> 40) & 0x3f) | (im.dfmt << 20) |
          (im.nfmt << 26);
  ud[6] = (im.width - 1) | ((im.height - 1) << 14);
  ud[7] = im.dst_sel | ((im.levels - 1) << 16) | (31u << 20) |
          (im.type << 28);
  ud[8] = (im.layers - 1) | ((im.width - 1) << 13);
  ud[9] = (im.layers - 1) << 13;
  ud[12] = s.clamp | (s.clamp << 3) | (s.clamp << 6) | (s.compare << 12);
  ud[13] = s.min_lod | (s.max_lod << 12);
  ud[14] = (static_cast<u32>(s.bias) & 0x3fff) | (s.xy_filter << 20) |
           (s.xy_filter << 22) | (s.mip_filter << 26);

  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  const bool translated = gpu::gcn::RecompileCompute({.cs_code = code,
                                                      .num_thread_x = kLanes,
                                                      .num_thread_y = 1,
                                                      .num_thread_z = 1,
                                                      .user_sgpr = 16,
                                                      .tgid_enable = 0,
                                                      .lds_dwords = 0})
                              .ok;
  if (translated) {
    gpu::Regs regs;
    const u64 pc = reinterpret_cast<u64>(code);
    regs[gpu::mmCOMPUTE_PGM_LO] = static_cast<u32>(pc >> 8);
    regs[gpu::mmCOMPUTE_PGM_HI] = static_cast<u32>(pc >> 40);
    regs[gpu::mmCOMPUTE_NUM_THREAD_X] = kLanes;
    regs[gpu::mmCOMPUTE_NUM_THREAD_Y] = 1;
    regs[gpu::mmCOMPUTE_NUM_THREAD_Z] = 1;
    regs[gpu::mmCOMPUTE_PGM_RSRC2] = 16 << 1;
    for (u32 i = 0; i < 16; i++)
      regs[gpu::mmCOMPUTE_USER_DATA_0 + i] = ud[i];
    gpu::render::BeginFrame(renderer);
    const u32 groups[] = {1, 1, 1, 1};
    gpu::ps4::DispatchCompute(renderer, regs, groups, 4);
  }
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  if (!translated)
    return false;
  if (!gpu::render::FlushCsWrites(renderer) ||
      !gpu::render::SettleGuestWrites(0, ~0ull >> 1, "test"))
    return false;
  for (u32 lane = 0; lane < kLanes; lane++)
    std::memcpy(r.out[lane], io + 512 + lane * 8, 20);
  r.image_after.assign(reinterpret_cast<u32*>(image),
                       reinterpret_cast<u32*>(image) + im.words.size());
  return true;
}

bool DeviceReady() {
  options::Init();
  return gpu::render::Init(gpu::render::DefaultRenderer());
}

#define REQUIRE_DEVICE()                     \
  const StagedComputeOnly staged;            \
  if (!DeviceReady())                        \
    GTEST_SKIP() << "A Vulkan device is required"

// An 8x8 R32 float image with four levels; texel (x, y) of level l holds
// l * 100 + y * 10 + x.
Image MipImage() {
  Image im;
  im.levels = 4;
  for (u32 l = 0; l < 4; l++)
    for (u32 y = 0; y < (8u >> l); y++)
      for (u32 x = 0; x < (8u >> l); x++)
        im.words.push_back(F(l * 100.f + y * 10.f + x));
  return im;
}

float MipTexel(u32 level, i32 x, i32 y) {
  const i32 size = 8 >> level;
  x = std::clamp(x, 0, size - 1);
  y = std::clamp(y, 0, size - 1);
  return level * 100.f + y * 10.f + x;
}

// Point sample of MipImage at level `level`.
float MipPoint(u32 level, float u, float v, i32 ox = 0, i32 oy = 0) {
  const float size = static_cast<float>(8 >> level);
  return MipTexel(level, static_cast<i32>(std::floor(u * size)) + ox,
                  static_cast<i32>(std::floor(v * size)) + oy);
}

// A quad whose lanes step by `d` in u (lane 1) and v (lane 2) from (u, v):
// the hardware's coarse derivatives are then d / 1 texel of a level of
// size 8: LOD log2(8 d).
void QuadCoords(u32 lane, float u, float v, float d, float* lu, float* lv) {
  *lu = u + ((lane & 1) ? d : 0.f);
  *lv = v + ((lane & 2) ? d : 0.f);
}

TEST(GcnExecMimg, SampleExplicitLodPicksTheNearestLevel) {
  REQUIRE_DEVICE();
  ImageRun r;
  r.mimg.op = 0x24;  // image_sample_l
  r.image = MipImage();
  float lods[kLanes];
  for (u32 lane = 0; lane < kLanes; lane++) {
    const float u = ((lane % 8) + .5f) / 8, v = ((lane / 8) + .5f) / 8;
    lods[lane] = (lane % 7) * 0.5f - 0.75f;  // -0.75 .. 2.25, and past
    r.in[lane][0] = F(u);
    r.in[lane][1] = F(v);
    r.in[lane][2] = F(lods[lane]);
  }
  ASSERT_TRUE(Execute(r));
  for (u32 lane = 0; lane < kLanes; lane++) {
    const float u = ((lane % 8) + .5f) / 8, v = ((lane / 8) + .5f) / 8;
    const u32 level = static_cast<u32>(
        std::min(3.f, std::floor(std::max(lods[lane], 0.f) + .5f)));
    EXPECT_EQ(AsF(r.out[lane][0]), MipPoint(level, u, v)) << "lane " << lane;
  }
}

TEST(GcnExecMimg, SampleOffsetsAreSignedSixBitTexelSteps) {
  REQUIRE_DEVICE();
  for (const u32 op : {0x37u /* sample_lz_o */, 0x34u /* sample_l_o */}) {
    SCOPED_TRACE(op);
    ImageRun r;
    r.mimg.op = op;
    r.image = MipImage();
    for (u32 lane = 0; lane < kLanes; lane++) {
      const i32 ox = static_cast<i32>(lane % 9) - 4;
      const i32 oy = static_cast<i32>(lane % 5) - 2;
      // Junk in the unused bits must not leak into the offsets.
      r.in[lane][0] = (static_cast<u32>(ox) & 0x3f) |
                      ((static_cast<u32>(oy) & 0x3f) << 8) | 0xc0c0c0c0u;
      r.in[lane][1] = F(((lane % 8) + .5f) / 8);
      r.in[lane][2] = F(((lane / 8) + .5f) / 8);
      r.in[lane][3] = F(1.f);  // the LOD of sample_l_o
    }
    ASSERT_TRUE(Execute(r));
    for (u32 lane = 0; lane < kLanes; lane++) {
      const i32 ox = static_cast<i32>(lane % 9) - 4;
      const i32 oy = static_cast<i32>(lane % 5) - 2;
      const float u = ((lane % 8) + .5f) / 8, v = ((lane / 8) + .5f) / 8;
      EXPECT_EQ(AsF(r.out[lane][0]),
                MipPoint(op == 0x37 ? 0 : 1, u, v, ox, oy))
          << "lane " << lane;
    }
  }
}

TEST(GcnExecMimg, ImplicitLodInComputeComesFromTheQuad) {
  REQUIRE_DEVICE();
  // image_sample, _b, _cl, _b_cl: the quad's derivatives give LOD q % 4.
  for (const u32 op : {0x20u, 0x25u, 0x21u, 0x26u}) {
    SCOPED_TRACE(op);
    const bool bias = op == 0x25 || op == 0x26;
    const bool clamp = op == 0x21 || op == 0x26;
    ImageRun r;
    r.mimg.op = op;
    r.image = MipImage();
    float expect_level[kLanes], lu[kLanes], lv[kLanes];
    for (u32 lane = 0; lane < kLanes; lane++) {
      const u32 quad = lane / 4;
      const float d = static_cast<float>(1u << (quad % 4)) / 8.f;
      QuadCoords(lane, 1.f / 16, ((quad / 4) % 4 + .5f) / 8, d, &lu[lane],
                 &lv[lane]);
      u32 n = 0;
      // Each lane biases by its own VGPR; the quad shares derivatives.
      const float b = bias ? (quad % 3 == 0 ? -1.f : 0.f) : 0.f;
      const float cl = clamp ? 2.f : 0.f;
      if (bias)
        r.in[lane][n++] = F(b);
      r.in[lane][n++] = F(lu[lane]);
      r.in[lane][n++] = F(lv[lane]);
      if (clamp)
        r.in[lane][n++] = F(cl);
      float lod = std::max(static_cast<float>(quad % 4) + b, cl);
      expect_level[lane] =
          std::min(3.f, std::floor(std::max(lod, 0.f) + .5f));
    }
    ASSERT_TRUE(Execute(r));
    for (u32 lane = 0; lane < kLanes; lane++)
      EXPECT_EQ(AsF(r.out[lane][0]),
                MipPoint(static_cast<u32>(expect_level[lane]), lu[lane],
                         lv[lane]))
          << "lane " << lane;
  }
}

TEST(GcnExecMimg, UserDerivativesSelectTheLevel) {
  REQUIRE_DEVICE();
  // image_sample_d, _cd, _d_cl, _d_o: dx/dh, dy/dh, dx/dv, dy/dv then x, y.
  for (const u32 op : {0x22u, 0x68u, 0x23u, 0x32u}) {
    SCOPED_TRACE(op);
    const bool clamp = op == 0x23, offset = op == 0x32;
    ImageRun r;
    r.mimg.op = op;
    r.image = MipImage();
    for (u32 lane = 0; lane < kLanes; lane++) {
      const float d = static_cast<float>(1u << (lane % 4)) / 8.f;
      u32 n = 0;
      if (offset)
        r.in[lane][n++] = 1u | (0x3fu << 8);  // +1, -1
      // The longer axis decides: one long derivative per lane.
      r.in[lane][n++] = F((lane & 4) ? d : 0.f);
      r.in[lane][n++] = F(0.f);
      r.in[lane][n++] = F(0.f);
      r.in[lane][n++] = F((lane & 4) ? 0.f : d);
      r.in[lane][n++] = F(((lane % 8) + .5f) / 8);
      r.in[lane][n++] = F(((lane / 8) + .5f) / 8);
      if (clamp)
        r.in[lane][n++] = F(1.f);
    }
    ASSERT_TRUE(Execute(r));
    for (u32 lane = 0; lane < kLanes; lane++) {
      u32 level = lane % 4;
      if (clamp)
        level = std::max(level, 1u);
      const float u = ((lane % 8) + .5f) / 8, v = ((lane / 8) + .5f) / 8;
      EXPECT_EQ(AsF(r.out[lane][0]),
                MipPoint(level, u, v, offset ? 1 : 0, offset ? -1 : 0))
          << "lane " << lane;
    }
  }
}

TEST(GcnExecMimg, SamplerBiasAndLodLimitsApply) {
  REQUIRE_DEVICE();
  ImageRun r;
  r.mimg.op = 0x24;  // image_sample_l
  r.image = MipImage();
  r.sampler.bias = 256;          // +1
  r.sampler.max_lod = 2u << 8;   // levels 0..2
  for (u32 lane = 0; lane < kLanes; lane++) {
    r.in[lane][0] = F(.5f);
    r.in[lane][1] = F(.5f);
    r.in[lane][2] = F(static_cast<float>(lane % 4));
  }
  ASSERT_TRUE(Execute(r));
  for (u32 lane = 0; lane < kLanes; lane++)
    EXPECT_EQ(AsF(r.out[lane][0]), MipPoint(std::min(lane % 4 + 1, 2u), .5f, .5f))
        << "lane " << lane;
}

TEST(GcnExecMimg, DepthCompareUsesTheSamplerFunction) {
  REQUIRE_DEVICE();
  // image_sample_c_lz, _c_l, _c_lz_o, _c_b: [offset] [bias] ref x y [lod]
  for (const u32 op : {0x2fu, 0x2cu, 0x3fu, 0x2du}) {
    SCOPED_TRACE(op);
    const bool offset = op == 0x3f, bias = op == 0x2d, lod = op == 0x2c;
    for (const u32 func : {1u /* less */, 6u /* gequal */}) {
      ImageRun r;
      r.mimg.op = op;
      r.mimg.dmask = 1;
      r.image = MipImage();
      r.sampler.compare = func;
      float u[kLanes], v[kLanes], ref[kLanes];
      for (u32 lane = 0; lane < kLanes; lane++) {
        u[lane] = ((lane % 8) + .5f) / 8;
        v[lane] = ((lane / 8) + .5f) / 8;
        ref[lane] = static_cast<float>((lane * 37) % 80);
        u32 n = 0;
        if (offset)
          r.in[lane][n++] = 1u;
        // The quad steps one texel in u to lane 1 and two to lane 2: LOD 1,
        // biased back to 0.
        if (bias)
          r.in[lane][n++] = F(-1.f);
        r.in[lane][n++] = F(ref[lane]);
        r.in[lane][n++] = F(u[lane]);
        r.in[lane][n++] = F(v[lane]);
        if (lod)
          r.in[lane][n++] = F(0.f);
      }
      ASSERT_TRUE(Execute(r));
      for (u32 lane = 0; lane < kLanes; lane++) {
        const float texel = MipPoint(0, u[lane], v[lane], offset ? 1 : 0, 0);
        const bool pass = func == 1 ? ref[lane] < texel : ref[lane] >= texel;
        EXPECT_EQ(AsF(r.out[lane][0]), pass ? 1.f : 0.f) << "lane " << lane;
      }
    }
  }
}

TEST(GcnExecMimg, GatherReturnsTheFootprintCounterClockwiseFromBottomLeft) {
  REQUIRE_DEVICE();
  // image_gather4_lz, _l, _o (implicit: the quad), _lz_o, _c_lz, _b
  struct Case {
    u32 op;
    bool offset, compare, bias, lod;
  };
  for (const Case c : {Case{0x47, false, false, false, false},
                       Case{0x44, false, false, false, true},
                       Case{0x50, true, false, false, false},
                       Case{0x57, true, false, false, false},
                       Case{0x4f, false, true, false, false},
                       Case{0x45, false, false, true, false}}) {
    SCOPED_TRACE(c.op);
    ImageRun r;
    r.mimg.op = c.op;
    r.mimg.dmask = 1;
    r.image = MipImage();
    r.sampler.compare = c.compare ? 4 : 0;  // greater
    float u[kLanes], v[kLanes];
    u32 level[kLanes];
    for (u32 lane = 0; lane < kLanes; lane++) {
      // Points between texels of every level, so no rounding decides; each
      // quad steps one level-0 texel per lane (LOD 0 for the implicit forms).
      QuadCoords(lane, ((lane / 4) % 4) / 4.f + 1.f / 64,
                 (lane / 16) / 4.f + 3.f / 64, 1.f / 8, &u[lane], &v[lane]);
      level[lane] = c.lod ? lane % 4 : 0;
      u32 n = 0;
      if (c.offset)
        r.in[lane][n++] = (static_cast<u32>(lane % 3) - 1u) & 0x3f;
      if (c.bias)
        r.in[lane][n++] = F(static_cast<float>(lane % 2));  // LOD 0 + b
      if (c.compare)
        r.in[lane][n++] = F(33.f);
      r.in[lane][n++] = F(u[lane]);
      r.in[lane][n++] = F(v[lane]);
      if (c.lod)
        r.in[lane][n++] = F(static_cast<float>(level[lane]));
      if (c.bias)
        level[lane] = lane % 2;
    }
    ASSERT_TRUE(Execute(r));
    for (u32 lane = 0; lane < kLanes; lane++) {
      const float size = static_cast<float>(8 >> level[lane]);
      i32 i0 = static_cast<i32>(std::floor(u[lane] * size - .5f));
      i32 j0 = static_cast<i32>(std::floor(v[lane] * size - .5f));
      if (c.offset)
        i0 += static_cast<i32>(lane % 3) - 1;
      const float want[4] = {MipTexel(level[lane], i0, j0 + 1),
                             MipTexel(level[lane], i0 + 1, j0 + 1),
                             MipTexel(level[lane], i0 + 1, j0),
                             MipTexel(level[lane], i0, j0)};
      for (u32 k = 0; k < 4; k++) {
        const float expected =
            c.compare ? (33.f > want[k] ? 1.f : 0.f) : want[k];
        EXPECT_EQ(AsF(r.out[lane][k]), expected)
            << "lane " << lane << " component " << k;
      }
    }
  }
}

TEST(GcnExecMimg, GetLodReportsClampedAndRawLod) {
  REQUIRE_DEVICE();
  ImageRun r;
  r.mimg.op = 0x60;  // image_get_lod
  r.mimg.dmask = 3;
  r.image = MipImage();
  for (u32 lane = 0; lane < kLanes; lane++) {
    const u32 quad = lane / 4;
    const float d = std::ldexp(1.f, static_cast<i32>(quad % 6) - 1) / 8.f;
    float lu, lv;
    QuadCoords(lane, .25f, .25f, d, &lu, &lv);
    r.in[lane][0] = F(lu);
    r.in[lane][1] = F(lv);
  }
  ASSERT_TRUE(Execute(r));
  for (u32 lane = 0; lane < kLanes; lane++) {
    // The longer of the two footprint axes: d in u horizontally, d in v
    // vertically, each 8 d texels.
    const float raw = static_cast<float>(static_cast<i32>((lane / 4) % 6) - 1);
    EXPECT_FLOAT_EQ(AsF(r.out[lane][1]), raw) << "lane " << lane;
    EXPECT_FLOAT_EQ(AsF(r.out[lane][0]), std::clamp(raw, 0.f, 3.f))
        << "lane " << lane;
  }
}

TEST(GcnExecMimg, ResinfoAndTfeStatus) {
  REQUIRE_DEVICE();
  ImageRun r;
  r.mimg.op = 0x0e;  // image_get_resinfo
  r.mimg.tfe = true;
  r.image = MipImage();
  for (u32 lane = 0; lane < kLanes; lane++)
    r.in[lane][0] = lane % 5;
  ASSERT_TRUE(Execute(r));
  for (u32 lane = 0; lane < kLanes; lane++) {
    const u32 mip = std::min(lane % 5, 3u);
    EXPECT_EQ(r.out[lane][0], 8u >> mip);
    EXPECT_EQ(r.out[lane][1], 8u >> mip);
    EXPECT_EQ(r.out[lane][2], 1u);
    EXPECT_EQ(r.out[lane][3], 4u);
    EXPECT_EQ(r.out[lane][4], 0u) << "TFE status";
  }
}

// RGBA8 texels with every byte distinct and both signs.
Image Rgba8Image(u32 nfmt) {
  Image im;
  im.dfmt = 10;
  im.nfmt = nfmt;
  for (u32 i = 0; i < 64; i++)
    im.words.push_back((i * 0x01030507u + 0x80f17f01u) ^ (i << 24));
  return im;
}

TEST(GcnExecMimg, PackedLoadsReturnRawChannelBits) {
  REQUIRE_DEVICE();
  // image_load_pck, _pck_sgn, _mip_pck, _mip_pck_sgn on UNORM and SNORM
  // RGBA8, with a swizzled DST_SEL (B, R, 1, G) for the last.
  for (const u32 op : {0x02u, 0x03u, 0x04u, 0x05u}) {
    for (const u32 nfmt : {0u, 1u}) {
      SCOPED_TRACE(testing::Message() << "op " << op << " nfmt " << nfmt);
      const bool sign = op & 1, mip = op >= 4, swizzled = op == 5;
      ImageRun r;
      r.mimg.op = op;
      r.image = Rgba8Image(nfmt);
      if (swizzled)
        r.image.dst_sel = 6 | (4 << 3) | (1 << 6) | (5 << 9);
      for (u32 lane = 0; lane < kLanes; lane++) {
        r.in[lane][0] = lane % 8;
        r.in[lane][1] = lane / 8;
        if (mip)
          r.in[lane][2] = 0;
      }
      ASSERT_TRUE(Execute(r));
      for (u32 lane = 0; lane < kLanes; lane++) {
        const u32 texel = r.image.words[lane];
        const auto channel = [&](u32 c) {
          const u32 b = (texel >> (8 * c)) & 0xff;
          return sign ? static_cast<u32>(static_cast<i32>(static_cast<i8>(b)))
                      : b;
        };
        u32 want[4] = {channel(0), channel(1), channel(2), channel(3)};
        if (swizzled) {
          // Unconverted data selects ONE as the integer 1.
          const u32 w[4] = {channel(2), channel(0), 1u, channel(1)};
          std::memcpy(want, w, sizeof(w));
        }
        for (u32 c = 0; c < 4; c++)
          EXPECT_EQ(r.out[lane][c], want[c])
              << "lane " << lane << " channel " << c;
      }
    }
  }
}

TEST(GcnExecMimg, PackedStoresWriteRawChannelBits) {
  REQUIRE_DEVICE();
  // image_store_pck and _mip_pck with a partial dmask (R and B): the data
  // VGPRs' low bytes land unconverted, the other channels stay.
  for (const u32 op : {0x0au, 0x0bu}) {
    SCOPED_TRACE(op);
    ImageRun r;
    r.mimg.op = op;
    r.mimg.dmask = 0x5;
    r.data_from_input = true;
    r.image = Rgba8Image(1);
    const base::Vector<u32> before = r.image.words;
    for (u32 lane = 0; lane < kLanes; lane++) {
      r.in[lane][0] = lane % 8;
      r.in[lane][1] = lane / 8;
      r.in[lane][2] = 0;  // the mip of _mip_pck
      r.in[lane][4] = 0xabcd0000u | (lane * 3);  // R
      r.in[lane][5] = 0x00000100u | (255 - lane);  // B
    }
    ASSERT_TRUE(Execute(r));
    for (u32 lane = 0; lane < kLanes; lane++) {
      const u32 want = (before[lane] & 0xff00ff00u) | ((lane * 3) & 0xff) |
                       (((255 - lane) & 0xff) << 16);
      EXPECT_EQ(r.image_after[lane], want) << "lane " << lane;
    }
  }
}

// One 32-bit atomic per lane on its own texel of an R32 image: the CPU
// reference of the GFX7 operation.
u32 AtomicRef(u32 op, u32 old, u32 data, u32 cmp) {
  const auto f = AsF;
  const auto nan = [](float x) { return std::isnan(x); };
  switch (op) {
    case 0x0f: return data;
    case 0x10: return old == cmp ? data : old;
    case 0x11: return old + data;
    case 0x12: return old - data;
    case 0x14: return static_cast<i32>(data) < static_cast<i32>(old) ? data : old;
    case 0x15: return std::min(old, data);
    case 0x16: return static_cast<i32>(data) > static_cast<i32>(old) ? data : old;
    case 0x17: return std::max(old, data);
    case 0x18: return old & data;
    case 0x19: return old | data;
    case 0x1a: return old ^ data;
    case 0x1b: return old >= data ? 0 : old + 1;
    case 0x1c: return (old == 0 || old > data) ? data : old - 1;
    case 0x1d: return f(old) == f(cmp) ? data : old;
    case 0x1e:
    case 0x1f: {
      if (nan(f(data)))
        return old;
      if (nan(f(old)))
        return data;
      if (f(data) == f(old))  // only zeros differ: -0 is the smaller
        return op == 0x1e ? (old | data) : (old & data);
      return (op == 0x1e) == (f(data) < f(old)) ? data : old;
    }
  }
  return old;
}

TEST(GcnExecMimg, AtomicsMatchTheIsaPerLane) {
  REQUIRE_DEVICE();
  // Old values and operands covering wrap points, signs, zeros of both
  // signs, infinities and NaN.
  const u32 specials[] = {0u,          1u,          2u,          0x7fffffffu,
                          0x80000000u, 0xffffffffu, 0x3f800000u, 0xbf800000u,
                          0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u,
                          0x40490fdbu, 5u,          6u,          0xfffffffeu};
  for (u32 op = 0x0f; op <= 0x1f; op++) {
    if (op == 0x13)
      continue;
    SCOPED_TRACE(op);
    const bool swap2 = op == 0x10 || op == 0x1d;
    ImageRun r;
    r.mimg.op = op;
    r.mimg.dmask = swap2 ? 3 : 1;
    r.mimg.glc = true;
    r.data_from_input = true;
    r.image.dfmt = 4;
    r.image.nfmt = (op >= 0x1d) ? 7 : 4;
    u32 data[kLanes], cmp[kLanes];
    for (u32 lane = 0; lane < kLanes; lane++) {
      const u32 old = specials[lane % 16];
      r.image.words.push_back(old);
      data[lane] = specials[(lane / 16 + lane * 7) % 16];
      // Compare-swaps see a match on every other lane.
      cmp[lane] = (lane & 1) ? old : data[lane];
      if (op == 0x1d && (lane & 2))
        cmp[lane] = old ^ 0x80000000u;  // -0 matches +0
      r.in[lane][0] = lane % 8;
      r.in[lane][1] = lane / 8;
      r.in[lane][4] = data[lane];
      r.in[lane][5] = cmp[lane];
    }
    ASSERT_TRUE(Execute(r));
    for (u32 lane = 0; lane < kLanes; lane++) {
      const u32 old = specials[lane % 16];
      EXPECT_EQ(r.out[lane][0], old) << "returned, lane " << lane;
      EXPECT_EQ(r.image_after[lane], AtomicRef(op, old, data[lane], cmp[lane]))
          << "lane " << lane << " old " << std::hex << old << " data "
          << data[lane] << " cmp " << cmp[lane];
    }
  }
}

TEST(GcnExecMimg, ContendedAtomicsSerialize) {
  REQUIRE_DEVICE();
  // Every lane on texel 0: add sums, inc counts up to its wrap, and the
  // returned values are the distinct intermediate states.
  for (const u32 op : {0x11u, 0x1bu}) {
    SCOPED_TRACE(op);
    ImageRun r;
    r.mimg.op = op;
    r.mimg.dmask = 1;
    r.mimg.glc = true;
    r.data_from_input = true;
    r.image.dfmt = 4;
    r.image.nfmt = 4;
    r.image.words.assign(64, 0);
    for (u32 lane = 0; lane < kLanes; lane++)
      r.in[lane][4] = op == 0x11 ? lane + 1 : 1000;
    ASSERT_TRUE(Execute(r));
    if (op == 0x11)
      EXPECT_EQ(r.image_after[0], kLanes * (kLanes + 1) / 2);
    else
      EXPECT_EQ(r.image_after[0], kLanes);
    base::Vector<u32> seen;
    for (u32 lane = 0; lane < kLanes; lane++)
      seen.push_back(r.out[lane][0]);
    std::sort(seen.begin(), seen.end());
    EXPECT_TRUE(std::adjacent_find(seen.begin(), seen.end()) == seen.end());
  }
}

// Pixel shaders take the graphics path (real Vulkan images and samplers).
// One point lands on one pixel; its exported color is the instruction's
// result over 255, so RGBA8 texels come back exactly.
struct PixelResult {
  bool drawn = false;
  u8 rgba[4] = {};
};

u32 PixelTexel(u32 x, u32 y) {
  return (x * 13 + y) | ((y * 11 + x + 3) << 8) | (((x ^ y) * 9 + 1) << 16) |
         ((255 - x - y) << 24);
}

PixelResult DrawPixel(const u32* body, u32 body_words) {
  auto& renderer = gpu::render::DefaultRenderer();
  u8* slot = Memory() + kSlotBytes * g_next_slot++;
  auto* ps = reinterpret_cast<u32*>(slot);
  auto* vs = reinterpret_cast<u32*>(slot + 16384);
  auto* texels = reinterpret_cast<u32*>(slot + 32768);
  u8* target = slot + 49152;
  std::memset(slot, 0, kSlotBytes);
  for (u32 y = 0; y < 16; y++)
    for (u32 x = 0; x < 16; x++)
      texels[y * 16 + x] = PixelTexel(x, y);
  const u32 vs_code[] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                         0xbf810000};
  std::memcpy(vs, vs_code, sizeof(vs_code));
  std::memcpy(ps, body, body_words * 4);
  const u32 tail[] = {0xbf8c0f70, 0xf800180f, 0x07060504, 0xbf810000};
  std::memcpy(ps + body_words, tail, sizeof(tail));

  const u64 base = reinterpret_cast<u64>(texels);
  u32 user_data[32] = {};
  user_data[4] = static_cast<u32>(base >> 8);
  user_data[5] = static_cast<u32>((base >> 40) & 0x3f) | (10u << 20);
  user_data[6] = 15 | (15u << 14);
  user_data[7] = 0xfac | (8u << 20) | (9u << 28);
  user_data[8] = 15u << 13;
  user_data[12] = 2 | (2 << 3) | (2 << 6);  // clamp; point filters
  user_data[13] = 15u << 20;                 // MAX_LOD 15
  PixelResult out;
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static gpu::gcn::Recompiled program;
  program = gpu::gcn::Recompile({.vs_code = vs,
                                 .ps_code = ps,
                                 .vs_user_data = user_data,
                                 .ps_user_data = user_data});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  if (!program.ok)
    return out;
  gpu::render::DrawInfo draw;
  draw.recomp = &program;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  std::memcpy(draw.ps_user_data, user_data, sizeof(user_data));
  draw.prim_type = draw.vertex_count = 1;
  draw.num_texs = 1;
  auto& tex = draw.texs[0];
  tex.base = base;
  tex.w = tex.h = tex.pitch = 16;
  tex.dfmt = 10;
  tex.tiling = 8;
  tex.sampler_valid = true;
  std::memcpy(tex.sampler, user_data + 12, sizeof(tex.sampler));
  draw.tex_base = base;
  draw.tex_w = draw.tex_h = draw.tex_pitch = 16;
  draw.tex_dfmt = 10;
  draw.tex_tiling = 8;
  draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target);
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  if (!gpu::render::DrawRecomp(renderer, draw))
    return out;
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& frame_slot = gpu::render::g_frame.slots[slot_index];
  if (!gpu::render::Device().Wait(frame_slot.submission) ||
      !frame_slot.presentable)
    return out;
  const auto* pixels = frame_slot.readback->mapped();
  for (u32 i = 0; i < 256; i++) {
    if (!pixels[i * 4 + 3])
      continue;
    out.drawn = true;
    std::memcpy(out.rgba, pixels + i * 4, 4);
  }
  return out;
}

void ExpectPixel(const PixelResult& got, const u8 (&want)[4]) {
  ASSERT_TRUE(got.drawn);
  for (u32 c = 0; c < 4; c++)
    EXPECT_EQ(got.rgba[c], want[c]) << "channel " << c;
}

u8 Byte(u32 word, u32 i) {
  return static_cast<u8>(word >> (8 * i));
}

TEST(GcnExecMimgPixel, SampleOffsetShiftsByTexels) {
  REQUIRE_DEVICE();
  // image_sample_o: offset (+1, +2) from texel (3, 5).
  const u32 body[] = {0x7e0402ff, 0x00000201,              // v2 = offset
                      0x7e0602ff, F(3.5f / 16),            // v3 = u
                      0x7e0802ff, F(5.5f / 16),            // v4 = v
                      0xf0c00f00, 0x00610402};
  const u32 texel = PixelTexel(4, 7);
  const u8 want[4] = {Byte(texel, 0), Byte(texel, 1), Byte(texel, 2),
                      Byte(texel, 3)};
  ExpectPixel(DrawPixel(body, sizeof(body) / 4), want);
}

TEST(GcnExecMimgPixel, ImplicitGatherReadsTheFootprint) {
  REQUIRE_DEVICE();
  // image_gather4 of R at (6/16, 9/16): texels x 5..6, y 8..9.
  const u32 body[] = {0x7e0602ff, F(6.f / 16), 0x7e0802ff, F(9.f / 16),
                      0xf1000100, 0x00610403};
  const u8 want[4] = {Byte(PixelTexel(5, 9), 0), Byte(PixelTexel(6, 9), 0),
                      Byte(PixelTexel(6, 8), 0), Byte(PixelTexel(5, 8), 0)};
  ExpectPixel(DrawPixel(body, sizeof(body) / 4), want);
}

TEST(GcnExecMimgPixel, GatherAtAnLodTakesItsOffsetInTexels) {
  REQUIRE_DEVICE();
  // image_gather4_l_o of R at (6/16, 9/16), LOD 0, offset (-1, +1): texels
  // x 4..5, y 9..10.
  const u32 body[] = {0x7e0402ff, 0x0000013f,  0x7e0602ff, F(6.f / 16),
                      0x7e0802ff, F(9.f / 16), 0x7e0a0280,  // v5 = LOD 0
                      0xf1500100, 0x00610402};
  const u8 want[4] = {Byte(PixelTexel(4, 10), 0), Byte(PixelTexel(5, 10), 0),
                      Byte(PixelTexel(5, 9), 0), Byte(PixelTexel(4, 9), 0)};
  ExpectPixel(DrawPixel(body, sizeof(body) / 4), want);
}

TEST(GcnExecMimgPixel, PackedLoadReturnsRawBytes) {
  REQUIRE_DEVICE();
  // image_load_pck at (11, 2); the bytes come back as integers, scaled by
  // 1/255 for the export.
  const u32 body[] = {0x7e0402ff, 11,          0x7e060282,  // v2 = 11, v3 = 2
                      0xf0080f00, 0x00010402,               // image_load_pck
                      0x7e080d04, 0x7e0a0d05, 0x7e0c0d06, 0x7e0e0d07,
                      0x100808ff, 0x3b808081, 0x100a0aff, 0x3b808081,
                      0x100c0cff, 0x3b808081, 0x100e0eff, 0x3b808081};
  const u32 texel = PixelTexel(11, 2);
  const u8 want[4] = {Byte(texel, 0), Byte(texel, 1), Byte(texel, 2),
                      Byte(texel, 3)};
  ExpectPixel(DrawPixel(body, sizeof(body) / 4), want);
}

}  // namespace
