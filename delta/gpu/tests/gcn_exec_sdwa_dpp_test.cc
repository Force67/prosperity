// Runs the Neo SDWA and DPP operand forms and the LDS_DIRECT source through
// the GCN -> SPIR-V translator on the GPU and compares every lane against a
// CPU model of the GFX8 rules: SDWA source selection / sign extension,
// dst_sel with each dst_unused, neg/abs/clamp/omod; every DPP control with
// row/bank masks, bound_ctrl and inactive source lanes over a 64-lane wave;
// LDS_DIRECT's M0 address and data types.

#include "base/arch.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <string>

#include "base/containers/vector.h"
#include "base/memory/bit_cast.h"
#include "gpu/gcn/gcn_decode.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/render/compute/compute.h"
#include "gpu/render/device.h"
#include "gpu/render/draw/draw_recomp.h"
#include "gpu/render/frame.h"
#include "gpu/render/renderer.h"
#include "options/options.h"

// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" void prosperity_gpu_end_of_pipe() {}
// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" bool prosperity_ps5_is_display_buffer(u64) {
  return false;
}

namespace {

using gpu::gcn::IsaMode;

constexpr u32 kWave = 64;
constexpr u32 kGroups = 8;
constexpr u32 kLanes = kWave * kGroups;
constexpr u32 kInSlots = 8;
constexpr u32 kOutSlots = 8;
constexpr u32 kInVgpr = 1;    // inputs land in v1..v8
constexpr u32 kOutVgpr = 20;  // results are stored from v20..v27
constexpr u32 kTmp = 12;      // v12..v19 are free for the body

u32 V(u32 n) {
  return 256 + n;
}
u32 In(u32 slot) {
  return kInVgpr + slot;
}
u32 Out(u32 slot) {
  return kOutVgpr + slot;
}

constexpr u32 kVcc = 106, kM0 = 124, kExec = 126, kLiteral = 255;

// --- encodings ---

// SDWA control dword (GFX8): src0 VGPR [7:0], dst_sel [10:8],
// dst_unused [12:11], clamp [13], omod [15:14] (GFX9), src0_sel [18:16],
// src0_sext [19], src0_neg [20], src0_abs [21], src1_sel [26:24],
// src1_sext [27], src1_neg [28], src1_abs [29].
struct SdwaCtl {
  u32 src0 = 0;
  u32 dst_sel = 6, dst_unused = 0;
  bool clamp = false;
  u32 omod = 0;
  u32 src0_sel = 6, src1_sel = 6;
  bool src0_sext = false, src1_sext = false;
  bool src0_neg = false, src0_abs = false, src1_neg = false, src1_abs = false;
  u32 sdst = 0;  // VOPC, GFX9 SD form: nonzero writes this SGPR pair
  u32 Word() const {
    u32 w = src0 | (src0_sel << 16) | (u32(src0_sext) << 19) |
            (u32(src0_neg) << 20) | (u32(src0_abs) << 21) | (src1_sel << 24) |
            (u32(src1_sext) << 27) | (u32(src1_neg) << 28) |
            (u32(src1_abs) << 29);
    if (sdst)
      return w | (sdst << 8) | (1u << 15);
    return w | (dst_sel << 8) | (dst_unused << 11) | (u32(clamp) << 13) |
           (omod << 14);
  }
};

// DPP control dword: src0 VGPR [7:0], dpp_ctrl [16:8], bound_ctrl [19],
// src0 neg/abs [20]/[21], src1 neg/abs [22]/[23], bank_mask [27:24],
// row_mask [31:28].
struct DppCtl {
  u32 src0 = 0;
  u32 ctrl = 0xe4;
  bool bound_ctrl = false;
  bool src0_neg = false, src0_abs = false, src1_neg = false, src1_abs = false;
  u32 bank_mask = 0xf, row_mask = 0xf;
  u32 Word() const {
    return src0 | (ctrl << 8) | (u32(bound_ctrl) << 19) |
           (u32(src0_neg) << 20) | (u32(src0_abs) << 21) |
           (u32(src1_neg) << 22) | (u32(src1_abs) << 23) | (bank_mask << 24) |
           (row_mask << 28);
  }
};

struct Code {
  base::Vector<u32> w;
  void Vop1(u32 op, u32 vdst, u32 src0, u32 literal = 0) {
    w.push_back((0x3fu << 25) | (vdst << 17) | (op << 9) | src0);
    if (src0 == kLiteral)
      w.push_back(literal);
  }
  void Vop2(u32 op, u32 vdst, u32 src0, u32 vsrc1, u32 literal = 0) {
    w.push_back((op << 25) | (vdst << 17) | (vsrc1 << 9) | src0);
    if (src0 == kLiteral)
      w.push_back(literal);
  }
  void Vopc(u32 op, u32 src0, u32 vsrc1, u32 literal = 0) {
    w.push_back((0x3eu << 25) | (op << 17) | (vsrc1 << 9) | src0);
    if (src0 == kLiteral)
      w.push_back(literal);
  }
  void Vop3(u32 op, u32 vdst, u32 s0, u32 s1 = 0, u32 s2 = 0) {
    w.push_back((0x34u << 26) | ((op & 0x1ff) << 17) | ((op >> 9) << 16) |
                vdst);
    w.push_back(s0 | (s1 << 9) | (s2 << 18));
  }
  void Sdwa1(u32 op, u32 vdst, const SdwaCtl& c) {
    w.push_back((0x3fu << 25) | (vdst << 17) | (op << 9) | 249u);
    w.push_back(c.Word());
  }
  void Sdwa2(u32 op, u32 vdst, u32 vsrc1, const SdwaCtl& c) {
    w.push_back((op << 25) | (vdst << 17) | (vsrc1 << 9) | 249u);
    w.push_back(c.Word());
  }
  void SdwaC(u32 op, u32 vsrc1, const SdwaCtl& c) {
    w.push_back((0x3eu << 25) | (op << 17) | (vsrc1 << 9) | 249u);
    w.push_back(c.Word());
  }
  void Dpp1(u32 op, u32 vdst, const DppCtl& c) {
    w.push_back((0x3fu << 25) | (vdst << 17) | (op << 9) | 250u);
    w.push_back(c.Word());
  }
  void Dpp2(u32 op, u32 vdst, u32 vsrc1, const DppCtl& c) {
    w.push_back((op << 25) | (vdst << 17) | (vsrc1 << 9) | 250u);
    w.push_back(c.Word());
  }
  void DppC(u32 op, u32 vsrc1, const DppCtl& c) {
    w.push_back((0x3eu << 25) | (op << 17) | (vsrc1 << 9) | 250u);
    w.push_back(c.Word());
  }
  void SMov(u32 sdst, u32 src, u32 literal = 0) {
    w.push_back((0x17du << 23) | (sdst << 16) | (0x03u << 8) | src);
    if (src == kLiteral)
      w.push_back(literal);
  }
  void SMov64(u32 sdst, u32 src) {
    w.push_back((0x17du << 23) | (sdst << 16) | (0x04u << 8) | src);
  }
  // A lane mask (or VCC) as 0/1 in a VGPR.
  void MaskToVgpr(u32 vdst, u32 mask) { Vop3(0x100, vdst, 128, 129, mask); }
  void VMov(u32 vdst, u32 src) { Vop1(0x01, vdst, src); }
  // EXEC = lanes whose in[slot] < threshold.
  void ExecWhereBelow(u32 slot, u32 threshold) {
    Vopc(0xd4, kLiteral, In(slot), threshold);  // v_cmpx_gt_u32 K, v
  }
  void ExecAll() { SMov64(kExec, 193); }  // s_mov_b64 exec, -1
};

// --- dispatch harness (as gcn_exec_valu_test) ---
struct Gpu {
  bool ready = false;
  gpu::render::Renderer* renderer = nullptr;
};

Gpu& Device() {
  static Gpu gpu = [] {
    Gpu g;
    options::Init();
    auto& renderer = gpu::render::DefaultRenderer();
    g.ready = gpu::render::Init(renderer);
    g.renderer = &renderer;
    return g;
  }();
  return gpu;
}

using Buffer = u32[kInSlots + kOutSlots][kLanes];
constexpr u32 kBufferPool = 96;
struct alignas(65536) PoolEntry {
  Buffer data;
  u8 pad[65536 - sizeof(Buffer)];
};
PoolEntry g_pool[kBufferPool];
Buffer* FreshBuffer() {
  static u32 next = 0;
  return next < kBufferPool ? &g_pool[next++].data : nullptr;
}

struct Lanes {
  u32 in[kInSlots][kLanes] = {};
  u32 out[kOutSlots][kLanes] = {};
};

// Runs `body` (reads v1.., writes v20..) over kLanes lanes in 64-lane
// workgroups. Returns false when the translator declined the kernel.
bool RunKernel(const Code& body,
               Lanes& lanes,
               IsaMode isa = IsaMode::kNeo,
               u32 lds_granules = 0) {
  static std::deque<base::Vector<u32>> code_pool;
  static std::deque<gpu::gcn::RecompiledCs> programs;
  Code c;
  // s9 = tgid * 64; v10 = (s9 + v0) * 4
  c.w.push_back((2u << 30) | (0x1eu << 23) | (9u << 16) | (134u << 8) | 8u);
  c.Vop2(0x25, 10, 9, 0);
  c.Vop2(0x1a, 10, 130, 10);
  const auto address = [&](u32 slot) {
    c.Vop2(0x25, 11, kLiteral, 10, slot * kLanes * 4);
  };
  for (u32 i = 0; i < kInSlots; i++) {
    address(i);
    c.w.push_back((0x38u << 26) | (0x0cu << 18) | (1u << 12));
    c.w.push_back(11u | (In(i) << 8) | (0u << 16) | (128u << 24));
  }
  c.w.push_back(0xbf8c0f70);  // s_waitcnt vmcnt(0)
  for (u32 x : body.w)
    c.w.push_back(x);
  for (u32 i = 0; i < kOutSlots; i++) {
    address(kInSlots + i);
    c.w.push_back((0x38u << 26) | (0x1cu << 18) | (1u << 12));
    c.w.push_back(11u | (Out(i) << 8) | (0u << 16) | (128u << 24));
  }
  c.w.push_back(0xbf810000);
  base::Vector<u32>& code = code_pool.emplace_back(c.w);
  code.resize(4096);

  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(isa);
  programs.push_back(gpu::gcn::RecompileCompute({.cs_code = code.data(),
                                                 .num_thread_x = kWave,
                                                 .num_thread_y = 1,
                                                 .num_thread_z = 1,
                                                 .user_sgpr = 8,
                                                 .tgid_enable = 1,
                                                 .lds_dwords = lds_granules}));
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  gpu::gcn::RecompiledCs& program = programs.back();
  if (!program.ok || program.resources.size() != 1)
    return false;

  Buffer* fresh = FreshBuffer();
  if (!fresh)
    return false;
  Buffer& g_buffer = *fresh;
  std::memcpy(g_buffer, lanes.in, sizeof(lanes.in));
  std::memset(g_buffer[kInSlots], 0xcd, sizeof(lanes.out));
  gpu::render::ComputeInfo ci;
  ci.cs_addr = reinterpret_cast<u64>(code.data());
  ci.recomp = &program;
  ci.groups[0] = kGroups;
  ci.groups[1] = ci.groups[2] = 1;
  ci.num_res = 1;
  auto& resource = ci.res[0];
  resource.base = reinterpret_cast<u64>(g_buffer);
  resource.size = resource.guest_size = sizeof(g_buffer);
  resource.binding = program.resources[0].binding;
  resource.written = resource.shader_writes = true;
  ci.user_data[0] = static_cast<u32>(resource.base);
  ci.user_data[1] = static_cast<u32>(resource.base >> 32);
  ci.user_data[2] = sizeof(g_buffer);
  ci.user_data[3] = (4u << 15) | (4u << 12);
  Gpu& gpu = Device();
  if (!gpu::render::Dispatch(*gpu.renderer, ci) ||
      !gpu::render::FlushCsWrites(*gpu.renderer) ||
      !gpu::render::SettleGuestWrites(resource.base, sizeof(g_buffer), "test"))
    return false;
  std::memcpy(lanes.out, g_buffer[kInSlots], sizeof(lanes.out));
  return true;
}

#define REQUIRE_GPU()                                \
  do {                                               \
    if (!Device().ready)                             \
      GTEST_SKIP() << "A Vulkan device is required"; \
  } while (0)

// --- values ---
u32 F2U(float f) {
  return base::BitCast<u32>(f);
}
float U2F(u32 u) {
  return base::BitCast<float>(u);
}

struct Rng {
  u64 s = 0x9e3779b97f4a7c15ull;
  u64 Next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  u32 Next32() { return static_cast<u32>(Next() >> 16); }
  // A float in [-8, 8) with a short mantissa, so sums and products are
  // exact or round the same way everywhere.
  float Moderate() {
    return static_cast<float>(static_cast<i32>(Next32() % 4096) - 2048) /
           256.0f;
  }
};

// Bit patterns with every byte and word sign seen: random dwords, edge
// values, and dwords made of 0x00 / 0x7f / 0x80 / 0xff bytes.
u32 AnyBits(Rng& rng, u32 i) {
  static const u32 kEdge[] = {0x00000000u, 0xffffffffu, 0x80000000u,
                              0x7fffffffu, 0x00800080u, 0x7f7f7f7fu,
                              0x80808080u, 0x0000ffffu, 0xffff0000u,
                              0x01020304u};
  if (i % 9 == 0)
    return kEdge[(i / 9) % (sizeof(kEdge) / sizeof(kEdge[0]))];
  if (i % 9 == 1) {
    static const u32 kBytes[] = {0x00, 0x7f, 0x80, 0xff};
    u32 v = 0;
    for (u32 b = 0; b < 4; b++)
      v |= kBytes[rng.Next() & 3] << (b * 8);
    return v;
  }
  return rng.Next32();
}

// --- SDWA model ---
u32 Select(u32 v, u32 sel, bool sext) {
  if (sel >= 6)
    return v;
  const u32 bits = sel < 4 ? 8 : 16;
  const u32 shift = sel < 4 ? sel * 8 : (sel - 4) * 16;
  const u32 field = (v >> shift) & ((1u << bits) - 1);
  if (!sext)
    return field;
  const u32 sign = 1u << (bits - 1);
  return (field ^ sign) - sign;
}

u32 Mods(u32 v, bool neg, bool abs, u32 sign = 0x80000000u) {
  if (abs)
    v &= ~sign;
  if (neg)
    v ^= sign;
  return v;
}

u32 Place(u32 result, u32 old, u32 sel, u32 unused) {
  if (sel >= 6)
    return result;
  const u32 bits = sel < 4 ? 8 : 16;
  const u32 shift = sel < 4 ? sel * 8 : (sel - 4) * 16;
  const u32 mask = ((1u << bits) - 1) << shift;
  const u32 field = (result << shift) & mask;
  switch (unused) {
    case 1: {  // sign of the field above it, zeros below
      const bool negative = (result >> (bits - 1)) & 1;
      const u32 above = shift + bits >= 32 ? 0u : ~0u << (shift + bits);
      return field | (negative ? above : 0u);
    }
    case 2:
      return (old & ~mask) | field;
    default:
      return field;
  }
}

u32 SrcOf(const SdwaCtl& c, u32 v0) {
  return Mods(Select(v0, c.src0_sel, c.src0_sext), c.src0_neg, c.src0_abs);
}
u32 Src1Of(const SdwaCtl& c, u32 v1) {
  return Mods(Select(v1, c.src1_sel, c.src1_sext), c.src1_neg, c.src1_abs);
}

// --- DPP model ---
struct DppLaneRef {
  u32 lane;
  bool in_range;
};

DppLaneRef DppSource(u32 i, u32 ctrl) {
  const u32 row = i & ~15u, in_row = i & 15u, n = ctrl & 15u;
  if (ctrl <= 0xff)
    return {(i & ~3u) | ((ctrl >> ((i & 3) * 2)) & 3), true};
  if (ctrl >= 0x101 && ctrl <= 0x10f)
    return {i + n, in_row + n <= 15};
  if (ctrl >= 0x111 && ctrl <= 0x11f)
    return {i - n, in_row >= n};
  if (ctrl >= 0x121 && ctrl <= 0x12f)
    return {row | ((in_row - n) & 15), true};
  switch (ctrl) {
    case 0x130:
      return {i + 1, i < kWave - 1};
    case 0x134:
      return {(i + 1) % kWave, true};
    case 0x138:
      return {i - 1, i > 0};
    case 0x13c:
      return {(i + kWave - 1) % kWave, true};
    case 0x140:
      return {row | (15 - in_row), true};
    case 0x141:
      return {(i & ~7u) | (7 - (i & 7)), true};
    case 0x142:
      return {row - 1, i >= 16};
    case 0x143:
      return {31, i >= 32};
  }
  return {i, false};
}

struct DppRef {
  bool write;   // the lane writes its result
  u32 src0;     // the src0 value it computes with (bound_ctrl zero applied)
};

// `values` / `active`: the 64 lanes of one wave.
DppRef DppAt(const DppCtl& c,
             u32 i,
             const u32* values,
             const bool* active) {
  const DppLaneRef s = DppSource(i, c.ctrl);
  const bool valid = s.in_range && active[s.lane];
  const bool masked = ((c.row_mask >> (i / 16)) & 1) &&
                      ((c.bank_mask >> ((i / 4) & 3)) & 1);
  DppRef r;
  r.write = active[i] && masked && (valid || c.bound_ctrl);
  r.src0 = Mods(valid ? values[s.lane] : 0u, c.src0_neg, c.src0_abs);
  return r;
}

// --- halves (exact for the small values used here) ---
float HalfToFloat(u32 h) {
  const u32 sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
  float v;
  if (exp == 0)
    v = std::ldexp(static_cast<float>(man), -24);
  else if (exp == 31)
    v = man ? NAN : INFINITY;
  else
    v = std::ldexp(static_cast<float>(man | 0x400), static_cast<int>(exp) - 25);
  return sign ? -v : v;
}
// Exact conversion of a value representable as a normal half (or zero).
// Round to nearest even, for values in the normal half range (the inputs
// here are n / 8, so sums and products stay normal but need not be exact:
// halves from 2048 up step by 2).
u32 FloatToHalfExact(float f) {
  const u32 u = F2U(f);
  const u32 sign = (u >> 16) & 0x8000;
  if ((u & 0x7fffffff) == 0)
    return sign;
  const i32 exp = static_cast<i32>((u >> 23) & 0xff) - 127 + 15;
  u32 h = (static_cast<u32>(exp) << 10) | ((u >> 13) & 0x3ff);
  const u32 rest = u & 0x1fff;
  if (rest > 0x1000 || (rest == 0x1000 && (h & 1)))
    h++;  // a carry into the exponent is the correct rounding too
  return sign | h;
}
// A half with a short mantissa: n / 8 for |n| < 512.
u32 SmallHalf(Rng& rng) {
  const i32 n = static_cast<i32>(rng.Next32() % 1024) - 512;
  return FloatToHalfExact(static_cast<float>(n) / 8.0f);
}

// --- SDWA ---

TEST(GcnExecSdwa, MoveSelectsAndPlacesEveryField) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = AnyBits(rng, i);
    l.in[7][i] = rng.Next32();
  }
  base::Vector<SdwaCtl> controls;
  for (u32 src_sel = 0; src_sel <= 6; src_sel++)
    for (u32 sext = 0; sext < 2; sext++)
      for (u32 dst_sel = 0; dst_sel <= 6; dst_sel++)
        for (u32 unused = 0; unused < 3; unused++) {
          if (dst_sel == 6 && unused)
            continue;
          SdwaCtl c;
          c.src0 = In(0);
          c.src0_sel = src_sel;
          c.src0_sext = sext;
          c.dst_sel = dst_sel;
          c.dst_unused = unused;
          controls.push_back(c);
        }
  for (size_t first = 0; first < controls.size(); first += kOutSlots) {
    Code code;
    const size_t n = base::Min<size_t>(kOutSlots, controls.size() - first);
    for (u32 k = 0; k < n; k++) {
      code.VMov(Out(k), V(In(7)));
      code.Sdwa1(0x01, Out(k), controls[first + k]);  // v_mov_b32
    }
    ASSERT_TRUE(RunKernel(code, l));
    for (u32 k = 0; k < n; k++) {
      const SdwaCtl& c = controls[first + k];
      for (u32 i = 0; i < kLanes; i++) {
        const u32 want = Place(SrcOf(c, l.in[0][i]), l.in[7][i], c.dst_sel,
                               c.dst_unused);
        ASSERT_EQ(l.out[k][i], want)
            << "src_sel " << c.src0_sel << " sext " << c.src0_sext
            << " dst_sel " << c.dst_sel << " unused " << c.dst_unused
            << " lane " << i << std::hex << " in " << l.in[0][i] << " old "
            << l.in[7][i];
      }
    }
  }
}

TEST(GcnExecSdwa, IntegerOpsWithCarryAndClamp) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    for (u32 s = 0; s < 4; s++)
      l.in[s][i] = AnyBits(rng, i * 5 + s);
    l.in[7][i] = rng.Next32();
  }
  SdwaCtl add;  // v_add_i32 b1-sext + w1 -> word 1, preserve
  add.src0 = In(0);
  add.src0_sel = 1;
  add.src0_sext = true;
  add.src1_sel = 5;
  add.dst_sel = 5;
  add.dst_unused = 2;
  SdwaCtl addc;  // v_addc_u32 b3 + b2 + carry
  addc.src0 = In(2);
  addc.src0_sel = 3;
  addc.src1_sel = 2;
  SdwaCtl sub_clamp;  // v_sub_i32 clamp: w0 - w1, unsigned saturating
  sub_clamp.src0 = In(0);
  sub_clamp.src0_sel = 4;
  sub_clamp.src1_sel = 5;
  sub_clamp.clamp = true;
  SdwaCtl add_clamp;  // v_add_i32 clamp on whole dwords
  add_clamp.src0 = In(2);
  add_clamp.clamp = true;
  SdwaCtl and_sext;  // v_and_b32 -> byte 1, sign-extended
  and_sext.src0 = In(0);
  and_sext.dst_sel = 1;
  and_sext.dst_unused = 1;
  SdwaCtl max_bytes;  // v_max_i32 on sign-extended bytes -> word 1, pad
  max_bytes.src0 = In(1);
  max_bytes.src0_sel = 0;
  max_bytes.src0_sext = true;
  max_bytes.src1_sel = 2;
  max_bytes.src1_sext = true;
  max_bytes.dst_sel = 5;
  SdwaCtl shift;  // v_lshlrev_b32 (byte 0 of src0) word 0 -> byte 2, preserve
  shift.src0 = In(3);
  shift.src0_sel = 0;
  shift.src1_sel = 4;
  shift.dst_sel = 2;
  shift.dst_unused = 2;

  Code code;
  for (u32 k = 0; k < kOutSlots; k++)
    code.VMov(Out(k), V(In(7)));
  code.Sdwa2(0x25, Out(0), In(1), add);
  code.MaskToVgpr(Out(1), kVcc);
  code.Sdwa2(0x28, Out(2), In(3), addc);
  code.Sdwa2(0x26, Out(3), In(1), sub_clamp);
  code.Sdwa2(0x25, Out(4), In(3), add_clamp);
  code.Sdwa2(0x1b, Out(5), In(1), and_sext);
  code.Sdwa2(0x12, Out(6), In(2), max_bytes);
  code.Sdwa2(0x1a, Out(7), In(2), shift);
  ASSERT_TRUE(RunKernel(code, l));
  for (u32 i = 0; i < kLanes; i++) {
    const u32 a = l.in[0][i], b = l.in[1][i], c = l.in[2][i], d = l.in[3][i];
    const u32 old = l.in[7][i];
    const u32 s0 = SrcOf(add, a), s1 = Src1Of(add, b);
    const u32 sum = s0 + s1;
    const bool carry = sum < s0;
    EXPECT_EQ(l.out[0][i], Place(sum, old, 5, 2)) << "add lane " << i;
    EXPECT_EQ(l.out[1][i], carry ? 1u : 0u) << "add carry lane " << i;
    const u64 wide = u64(SrcOf(addc, c)) + Src1Of(addc, d) + (carry ? 1 : 0);
    EXPECT_EQ(l.out[2][i], static_cast<u32>(wide)) << "addc lane " << i;
    const u32 m = SrcOf(sub_clamp, a), n = Src1Of(sub_clamp, b);
    EXPECT_EQ(l.out[3][i], m >= n ? m - n : 0u) << "sub clamp lane " << i;
    const u64 total = u64(c) + d;
    EXPECT_EQ(l.out[4][i], total > 0xffffffffull ? 0xffffffffu : u32(total))
        << "add clamp lane " << i;
    EXPECT_EQ(l.out[5][i], Place(a & b, old, 1, 1)) << "and lane " << i;
    const i32 x = static_cast<i32>(SrcOf(max_bytes, b));
    const i32 y = static_cast<i32>(Src1Of(max_bytes, c));
    EXPECT_EQ(l.out[6][i], Place(static_cast<u32>(x > y ? x : y), old, 5, 0))
        << "max lane " << i;
    const u32 amount = SrcOf(shift, d) & 31, value = Src1Of(shift, c);
    EXPECT_EQ(l.out[7][i], Place(value << amount, old, 2, 2))
        << "lshlrev lane " << i;
  }
}

TEST(GcnExecSdwa, FloatModifiersClampAndOmod) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = F2U(rng.Moderate() / 4.0f);
    l.in[1][i] = F2U(rng.Moderate() / 4.0f);
    l.in[2][i] = AnyBits(rng, i);
    l.in[3][i] = F2U(rng.Moderate());
    l.in[7][i] = rng.Next32();
  }
  SdwaCtl negabs;
  negabs.src0 = In(0);
  negabs.src0_neg = true;
  negabs.src1_abs = true;
  SdwaCtl clamp;
  clamp.src0 = In(0);
  clamp.clamp = true;
  SdwaCtl mul2;
  mul2.src0 = In(0);
  mul2.omod = 1;
  SdwaCtl half_clamp;
  half_clamp.src0 = In(0);
  half_clamp.omod = 3;
  half_clamp.clamp = true;
  half_clamp.src1_neg = true;
  half_clamp.src1_abs = true;
  SdwaCtl ubyte2;  // v_cvt_f32_ubyte0 of byte 2
  ubyte2.src0 = In(2);
  ubyte2.src0_sel = 2;
  SdwaCtl mac;  // v_mac_f32 with -src0
  mac.src0 = In(0);
  mac.src0_neg = true;
  SdwaCtl mul_hi;  // v_mul_f32 low word of the result into word 1, preserve
  mul_hi.src0 = In(0);
  mul_hi.dst_sel = 5;
  mul_hi.dst_unused = 2;

  Code code;
  for (u32 k = 0; k < kOutSlots; k++)
    code.VMov(Out(k), V(In(7)));
  code.VMov(Out(5), V(In(3)));
  code.Sdwa2(0x03, Out(0), In(1), negabs);      // v_add_f32
  code.Sdwa2(0x03, Out(1), In(1), clamp);       // v_add_f32 clamp
  code.Sdwa2(0x08, Out(2), In(1), mul2);        // v_mul_f32 mul:2
  code.Sdwa2(0x03, Out(3), In(1), half_clamp);  // v_add_f32 div:2 clamp
  code.Sdwa1(0x11, Out(4), ubyte2);             // v_cvt_f32_ubyte0
  code.Sdwa2(0x1f, Out(5), In(1), mac);         // v_mac_f32
  code.Sdwa2(0x08, Out(6), In(1), mul_hi);      // v_mul_f32
  ASSERT_TRUE(RunKernel(code, l));
  const auto clamp01 = [](float f) {
    return f < 0.0f ? 0.0f : f > 1.0f ? 1.0f : f;
  };
  for (u32 i = 0; i < kLanes; i++) {
    volatile float a = U2F(l.in[0][i]), b = U2F(l.in[1][i]);
    volatile float c = U2F(l.in[3][i]);
    volatile float sum = a + b;
    volatile float neg_sum = -a + std::fabs(b);
    volatile float product = a * b;
    volatile float half_sum = a + -std::fabs(b);
    EXPECT_EQ(l.out[0][i], F2U(neg_sum)) << "neg/abs lane " << i;
    EXPECT_EQ(l.out[1][i], F2U(clamp01(sum))) << "clamp lane " << i;
    EXPECT_EQ(l.out[2][i], F2U(product * 2.0f)) << "mul:2 lane " << i;
    EXPECT_EQ(l.out[3][i], F2U(clamp01(half_sum * 0.5f)))
        << "div:2 clamp lane " << i;
    EXPECT_EQ(l.out[4][i], F2U(static_cast<float>((l.in[2][i] >> 16) & 0xff)))
        << "ubyte2 lane " << i;
    volatile float mac_product = -a * b;
    volatile float mac_sum = mac_product + c;
    EXPECT_EQ(l.out[5][i], F2U(mac_sum)) << "mac lane " << i;
    EXPECT_EQ(l.out[6][i], Place(F2U(product), l.in[7][i], 5, 2))
        << "mul word1 lane " << i;
  }
}

TEST(GcnExecSdwa, HalfOpsSelectWords) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = SmallHalf(rng) | (SmallHalf(rng) << 16);
    l.in[1][i] = SmallHalf(rng) | (SmallHalf(rng) << 16);
    if (i % 4 == 0)  // equal halves for the compares
      l.in[1][i] = (l.in[1][i] & 0xffff0000u) | (l.in[0][i] >> 16);
    l.in[7][i] = rng.Next32();
  }
  SdwaCtl hi_lo;  // v_add_f16 word 1 + word 0 -> word 1, preserve
  hi_lo.src0 = In(0);
  hi_lo.src0_sel = 5;
  hi_lo.src1_sel = 4;
  hi_lo.dst_sel = 5;
  hi_lo.dst_unused = 2;
  SdwaCtl negabs;  // v_mul_f16 -(word 0) * |word 1|
  negabs.src0 = In(0);
  negabs.src0_neg = true;
  negabs.src1_sel = 5;
  negabs.src1_abs = true;
  negabs.dst_sel = 4;
  SdwaCtl cmp;  // v_cmp_eq_f16 word 1 vs word 0
  cmp.src0 = In(0);
  cmp.src0_sel = 5;
  cmp.src1_sel = 4;
  SdwaCtl cmp_sd = cmp;  // the same compare into s[20:21] (GFX9 SD form)
  cmp_sd.sdst = 20;
  SdwaCtl lt16;  // v_cmp_lt_i16 word 1 vs word 1
  lt16.src0 = In(0);
  lt16.src0_sel = 5;
  lt16.src1_sel = 5;

  Code code;
  for (u32 k = 0; k < kOutSlots; k++)
    code.VMov(Out(k), V(In(7)));
  code.Sdwa2(0x32, Out(0), In(1), hi_lo);   // v_add_f16
  code.Sdwa2(0x35, Out(1), In(1), negabs);  // v_mul_f16
  code.SdwaC(0xca, In(1), cmp);             // v_cmp_eq_f16
  code.MaskToVgpr(Out(2), kVcc);
  code.SdwaC(0x89, In(1), lt16);  // v_cmp_lt_i16
  code.MaskToVgpr(Out(3), kVcc);
  code.SdwaC(0xca, In(1), cmp_sd);
  code.MaskToVgpr(Out(4), 20);
  ASSERT_TRUE(RunKernel(code, l));
  for (u32 i = 0; i < kLanes; i++) {
    const u32 a = l.in[0][i], b = l.in[1][i], old = l.in[7][i];
    const float a_hi = HalfToFloat(a >> 16), a_lo = HalfToFloat(a & 0xffff);
    const float b_hi = HalfToFloat(b >> 16), b_lo = HalfToFloat(b & 0xffff);
    EXPECT_EQ(l.out[0][i] >> 16, FloatToHalfExact(a_hi + b_lo))
        << "add_f16 lane " << i;
    EXPECT_EQ(l.out[0][i] & 0xffff, old & 0xffff) << "add_f16 kept lane " << i;
    EXPECT_EQ(l.out[1][i] & 0xffff,
              FloatToHalfExact(-a_lo * std::fabs(b_hi)))
        << "mul_f16 lane " << i;
    EXPECT_EQ(l.out[2][i], a_hi == b_lo ? 1u : 0u) << "eq_f16 lane " << i;
    EXPECT_EQ(l.out[3][i],
              static_cast<i16>(a >> 16) < static_cast<i16>(b >> 16) ? 1u : 0u)
        << "lt_i16 lane " << i;
    EXPECT_EQ(l.out[4][i], a_hi == b_lo ? 1u : 0u) << "eq_f16 sdst lane " << i;
  }
}

TEST(GcnExecSdwa, ComparesSelectBytes) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = AnyBits(rng, i);
    l.in[1][i] = AnyBits(rng, i + 3);
    if (i % 3 == 0)  // byte 1 of b equals byte 0 of a
      l.in[1][i] = (l.in[1][i] & 0xffff00ffu) | ((l.in[0][i] & 0xff) << 8);
    l.in[7][i] = rng.Next32();
  }
  SdwaCtl eq;  // v_cmp_eq_u32 byte 0 vs byte 1
  eq.src0 = In(0);
  eq.src0_sel = 0;
  eq.src1_sel = 1;
  SdwaCtl gt;  // v_cmp_gt_i32 sign-extended byte 2 vs sign-extended word 0
  gt.src0 = In(0);
  gt.src0_sel = 2;
  gt.src0_sext = true;
  gt.src1_sel = 4;
  gt.src1_sext = true;
  SdwaCtl cmpx;  // v_cmpx_gt_u32 word 1 vs word 1
  cmpx.src0 = In(0);
  cmpx.src0_sel = 5;
  cmpx.src1_sel = 5;
  Code code;
  code.VMov(Out(2), V(In(7)));  // what lanes the cmpx clears keep
  code.SdwaC(0xc2, In(1), eq);
  code.MaskToVgpr(Out(0), kVcc);
  code.SdwaC(0x84, In(1), gt);
  code.MaskToVgpr(Out(1), kVcc);
  code.SdwaC(0xd4, In(1), cmpx);
  code.MaskToVgpr(Out(2), kVcc);
  code.ExecAll();
  code.MaskToVgpr(Out(3), 0);  // placeholder: overwritten below
  code.VMov(Out(3), 128);
  ASSERT_TRUE(RunKernel(code, l));
  for (u32 i = 0; i < kLanes; i++) {
    const u32 a = l.in[0][i], b = l.in[1][i];
    EXPECT_EQ(l.out[0][i], (a & 0xff) == ((b >> 8) & 0xff) ? 1u : 0u)
        << "eq lane " << i;
    EXPECT_EQ(l.out[1][i],
              static_cast<i32>(Select(a, 2, true)) >
                      static_cast<i32>(Select(b, 4, true))
                  ? 1u
                  : 0u)
        << "gt lane " << i;
    // Written while the cmpx result was EXEC: a lane it cleared keeps the
    // register's earlier value.
    const bool on = (a >> 16) > (b >> 16);
    EXPECT_EQ(l.out[2][i], on ? 1u : l.in[7][i]) << "cmpx lane " << i;
  }
}

// --- DPP ---

struct DppCase {
  const char* name;
  u32 ctrl;
};
constexpr DppCase kDppControls[] = {
    {"quad_perm:[3,2,1,0]", 0x1b}, {"quad_perm:[0,1,2,3]", 0xe4},
    {"quad_perm:[0,0,0,0]", 0x00}, {"quad_perm:[1,1,1,1]", 0x55},
    {"quad_perm:[3,0,1,2]", 0x93}, {"row_shl:1", 0x101},
    {"row_shl:15", 0x10f},         {"row_shr:1", 0x111},
    {"row_shr:3", 0x113},          {"row_shr:15", 0x11f},
    {"row_ror:1", 0x121},          {"row_ror:4", 0x124},
    {"row_ror:15", 0x12f},         {"wave_shl:1", 0x130},
    {"wave_rol:1", 0x134},         {"wave_shr:1", 0x138},
    {"wave_ror:1", 0x13c},         {"row_mirror", 0x140},
    {"row_half_mirror", 0x141},    {"row_bcast:15", 0x142},
    {"row_bcast:31", 0x143},
};

TEST(GcnExecDpp, MoveEveryControlMaskAndBound) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = rng.Next32();
    l.in[6][i] = rng.Next32() % 100;
    l.in[7][i] = rng.Next32();
  }
  // EXEC: a lane is active when in[6] < 70, so sources go inactive too.
  constexpr u32 kActiveBelow = 70;
  struct Variant {
    DppCtl ctl;
    const char* name;
  };
  base::Vector<Variant> variants;
  const struct {
    u32 row, bank;
  } masks[] = {{0xf, 0xf}, {0x5, 0x9}, {0xa, 0x6}};
  for (const DppCase& d : kDppControls)
    for (u32 bound = 0; bound < 2; bound++)
      for (const auto& m : masks) {
        DppCtl c;
        c.src0 = In(0);
        c.ctrl = d.ctrl;
        c.bound_ctrl = bound;
        c.row_mask = m.row;
        c.bank_mask = m.bank;
        variants.push_back({c, d.name});
      }
  for (size_t first = 0; first < variants.size(); first += kOutSlots) {
    const size_t n = base::Min<size_t>(kOutSlots, variants.size() - first);
    Code code;
    for (u32 k = 0; k < kOutSlots; k++)
      code.VMov(Out(k), V(In(7)));
    code.ExecWhereBelow(6, kActiveBelow);
    for (u32 k = 0; k < n; k++)
      code.Dpp1(0x01, Out(k), variants[first + k].ctl);  // v_mov_b32
    code.ExecAll();
    ASSERT_TRUE(RunKernel(code, l));
    for (u32 k = 0; k < n; k++) {
      const Variant& v = variants[first + k];
      for (u32 g = 0; g < kGroups; g++) {
        bool active[kWave];
        const u32* values = &l.in[0][g * kWave];
        for (u32 i = 0; i < kWave; i++)
          active[i] = l.in[6][g * kWave + i] < kActiveBelow;
        for (u32 i = 0; i < kWave; i++) {
          const u32 lane = g * kWave + i;
          const DppRef r = DppAt(v.ctl, i, values, active);
          const u32 want = r.write ? r.src0 : l.in[7][lane];
          ASSERT_EQ(l.out[k][lane], want)
              << v.name << " bound_ctrl " << v.ctl.bound_ctrl << " row_mask "
              << v.ctl.row_mask << " bank_mask " << v.ctl.bank_mask
              << " lane " << i << " active " << active[i];
        }
      }
    }
  }
}

TEST(GcnExecDpp, AluOpsAndCompares) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = rng.Next32();
    l.in[1][i] = rng.Next32();
    l.in[2][i] = F2U(rng.Moderate());
    l.in[3][i] = F2U(rng.Moderate());
    l.in[4][i] = rng.Next32() % 4;  // small, so quad compares hit
    l.in[5][i] = F2U(rng.Moderate());
    l.in[6][i] = rng.Next32() % 100;
    l.in[7][i] = rng.Next32();
  }
  constexpr u32 kActiveBelow = 80;
  DppCtl add;  // v_add_i32 row_shr:1 bound_ctrl
  add.src0 = In(0);
  add.ctrl = 0x111;
  add.bound_ctrl = true;
  DppCtl fadd;  // v_add_f32 quad_perm:[1,0,3,2] -src0 |src1|
  fadd.src0 = In(2);
  fadd.ctrl = 0xb1;
  fadd.src0_neg = true;
  fadd.src1_abs = true;
  DppCtl mac;  // v_mac_f32 row_mirror, bank_mask 0x5
  mac.src0 = In(2);
  mac.ctrl = 0x140;
  mac.bank_mask = 0x5;
  DppCtl cmp;  // v_cmp_eq_u32 quad_perm:[0,0,0,0] row_mask 0x5
  cmp.src0 = In(4);
  cmp.ctrl = 0x00;
  cmp.row_mask = 0x5;
  DppCtl cnd;  // v_cndmask_b32 wave_ror:1
  cnd.src0 = In(0);
  cnd.ctrl = 0x13c;
  DppCtl cmpx;  // v_cmpx_gt_u32 row_shr:2 (no bound_ctrl)
  cmpx.src0 = In(0);
  cmpx.ctrl = 0x112;

  Code code;
  for (u32 k = 0; k < kOutSlots; k++)
    code.VMov(Out(k), V(In(7)));
  code.VMov(Out(3), V(In(5)));
  code.ExecWhereBelow(6, kActiveBelow);
  code.Dpp2(0x25, Out(0), In(1), add);
  code.Dpp2(0x03, Out(2), In(3), fadd);
  code.Dpp2(0x1f, Out(3), In(3), mac);
  code.DppC(0xc2, In(4), cmp);
  code.Dpp2(0x00, Out(4), In(1), cnd);
  code.MaskToVgpr(Out(5), kVcc);
  code.DppC(0xd4, In(1), cmpx);
  code.MaskToVgpr(Out(6), kExec);
  code.ExecAll();
  ASSERT_TRUE(RunKernel(code, l));
  for (u32 g = 0; g < kGroups; g++) {
    bool active[kWave];
    for (u32 i = 0; i < kWave; i++)
      active[i] = l.in[6][g * kWave + i] < kActiveBelow;
    const auto at = [&](u32 slot) { return &l.in[slot][g * kWave]; };
    bool vcc[kWave];
    for (u32 i = 0; i < kWave; i++) {
      const DppRef r = DppAt(cmp, i, at(4), active);
      vcc[i] = r.write && r.src0 == at(4)[i];
    }
    for (u32 i = 0; i < kWave; i++) {
      const u32 lane = g * kWave + i, old = l.in[7][lane];
      const u32 b = l.in[1][lane];
      {
        const DppRef r = DppAt(add, i, at(0), active);
        EXPECT_EQ(l.out[0][lane], r.write ? r.src0 + b : old)
            << "add lane " << i;
      }
      {
        const DppRef r = DppAt(fadd, i, at(2), active);
        volatile float x = U2F(r.src0), y = std::fabs(U2F(l.in[3][lane]));
        volatile float sum = x + y;
        EXPECT_EQ(l.out[2][lane], r.write ? F2U(sum) : old)
            << "fadd lane " << i;
      }
      {
        const DppRef r = DppAt(mac, i, at(2), active);
        volatile float x = U2F(r.src0), y = U2F(l.in[3][lane]);
        volatile float product = x * y;
        volatile float sum = product + U2F(l.in[5][lane]);
        EXPECT_EQ(l.out[3][lane], r.write ? F2U(sum) : l.in[5][lane])
            << "mac lane " << i;
      }
      {
        const DppRef r = DppAt(cnd, i, at(0), active);
        EXPECT_EQ(l.out[4][lane], r.write ? (vcc[i] ? b : r.src0) : old)
            << "cndmask lane " << i;
      }
      EXPECT_EQ(l.out[5][lane], active[i] ? (vcc[i] ? 1u : 0u) : old)
          << "cmp lane " << i;
      {
        const DppRef r = DppAt(cmpx, i, at(0), active);
        const bool on = r.write && r.src0 > b;
        EXPECT_EQ(l.out[6][lane], on ? 1u : old) << "cmpx lane " << i;
      }
    }
  }
}

// The wave prefix sum the AMDGPU backend builds from DPP moves (row_shr
// 1/2/4/8, then row_bcast 15/31), and the same scan with the DPP adds.
TEST(GcnExecDpp, WavePrefixSum) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++)
    l.in[0][i] = rng.Next32() % 1000;
  Code code;
  const u32 v = Out(0), tmp = kTmp;
  code.VMov(v, V(In(0)));
  for (u32 shift : {1u, 2u, 4u, 8u}) {
    code.VMov(tmp, 128);
    DppCtl c;
    c.src0 = v;
    c.ctrl = 0x110 | shift;
    code.Dpp1(0x01, tmp, c);
    code.Vop2(0x25, v, V(v), tmp);
  }
  for (const auto& [ctrl, rows] : {std::pair<u32, u32>{0x142, 0xa}, {0x143, 0xc}}) {
    code.VMov(tmp, 128);
    DppCtl c;
    c.src0 = v;
    c.ctrl = ctrl;
    c.row_mask = rows;
    code.Dpp1(0x01, tmp, c);
    code.Vop2(0x25, v, V(v), tmp);
  }
  // The same with v_add_i32_dpp: row_shr 1..3 with bound_ctrl reading 0
  // past the row, then 4 and 8 masked to the banks they reach.
  const u32 w = Out(1);
  code.VMov(w, V(In(0)));
  code.VMov(Out(2), V(In(0)));
  for (u32 shift : {1u, 2u, 3u}) {
    DppCtl c;
    c.src0 = Out(2);
    c.ctrl = 0x110 | shift;
    c.bound_ctrl = true;
    code.Dpp2(0x25, w, w, c);
  }
  {
    DppCtl c;
    c.src0 = w;
    c.ctrl = 0x114;
    c.bank_mask = 0xe;
    code.Dpp2(0x25, w, w, c);
    c.ctrl = 0x118;
    c.bank_mask = 0xc;
    code.Dpp2(0x25, w, w, c);
    c.ctrl = 0x142;
    c.bank_mask = 0xf;
    c.row_mask = 0xa;
    code.Dpp2(0x25, w, w, c);
    c.ctrl = 0x143;
    c.row_mask = 0xc;
    code.Dpp2(0x25, w, w, c);
  }
  ASSERT_TRUE(RunKernel(code, l));
  for (u32 g = 0; g < kGroups; g++) {
    u32 sum = 0;
    for (u32 i = 0; i < kWave; i++) {
      const u32 lane = g * kWave + i;
      sum += l.in[0][lane];
      EXPECT_EQ(l.out[0][lane], sum) << "mov scan lane " << i;
      EXPECT_EQ(l.out[1][lane], sum) << "add scan lane " << i;
    }
  }
}

// --- LDS_DIRECT ---

void LdsDirectCase(IsaMode isa) {
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = AnyBits(rng, i);
    l.in[1][i] = rng.Next32();
    l.in[2][i] = rng.Next32() & 0xffffff;
  }
  // Each lane stores in[0] at LDS dword `lane`; then each read is one M0.
  struct Read {
    u32 address, type;
  };
  const Read reads[] = {{5, 0}, {6, 1}, {12, 2}, {7, 4},
                        {2, 5}, {13, 2}, {0x300, 2}, {41, 3}};
  Code code;
  code.SMov(kM0, 193);                  // M0 = -1: no LDS clamp
  code.Vop2(0x1a, kTmp, 130, 0);        // v12 = lane * 4 (vsrc1 is a VGPR number)
  code.w.push_back((0x36u << 26) | (13u << 18));  // ds_write_b32 v12, v1
  code.w.push_back(kTmp | (In(0) << 8));
  code.w.push_back(0xbf8c007f);  // s_waitcnt lgkmcnt(0)
  code.w.push_back(0xbf8a0000);  // s_barrier
  for (u32 k = 0; k < 6; k++) {
    code.SMov(kM0, kLiteral, (reads[k].type << 16) | reads[k].address);
    code.VMov(Out(k), 254);  // v_mov_b32 vk, lds_direct
  }
  code.SMov(kM0, kLiteral, (reads[6].type << 16) | reads[6].address);
  code.Vop2(0x25, Out(6), 254, In(1));  // v_add_i32 v26, lds_direct, v2
  code.SMov(kM0, kLiteral, (reads[7].type << 16) | reads[7].address);
  code.Vop3(0x143, Out(7), V(In(2)), 136, 254);  // v_mad_u32_u24 .., 8, lds
  ASSERT_TRUE(RunKernel(code, l, isa, /*lds_granules=*/1));
  for (u32 g = 0; g < kGroups; g++) {
    const u32* lds = &l.in[0][g * kWave];  // 64 dwords; the rest reads 0
    const auto load = [&](u32 address, u32 type) -> u32 {
      const u32 word = address / 4 < kWave ? lds[address / 4] : 0;
      const u32 byte = (word >> ((address & 3) * 8)) & 0xff;
      const u32 half = (word >> ((address & 2) * 8)) & 0xffff;
      switch (type) {
        case 0:
          return byte;
        case 1:
          return half;
        case 4:
          return (byte ^ 0x80u) - 0x80u;
        case 5:
          return (half ^ 0x8000u) - 0x8000u;
        default:
          return word;
      }
    };
    for (u32 i = 0; i < kWave; i++) {
      const u32 lane = g * kWave + i;
      for (u32 k = 0; k < 6; k++)
        EXPECT_EQ(l.out[k][lane], load(reads[k].address, reads[k].type))
            << "read " << k << " lane " << i;
      EXPECT_EQ(l.out[6][lane], load(reads[6].address, 2) + l.in[1][lane])
          << "add lane " << i;
      EXPECT_EQ(l.out[7][lane], l.in[2][lane] * 8u + load(reads[7].address, 3))
          << "mad lane " << i;
    }
  }
}

TEST(GcnExecLdsDirect, BaseReadsM0AddressAndType) {
  REQUIRE_GPU();
  LdsDirectCase(IsaMode::kBase);
}

TEST(GcnExecLdsDirect, NeoReadsM0AddressAndType) {
  REQUIRE_GPU();
  LdsDirectCase(IsaMode::kNeo);
}

}  // namespace
