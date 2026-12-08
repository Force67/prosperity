// Runs vector ALU instructions through the GCN -> SPIR-V translator on the
// GPU and compares every lane against a CPU reference: the 64-bit float ops
// (on host Float64 and on the 32-bit integer emulation), the 64-bit compares
// with their constant and modifier rules, the divide helpers, and the
// remaining VALU ops (SAD family, frexp, legacy log/exp, M0-relative moves).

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

constexpr u32 kGroups = 8;
constexpr u32 kLanes = 64 * kGroups;
constexpr u32 kInSlots = 8;
constexpr u32 kOutSlots = 8;
constexpr u32 kInVgpr = 1;    // inputs land in v1..v8
constexpr u32 kOutVgpr = 20;  // results are stored from v20..v27
constexpr u32 kParamSgpr = 4;  // s4..s7: per-dispatch scalar parameters

u32 V(u32 n) {
  return 256 + n;
}
u32 In(u32 slot) {
  return kInVgpr + slot;
}
u32 Out(u32 slot) {
  return kOutVgpr + slot;
}

constexpr u32 kVcc = 106, kM0 = 124, kLiteral = 255;

// --- a little GCN (GFX7) encoder ---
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
  void Vop3(u32 op,
            u32 vdst,
            u32 s0,
            u32 s1 = 0,
            u32 s2 = 0,
            u32 abs = 0,
            u32 neg = 0,
            bool clamp = false,
            u32 omod = 0) {
    w.push_back((0x34u << 26) | ((op & 0x1ff) << 17) | ((op >> 9) << 16) |
                (u32(clamp) << 11) | (abs << 8) | vdst);
    w.push_back(s0 | (s1 << 9) | (s2 << 18) | (omod << 27) | (neg << 29));
  }
  void Vop3b(u32 op, u32 vdst, u32 sdst, u32 s0, u32 s1, u32 s2, u32 neg = 0) {
    w.push_back((0x34u << 26) | (op << 17) | (sdst << 8) | vdst);
    w.push_back(s0 | (s1 << 9) | (s2 << 18) | (neg << 29));
  }
  void Vopc(u32 op, u32 src0, u32 vsrc1, u32 literal = 0) {
    w.push_back((0x3eu << 25) | (op << 17) | (vsrc1 << 9) | src0);
    if (src0 == kLiteral)
      w.push_back(literal);
  }
  void SMov(u32 sdst, u32 src, u32 literal = 0) {
    w.push_back((0x17du << 23) | (sdst << 16) | (0x03u << 8) | src);
    if (src == kLiteral)
      w.push_back(literal);
  }
  // A lane mask in s[mask:mask+1] (or VCC) as 0/1 in a VGPR.
  void MaskToVgpr(u32 vdst, u32 mask) { Vop3(0x100, vdst, 128, 129, mask); }
  void VMov(u32 vdst, u32 src, u32 literal = 0) { Vop1(0x01, vdst, src, literal); }
};

// --- dispatch harness ---
struct Gpu {
  bool ready = false;
  gpu::render::Renderer* renderer = nullptr;
  bool native_f64 = false;
};

Gpu& Device() {
  static Gpu gpu = [] {
    Gpu g;
    options::Init();
    auto& renderer = gpu::render::DefaultRenderer();
    g.ready = gpu::render::Init(renderer);
    g.renderer = &renderer;
    g.native_f64 = gpu::gcn::HostFloat64();
    return g;
  }();
  return gpu;
}

// Each dispatch gets its own guest buffer (one per 64 KiB page): the
// renderer caches what it has seen of guest memory, and these tests rewrite
// inputs from the CPU without the write tracking a real guest runs under.
using Buffer = u32[kInSlots + kOutSlots][kLanes];
constexpr u32 kBufferPool = 320;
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
  u32 params[4] = {};
};

// Runs `body` (which reads v1.., writes v20..) over kLanes lanes. Returns
// false when the translator declined the kernel.
bool RunKernel(const Code& body,
         Lanes& lanes,
         gpu::gcn::IsaMode isa = gpu::gcn::IsaMode::kBase) {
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
                                                 .num_thread_x = 64,
                                                 .num_thread_y = 1,
                                                 .num_thread_z = 1,
                                                 .user_sgpr = 8,
                                                 .tgid_enable = 1,
                                                 .lds_dwords = 0}));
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
  for (u32 i = 0; i < 4; i++)
    ci.user_data[kParamSgpr + i] = lanes.params[i];
  Gpu& gpu = Device();
  if (!gpu::render::Dispatch(*gpu.renderer, ci) ||
      !gpu::render::FlushCsWrites(*gpu.renderer) ||
      !gpu::render::SettleGuestWrites(resource.base, sizeof(g_buffer), "test"))
    return false;
  std::memcpy(lanes.out, g_buffer[kInSlots], sizeof(lanes.out));
  return true;
}

// Runs once per float64 implementation the device offers.
void ForEachF64Mode(const std::function<void(const char*)>& fn) {
  Gpu& gpu = Device();
  const bool was = gpu::gcn::HostFloat64();
  gpu::gcn::SetHostFloat64(false);
  fn("emulated");
  if (gpu.native_f64) {
    gpu::gcn::SetHostFloat64(true);
    fn("native");
  }
  gpu::gcn::SetHostFloat64(was);
}

#define REQUIRE_GPU()                          \
  do {                                         \
    if (!Device().ready)                       \
      GTEST_SKIP() << "A Vulkan device is required"; \
  } while (0)

// --- values ---
u64 D2U(double d) {
  return base::BitCast<u64>(d);
}
double U2D(u64 u) {
  return base::BitCast<double>(u);
}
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
  // A double with a random exponent over the whole range, sign and mantissa.
  u64 AnyDouble() {
    const u64 r = Next();
    switch (r & 7) {
      case 0:  // around 1
        return (r & 0x800fffffffffffffull) |
               (static_cast<u64>(1013 + (Next() % 20)) << 52);
      case 1:  // denormal or near it
        return (r & 0x800fffffffffffffull) |
               (static_cast<u64>(Next() % 3) << 52);
      case 2:  // huge
        return (r & 0x800fffffffffffffull) |
               (static_cast<u64>(2030 + (Next() % 17)) << 52);
      default:
        return (r & 0x800fffffffffffffull) |
               (static_cast<u64>(Next() % 2047) << 52);
    }
  }
  u32 AnyFloat() {
    const u32 r = Next32();
    switch (r & 3) {
      case 0:
        return (r & 0x807fffffu) | ((122u + (Next32() % 10)) << 23);
      case 1:
        return (r & 0x807fffffu) | ((Next32() % 3) << 23);
      default:
        return (r & 0x807fffffu) | ((Next32() % 255) << 23);
    }
  }
};

const u64 kEdge64[] = {
    0x0000000000000000ull, 0x8000000000000000ull, 0x0000000000000001ull,
    0x000fffffffffffffull, 0x0010000000000000ull, 0x3ff0000000000000ull,
    0xbff0000000000000ull, 0x3ff8000000000000ull, 0x4000000000000000ull,
    0x7fefffffffffffffull, 0xffefffffffffffffull, 0x7ff0000000000000ull,
    0xfff0000000000000ull, 0x7ff8000000000000ull, 0x7ff4000000000000ull,
    0x400921fb54442d18ull, 0x3fe0000000000000ull, 0xbfe0000000000000ull,
    0x4330000000000001ull, 0x3fefffffffffffffull, 0xc1e0000000000000ull,
    0x41dfffffffc00000ull, 0x41efffffffe00000ull, 0x41f0000000000000ull,
    0xc00c000000000000ull, 0x4004000000000000ull, 0x0000000000000003ull,
    0x7fe0000000000000ull, 0x3cb0000000000000ull, 0xbcb0000000000000ull,
    0x433fffffffffffffull, 0xc3e0000000000000ull, 0x8008000000000000ull,
};
constexpr u32 kNumEdge64 = sizeof(kEdge64) / sizeof(kEdge64[0]);

const u32 kEdge32[] = {
    0x00000000, 0x80000000, 0x00000001, 0x007fffff, 0x00800000, 0x3f800000,
    0xbf800000, 0x3fc00000, 0x40000000, 0x7f7fffff, 0xff7fffff, 0x7f800000,
    0xff800000, 0x7fc00000, 0x7fa00000, 0x40490fdb, 0x3f000000, 0xbf000000,
    0x4b000001, 0x3f7fffff, 0xcf000000, 0x4effffff, 0x4f7fffff, 0x4f800000,
    0xc0600000, 0x40200000, 0x437f0000, 0x43800000, 0xc2fe0000, 0xc2fc0000,
    0x3f000001, 0x40400000,
};
constexpr u32 kNumEdge32 = sizeof(kEdge32) / sizeof(kEdge32[0]);

void Set64(Lanes& l, u32 slot, u32 lane, u64 v) {
  l.in[slot][lane] = static_cast<u32>(v);
  l.in[slot + 1][lane] = static_cast<u32>(v >> 32);
}
u64 Get64(const Lanes& l, u32 slot, u32 lane) {
  return l.out[slot][lane] | (static_cast<u64>(l.out[slot + 1][lane]) << 32);
}
u64 In64(const Lanes& l, u32 slot, u32 lane) {
  return l.in[slot][lane] | (static_cast<u64>(l.in[slot + 1][lane]) << 32);
}

bool IsNan64(u64 v) {
  return (v & 0x7fffffffffffffffull) > 0x7ff0000000000000ull;
}
bool IsNan32(u32 v) {
  return (v & 0x7fffffffu) > 0x7f800000u;
}
u64 Quiet64(u64 v) {
  return v | 0x0008000000000000ull;
}

// Bit-exact, except that a NaN only has to be a NaN (and, with `payload`,
// the quieted input NaN the ISA says propagates).
std::string Hex(u64 v) {
  char text[24];
  std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(v));
  return text;
}

::testing::AssertionResult Same64(u64 got, u64 want) {
  if (got == want || (IsNan64(got) && IsNan64(want)))
    return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
         << "got " << Hex(got) << " (" << U2D(got) << ") want " << Hex(want)
         << " (" << U2D(want) << ")";
}
::testing::AssertionResult Same32(u32 got, u32 want) {
  if (got == want || (IsNan32(got) && IsNan32(want)))
    return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
         << "got " << Hex(got) << " (" << U2F(got) << ") want " << Hex(want)
         << " (" << U2F(want) << ")";
}
// Within `ulps` units in the last place (same sign, finite), or identical.
::testing::AssertionResult Near64(u64 got, u64 want, u64 ulps) {
  if (Same64(got, want))
    return ::testing::AssertionSuccess();
  const bool finite = (got & 0x7ff0000000000000ull) != 0x7ff0000000000000ull &&
                      (want & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
  if (finite && (got >> 63) == (want >> 63)) {
    const u64 d = got > want ? got - want : want - got;
    if (d <= ulps)
      return ::testing::AssertionSuccess();
  }
  return ::testing::AssertionFailure()
         << "got " << Hex(got) << " (" << U2D(got) << ") want " << Hex(want)
         << " (" << U2D(want) << ")";
}
::testing::AssertionResult Near32(u32 got, u32 want, u32 ulps) {
  if (Same32(got, want))
    return ::testing::AssertionSuccess();
  const bool finite = (got & 0x7f800000u) != 0x7f800000u &&
                      (want & 0x7f800000u) != 0x7f800000u;
  if (finite && (got >> 31) == (want >> 31)) {
    const u32 d = got > want ? got - want : want - got;
    if (d <= ulps)
      return ::testing::AssertionSuccess();
  }
  return ::testing::AssertionFailure()
         << "got " << Hex(got) << " (" << U2F(got) << ") want " << Hex(want)
         << " (" << U2F(want) << ")";
}

// Pairs from the edge table first, then random doubles.
void FillPairs64(Lanes& l, u32 slot_a, u32 slot_b, Rng& rng) {
  for (u32 i = 0; i < kLanes; i++) {
    u64 a, b;
    if (i < kNumEdge64 * 12) {
      a = kEdge64[i % kNumEdge64];
      b = kEdge64[(i / kNumEdge64 + i) % kNumEdge64];
    } else {
      a = rng.AnyDouble();
      b = rng.AnyDouble();
    }
    Set64(l, slot_a, i, a);
    Set64(l, slot_b, i, b);
  }
}

// --- CPU references (GCN semantics) ---
u64 RefMinMax(u64 a, u64 b, bool is_max) {
  if (IsNan64(a))
    return b;
  if (IsNan64(b))
    return a;
  const double x = U2D(a), y = U2D(b);
  if (x == 0 && y == 0) {
    const bool a_neg = a >> 63;
    return (is_max ? !a_neg : a_neg) ? a : b;
  }
  return (is_max ? x > y : x < y) ? a : b;
}

u32 RefCvtI32(double x) {
  if (std::isnan(x))
    return 0;
  if (x >= 2147483648.0)
    return 0x7fffffff;
  if (x <= -2147483648.0)
    return 0x80000000;
  return static_cast<u32>(static_cast<i32>(std::trunc(x)));
}
u32 RefCvtU32(double x) {
  if (std::isnan(x) || x <= 0)
    return 0;
  if (x >= 4294967296.0)
    return 0xffffffff;
  return static_cast<u32>(std::trunc(x));
}

u64 RefFract(u64 a) {
  const double x = U2D(a);
  if (std::isnan(x) || std::isinf(x))
    return 0x7ff8000000000000ull;
  double r = x - std::floor(x);
  if (r > U2D(0x3fefffffffffffffull))
    r = U2D(0x3fefffffffffffffull);
  return D2U(r);
}

int ExpField64(u64 v) {
  return static_cast<int>((v >> 52) & 0x7ff);
}

// divWouldBeDenorm with a quad-precision quotient.
bool QuotientDenorm64(double n, double d) {
  if (n == 0 || d == 0 || !std::isfinite(n) || !std::isfinite(d))
    return false;
  const double q = static_cast<double>(static_cast<long double>(n) /
                                       static_cast<long double>(d));
  return q != 0 && std::fpclassify(q) == FP_SUBNORMAL;
}

struct DivScaleRef {
  u64 value;
  bool vcc;
};
DivScaleRef RefDivScale64(u64 s0, u64 s1, u64 s2) {
  const double d0 = U2D(s0), d1 = U2D(s1), d2 = U2D(s2);
  const auto up = [&] { return D2U(std::ldexp(d0, 128)); };
  if (d2 == 0 || d1 == 0)
    return {0x7ff8000000000000ull, false};
  const int e1 = ExpField64(s1), e2 = ExpField64(s2);
  const bool d_denorm = std::fpclassify(d1) == FP_SUBNORMAL;
  const bool r_denorm =
      e1 == 2046 || (e1 == 2045 && (s1 & 0x000fffffffffffffull));
  const bool q_denorm = QuotientDenorm64(d2, d1);
  if (e2 - e1 >= 768)
    return {d0 == d1 ? up() : s0, true};
  if (d_denorm)
    return {up(), false};
  if (r_denorm && q_denorm)  // the denominator scales down (see translator)
    return {d0 == d1 ? D2U(std::ldexp(d0, -128)) : s0, true};
  if (r_denorm)
    return {D2U(std::ldexp(d0, -128)), false};
  if (q_denorm)
    return {d0 == d2 ? up() : s0, true};
  if (e2 <= 53)
    return {up(), false};
  return {s0, false};
}

u64 RefDivFixup64(u64 s0, u64 s1, u64 s2) {
  const double d1 = U2D(s1), d2 = U2D(s2);
  const u64 sign = (s1 ^ s2) & 0x8000000000000000ull;
  if (IsNan64(s2))
    return Quiet64(s2);
  if (IsNan64(s1))
    return Quiet64(s1);
  if ((d1 == 0 && d2 == 0) || (std::isinf(d1) && std::isinf(d2)))
    return 0xfff8000000000000ull;
  if (d1 == 0 || std::isinf(d2))
    return sign | 0x7ff0000000000000ull;
  if (std::isinf(d1) || d2 == 0)
    return sign;
  if (ExpField64(s2) - ExpField64(s1) < -1075)
    return sign;
  if (IsNan64(s0))  // an overflowed quotient
    return sign | 0x7ff0000000000000ull;
  return sign | (s0 & 0x7fffffffffffffffull);
}

// --- tests ---

TEST(GcnExecF64, Arithmetic) {
  REQUIRE_GPU();
  ForEachF64Mode([](const char* mode) {
    Rng rng;
    Lanes l;
    FillPairs64(l, 0, 2, rng);
    for (u32 i = 0; i < kLanes; i++) {
      // fma addends: random, the negated rounded product (cancellation),
      // or an edge value.
      const double p = U2D(In64(l, 0, i)) * U2D(In64(l, 2, i));
      u64 c = rng.AnyDouble();
      if (i % 3 == 1)
        c = D2U(-p) ^ (rng.Next() & 3);
      if (i % 5 == 2)
        c = kEdge64[rng.Next() % kNumEdge64];
      Set64(l, 4, i, c);
      l.in[6][i] = static_cast<u32>(static_cast<i32>(rng.Next() % 2400) - 1200);
      if (i % 7 == 0)
        l.in[6][i] = static_cast<u32>(rng.Next());
    }
    Code c;
    c.Vop3(0x164, Out(0), V(In(0)), V(In(2)));                   // add
    c.Vop3(0x165, Out(2), V(In(0)), V(In(2)));                   // mul
    c.Vop3(0x14c, Out(4), V(In(0)), V(In(2)), V(In(4)));         // fma
    c.Vop3(0x168, Out(6), V(In(4)), V(In(6)));                   // ldexp
    ASSERT_TRUE(RunKernel(c, l)) << mode;
    for (u32 i = 0; i < kLanes; i++) {
      const u64 a = In64(l, 0, i), b = In64(l, 2, i), cc = In64(l, 4, i);
      const i32 n = static_cast<i32>(l.in[6][i]);
      EXPECT_TRUE(Same64(Get64(l, 0, i), D2U(U2D(a) + U2D(b))))
          << mode << " add lane " << i;
      EXPECT_TRUE(Same64(Get64(l, 2, i), D2U(U2D(a) * U2D(b))))
          << mode << " mul lane " << i;
      EXPECT_TRUE(Same64(Get64(l, 4, i), D2U(std::fma(U2D(a), U2D(b), U2D(cc)))))
          << mode << " fma lane " << i << std::hex << " " << a << " " << b
          << " " << cc;
      EXPECT_TRUE(Same64(Get64(l, 6, i), D2U(std::ldexp(U2D(cc), n))))
          << mode << " ldexp lane " << i << " n " << n;
    }
  });
}

TEST(GcnExecF64, NanPropagationAndModifiers) {
  REQUIRE_GPU();
  ForEachF64Mode([](const char* mode) {
    Rng rng;
    Lanes l;
    FillPairs64(l, 0, 2, rng);
    Code c;
    // add with |a| and -b; mul with -|a|; omod x2 and clamp on add.
    c.Vop3(0x164, Out(0), V(In(0)), V(In(2)), 0, /*abs=*/1, /*neg=*/2);
    c.Vop3(0x165, Out(2), V(In(0)), V(In(2)), 0, 1, 1);
    c.Vop3(0x164, Out(4), V(In(0)), V(In(2)), 0, 0, 0, /*clamp=*/true, 1);
    c.Vop3(0x164, Out(6), V(In(0)), 242);  // + 1.0 inline constant (double)
    ASSERT_TRUE(RunKernel(c, l)) << mode;
    for (u32 i = 0; i < kLanes; i++) {
      const u64 a = In64(l, 0, i), b = In64(l, 2, i);
      const double abs_a = std::fabs(U2D(a));
      EXPECT_TRUE(Same64(Get64(l, 0, i), D2U(abs_a + -U2D(b))))
          << mode << " lane " << i;
      EXPECT_TRUE(Same64(Get64(l, 2, i), D2U(-abs_a * U2D(b))))
          << mode << " lane " << i;
      double sum = U2D(a) + U2D(b);
      sum = std::ldexp(sum, 1);
      const u64 clamped = std::isnan(sum)  ? 0
                          : sum < 0 || (sum == 0 && std::signbit(sum)) ? 0
                          : sum > 1        ? D2U(1.0)
                                           : D2U(sum);
      EXPECT_TRUE(Same64(Get64(l, 4, i), clamped)) << mode << " lane " << i;
      EXPECT_TRUE(Same64(Get64(l, 6, i), D2U(U2D(a) + 1.0)))
          << mode << " lane " << i;
      // A NaN operand comes back quieted, a first, as the ISA propagates it.
      if (IsNan64(a) && std::string(mode) == "emulated")
        EXPECT_EQ(Get64(l, 6, i), Quiet64(a)) << "lane " << i;
    }
  });
}

TEST(GcnExecF64, MinMaxRoundingAndConversions) {
  REQUIRE_GPU();
  ForEachF64Mode([](const char* mode) {
    Rng rng;
    Lanes l;
    FillPairs64(l, 0, 2, rng);
    for (u32 i = 0; i < kLanes; i++) {
      // Halfway and near-integer values for the rounding ops.
      if (i % 4 == 3) {
        const double h = static_cast<double>(static_cast<i64>(rng.Next() % 2001) -
                                             1000) * 0.5;
        Set64(l, 0, i, D2U(h));
      }
      l.in[4][i] = i < kNumEdge32 ? kEdge32[i] : rng.AnyFloat();
      l.in[5][i] = rng.Next32();
    }
    Code c;
    c.Vop3(0x166, Out(0), V(In(0)), V(In(2)));  // min
    c.Vop3(0x167, Out(2), V(In(0)), V(In(2)));  // max
    c.Vop1(0x17, Out(4), V(In(0)));             // trunc
    c.Vop1(0x18, Out(6), V(In(2)));             // ceil (on b)
    ASSERT_TRUE(RunKernel(c, l)) << mode;
    for (u32 i = 0; i < kLanes; i++) {
      const u64 a = In64(l, 0, i), b = In64(l, 2, i);
      EXPECT_TRUE(Same64(Get64(l, 0, i), RefMinMax(a, b, false)))
          << mode << " min lane " << i;
      EXPECT_TRUE(Same64(Get64(l, 2, i), RefMinMax(a, b, true)))
          << mode << " max lane " << i;
      EXPECT_TRUE(Same64(Get64(l, 4, i), D2U(std::trunc(U2D(a)))))
          << mode << " trunc lane " << i;
      EXPECT_TRUE(Same64(Get64(l, 6, i), D2U(std::ceil(U2D(b)))))
          << mode << " ceil lane " << i;
    }
    Code d;
    d.Vop1(0x19, Out(0), V(In(0)));  // rndne
    d.Vop1(0x1a, Out(2), V(In(0)));  // floor
    d.Vop1(0x3e, Out(4), V(In(0)));  // fract
    d.Vop1(0x0f, Out(6), V(In(0)));  // cvt_f32_f64
    ASSERT_TRUE(RunKernel(d, l)) << mode;
    for (u32 i = 0; i < kLanes; i++) {
      const u64 a = In64(l, 0, i);
      EXPECT_TRUE(Same64(Get64(l, 0, i), D2U(std::nearbyint(U2D(a)))))
          << mode << " rndne lane " << i;
      EXPECT_TRUE(Same64(Get64(l, 2, i), D2U(std::floor(U2D(a)))))
          << mode << " floor lane " << i;
      EXPECT_TRUE(Same64(Get64(l, 4, i), RefFract(a)))
          << mode << " fract lane " << i << std::hex << " " << a;
      EXPECT_TRUE(Same32(l.out[6][i], F2U(static_cast<float>(U2D(a)))))
          << mode << " cvt_f32_f64 lane " << i << std::hex << " " << a;
    }
    Code e;
    e.Vop1(0x10, Out(0), V(In(4)));  // cvt_f64_f32
    e.Vop1(0x04, Out(2), V(In(5)));  // cvt_f64_i32
    e.Vop1(0x16, Out(4), V(In(5)));  // cvt_f64_u32
    e.Vop1(0x03, Out(6), V(In(0)));  // cvt_i32_f64
    e.Vop1(0x15, Out(7), V(In(2)));  // cvt_u32_f64
    ASSERT_TRUE(RunKernel(e, l)) << mode;
    for (u32 i = 0; i < kLanes; i++) {
      const float f = U2F(l.in[4][i]);
      EXPECT_TRUE(Same64(Get64(l, 0, i), D2U(static_cast<double>(f))))
          << mode << " cvt_f64_f32 lane " << i;
      if (IsNan32(l.in[4][i]))
        EXPECT_EQ(Get64(l, 0, i) & 0x0008000000000000ull,
                  0x0008000000000000ull);
      EXPECT_EQ(Get64(l, 2, i),
                D2U(static_cast<double>(static_cast<i32>(l.in[5][i]))));
      EXPECT_EQ(Get64(l, 4, i), D2U(static_cast<double>(l.in[5][i])));
      EXPECT_EQ(l.out[6][i], RefCvtI32(U2D(In64(l, 0, i))))
          << mode << " cvt_i32_f64 lane " << i;
      EXPECT_EQ(l.out[7][i], RefCvtU32(U2D(In64(l, 2, i))))
          << mode << " cvt_u32_f64 lane " << i;
    }
  });
}

TEST(GcnExecF64, FrexpAndClass) {
  REQUIRE_GPU();
  ForEachF64Mode([](const char* mode) {
    Rng rng;
    Lanes l;
    FillPairs64(l, 0, 2, rng);
    for (u32 i = 0; i < kLanes; i++)
      l.in[4][i] = static_cast<u32>(rng.Next()) & 0x3ff;
    Code c;
    c.Vop1(0x3c, Out(0), V(In(0)));  // frexp_exp_i32_f64
    c.Vop1(0x3d, Out(2), V(In(0)));  // frexp_mant_f64
    c.Vopc(0xa8, V(In(0)), In(4));   // v_cmp_class_f64 vcc
    c.MaskToVgpr(Out(4), kVcc);
    c.Vop3(0xa8, 20 + 0, V(In(0)), V(In(4)), 0, 1);  // |x| class into s20
    c.MaskToVgpr(Out(5), 20);
    ASSERT_TRUE(RunKernel(c, l)) << mode;
    for (u32 i = 0; i < kLanes; i++) {
      const u64 a = In64(l, 0, i);
      const double x = U2D(a);
      int e = 0;
      const double m = std::frexp(x, &e);
      if (std::isnan(x) || std::isinf(x)) {
        EXPECT_EQ(l.out[0][i], 0u) << mode << " lane " << i;
        EXPECT_TRUE(Same64(Get64(l, 2, i), a)) << mode << " lane " << i;
      } else {
        EXPECT_EQ(static_cast<i32>(l.out[0][i]), x == 0 ? 0 : e)
            << mode << " frexp_exp lane " << i << std::hex << " " << a;
        EXPECT_TRUE(Same64(Get64(l, 2, i), D2U(m)))
            << mode << " frexp_mant lane " << i << std::hex << " " << a;
      }
      const auto cls = [](u64 v) {
        const bool neg = v >> 63;
        const int ex = ExpField64(v);
        const u64 frac = v & 0x000fffffffffffffull;
        if (ex == 2047 && frac)
          return (frac & 0x0008000000000000ull) ? 1 : 0;
        if (ex == 2047)
          return neg ? 2 : 9;
        if (ex)
          return neg ? 3 : 8;
        if (frac)
          return neg ? 4 : 7;
        return neg ? 5 : 6;
      };
      const u32 mask = l.in[4][i];
      EXPECT_EQ(l.out[4][i], (mask >> cls(a)) & 1) << mode << " lane " << i;
      EXPECT_EQ(l.out[5][i], (mask >> cls(a & 0x7fffffffffffffffull)) & 1)
          << mode << " lane " << i;
    }
  });
}

// v_div_scale / v_rcp / v_fma / v_div_fmas / v_div_fixup as LLVM chains
// them for an f64 division: the quotient has to come out correctly rounded.
TEST(GcnExecF64, DivisionSequence) {
  REQUIRE_GPU();
  ForEachF64Mode([](const char* mode) {
    Rng rng;
    Lanes l;
    FillPairs64(l, 0, 2, rng);  // x = a, y = b
    for (u32 i = 0; i < kLanes; i++) {
      if (i % 9 == 4) {  // quotients near the denormal/overflow edges
        Set64(l, 0, i, D2U(std::ldexp(1.0 + (rng.Next() % 1000) / 999.0,
                                      -1000 - static_cast<int>(rng.Next() % 60))));
        Set64(l, 2, i, D2U(std::ldexp(1.0 + (rng.Next() % 1000) / 999.0,
                                      30 + static_cast<int>(rng.Next() % 60))));
      }
    }
    const u32 x = V(In(0)), y = V(In(2));
    const u32 ds0 = 30, rcp = 32, f0 = 34, f1 = 36, f2 = 38, ds1 = 40, f3 = 42,
              mul = 44, f4 = 46, fmas = 48;
    Code c;
    c.Vop3b(0x16e, ds0, kVcc, y, y, x);
    c.Vop1(0x2f, rcp, V(ds0));
    c.Vop3(0x14c, f0, V(ds0), V(rcp), 242, 0, 1);  // fma(-ds0, rcp, 1.0)
    c.Vop3(0x14c, f1, V(rcp), V(f0), V(rcp));
    c.Vop3(0x14c, f2, V(ds0), V(f1), 242, 0, 1);
    c.Vop3b(0x16e, ds1, kVcc, x, y, x);
    c.Vop3(0x14c, f3, V(f1), V(f2), V(f1));
    c.Vop3(0x165, mul, V(ds1), V(f3));
    c.Vop3(0x14c, f4, V(ds0), V(mul), V(ds1), 0, 1);
    c.Vop3(0x170, fmas, V(f4), V(f3), V(mul));
    c.Vop3(0x160, Out(0), V(fmas), y, x);
    // The scale step on its own, both forms, with VCC.
    c.Vop3b(0x16e, Out(2), 20, x, y, x);
    c.MaskToVgpr(Out(4), 20);
    c.Vop3b(0x16e, Out(5), 22, y, y, x);
    c.MaskToVgpr(Out(7), 22);
    ASSERT_TRUE(RunKernel(c, l)) << mode;
    u32 off_by_one = 0;
    for (u32 i = 0; i < kLanes; i++) {
      const u64 a = In64(l, 0, i), b = In64(l, 2, i);
      const u64 want = D2U(U2D(a) / U2D(b));
      EXPECT_TRUE(Near64(Get64(l, 0, i), want, 1))
          << mode << " lane " << i << std::hex << " " << a << " / " << b;
      if (Get64(l, 0, i) != want && !IsNan64(want)) {
        off_by_one++;
        ADD_FAILURE() << mode << " inexact lane " << i << " " << Hex(a)
                      << " / " << Hex(b) << " got " << Hex(Get64(l, 0, i))
                      << " want " << Hex(want);
      }
      const DivScaleRef n = RefDivScale64(a, b, a);
      EXPECT_TRUE(Same64(Get64(l, 2, i), n.value))
          << mode << " div_scale num lane " << i << std::hex << " " << a
          << " " << b;
      EXPECT_EQ(l.out[4][i], n.vcc ? 1u : 0u) << mode << " lane " << i;
      const DivScaleRef d = RefDivScale64(b, b, a);
      EXPECT_TRUE(Same64(Get64(l, 5, i), d.value))
          << mode << " div_scale den lane " << i;
      EXPECT_EQ(l.out[7][i], d.vcc ? 1u : 0u) << mode << " lane " << i;
    }
    EXPECT_EQ(off_by_one, 0u) << mode << " quotients not correctly rounded";
  });
}

TEST(GcnExecF64, DivFixupAndFmas) {
  REQUIRE_GPU();
  ForEachF64Mode([](const char* mode) {
    Rng rng;
    Lanes l;
    FillPairs64(l, 0, 2, rng);
    for (u32 i = 0; i < kLanes; i++) {
      Set64(l, 4, i, i % 3 ? rng.AnyDouble() : kEdge64[i % kNumEdge64]);
      l.in[6][i] = i & 1;
    }
    Code c;
    c.Vop3(0x160, Out(0), V(In(4)), V(In(0)), V(In(2)));
    // VCC per lane from v7, then div_fmas.
    c.Vopc(0xc5, 128, In(6));  // v_cmp_ne_u32 vcc, 0, v7
    c.Vop3(0x170, Out(2), V(In(0)), V(In(2)), V(In(4)));
    ASSERT_TRUE(RunKernel(c, l)) << mode;
    for (u32 i = 0; i < kLanes; i++) {
      const u64 a = In64(l, 0, i), b = In64(l, 2, i), cc = In64(l, 4, i);
      EXPECT_TRUE(Same64(Get64(l, 0, i), RefDivFixup64(cc, a, b)))
          << mode << " fixup lane " << i << std::hex << " " << cc << " " << a
          << " " << b;
      double r = std::fma(U2D(a), U2D(b), U2D(cc));
      if (l.in[6][i])
        r = std::ldexp(r, ExpField64(cc) > 1023 ? 128 : -128);
      EXPECT_TRUE(Same64(Get64(l, 2, i), D2U(r))) << mode << " fmas lane " << i;
    }
  });
}

TEST(GcnExecF64, ReciprocalAndRoots) {
  REQUIRE_GPU();
  ForEachF64Mode([](const char* mode) {
    Rng rng;
    Lanes l;
    FillPairs64(l, 0, 2, rng);
    Code c;
    c.Vop1(0x2f, Out(0), V(In(0)));  // rcp
    c.Vop1(0x31, Out(2), V(In(0)));  // rsq
    c.Vop1(0x34, Out(4), V(In(0)));  // sqrt
    c.Vop1(0x30, Out(6), V(In(0)));  // rcp_clamp
    ASSERT_TRUE(RunKernel(c, l)) << mode;
    for (u32 i = 0; i < kLanes; i++) {
      const u64 a = In64(l, 0, i);
      const double x = U2D(a);
      // The hardware ops are approximations; these are held to 2 ulps
      // (denormal results to an absolute 2^-1074 * 4).
      EXPECT_TRUE(Near64(Get64(l, 0, i), D2U(1.0 / x), 2))
          << mode << " rcp lane " << i << std::hex << " " << a;
      if (x < 0 && !std::isnan(x) && x != 0)
        EXPECT_TRUE(IsNan64(Get64(l, 2, i)) && IsNan64(Get64(l, 4, i)))
            << mode << " lane " << i;
      else {
        EXPECT_TRUE(Near64(Get64(l, 2, i), D2U(1.0 / std::sqrt(x)), 2))
            << mode << " rsq lane " << i << std::hex << " " << a;
        EXPECT_TRUE(Near64(Get64(l, 4, i), D2U(std::sqrt(x)), 2))
            << mode << " sqrt lane " << i << std::hex << " " << a;
      }
      double rc = 1.0 / x;
      if (std::isinf(rc))
        rc = std::copysign(U2D(0x7fefffffffffffffull), rc);
      EXPECT_TRUE(Near64(Get64(l, 6, i), D2U(rc), 2))
          << mode << " rcp_clamp lane " << i;
    }
  });
}

TEST(GcnExecF64, TrigPreop) {
  REQUIRE_GPU();
  // 2/pi, 1201 fractional bits.
  static const char kHex[] =
      "0145f306dc9c882a53f84eafa3ea69bb81b6c52b3278872083fca2c757bd778ac36e48dc"
      "74849ba5c00c925dd413a32439fc3bd63962534e7dd1046bea5d768909d338e04d68bef"
      "c827323ac7306a673e93908bf177bf250763ff12fffbc0b301fde5e2316b414da3eda6c"
      "fd9e4f96136e9e8c7ecd3cbfd45aea4f758fd7cbe2f67a0e73ef14a525d4d7f6bf623f1"
      "aba10ac06608df8f6";
  // Bit k of the constant (k = 0 is the least significant).
  const auto bit = [](i32 k) -> u64 {
    if (k < 0)
      return 0;
    const size_t n = sizeof(kHex) - 1;
    const size_t digit = n - 1 - static_cast<size_t>(k / 4);
    if (static_cast<i32>(digit) < 0 || digit >= n)
      return 0;
    const char ch = kHex[digit];
    const u32 v = ch <= '9' ? ch - '0' : ch - 'a' + 10;
    return (v >> (k % 4)) & 1;
  };
  ForEachF64Mode([&](const char* mode) {
    Rng rng;
    Lanes l;
    for (u32 i = 0; i < kLanes; i++) {
      Set64(l, 0, i, i < kNumEdge64 ? kEdge64[i] : rng.AnyDouble());
      l.in[2][i] = i % 33;
    }
    Code c;
    c.Vop3(0x174, Out(0), V(In(0)), V(In(2)));
    ASSERT_TRUE(RunKernel(c, l)) << mode;
    for (u32 i = 0; i < kLanes; i++) {
      const u64 a = In64(l, 0, i);
      const int ex = ExpField64(a);
      i32 shift = static_cast<i32>(l.in[2][i] & 31) * 53;
      if (ex > 1077)
        shift += ex - 1077;
      u64 m = 0;
      for (i32 k = 0; k < 53; k++)
        m |= bit(1148 - shift + k) << k;
      int scale = -53 - shift;
      if (ex >= 1968)
        scale += 128;
      const u64 want = D2U(std::ldexp(static_cast<double>(m), scale));
      EXPECT_TRUE(Same64(Get64(l, 0, i), want))
          << mode << " lane " << i << std::hex << " " << a << " seg "
          << l.in[2][i];
    }
  });
}

// Every f64/i64/u64 predicate in VOPC and VOP3 form, with 64-bit inline
// constants, a literal and VOP3 neg/abs.
TEST(GcnExecCompare64, PredicatesAndOperands) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  FillPairs64(l, 0, 2, rng);
  for (u32 i = 0; i < kLanes; i++) {
    // Integers near the constants too.
    if (i % 5 == 0)
      Set64(l, 2, i, static_cast<u64>(static_cast<i64>(rng.Next() % 21) - 10));
    if (i % 11 == 0)
      Set64(l, 0, i, In64(l, 2, i));
  }
  const auto fpred = [](u32 p, double a, double b) {
    const bool un = std::isnan(a) || std::isnan(b);
    switch (p) {
      case 0: return false;
      case 1: return a < b;
      case 2: return a == b;
      case 3: return a <= b;
      case 4: return a > b;
      case 5: return !un && a != b;
      case 6: return a >= b;
      case 7: return !un;
      case 8: return un;
      case 9: return un || a < b;
      case 10: return un || a == b;
      case 11: return un || a <= b;
      case 12: return un || a > b;
      case 13: return a != b;
      case 14: return un || a >= b;
      default: return true;
    }
  };
  const auto ipred = [](u32 p, auto a, auto b) {
    switch (p) {
      case 0: return false;
      case 1: return a < b;
      case 2: return a == b;
      case 3: return a <= b;
      case 4: return a > b;
      case 5: return a != b;
      case 6: return a >= b;
      default: return true;
    }
  };
  // Operand forms for src0: VGPR pair, float inline 1.0 (double), int -3,
  // literal (high dword for doubles, extended dword for integers).
  struct Form {
    u32 field, literal;
    u64 f64_value, i64_value, u64_value;
  };
  const Form forms[] = {
      {V(In(0)), 0, 0, 0, 0},
      {242, 0, 0x3ff0000000000000ull, 0x3ff0000000000000ull,
       0x3ff0000000000000ull},
      {195, 0, 0xfffffffffffffffdull, 0xfffffffffffffffdull,
       0xfffffffffffffffdull},
      {kLiteral, 0xc0490000u, 0xc049000000000000ull, 0xffffffffc0490000ull,
       0xc0490000ull},
  };
  for (u32 base_op : {0x20u, 0x60u, 0xa0u, 0xe0u}) {
    const u32 count = base_op < 0x80 ? 16 : 8;
    for (u32 p = 0; p < count; p++) {
      const u32 op = base_op + p;
      for (const Form& form : forms) {
        Code c;
        // VOPC (VCC) and its cmpx-free VOP3 twin into s20, plus VOP3 with
        // neg on src0 and abs on src1 (float compares only).
        c.Vopc(op, form.field, In(2), form.literal);
        c.MaskToVgpr(Out(0), kVcc);
        if (form.field != kLiteral) {
          c.Vop3(op, 20, form.field, V(In(2)));
          c.MaskToVgpr(Out(1), 20);
          c.Vop3(op, 22, form.field, V(In(2)), 0, /*abs=*/2, /*neg=*/1);
          c.MaskToVgpr(Out(2), 22);
        }
        ASSERT_TRUE(RunKernel(c, l)) << std::hex << op;
        for (u32 i = 0; i < kLanes; i++) {
          const u64 a = form.field == V(In(0)) ? In64(l, 0, i)
                        : base_op < 0x80       ? form.f64_value
                        : base_op < 0xc0       ? form.i64_value
                                               : form.u64_value;
          const u64 b = In64(l, 2, i);
          bool want, want_mod;
          if (base_op < 0x80) {
            want = fpred(p, U2D(a), U2D(b));
            want_mod = fpred(p, -U2D(a), std::fabs(U2D(b)));
          } else if (base_op == 0xa0) {
            want = want_mod = ipred(p, static_cast<i64>(a), static_cast<i64>(b));
          } else {
            want = want_mod = ipred(p, a, b);
          }
          EXPECT_EQ(l.out[0][i], want ? 1u : 0u)
              << std::hex << "op " << op << " src0 " << form.field << " lane "
              << std::dec << i;
          if (form.field != kLiteral) {
            EXPECT_EQ(l.out[1][i], want ? 1u : 0u)
                << std::hex << "vop3 op " << op << " lane " << std::dec << i;
            EXPECT_EQ(l.out[2][i], want_mod ? 1u : 0u)
                << std::hex << "vop3 neg/abs op " << op << " lane " << std::dec
                << i;
          }
        }
      }
    }
  }
}

// --- 32-bit ops ---

TEST(GcnExecValu, DivideF32Sequence) {
  REQUIRE_GPU();
  Rng rng;
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = i < kNumEdge32 * 8 ? kEdge32[i % kNumEdge32] : rng.AnyFloat();
    l.in[1][i] = i < kNumEdge32 * 8 ? kEdge32[(i / kNumEdge32 + i) % kNumEdge32]
                                    : rng.AnyFloat();
  }
  const u32 x = V(In(0)), y = V(In(1));
  const u32 dn = 30, nm = 31, rcp = 32, f0 = 33, f1 = 34, mul = 35, f2 = 36,
            f3 = 37, f4 = 38, fmas = 39;
  Code c;
  c.Vop3b(0x16d, dn, 20, y, y, x);
  c.Vop3b(0x16d, nm, kVcc, x, y, x);
  c.Vop1(0x2a, rcp, V(dn));
  c.Vop3(0x14b, f0, V(dn), V(rcp), 242, 0, 1);
  c.Vop3(0x14b, f1, V(f0), V(rcp), V(rcp));
  c.Vop3(0x108, mul, V(nm), V(f1));
  c.Vop3(0x14b, f2, V(dn), V(mul), V(nm), 0, 1);
  c.Vop3(0x14b, f3, V(f2), V(f1), V(mul));
  c.Vop3(0x14b, f4, V(dn), V(f3), V(nm), 0, 1);
  c.Vop3(0x16f, fmas, V(f4), V(f1), V(f3));
  c.Vop3(0x15f, Out(0), V(fmas), y, x);
  c.VMov(Out(1), V(nm));
  c.MaskToVgpr(Out(2), kVcc);
  ASSERT_TRUE(RunKernel(c, l));
  for (u32 i = 0; i < kLanes; i++) {
    const float a = U2F(l.in[0][i]), b = U2F(l.in[1][i]);
    const float q = a / b;
    // The chain passes through f32 denormals when an operand, the quotient
    // or 1/b is one; LLVM brackets it with a denormal-mode s_setreg that is
    // not modelled, and the host flushes f32 denormals. Those lanes are not
    // checked.
    const bool denorm_io = std::fpclassify(a) == FP_SUBNORMAL ||
                           std::fpclassify(b) == FP_SUBNORMAL ||
                           std::fpclassify(q) == FP_SUBNORMAL ||
                           std::fabs(b) >= 0x1p126f;
    if (!denorm_io)
      EXPECT_TRUE(Near32(l.out[0][i], F2U(q), 1))
          << "lane " << i << " " << a << " / " << b;
  }
}

TEST(GcnExecValu, DivFixupF32Specials) {
  REQUIRE_GPU();
  Lanes l;
  Rng rng;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = rng.AnyFloat();
    l.in[1][i] = kEdge32[i % kNumEdge32];
    l.in[2][i] = kEdge32[(i / kNumEdge32 + 3 * i) % kNumEdge32];
  }
  Code c;
  c.Vop3(0x15f, Out(0), V(In(0)), V(In(1)), V(In(2)));
  ASSERT_TRUE(RunKernel(c, l));
  for (u32 i = 0; i < kLanes; i++) {
    const u32 s0 = l.in[0][i], s1 = l.in[1][i], s2 = l.in[2][i];
    const float d1 = U2F(s1), d2 = U2F(s2);
    const u32 sign = (s1 ^ s2) & 0x80000000u;
    u32 want;
    const int e1 = (s1 >> 23) & 0xff, e2 = (s2 >> 23) & 0xff;
    if (IsNan32(s2))
      want = s2 | 0x400000;
    else if (IsNan32(s1))
      want = s1 | 0x400000;
    else if ((d1 == 0 && d2 == 0) || (std::isinf(d1) && std::isinf(d2)))
      want = 0xffc00000;
    else if (d1 == 0 || std::isinf(d2))
      want = sign | 0x7f800000;
    else if (std::isinf(d1) || d2 == 0)
      want = sign;
    else if (e2 - e1 < -150)
      want = sign;
    else if (IsNan32(s0))
      want = sign | 0x7f800000;
    else
      want = sign | (s0 & 0x7fffffff);
    EXPECT_EQ(l.out[0][i], want) << std::hex << "lane " << i << " " << s0
                                 << " " << s1 << " " << s2;
  }
}

TEST(GcnExecValu, ConversionsFrexpFract) {
  REQUIRE_GPU();
  Lanes l;
  Rng rng;
  for (u32 i = 0; i < kLanes; i++)
    l.in[0][i] = i < kNumEdge32 ? kEdge32[i] : rng.AnyFloat();
  Code c;
  c.Vop1(0x07, Out(0), V(In(0)));  // cvt_u32_f32
  c.Vop1(0x08, Out(1), V(In(0)));  // cvt_i32_f32
  c.Vop1(0x0d, Out(2), V(In(0)));  // cvt_flr_i32_f32
  c.Vop1(0x0c, Out(3), V(In(0)));  // cvt_rpi_i32_f32
  c.Vop1(0x3f, Out(4), V(In(0)));  // frexp_exp_i32_f32
  c.Vop1(0x40, Out(5), V(In(0)));  // frexp_mant_f32
  c.Vop1(0x20, Out(6), V(In(0)));  // fract_f32
  c.Vop1(0x09, Out(7), V(In(0)));  // mov_fed_b32
  c.Vop1(0x41, 0, 0);              // clrexcp
  ASSERT_TRUE(RunKernel(c, l));
  const auto sat_i32 = [](double v, u32 nan) -> u32 {
    if (std::isnan(v))
      return nan;
    if (v >= 2147483648.0)
      return 0x7fffffff;
    if (v <= -2147483648.0)
      return 0x80000000;
    return static_cast<u32>(static_cast<i32>(v));
  };
  for (u32 i = 0; i < kLanes; i++) {
    const u32 bits = l.in[0][i];
    const float f = U2F(bits);
    const u32 nan_sat = (bits >> 31) ? 0x80000000u : 0x7fffffffu;
    EXPECT_EQ(l.out[0][i], RefCvtU32(std::trunc(f))) << "lane " << i;
    EXPECT_EQ(l.out[1][i], sat_i32(std::trunc(f), 0)) << "lane " << i;
    EXPECT_EQ(l.out[2][i], sat_i32(std::floor(f), nan_sat)) << "lane " << i;
    EXPECT_EQ(l.out[3][i], sat_i32(std::floor(f + 0.5f), nan_sat))
        << "lane " << i;
    const int e = (bits >> 23) & 0xff;
    if (e == 0xff) {
      EXPECT_EQ(l.out[4][i], 0u);
      EXPECT_TRUE(Same32(l.out[5][i], bits));
    } else if (e == 0) {  // denormals read as zero
      EXPECT_EQ(l.out[4][i], 0u);
      EXPECT_EQ(l.out[5][i], bits & 0x80000000u);
    } else {
      int fe;
      const float m = std::frexp(f, &fe);
      EXPECT_EQ(static_cast<i32>(l.out[4][i]), fe) << "lane " << i;
      EXPECT_EQ(l.out[5][i], F2U(m)) << "lane " << i;
    }
    if (std::isnan(f) || std::isinf(f)) {
      EXPECT_TRUE(IsNan32(l.out[6][i])) << "lane " << i;
    } else if (std::fpclassify(f) != FP_SUBNORMAL) {
      const float fr = std::fmin(f - std::floor(f), U2F(0x3f7fffff));
      EXPECT_EQ(l.out[6][i], F2U(fr)) << std::hex << "lane " << i << " " << bits;
    }
    EXPECT_EQ(l.out[7][i], bits);
  }
}

TEST(GcnExecValu, LegacyLogExpAndMullit) {
  REQUIRE_GPU();
  Lanes l;
  Rng rng;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = i < kNumEdge32 ? kEdge32[i] : rng.AnyFloat();
    l.in[1][i] = F2U(static_cast<float>(static_cast<i32>(rng.Next() % 400) -
                                        200) *
                     0.7f);
    l.in[2][i] = rng.AnyFloat();
    l.in[3][i] = kEdge32[(i * 7) % kNumEdge32];
  }
  Code c;
  c.Vop1(0x45, Out(0), V(In(0)));  // log_legacy
  c.Vop1(0x46, Out(1), V(In(1)));  // exp_legacy
  c.Vop3(0x150, Out(2), V(In(0)), V(In(2)), V(In(3)));  // mullit
  ASSERT_TRUE(RunKernel(c, l));
  for (u32 i = 0; i < kLanes; i++) {
    const u32 bits = l.in[0][i];
    const float f = U2F(bits);
    if (std::isnan(f))
      EXPECT_TRUE(IsNan32(l.out[0][i]));
    else if ((bits & 0x7f800000) == 0)
      EXPECT_EQ(l.out[0][i], 0xff800000u) << "lane " << i;
    else if (f < 0)
      EXPECT_EQ(l.out[0][i], 0xffc00000u) << "lane " << i;
    else if (f >= 0.5f && f <= 2.0f)  // Vulkan: absolute error 2^-21 here
      EXPECT_NEAR(U2F(l.out[0][i]), std::log2(f), 1.0 / (1 << 21))
          << "lane " << i;
    else
      EXPECT_TRUE(Near32(l.out[0][i], F2U(std::log2(f)), 3)) << "lane " << i;
    const float x = U2F(l.in[1][i]);
    if (x < -126)
      EXPECT_EQ(l.out[1][i], 0u) << "lane " << i;
    else  // Vulkan: 3 + 2|x| ulp
      EXPECT_TRUE(Near32(l.out[1][i], F2U(std::exp2(x)),
                         3 + 2 * static_cast<u32>(std::fabs(x)) + 2))
          << "lane " << i;
    const float a = U2F(l.in[0][i]), b = U2F(l.in[2][i]), g = U2F(l.in[3][i]);
    float want = -3.402823466e+38f;
    if (g > 0)
      want = (a == 0 || b == 0) ? 0.0f : a * b;
    // Denormal products depend on the host's f32 denormal mode.
    if (std::fpclassify(want) != FP_SUBNORMAL &&
        std::fpclassify(a) != FP_SUBNORMAL &&
        std::fpclassify(b) != FP_SUBNORMAL && std::fpclassify(g) != FP_SUBNORMAL)
      EXPECT_TRUE(Same32(l.out[2][i], F2U(want))) << "lane " << i;
  }
}

u32 Sad8(u32 a, u32 b, u32 acc, bool masked) {
  for (u32 k = 0; k < 4; k++) {
    const u32 x = (a >> (8 * k)) & 0xff, y = (b >> (8 * k)) & 0xff;
    if (!masked || y)
      acc += x > y ? x - y : y - x;
  }
  return acc;
}

TEST(GcnExecValu, SadFamily) {
  REQUIRE_GPU();
  Lanes l;
  Rng rng;
  for (u32 i = 0; i < kLanes; i++)
    for (u32 s = 0; s < 6; s++)
      l.in[s][i] = rng.Next32() & (i % 3 ? 0xffffffffu : 0xff00ff00u);
  Code c;
  c.Vop3(0x15a, Out(0), V(In(0)), V(In(1)), V(In(2)));  // sad_u8
  c.Vop3(0x15b, Out(1), V(In(0)), V(In(1)), V(In(2)));  // sad_hi_u8
  c.Vop3(0x15c, Out(2), V(In(0)), V(In(1)), V(In(2)));  // sad_u16
  c.Vop3(0x171, Out(3), V(In(0)), V(In(1)), V(In(2)));  // msad_u8
  c.Vop3(0x172, Out(4), V(In(0)), V(In(2)), V(In(4)));  // qsad_pk (S0, S2: 64)
  c.Vop3(0x173, Out(6), V(In(0)), V(In(2)), V(In(4)));  // mqsad_pk
  ASSERT_TRUE(RunKernel(c, l));
  Code d;
  d.Vop3(0x175, Out(0), V(In(0)), V(In(2)), V(In(2)));  // mqsad_u32 (S2: 128)
  d.Vop2(0x2c, Out(4), V(In(0)), In(5));  // cvt_pkaccum_u8_f32 into v24
  Lanes m = l;
  for (u32 i = 0; i < kLanes; i++)
    m.in[0][i] = F2U(static_cast<float>(rng.Next() % 600) * 0.5f - 20.0f);
  ASSERT_TRUE(RunKernel(d, m));
  for (u32 i = 0; i < kLanes; i++) {
    const u32 a = l.in[0][i], b = l.in[1][i], acc = l.in[2][i];
    EXPECT_EQ(l.out[0][i], Sad8(a, b, acc, false)) << "lane " << i;
    EXPECT_EQ(l.out[1][i], (Sad8(a, b, 0, false) << 16) + acc) << "lane " << i;
    const u32 s16 = acc + ((a & 0xffff) > (b & 0xffff)
                               ? (a & 0xffff) - (b & 0xffff)
                               : (b & 0xffff) - (a & 0xffff)) +
                    ((a >> 16) > (b >> 16) ? (a >> 16) - (b >> 16)
                                           : (b >> 16) - (a >> 16));
    EXPECT_EQ(l.out[2][i], s16) << "lane " << i;
    EXPECT_EQ(l.out[3][i], Sad8(a, b, acc, true)) << "lane " << i;
    const u64 s0 = l.in[0][i] | (static_cast<u64>(l.in[1][i]) << 32);
    const u32 ref = l.in[2][i];
    const u64 acc64 = l.in[4][i] | (static_cast<u64>(l.in[5][i]) << 32);
    for (u32 masked = 0; masked < 2; masked++) {
      u64 want = 0;
      for (u32 k = 0; k < 4; k++) {
        const u32 win = static_cast<u32>(s0 >> (8 * k));
        const u32 lane_acc = static_cast<u32>(acc64 >> (16 * k)) & 0xffff;
        want |= static_cast<u64>(Sad8(win, ref, lane_acc, masked) & 0xffff)
                << (16 * k);
      }
      const u32 slot = masked ? 6 : 4;
      EXPECT_EQ(l.out[slot][i] | (static_cast<u64>(l.out[slot + 1][i]) << 32),
                want)
          << (masked ? "mqsad_pk" : "qsad_pk") << " lane " << i;
    }
    // mqsad_u32: accumulators are v3..v6 (S2 = v[3:6]).
    const u64 m0 = m.in[0][i] | (static_cast<u64>(m.in[1][i]) << 32);
    for (u32 k = 0; k < 4; k++)
      EXPECT_EQ(m.out[k][i],
                Sad8(static_cast<u32>(m0 >> (8 * k)), m.in[2][i],
                     m.in[2 + k][i], true))
          << "mqsad_u32 k " << k << " lane " << i;
    const float f = U2F(m.in[0][i]);
    const u32 byte = std::isnan(f) ? 0
                     : f <= 0     ? 0
                     : f >= 255   ? 255
                                  : static_cast<u32>(std::nearbyint(f));
    const u32 sh = (m.in[5][i] & 3) * 8;
    EXPECT_EQ(m.out[4][i] & (0xffu << sh), byte << sh) << "lane " << i;
  }
}

// M0-relative moves with M0 from a user SGPR, so the translator cannot see it.
TEST(GcnExecValu, MovrelWithRuntimeM0) {
  REQUIRE_GPU();
  for (u32 m0 : {0u, 1u, 3u}) {
    Lanes l;
    for (u32 i = 0; i < kLanes; i++)
      for (u32 s = 0; s < 8; s++)
        l.in[s][i] = (s << 24) | i;
    l.params[0] = m0;
    Code c;
    c.SMov(kM0, kParamSgpr);
    for (u32 k = 0; k < 8; k++)
      c.VMov(Out(k), 128);
    c.Vop1(0x43, Out(0), V(In(0)));                  // movrels v20, v[1+m0]
    c.Vop3(0x1c3, Out(1), V(In(1)));                 // VOP3 movrels
    c.Vop1(0x42, Out(3), V(In(7)));                  // movreld v[23+m0], v8
    ASSERT_TRUE(RunKernel(c, l));
    for (u32 i = 0; i < kLanes; i++) {
      EXPECT_EQ(l.out[0][i], l.in[m0][i]) << "m0 " << m0;
      EXPECT_EQ(l.out[1][i], l.in[1 + m0][i]) << "m0 " << m0;
      EXPECT_EQ(l.out[3 + m0][i], l.in[7][i]) << "m0 " << m0;
    }
  }
}

TEST(GcnExecNeo, DivFixupF16AndSatPack) {
  REQUIRE_GPU();
  const u16 edge16[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xbc00,
                        0x3e00, 0x4000, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00,
                        0x7d00, 0x4248};
  constexpr u32 n16 = sizeof(edge16) / sizeof(edge16[0]);
  Lanes l;
  Rng rng;
  for (u32 i = 0; i < kLanes; i++) {
    l.in[0][i] = rng.Next32() & 0x7bff7bff;
    l.in[1][i] = edge16[i % n16];
    l.in[2][i] = edge16[(i / n16 + i) % n16];
    l.in[3][i] = rng.Next32();
  }
  Code c;
  c.Vop3(0x35f, Out(0), V(In(0)), V(In(1)), V(In(2)));
  c.Vop3(0x1e2, Out(1), V(In(3)));  // v_sat_pk_u8_i16 (VOP3)
  ASSERT_TRUE(RunKernel(c, l, gpu::gcn::IsaMode::kNeo));
  for (u32 i = 0; i < kLanes; i++) {
    const u32 s0 = l.in[0][i] & 0xffff, s1 = l.in[1][i], s2 = l.in[2][i];
    const auto nan = [](u32 h) { return (h & 0x7fff) > 0x7c00; };
    const auto inf = [](u32 h) { return (h & 0x7fff) == 0x7c00; };
    const auto zero = [](u32 h) { return (h & 0x7fff) == 0; };
    const u32 sign = (s1 ^ s2) & 0x8000;
    u32 want;
    if (nan(s2))
      want = s2 | 0x200;
    else if (nan(s1))
      want = s1 | 0x200;
    else if ((zero(s1) && zero(s2)) || (inf(s1) && inf(s2)))
      want = 0xfe00;
    else if (zero(s1) || inf(s2))
      want = sign | 0x7c00;
    else if (inf(s1) || zero(s2))
      want = sign;
    else
      want = sign | (s0 & 0x7fff);
    EXPECT_EQ(l.out[0][i] & 0xffff, want)
        << std::hex << "lane " << i << " " << s0 << " " << s1 << " " << s2;
    const auto sat = [](u32 h) -> u32 {
      const i32 v = static_cast<i16>(h);
      return v <= 0 ? 0 : v >= 255 ? 255 : static_cast<u32>(v);
    };
    EXPECT_EQ(l.out[1][i] & 0xffff,
              sat(l.in[3][i] & 0xffff) | (sat(l.in[3][i] >> 16) << 8))
        << "lane " << i;
  }
}


// v_interp_p1ll_f16 + v_interp_p2_f16 on both halves of a packed attribute:
// the low half varies along x (vertex 1), the high half along y (vertex 2),
// so each covered pixel's colour follows from its barycentrics.
TEST(GcnExecNeo, InterpolatesPackedHalfAttributes) {
  REQUIRE_GPU();
  if (!gpu::render::Device().caps().fragment_barycentric)
    GTEST_SKIP() << "Fragment barycentrics are required";
  auto& renderer = *Device().renderer;
  const auto mov_lit = [](u32 vdst) { return (0x3fu << 25) | (vdst << 17) | (1u << 9) | 255u; };
  const auto cmp_eq = [](u32 constant) {  // v_cmp_eq_u32 vcc, constant, v0
    return (0x3eu << 25) | (0xc2u << 17) | (0u << 9) | (128u + constant);
  };
  const auto cndmask = [](u32 vdst, u32 a, u32 b) {  // vcc ? b : a
    return (vdst << 17) | (b << 9) | (256u + a);
  };
  // Packed halves per vertex: lo = 0.25 / 0.75 / 0.25, hi = 0.125 / 0.125 /
  // 0.875.
  constexpr u32 kP0 = 0x30003400, kP1 = 0x30003a00, kP2 = 0x3b003400;
  alignas(256) static u32 vs[4096];
  const u32 vs_code[] = {
      mov_lit(1), F2U(-1.0f), mov_lit(2), F2U(1.0f),  //
      cmp_eq(1), cndmask(4, 1, 2),                     // x
      cmp_eq(2), cndmask(5, 1, 2),                     // y
      mov_lit(6), kP0, mov_lit(7), kP1, mov_lit(8), kP2,
      cmp_eq(1), cndmask(9, 6, 7), cmp_eq(2), cndmask(9, 9, 8),
      mov_lit(10), F2U(1.0f), mov_lit(11), 0u,
      0xf80008cf, 4u | (5u << 8) | (11u << 16) | (10u << 24),  // pos0
      0xf800020f, 9u | (9u << 8) | (9u << 16) | (9u << 24),    // param0
      0xbf810000};
  std::memcpy(vs, vs_code, sizeof(vs_code));
  const auto interp = [](u32 op, u32 vdst, bool high, u32 s1, u32 s2) {
    return base::Vector<u32>{(0x34u << 26) | ((op & 0x1ff) << 17) |
                                 ((op >> 9) << 16) | vdst,
                             (high ? 1u << 8 : 0u) | (s1 << 9) | (s2 << 18)};
  };
  alignas(256) static u32 ps[4096];
  base::Vector<u32> ps_code;
  for (const auto& w : {interp(0x342, 2, false, V(0), 0),
                        interp(0x35a, 3, false, V(1), V(2)),
                        interp(0x342, 4, true, V(0), 0),
                        interp(0x35a, 5, true, V(1), V(4))})
    for (u32 x : w)
      ps_code.push_back(x);
  for (u32 x : {(0x3fu << 25) | (6u << 17) | (0x0bu << 9) | V(3),
                (0x3fu << 25) | (7u << 17) | (0x0bu << 9) | V(5),
                (0x3fu << 25) | (8u << 17) | (0x01u << 9) | 128u,
                (0x3fu << 25) | (9u << 17) | (0x01u << 9) | 242u, 0xf800080fu,
                6u | (7u << 8) | (8u << 16) | (9u << 24), 0xbf810000u})
    ps_code.push_back(x);
  std::memcpy(ps, ps_code.data(), ps_code.size() * 4);
  const u32 user_data[32] = {};
  const u32 in_cntl[32] = {0};
  static gpu::gcn::Recompiled program;
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kNeo);
  program = gpu::gcn::Recompile({.vs_code = vs,
                                 .ps_code = ps,
                                 .vs_user_data = user_data,
                                 .ps_user_data = user_data,
                                 .ps_input_ena = 0x2,
                                 .ps_in_cntl = in_cntl,
                                 .ps_num_interp = 1});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  ASSERT_TRUE(program.ok);
  alignas(65536) static base::Array<u8, 65536> target{};
  gpu::render::DrawInfo draw;
  draw.recomp = &program;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  draw.prim_type = 4;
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
  const u8* pixels = slot.readback->mapped();
  // Which way the rows run is the renderer's business: find the covered
  // half, then hold every covered pixel to the reference.
  u32 covered = 0, bottom_rows = 0;
  for (u32 y = 0; y < 16; y++)
    for (u32 x = 0; x < 16; x++)
      if (pixels[(y * 16 + x) * 4 + 3]) {
        covered++;
        bottom_rows += y < 8;
      }
  ASSERT_GT(covered, 100u);
  const bool flipped = bottom_rows < covered / 2;
  u32 checked = 0;
  for (u32 y = 0; y < 16; y++) {
    for (u32 x = 0; x < 16; x++) {
      const u8* p = &pixels[(y * 16 + x) * 4];
      if (!p[3])
        continue;
      const float i = (x + 0.5f) / 16.0f;
      const float j = ((flipped ? 15 - y : y) + 0.5f) / 16.0f;
      if (i + j >= 1.0f)
        continue;  // edge pixels; coverage there is the rasterizer's call
      const float red = 0.25f + 0.5f * i, green = 0.125f + 0.75f * j;
      EXPECT_NEAR(p[0], red * 255.0f, 1.5f) << x << "," << y;
      EXPECT_NEAR(p[1], green * 255.0f, 1.5f) << x << "," << y;
      checked++;
    }
  }
  EXPECT_GT(checked, 100u);
}

}  // namespace

namespace {
// A half from a float exactly representable in half (normal or zero).
u32 ExactHalf(float f) {
  const u32 u = F2U(f);
  const u32 sign = (u >> 16) & 0x8000;
  if ((u & 0x7fffffff) == 0)
    return sign;
  const i32 exp = static_cast<i32>((u >> 23) & 0xff) - 127 + 15;
  return sign | (static_cast<u32>(exp) << 10) | ((u >> 13) & 0x3ff);
}
float HalfValue(u32 h) {
  const u32 e = (h >> 10) & 0x1f, m = h & 0x3ff;
  const float mag = e ? std::ldexp(1.0f + m / 1024.0f, int(e) - 15)
                      : std::ldexp(m / 1024.0f, -14);
  return (h & 0x8000) ? -mag : mag;
}
}  // namespace

// Output and input modifiers that used to be declined: v_cvt_pkrtz_f16_f32
// with OMOD and clamp, the Neo v_pack_b32_f16 with clamp and v_cmp_class_f16
// with abs/neg on the classified value.
TEST(GcnExecModifiers, PkrtzOmodClampPackClampAndClassModifiers) {
  REQUIRE_GPU();
  Lanes l;
  for (u32 i = 0; i < kLanes; i++) {
    // n / 1024 for n in [-1024, 1024): doubled and clamped it stays exact.
    const float a = (static_cast<i32>(i * 37 % 2048) - 1024) / 1024.0f;
    const float b = (static_cast<i32>(i * 53 % 2048) - 1024) / 1024.0f;
    l.in[0][i] = F2U(a);
    l.in[1][i] = F2U(b);
    // Two halves in [-4, 4) for the pack, and a half for the class test.
    l.in[2][i] = ExactHalf((static_cast<i32>(i % 64) - 32) / 8.0f) |
                 (ExactHalf((static_cast<i32>(i * 7 % 64) - 32) / 8.0f) << 16);
    const u32 specials[] = {0x0000, 0x8000, 0x3c00, 0xbc00, 0x7c00,
                            0xfc00, 0x7e00, 0x0001, 0x8001, 0x3555};
    l.in[3][i] = specials[i % 10];
    l.in[4][i] = 0x3ff;  // every class bit
    l.in[5][i] = i % 2 ? 0x60 : 0x1c;  // +normal|+denorm|+zero | -normal..-zero
  }
  Code c;
  // v_cvt_pkrtz_f16_f32 (VOP3 0x12f) with clamp and OMOD *2.
  c.Vop3(0x12f, Out(0), V(In(0)), V(In(1)), 0, 0, 0, /*clamp=*/true, 1);
  ASSERT_TRUE(RunKernel(c, l));
  for (u32 i = 0; i < kLanes; i++) {
    const auto mod = [](float v) {
      return std::fmin(std::fmax(v * 2.0f, 0.0f), 1.0f);
    };
    const u32 want = ExactHalf(mod(U2F(l.in[0][i]))) |
                     (ExactHalf(mod(U2F(l.in[1][i]))) << 16);
    EXPECT_EQ(l.out[0][i], want) << "pkrtz lane " << i;
  }

  // Neo: v_pack_b32_f16 (0x311) plain and clamped; the clamped result is the
  // plain one with each half clamped to [0, 1].
  Code p;
  p.Vop3(0x311, Out(0), V(In(2)), V(In(2)) /* hi half via op_sel below */);
  p.Vop3(0x311, Out(1), V(In(2)), V(In(2)), 0, 0, 0, /*clamp=*/true);
  // v_cmp_class_f16 (Neo VOPC 0x8f) of the raw value, and of -|value| via a
  // VOP3 form with abs and neg on src0; then the class of -|value| computed
  // on the CPU's bits through the plain compare.
  p.Vop3(0x8f, 30, V(In(3)), V(In(5)));
  p.MaskToVgpr(Out(2), 30);
  p.Vop3(0x8f, 30, V(In(3)), V(In(5)), 0, /*abs=*/1, /*neg=*/1);
  p.MaskToVgpr(Out(3), 30);
  ASSERT_TRUE(RunKernel(p, l, gpu::gcn::IsaMode::kNeo));
  Lanes neg_abs = l;
  for (u32 i = 0; i < kLanes; i++)
    neg_abs.in[3][i] = l.in[3][i] | 0x8000;  // -|x|
  Code q;
  q.Vop3(0x8f, 30, V(In(3)), V(In(5)));
  q.MaskToVgpr(Out(3), 30);
  ASSERT_TRUE(RunKernel(q, neg_abs, gpu::gcn::IsaMode::kNeo));
  for (u32 i = 0; i < kLanes; i++) {
    const auto clamp01 = [](u32 h) {
      const float v = HalfValue(h);
      return v != v ? h : ExactHalf(std::fmin(std::fmax(v, 0.0f), 1.0f));
    };
    const u32 plain = l.out[0][i];
    EXPECT_EQ(l.out[1][i],
              clamp01(plain & 0xffff) | (clamp01(plain >> 16) << 16))
        << "pack clamp lane " << i;
    EXPECT_EQ(l.out[3][i], neg_abs.out[3][i]) << "class -|x| lane " << i;
  }
}
