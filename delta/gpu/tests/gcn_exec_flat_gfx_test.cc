// GPU execution tests for FLAT in vertex and pixel shaders: loads, stores
// and atomics through the draw's guest address map (the windows of guest
// memory the renderer stages around the user data's pointers, and those it
// learns from addresses earlier draws missed), each lane's result checked
// bit for bit against a CPU model of the Sea Islands pseudo-code. Every
// draw is 64 points, one vertex / one pixel per lane, as in
// gcn_exec_mem_test.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "base/arch.h"
#ifdef OS_LINUX
#include <sys/mman.h>
#endif

#include "base/containers/array.h"
#include "base/containers/vector.h"
#include "gpu/gcn/gcn_decode.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/render/command.h"
#include "gpu/render/compute/compute.h"
#include "gpu/render/device.h"
#include "gpu/render/draw/draw_recomp.h"
#include "gpu/render/frame.h"
#include "gpu/render/renderer.h"
#include "options/options.h"

// The PS4 command processor signals end-of-pipe through the kernel driver,
// which this binary does not link.
extern "C" void prosperity_gpu_end_of_pipe() {}
extern "C" void prosperity_gpu_end_of_pipe_ctx(u64) {}

namespace {

constexpr u32 kLanes = 64;
// Buffer layout in dwords: eight input regions of 64 then eight outputs.
constexpr u32 kRegion = kLanes;
constexpr u32 kInputs = 8;
constexpr u32 kBufferDwords = 2 * kInputs * kRegion;
constexpr u32 kOut = kInputs * kRegion;  // first output dword

using Buffer = base::Array<u32, kBufferDwords>;
using Inputs = base::Array<base::Array<u32, kLanes>, kInputs>;

u32 F2U(float f) {
  u32 u;
  std::memcpy(&u, &f, 4);
  return u;
}
float U2F(u32 u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
double U2D(u64 u) {
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

// A tiny GFX7 assembler for the encodings the tests need.
struct Asm {
  base::Vector<u32> w;
  void Vop1(u32 op, u32 vdst, u32 src0) {
    w.push_back((0x3fu << 25) | (vdst << 17) | (op << 9) | src0);
  }
  void Vop2(u32 op, u32 vdst, u32 src0, u32 vsrc1) {
    w.push_back((op << 25) | (vdst << 17) | (vsrc1 << 9) | src0);
  }
  void MovImm(u32 vdst, u32 imm) {
    Vop1(0x01, vdst, 255);
    w.push_back(imm);
  }
  void MovV(u32 vdst, u32 src) { Vop1(0x01, vdst, src); }
  void AddImm(u32 vdst, u32 vsrc, u32 imm) {  // v_add_i32 vdst, vcc, imm, vsrc
    Vop2(0x25, vdst, 255, vsrc);
    w.push_back(imm);
  }
  void M0(u32 imm) {
    w.push_back(0xbefc03ff);
    w.push_back(imm);
  }
  void Barrier() { w.push_back(0xbf8a0000); }
  void Ds(u32 op,
          u32 addr,
          u32 d0,
          u32 d1,
          u32 vdst,
          u32 offset0 = 0,
          u32 offset1 = 0,
          bool gds = false) {
    w.push_back((0x36u << 26) | (op << 18) | (u32(gds) << 17) |
                (offset1 << 8) | offset0);
    w.push_back(addr | (d0 << 8) | (d1 << 16) | (vdst << 24));
  }
  void Ds16(u32 op, u32 addr, u32 d0, u32 d1, u32 vdst, u32 offset16,
            bool gds = false) {
    Ds(op, addr, d0, d1, vdst, offset16 & 0xFF, offset16 >> 8, gds);
  }
  // offen, s[4*srsrc:4*srsrc+3] (default s[0:3]), soffset 0.
  void Mubuf(u32 op, u32 vaddr, u32 vdata, u32 offset, bool glc = false,
             u32 srsrc = 0) {
    w.push_back((0x38u << 26) | (op << 18) | (u32(glc) << 14) | (1u << 12) |
                offset);
    w.push_back(vaddr | (vdata << 8) | (srsrc << 16) | (128u << 24));
  }
  void Mtbuf(u32 op, u32 dfmt, u32 nfmt, u32 vaddr, u32 vdata, u32 offset) {
    w.push_back((0x3au << 26) | (nfmt << 23) | (dfmt << 19) | (op << 16) |
                (1u << 12) | offset);
    w.push_back(vaddr | (vdata << 8) | (128u << 24));
  }
  // EXEC = lanes below `n`; RestoreExec() sets all 64 again.
  void ExecBelow(u32 n) {
    w.push_back((0x3eu << 25) | (0xd4u << 17) | (0u << 9) | 255u);
    w.push_back(n);  // v_cmpx_gt_u32 n, v0
  }
  void RestoreExec() { w.push_back(0xbefe04c1); }
  void Flat(u32 op, u32 addr, u32 data, u32 vdst, bool glc = false) {
    w.push_back((0x37u << 26) | (op << 18) | (u32(glc) << 16));
    w.push_back(addr | (data << 8) | (vdst << 24));
  }
  // v[18:19] = buffer address (s[4:5]) + region * 256 + v[lane_bytes].
  void FlatAddress(u32 region, u32 lane_bytes) {
    AddImm(21, lane_bytes, region * kRegion * 4);
    Vop2(0x25, 18, 4, 21);  // v_add_i32 v18, vcc, s4, v21
    MovV(19, 5);
    Vop2(0x28, 19, 128, 19);  // v_addc_u32 v19, vcc, 0, v19, vcc
  }
};

// Never-reused memory of its own mapping, so no two runs share a resident
// range or an imported host page.
void* FreshPages(size_t bytes) {
#ifdef OS_LINUX
  // 64 KiB aligned, as host imports of guest pages are.
  constexpr size_t kAlign = 65536;
  void* p = mmap(nullptr, bytes + kAlign, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    return nullptr;
  return reinterpret_cast<void*>(
      (reinterpret_cast<uintptr_t>(p) + kAlign - 1) & ~(kAlign - 1));
#else
  return std::aligned_alloc(65536, (bytes + 65535) & ~size_t(65535));
#endif
}

// Where Run executes the kernel: one vertex / one pixel per lane of a
// 64-point draw (the vertex id, passed to the pixel shader as a flat
// attribute, stands in for the lane).
enum class Stage { kVs, kPs };

class GcnExecFlat : public testing::Test {
 public:
  static inline u32 dumped_ = 0;
  Stage stage = Stage::kVs;
  void SetUp() override {
    options::Init();
    if (!gpu::render::Init(gpu::render::DefaultRenderer()))
      GTEST_SKIP() << "A Vulkan device is required";
  }

  // The prologue, `body` and the epilogue described at Run, unterminated.
  static void Kernel(Asm& a, const Asm& body, u32 outputs) {
    a.Vop2(0x1a, 1, 130, 0);  // v_lshlrev_b32 v1, 2, v0
    a.Vop2(0x1a, 20, 131, 0);  // v_lshlrev_b32 v20, 3, v0
    for (u32 i = 0; i < kInputs; i++)
      a.Mubuf(0x0c, 1, 2 + i, i * kRegion * 4);
    a.M0(0);
    a.w.insert(a.w.end(), body.w.begin(), body.w.end());
    for (u32 i = 0; i < outputs; i++)
      a.Mubuf(0x1c, 1, 10 + i, (kInputs + i) * kRegion * 4);
  }

  static u32* Code(const Asm& a) {
    u32* code = static_cast<u32*>(FreshPages(4096 * 4));
    std::memset(code, 0, 4096 * 4);
    std::memcpy(code, a.w.data(), a.w.size() * 4);
    return code;
  }

  // Fills the inputs and poisons the outputs of one of a few rotating data
  // buffers.
  static u32* Data(const Inputs& in) {
    static u32* pool[8] = {};
    static u32 next = 0;
    u32*& buf = pool[next++ % 8];
    if (!buf)
      buf = static_cast<u32*>(FreshPages(65536));
    for (u32 r = 0; r < kInputs; r++)
      for (u32 l = 0; l < kLanes; l++)
        buf[r * kRegion + l] = in[r][l];
    for (u32 i = kOut; i < kBufferDwords; i++)
      buf[i] = 0xdeadbeef;
    const u64 base = reinterpret_cast<u64>(buf);
    gpu::render::CsNoteGuestWrites(base, base + kBufferDwords * 4);
    return buf;
  }

  // Run in a vertex or a pixel shader: 64 points on an 8x8 grid of pixels
  // two apart, vertex v drawn by pixel v.
  Buffer RunGfx(const Asm& body, const Inputs& in, u32 outputs) {
    const bool ps = stage == Stage::kPs;
    Asm vs, fs;
    if (ps) {
      fs.M0(0);
      fs.w.push_back(0xc8020002);  // v_interp_mov_f32 v0, p0, attr0.x
      fs.Vop1(0x07, 0, 256);       // v_cvt_u32_f32 v0, v0
      Kernel(fs, body, outputs);
    } else {
      Kernel(vs, body, outputs);
    }
    // Position ((2 * (v & 7) + .5) / 8 - 1, (2 * (v >> 3) + .5) / 8 - 1) in
    // a 16x16 target, and the vertex id as a float in param 0.
    vs.Vop2(0x1b, 40, 135, 0);  // v_and_b32 v40, 7, v0
    vs.Vop2(0x16, 41, 131, 0);  // v_lshrrev_b32 v41, 3, v0
    for (u32 r : {40u, 41u}) {
      vs.Vop1(0x06, r, 256 + r);  // v_cvt_f32_u32
      vs.Vop2(0x08, r, 255, r);   // v_mul_f32 0.25
      vs.w.push_back(F2U(0.25f));
      vs.Vop2(0x03, r, 255, r);   // v_add_f32 -0.9375
      vs.w.push_back(F2U(-0.9375f));
    }
    vs.MovImm(42, 0);
    vs.MovImm(43, F2U(1.f));
    vs.Vop1(0x06, 44, 256);  // v_cvt_f32_u32 v44, v0
    vs.w.push_back(0xf80008cf);  // exp pos0 v40, v41, v42, v43 done
    vs.w.push_back(40u | 41u << 8 | 42u << 16 | 43u << 24);
    vs.w.push_back(0xf8000201);  // exp param0 v44
    vs.w.push_back(44);
    vs.w.push_back(0xbf810000);
    fs.MovImm(30, F2U(1.f));
    fs.w.push_back(0xf800080f);  // exp mrt0 v30 x4 done
    fs.w.push_back(0x1e1e1e1e);
    fs.w.push_back(0xbf810000);

    const u32* vs_code = Code(vs);
    const u32* ps_code = Code(fs);
    u32* buf = Data(in);
    const u64 base = reinterpret_cast<u64>(buf);
    // s[0:3] and s[8:11] the buffer's V#, s[4:5] its address.
    u32 user_data[32] = {static_cast<u32>(base),
                         static_cast<u32>(base >> 32),
                         kBufferDwords * 4,
                         (4u << 15) | (4u << 12),
                         static_cast<u32>(base),
                         static_cast<u32>(base >> 32),
                         0,
                         0,
                         static_cast<u32>(base),
                         static_cast<u32>(base >> 32),
                         kBufferDwords * 4,
                         (4u << 15) | (4u << 12)};
    const u32 input_control[32] = {1u << 10};  // flat
    const auto previous = gpu::gcn::DefaultIsaMode();
    gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
    gpu::gcn::Recompiled& program = *new gpu::gcn::Recompiled(
        gpu::gcn::Recompile({.vs_code = vs_code,
                             .ps_code = ps_code,
                             .vs_user_data = user_data,
                             .ps_user_data = user_data,
                             .ps_input_ena = 0x2,
                             .ps_in_cntl = input_control,
                             .ps_num_interp = 1}));
    gpu::gcn::SetDefaultIsaMode(previous);
    Buffer out{};
    EXPECT_TRUE(program.ok);
    if (!program.ok)
      return out;
    if (const char* dir = std::getenv("GCN_EXEC_DUMP")) {
      for (const auto* spirv : {&program.vs_spirv, &program.fs_spirv}) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/%s_%u.spv", dir,
                      spirv == &program.vs_spirv ? "vs" : "fs", dumped_++);
        if (std::FILE* f = std::fopen(path, "wb")) {
          std::fwrite(spirv->data(), 4, spirv->size(), f);
          std::fclose(f);
        }
      }
    }
    gpu::render::DrawInfo draw;
    draw.recomp = &program;
    draw.vs_addr = reinterpret_cast<u64>(vs_code);
    draw.ps_addr = reinterpret_cast<u64>(ps_code);
    std::memcpy(draw.vs_user_data, user_data, sizeof(user_data));
    std::memcpy(draw.ps_user_data, user_data, sizeof(user_data));
    draw.prim_type = 1;
    draw.vertex_count = kLanes;
    for (const auto* bufs : {&program.vs_bufs, &program.ps_bufs})
      for (const auto& b : *bufs) {
        draw.bufs[b.binding] = {base, kBufferDwords * 4, 0};
        draw.num_bufs = std::max(draw.num_bufs, b.binding + 1);
      }
    alignas(65536) static base::Array<u8, 65536> target{};
    draw.rt_base = draw.mrt_base[0] = reinterpret_cast<u64>(target.data());
    draw.rt_w = draw.rt_h = 16;
    draw.mrt_count = draw.mrt_bound_mask = 1;
    draw.mrt_info[0] = 10u << 2;
    auto& renderer = gpu::render::DefaultRenderer();
    // As the command processor sets up: compute (and the guest writes the
    // draw publishes) records on the frame list.
    gpu::render::RecordComputeInFrame();
    gpu::render::BeginFrame(renderer);
    EXPECT_TRUE(gpu::render::DrawRecomp(renderer, draw));
    const u32 slot_index = gpu::render::g_frame.slot_idx;
    gpu::render::EndFrame(renderer, draw.rt_base);
    EXPECT_TRUE(gpu::render::Device().Wait(
        gpu::render::g_frame.slots[slot_index].submission));
    EXPECT_TRUE(gpu::render::FlushCsWrites(renderer) &&
                gpu::render::SettleGuestWrites(0, ~0ull >> 1, "test"));
    std::memcpy(out.data(), buf, sizeof(out));
    return out;
  }

  // Runs `body` between the common prologue (v0 lane, v1 = lane*4,
  // v20 = lane*8, v2..v9 = inputs 0..7, m0 = 0) and an epilogue storing
  // v10..v(10+outputs-1) to the output regions, in the stage under test.
  // Returns the whole buffer.
  Buffer Run(const Asm& body, const Inputs& in, u32 outputs) {
    return RunGfx(body, in, outputs);
  }
};

// Edge-heavy integer inputs.
u32 IntValue(u32 i) {
  static const u32 kEdge[] = {0,          1,          2,          0x7fffffff,
                              0x80000000, 0xffffffff, 0xfffffffe, 0x80000001,
                              100,        99,         101,        0x12345678};
  if (i < sizeof(kEdge) / 4)
    return kEdge[i];
  u32 x = i * 0x9e3779b9u;
  x ^= x >> 15;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  return (i & 3) == 0 ? x & 0xff : x;
}

const u32 kFloats[] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x00000001,
    0x807fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001,
    0xffc00000, 0x7f7fffff, 0x3fc00000, 0x00800000, 0x40490fdb,
};
constexpr u32 kNumFloats = sizeof(kFloats) / 4;

const u64 kDoubles[] = {
    0x0000000000000000ull, 0x8000000000000000ull, 0x3ff0000000000000ull,
    0xbff0000000000000ull, 0x0000000000000001ull, 0x800fffffffffffffull,
    0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff8000000000000ull,
    0x7ff0000000000001ull, 0xfff8000000000000ull, 0x7fefffffffffffffull,
    0x3ff8000000000000ull, 0x3ff0000000000001ull, 0x400921fb54442d18ull,
};
constexpr u32 kNumDoubles = sizeof(kDoubles) / 8;

// Sea Islands DS RMW pseudo-code on the low five opcode bits.
u32 DsRef32(u32 low, u32 old, u32 d0, u32 d1) {
  const auto i = [](u32 v) { return static_cast<i32>(v); };
  switch (low) {
    case 0x00:
      return old + d0;
    case 0x01:
      return old - d0;
    case 0x02:
      return d0 - old;
    case 0x03:
      return old >= d0 ? 0 : old + 1;
    case 0x04:
      return (old == 0 || old > d0) ? d0 : old - 1;
    case 0x05:
      return i(d0) < i(old) ? d0 : old;
    case 0x06:
      return i(d0) > i(old) ? d0 : old;
    case 0x07:
      return d0 < old ? d0 : old;
    case 0x08:
      return d0 > old ? d0 : old;
    case 0x09:
      return old & d0;
    case 0x0a:
      return old | d0;
    case 0x0b:
      return old ^ d0;
    case 0x0c:
      return (old & ~d0) | d1;
    case 0x0d:
      return d0;
    case 0x10:
      return old == d0 ? d1 : old;
    case 0x11:
      return U2F(old) == U2F(d0) ? d1 : old;
    case 0x12:
      return U2F(d0) < U2F(old) ? d0 : old;
    case 0x13:
      return U2F(d0) > U2F(old) ? d0 : old;
    case 0x14:
      return old >= d0 ? old - d0 : old + d1;
  }
  ADD_FAILURE() << "no model for ds op " << low;
  return old;
}

u64 DsRef64(u32 low, u64 old, u64 d0, u64 d1) {
  const auto i = [](u64 v) { return static_cast<i64>(v); };
  switch (low) {
    case 0x00:
      return old + d0;
    case 0x01:
      return old - d0;
    case 0x02:
      return d0 - old;
    case 0x03:
      return old >= d0 ? 0 : old + 1;
    case 0x04:
      return (old == 0 || old > d0) ? d0 : old - 1;
    case 0x05:
      return i(d0) < i(old) ? d0 : old;
    case 0x06:
      return i(d0) > i(old) ? d0 : old;
    case 0x07:
      return d0 < old ? d0 : old;
    case 0x08:
      return d0 > old ? d0 : old;
    case 0x09:
      return old & d0;
    case 0x0a:
      return old | d0;
    case 0x0b:
      return old ^ d0;
    case 0x0c:
      return (old & ~d0) | d1;
    case 0x0d:
      return d0;
    case 0x10:
      return old == d0 ? d1 : old;
    case 0x11:
      return U2D(old) == U2D(d0) ? d1 : old;
    case 0x12:
      return U2D(d0) < U2D(old) ? d0 : old;
    case 0x13:
      return U2D(d0) > U2D(old) ? d0 : old;
  }
  ADD_FAILURE() << "no model for ds op " << low;
  return old;
}

bool FloatOp(u32 low) {
  return low >= 0x11 && low <= 0x13;
}

// Per-lane (old, data0, data1) for an op: floats cross every pair of the
// edge set; inc/dec/wrap put the limit next to the old value.
void Operands32(u32 low, u32 lane, u32& old, u32& d0, u32& d1) {
  if (FloatOp(low)) {
    old = kFloats[lane % kNumFloats];
    d0 = kFloats[(lane / kNumFloats + lane * 7) % kNumFloats];
    d1 = IntValue(lane + 3);
    if (low == 0x11 && lane % 5 == 0)
      d0 = old;
    return;
  }
  old = IntValue(lane);
  d0 = IntValue(lane * 5 + 1);
  d1 = IntValue(lane * 3 + 2);
  if ((low == 0x03 || low == 0x04 || low == 0x14) && lane % 3 == 0)
    d0 = old + (lane % 2 ? 1 : 0);
  if ((low == 0x03 || low == 0x04 || low == 0x14) && lane % 3 == 1)
    d0 = old - 1;
  if (low == 0x10 && lane % 2 == 0)
    d0 = old;
}

void Operands64(u32 low, u32 lane, u64& old, u64& d0, u64& d1) {
  if (FloatOp(low)) {
    old = kDoubles[lane % kNumDoubles];
    d0 = kDoubles[(lane / kNumDoubles + lane * 7) % kNumDoubles];
    d1 = u64(IntValue(lane + 3)) << 32 | IntValue(lane + 9);
    if (low == 0x11 && lane % 5 == 0)
      d0 = old;
    return;
  }
  old = u64(IntValue(lane + 17)) << 32 | IntValue(lane);
  d0 = u64(IntValue(lane * 5 + 4)) << 32 | IntValue(lane * 5 + 1);
  d1 = u64(IntValue(lane * 3 + 8)) << 32 | IntValue(lane * 3 + 2);
  if (lane % 7 == 0)
    d0 = u64(IntValue(lane)) | (lane % 2 ? 0xffffffff00000000ull : 0);
  if ((low == 0x03 || low == 0x04) && lane % 3 == 0)
    d0 = old + (lane % 2 ? 1 : 0);
  if ((low == 0x03 || low == 0x04) && lane % 3 == 1)
    d0 = old - 1;
  if (low == 0x10 && lane % 2 == 0)
    d0 = old;
}

const char* Hex(u64 v) {
  static char s[8][24];
  static u32 n = 0;
  char* out = s[n++ % 8];
  std::snprintf(out, 24, "%#llx", static_cast<unsigned long long>(v));
  return out;
}

// --- Buffer atomics ------------------------------------------------------

u32 VmemRef32(u32 op, u32 old, u32 src, u32 cmp) {
  const auto i = [](u32 v) { return static_cast<i32>(v); };
  switch (op) {
    case 0x30:
      return src;
    case 0x31:
      return old == cmp ? src : old;
    case 0x32:
      return old + src;
    case 0x33:
      return old - src;
    case 0x35:
      return i(src) < i(old) ? src : old;
    case 0x36:
      return src < old ? src : old;
    case 0x37:
      return i(src) > i(old) ? src : old;
    case 0x38:
      return src > old ? src : old;
    case 0x39:
      return old & src;
    case 0x3a:
      return old | src;
    case 0x3b:
      return old ^ src;
    case 0x3c:
      return old >= src ? 0 : old + 1;
    case 0x3d:
      return (old == 0 || old > src) ? src : old - 1;
    case 0x3e:
      return U2F(old) == U2F(cmp) ? src : old;
    case 0x3f:
      return U2F(src) < U2F(old) ? src : old;
    case 0x40:
      return U2F(src) > U2F(old) ? src : old;
  }
  ADD_FAILURE() << "no model for atomic " << op;
  return old;
}

u64 VmemRef64(u32 op, u64 old, u64 src, u64 cmp) {
  const auto i = [](u64 v) { return static_cast<i64>(v); };
  switch (op) {
    case 0x30:
      return src;
    case 0x31:
      return old == cmp ? src : old;
    case 0x32:
      return old + src;
    case 0x33:
      return old - src;
    case 0x35:
      return i(src) < i(old) ? src : old;
    case 0x36:
      return src < old ? src : old;
    case 0x37:
      return i(src) > i(old) ? src : old;
    case 0x38:
      return src > old ? src : old;
    case 0x39:
      return old & src;
    case 0x3a:
      return old | src;
    case 0x3b:
      return old ^ src;
    case 0x3c:
      return old >= src ? 0 : old + 1;
    case 0x3d:
      return (old == 0 || old > src) ? src : old - 1;
    case 0x3e:
      return U2D(old) == U2D(cmp) ? src : old;
    case 0x3f:
      return U2D(src) < U2D(old) ? src : old;
    case 0x40:
      return U2D(src) > U2D(old) ? src : old;
  }
  ADD_FAILURE() << "no model for atomic " << op;
  return old;
}

// The DS model's operand generator, keyed by the matching DS opcode.
u32 DsLowFor(u32 vmem) {
  switch (vmem) {
    case 0x3c:
      return 0x03;
    case 0x3d:
      return 0x04;
    case 0x31:
      return 0x10;
    case 0x3e:
      return 0x11;
    case 0x3f:
      return 0x12;
    case 0x40:
      return 0x13;
    default:
      return 0x00;
  }
}

const u32 kVmemAtomics[] = {0x30, 0x31, 0x32, 0x33, 0x35, 0x36, 0x37, 0x38,
                            0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f, 0x40};

class GcnExecFlatGfx : public GcnExecFlat,
                       public testing::WithParamInterface<Stage> {
 public:
  void SetUp() override {
    GcnExecFlat::SetUp();
    stage = GetParam();
  }
};

TEST_P(GcnExecFlatGfx, Loads) {
  Inputs in{};
  for (u32 r = 0; r < kInputs; r++)
    for (u32 l = 0; l < kLanes; l++)
      in[r][l] = IntValue(l + r * 64) ^ (r * 0x01010101u);
  Asm a;
  // Region 0 at lane*4 (+1 / +2 for the sub-dword forms).
  a.FlatAddress(0, 1);
  a.Flat(0x0c, 18, 0, 10);  // dword
  a.AddImm(18, 18, 1);
  a.Flat(0x08, 18, 0, 11);  // ubyte at +1
  a.Flat(0x09, 18, 0, 12);  // sbyte at +1
  a.AddImm(18, 18, 1);
  a.Flat(0x0a, 18, 0, 13);  // ushort at +2
  a.Flat(0x0b, 18, 0, 14);  // sshort at +2
  // dwordx4/x3/x2 from region 1 at lane*4, spans overlapping the neighbours.
  a.FlatAddress(1, 1);
  a.Flat(0x0e, 18, 0, 22);  // v22..25
  a.MovV(15, 256 + 25);
  a.Flat(0x0f, 18, 0, 22);  // v22..24
  a.MovV(16, 256 + 24);
  a.Flat(0x0d, 18, 0, 22);  // v22..23
  a.MovV(17, 256 + 23);
  const Buffer out = Run(a, in, 8);
  const u8* bytes = reinterpret_cast<const u8*>(in.data());
  const auto at = [&](u32 byte) {
    u32 word;
    std::memcpy(&word, bytes + byte, 4);
    return word;
  };
  for (u32 l = 0; l < kLanes; l++) {
    const u32 w = in[0][l];
    EXPECT_EQ(out[kOut + l], w) << l;
    EXPECT_EQ(out[kOut + kRegion + l], (w >> 8) & 0xff) << l;
    EXPECT_EQ(out[kOut + 2 * kRegion + l], u32(i32(i8(w >> 8)))) << l;
    EXPECT_EQ(out[kOut + 3 * kRegion + l], (w >> 16) & 0xffff) << l;
    EXPECT_EQ(out[kOut + 4 * kRegion + l], u32(i32(i16(w >> 16)))) << l;
    const u32 base = kRegion * 4 + l * 4;
    EXPECT_EQ(out[kOut + 5 * kRegion + l], at(base + 12)) << l;
    EXPECT_EQ(out[kOut + 6 * kRegion + l], at(base + 8)) << l;
    EXPECT_EQ(out[kOut + 7 * kRegion + l], at(base + 4)) << l;
  }
}

// Stores change only their bytes; lanes outside EXEC store nothing; a load
// after the stores in the same draw sees them.
TEST_P(GcnExecFlatGfx, Stores) {
  Inputs in{};
  for (u32 r = 0; r < kInputs; r++)
    for (u32 l = 0; l < kLanes; l++)
      in[r][l] = IntValue(l + r * 64) ^ (r * 0x01010101u);
  // Targets are the output regions: bytes at 8:lane, shorts at 8:64+2*lane,
  // dwords region 9, x2/x3/x4 at lane*16 in regions 10..12 for lanes 0..15,
  // and region 13 the dword stored to region 9 read back.
  const u32 out_byte = kOut * 4;
  Asm a;
  a.AddImm(27, 0, out_byte);
  a.Vop2(0x25, 18, 4, 27);
  a.MovV(19, 5);
  a.Vop2(0x28, 19, 128, 19);
  a.Flat(0x18, 18, 2, 0);  // store_byte in0
  a.Vop2(0x1a, 28, 129, 0);  // v28 = lane * 2
  a.AddImm(28, 28, out_byte + 64);
  a.Vop2(0x25, 18, 4, 28);
  a.MovV(19, 5);
  a.Vop2(0x28, 19, 128, 19);
  a.Flat(0x1a, 18, 3, 0);  // store_short in1
  a.FlatAddress(kInputs + 1, 1);
  a.Flat(0x1c, 18, 4, 0);  // store_dword in2
  a.Flat(0x0c, 18, 0, 26);  // and load it back
  a.Vop2(0x1a, 29, 132, 0);  // v29 = lane * 16
  a.ExecBelow(16);
  a.FlatAddress(kInputs + 2, 29);
  a.Flat(0x1d, 18, 5, 0);  // x2: in3, in4
  a.FlatAddress(kInputs + 3, 29);
  a.Flat(0x1f, 18, 5, 0);  // x3: in3..in5
  a.FlatAddress(kInputs + 4, 29);
  a.Flat(0x1e, 18, 5, 0);  // x4: in3..in6
  a.RestoreExec();
  a.FlatAddress(kInputs + 5, 1);
  a.Flat(0x1c, 18, 26, 0);
  const Buffer out = Run(a, in, 0);
  const u8* got = reinterpret_cast<const u8*>(out.data()) + out_byte;
  for (u32 l = 0; l < kLanes; l++) {
    EXPECT_EQ(got[l], u8(in[0][l])) << l;
    u16 h;
    std::memcpy(&h, got + 64 + 2 * l, 2);
    EXPECT_EQ(h, u16(in[1][l])) << l;
    EXPECT_EQ(out[kOut + kRegion + l], in[2][l]) << l;
    EXPECT_EQ(out[kOut + 5 * kRegion + l], in[2][l]) << "load after " << l;
  }
  static const u8 kFill[4] = {0xef, 0xbe, 0xad, 0xde};  // 0xdeadbeef
  for (u32 i = 192; i < 256; i++)
    EXPECT_EQ(got[i], kFill[i & 3]) << "untouched byte " << i;
  for (u32 l = 0; l < 16; l++) {
    const u32* x2 = &out[kOut + 2 * kRegion + 4 * l];
    const u32* x3 = &out[kOut + 3 * kRegion + 4 * l];
    const u32* x4 = &out[kOut + 4 * kRegion + 4 * l];
    EXPECT_EQ(x2[0], in[3][l]);
    EXPECT_EQ(x2[1], in[4][l]);
    EXPECT_EQ(x2[2], 0xdeadbeefu);
    EXPECT_EQ(x3[0], in[3][l]);
    EXPECT_EQ(x3[1], in[4][l]);
    EXPECT_EQ(x3[2], in[5][l]);
    EXPECT_EQ(x3[3], 0xdeadbeefu);
    for (u32 k = 0; k < 4; k++)
      EXPECT_EQ(x4[k], in[3 + k][l]);
  }
  // Lanes 16.. stored nothing in regions 10..12.
  for (u32 i = kOut + 2 * kRegion + 64; i < kOut + 5 * kRegion; i++)
    if ((i - kOut - 2 * kRegion) % kRegion >= 64)
      EXPECT_EQ(out[i], 0xdeadbeefu) << "untouched dword " << i;
  for (u32 i = kOut + 6 * kRegion; i < kBufferDwords; i++)
    EXPECT_EQ(out[i], 0xdeadbeefu) << "untouched dword " << i;
}

// FLAT and buffer accesses of one draw see each other's writes: a FLAT store
// read back through a read-only binding of its bytes (s[8:11]), a buffer
// store (s[0:3], written) read back by FLAT.
TEST_P(GcnExecFlatGfx, BufferAndFlatAccessesShareTheBytes) {
  Inputs in{};
  for (u32 r = 0; r < kInputs; r++)
    for (u32 l = 0; l < kLanes; l++)
      in[r][l] = IntValue(l + r * 64) ^ (r * 0x01010101u);
  const u32 region = kRegion * 4;
  Asm a;
  a.FlatAddress(kInputs + 4, 1);
  a.Flat(0x1c, 18, 4, 0);  // flat_store_dword in2 to region 12
  a.Mubuf(0x0c, 1, 10, (kInputs + 4) * region, false, 2);  // read via s[8:11]
  a.Mubuf(0x1c, 1, 5, (kInputs + 5) * region);  // store in3 to region 13
  a.FlatAddress(kInputs + 5, 1);
  a.Flat(0x0c, 18, 0, 11);  // flat_load_dword it back
  const Buffer out = Run(a, in, 2);
  for (u32 l = 0; l < kLanes; l++) {
    EXPECT_EQ(out[kOut + 4 * kRegion + l], in[2][l]) << l;
    EXPECT_EQ(out[kOut + l], in[2][l]) << "buffer load after FLAT store " << l;
    EXPECT_EQ(out[kOut + 5 * kRegion + l], in[3][l]) << l;
    EXPECT_EQ(out[kOut + kRegion + l], in[3][l])
        << "FLAT load after buffer store " << l;
  }
}

// Region 15 holds each lane's old value (stored by buffer_store first); the
// FLAT atomic with GLC returns the old value into region 8 (and 9, _x2).
void AtomicCase(GcnExecFlat* test, u32 op, bool wide) {
  Inputs in{};
  for (u32 l = 0; l < kLanes; l++) {
    const bool cmp = op == 0x31 || op == 0x3e;
    if (!wide) {
      u32 old, d0, d1;
      Operands32(DsLowFor(op), l, old, d0, d1);
      in[0][l] = old;
      in[1][l] = cmp ? d1 : d0;
      in[2][l] = cmp ? d0 : d1;
    } else {
      u64 old, d0, d1;
      Operands64(DsLowFor(op), l, old, d0, d1);
      const u64 src = cmp ? d1 : d0, cmpv = cmp ? d0 : d1;
      in[0][l] = u32(old), in[1][l] = u32(old >> 32);
      in[2][l] = u32(src), in[3][l] = u32(src >> 32);
      in[4][l] = u32(cmpv), in[5][l] = u32(cmpv >> 32);
    }
  }
  const u32 target = (kInputs + 7) * kRegion * 4;
  const u32 vop = wide ? op + 0x20 : op;
  Asm a;
  if (!wide) {
    a.Mubuf(0x1c, 1, 2, target);
    a.MovV(10, 256 + 3);
    a.MovV(11, 256 + 4);
    a.FlatAddress(kInputs + 7, 1);
  } else {
    a.Mubuf(0x1d, 20, 2, target);
    for (u32 k = 0; k < 4; k++)
      a.MovV(10 + k, 256 + 4 + k);
    a.FlatAddress(kInputs + 7, 20);
  }
  a.Flat(vop, 18, 10, 10, true);
  const Buffer out = test->Run(a, in, wide ? 2 : 1);
  for (u32 l = 0; l < kLanes; l++) {
    if (!wide) {
      EXPECT_EQ(out[kOut + 7 * kRegion + l],
                VmemRef32(op, in[0][l], in[1][l], in[2][l]))
          << "op " << Hex(vop) << " lane " << l << " old " << Hex(in[0][l])
          << " src " << Hex(in[1][l]) << " cmp " << Hex(in[2][l]);
      EXPECT_EQ(out[kOut + l], in[0][l]) << "op " << Hex(vop) << " lane " << l;
    } else {
      if (l >= 32)
        continue;  // the qword region holds 32 lanes
      const u64 old = u64(in[1][l]) << 32 | in[0][l];
      const u64 src = u64(in[3][l]) << 32 | in[2][l];
      const u64 cmp = u64(in[5][l]) << 32 | in[4][l];
      const u64 got = u64(out[kOut + 7 * kRegion + 2 * l + 1]) << 32 |
                      out[kOut + 7 * kRegion + 2 * l];
      EXPECT_EQ(got, VmemRef64(op, old, src, cmp))
          << "op " << Hex(vop) << " lane " << l << " old " << Hex(old)
          << " src " << Hex(src) << " cmp " << Hex(cmp);
      const u64 ret = u64(out[kOut + kRegion + l]) << 32 | out[kOut + l];
      EXPECT_EQ(ret, old) << "op " << Hex(vop) << " lane " << l;
    }
  }
}

TEST_P(GcnExecFlatGfx, AtomicsMatchModel) {
  for (u32 op : kVmemAtomics)
    AtomicCase(this, op, false);
}

TEST_P(GcnExecFlatGfx, AtomicsX2MatchModel) {
  for (u32 op : kVmemAtomics)
    AtomicCase(this, op, true);
}

// Without Int64 atomics the pairs update under lock words the renderer
// keeps beside the staged windows.
TEST_P(GcnExecFlatGfx, X2AtomicsWithoutInt64AtomicsMatchModel) {
  struct Scope {
    bool was = gpu::gcn::HostInt64Atomics();
    Scope() { gpu::gcn::SetHostInt64Atomics(false); }
    ~Scope() { gpu::gcn::SetHostInt64Atomics(was); }
  } scope;
  for (u32 op : kVmemAtomics)
    AtomicCase(this, op, true);
}

// Every lane adds lane + 1 to one dword (input region 7's first, 0): the
// adds serialise, each returning the sum of those before it, and the dword
// ends at 1 + 2 + ... + 64. A pixel quad's helper lanes add nothing.
TEST_P(GcnExecFlatGfx, AtomicsSerialiseOnOneAddress) {
  Inputs in{};
  Asm a;
  a.MovImm(21, 7 * kRegion * 4);
  a.Vop2(0x25, 18, 4, 21);
  a.MovV(19, 5);
  a.Vop2(0x28, 19, 128, 19);
  a.AddImm(11, 0, 1);  // lane + 1
  a.Flat(0x32, 18, 11, 10, true);  // flat_atomic_add, returns the old value
  const Buffer out = Run(a, in, 1);
  EXPECT_EQ(out[7 * kRegion], kLanes * (kLanes + 1) / 2);
  base::Vector<std::pair<u32, u32>> order;  // (old, added)
  for (u32 l = 0; l < kLanes; l++)
    order.push_back({out[kOut + l], l + 1});
  std::sort(order.begin(), order.end());
  u32 sum = 0;
  for (const auto& [old, added] : order) {
    EXPECT_EQ(old, sum) << "lane adding " << added;
    sum += added;
  }
}

// An address no window holds misses (reads 0, stores are dropped) and is
// reported: a later draw has a window there.
TEST_P(GcnExecFlatGfx, LaterDrawsReachMissedAddresses) {
  // Half a MiB into a mapping of its own: no user data pointer's window.
  u8* far = static_cast<u8*>(FreshPages(1 << 20)) + (512 << 10);
  u32* words = reinterpret_cast<u32*>(far);
  for (u32 l = 0; l < kLanes; l++) {
    words[l] = 0x5a000000u + l;
    words[kLanes + l] = 0;
  }
  const u64 at = reinterpret_cast<u64>(far);
  gpu::render::CsNoteGuestWrites(at, at + 2 * kLanes * 4);
  Inputs in{};
  for (u32 l = 0; l < kLanes; l++) {
    in[0][l] = static_cast<u32>(at) + l * 4;
    in[1][l] = static_cast<u32>(at >> 32);
    in[2][l] = static_cast<u32>(at) + (kLanes + l) * 4;
    in[3][l] = static_cast<u32>(at >> 32);
  }
  Asm a;
  a.Flat(0x0c, 2, 0, 10);  // v10 = far[lane]
  a.AddImm(11, 0, 0x600d0000u);
  a.Flat(0x1c, 4, 11, 0);  // far[64 + lane] = 0x600d0000 + lane
  // The first draw finds no window there.
  const Buffer missed = Run(a, in, 1);
  for (u32 l = 0; l < kLanes; l++) {
    EXPECT_EQ(missed[kOut + l], 0u) << "missed load, lane " << l;
    EXPECT_EQ(words[kLanes + l], 0u) << "missed store, lane " << l;
  }
  // The next one, once the GPU finished the first, does.
  const Buffer out = Run(a, in, 1);
  for (u32 l = 0; l < kLanes; l++) {
    EXPECT_EQ(out[kOut + l], 0x5a000000u + l) << l;
    EXPECT_EQ(words[kLanes + l], 0x600d0000u + l) << l;
  }
}

INSTANTIATE_TEST_SUITE_P(Stages,
                         GcnExecFlatGfx,
                         testing::Values(Stage::kVs, Stage::kPs),
                         [](const testing::TestParamInfo<Stage>& info) {
                           return info.param == Stage::kVs ? "Vs" : "Ps";
                         });

}  // namespace
