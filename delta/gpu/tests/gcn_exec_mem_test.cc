// GPU execution tests for the GCN memory families: LDS/GDS (DS), buffer
// atomics, typed buffer formats and FLAT. Each kernel runs one 64-lane wave
// that loads per-lane inputs from a buffer, runs the instruction under test
// and stores what it returned (and what memory became) for comparison with a
// CPU model of the Sea Islands pseudo-code, bit for bit.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "base/arch.h"
#ifdef OS_LINUX
#include <sys/mman.h>
#endif

#include "base/containers/array.h"
#include "base/containers/vector.h"
#include "gpu/gcn/gcn_decode.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/gcn/translate_options.h"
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
  // offen, s[0:3], soffset 0.
  void Mubuf(u32 op, u32 vaddr, u32 vdata, u32 offset, bool glc = false) {
    w.push_back((0x38u << 26) | (op << 18) | (u32(glc) << 14) | (1u << 12) |
                offset);
    w.push_back(vaddr | (vdata << 8) | (128u << 24));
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

// Where Run executes the kernel: a compute wave, or one vertex / one pixel
// per lane of a 64-point draw (the vertex id, passed to the pixel shader as
// a flat attribute, stands in for the lane).
enum class Stage { kCs, kVs, kPs };

class GcnExecMem : public testing::Test {
 public:
  static inline u32 dumped_ = 0;
  Stage stage = Stage::kCs;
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
    u32 user_data[32] = {static_cast<u32>(base),
                         static_cast<u32>(base >> 32), kBufferDwords * 4,
                         (4u << 15) | (4u << 12), static_cast<u32>(base),
                         static_cast<u32>(base >> 32)};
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
  // v10..v(10+outputs-1) to the output regions. Returns the whole buffer.
  // `between` runs once the dispatch has executed, before its write-back.
  Buffer Run(const Asm& body,
             const Inputs& in,
             u32 outputs,
             u32 lds_granules = 8,
             bool flat = false,
             void (*between)(u32* buf) = nullptr) {
    if (stage != Stage::kCs)
      return RunGfx(body, in, outputs);
    Asm a;
    Kernel(a, body, outputs);
    a.w.push_back(0xbf810000);

    // Every run gets code of its own (the renderer keys compiled pipelines
    // by its address); the data buffers rotate through a few mappings so
    // the resident set stays small.
    u32* code = Code(a);
    u32* buf = Data(in);
    const u64 base = reinterpret_cast<u64>(buf);

    const auto previous = gpu::gcn::DefaultIsaMode();
    gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
    gpu::gcn::RecompiledCs& program = *new gpu::gcn::RecompiledCs(
        gpu::gcn::RecompileCompute({.cs_code = code,
                                    .num_thread_x = kLanes,
                                    .num_thread_y = 1,
                                    .num_thread_z = 1,
                                    .user_sgpr = 6,
                                    .tgid_enable = 0,
                                    .lds_dwords = lds_granules}));
    gpu::gcn::SetDefaultIsaMode(previous);
    Buffer out{};
    EXPECT_TRUE(program.ok);
    if (!program.ok)
      return out;
    if (const char* dir = std::getenv("GCN_EXEC_DUMP")) {
      char path[512];
      std::snprintf(path, sizeof(path), "%s/cs_%u.spv", dir, dumped_++);
      if (std::FILE* f = std::fopen(path, "wb")) {
        std::fwrite(program.spirv.data(), 4, program.spirv.size(), f);
        std::fclose(f);
      }
    }
    gpu::render::ComputeInfo ci;
    ci.cs_addr = reinterpret_cast<u64>(code);
    ci.recomp = &program;
    ci.num_res = static_cast<u32>(program.resources.size());
    for (u32 i = 0; i < ci.num_res; i++) {
      auto& res = ci.res[i];
      res.base = base;
      res.size = res.guest_size = kBufferDwords * 4;
      res.binding = program.resources[i].binding;
      res.written = res.shader_writes = program.resources[i].written;
    }
    ci.gds_binding = program.gds_binding;
    if (flat || program.guest_memory_binding >= 0) {
      gpu::render::GuestMemoryRange range;
      range.base = base;
      range.size = kBufferDwords * 4;
      range.writable = true;
      ci.guest_memory.push_back(range);
      ci.guest_memory_seeds.push_back(base);
    }
    ci.user_data[0] = static_cast<u32>(base);
    ci.user_data[1] = static_cast<u32>(base >> 32);
    ci.user_data[2] = kBufferDwords * 4;
    ci.user_data[3] = (4u << 15) | (4u << 12);
    ci.user_data[4] = static_cast<u32>(base);
    ci.user_data[5] = static_cast<u32>(base >> 32);
    auto& renderer = gpu::render::DefaultRenderer();
    EXPECT_TRUE(gpu::render::Dispatch(renderer, ci));
    if (between) {
      EXPECT_TRUE(
          gpu::render::WaitSubmission(gpu::render::SubmitRecordedWork()));
      between(buf);
    }
    EXPECT_TRUE(gpu::render::FlushCsWrites(renderer) &&
                gpu::render::SettleGuestWrites(0, ~0ull >> 1, "test"));
    std::memcpy(out.data(), buf, sizeof(out));
    return out;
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

// --- DS: 32-bit RMW, with and without return ---------------------------

TEST_F(GcnExecMem, DsRmw32MatchesModel) {
  for (u32 low : {0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u,
                  0x08u, 0x09u, 0x0au, 0x0bu, 0x0cu, 0x0du, 0x10u, 0x11u,
                  0x12u, 0x13u, 0x14u}) {
    for (bool rtn : {false, true}) {
      if ((low == 0x0d || low == 0x14) && !rtn)
        continue;  // ds_write_b32 is a store; wrap exists only with return
      Inputs in{};
      for (u32 l = 0; l < kLanes; l++)
        Operands32(low, l, in[0][l], in[1][l], in[2][l]);
      Asm a;
      a.Ds(0x0d, 1, 2, 0, 0);  // LDS[lane] = old
      a.Ds(low | (rtn ? 0x20 : 0), 1, 3, 4, 10);
      a.Ds(0x36, 1, 0, 0, 11);  // read back
      const Buffer out = Run(a, in, 2);
      for (u32 l = 0; l < kLanes; l++) {
        const u32 want = DsRef32(low, in[0][l], in[1][l], in[2][l]);
        EXPECT_EQ(out[kOut + kRegion + l], want)
            << "op " << Hex(low | (rtn ? 0x20 : 0)) << " lane " << l
            << " old " << Hex(in[0][l]) << " d0 " << Hex(in[1][l]) << " d1 "
            << Hex(in[2][l]);
        if (rtn)
          EXPECT_EQ(out[kOut + l], in[0][l])
              << "op " << Hex(low | 0x20) << " lane " << l;
      }
    }
  }
}

// --- DS: 64-bit RMW ------------------------------------------------------

TEST_F(GcnExecMem, DsRmw64MatchesModel) {
  for (u32 low : {0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u,
                  0x08u, 0x09u, 0x0au, 0x0bu, 0x0cu, 0x0du, 0x10u, 0x11u,
                  0x12u, 0x13u}) {
    for (bool rtn : {true, false}) {
      if (low == 0x0d && !rtn)
        continue;
      Inputs in{};
      for (u32 l = 0; l < kLanes; l++) {
        u64 old, d0, d1;
        Operands64(low, l, old, d0, d1);
        in[0][l] = u32(old), in[1][l] = u32(old >> 32);
        in[2][l] = u32(d0), in[3][l] = u32(d0 >> 32);
        in[4][l] = u32(d1), in[5][l] = u32(d1 >> 32);
      }
      Asm a;
      a.Ds(0x4d, 20, 2, 0, 0);  // ds_write_b64 LDS[lane*8] = old
      a.Ds(0x40 | low | (rtn ? 0x20 : 0), 20, 4, 6, 10);
      a.Ds(0x76, 20, 0, 0, 12);  // ds_read_b64 v[12:13]
      const Buffer out = Run(a, in, 4);
      for (u32 l = 0; l < kLanes; l++) {
        const u64 old = u64(in[1][l]) << 32 | in[0][l];
        const u64 d0 = u64(in[3][l]) << 32 | in[2][l];
        const u64 d1 = u64(in[5][l]) << 32 | in[4][l];
        const u64 want = DsRef64(low, old, d0, d1);
        const u64 got =
            u64(out[kOut + 3 * kRegion + l]) << 32 | out[kOut + 2 * kRegion + l];
        EXPECT_EQ(got, want) << "op " << Hex(0x40 | low | (rtn ? 0x20 : 0))
                             << " lane " << l << " old " << Hex(old) << " d0 "
                             << Hex(d0) << " d1 " << Hex(d1);
        if (rtn) {
          const u64 ret =
              u64(out[kOut + kRegion + l]) << 32 | out[kOut + l];
          EXPECT_EQ(ret, old) << "op " << Hex(0x60 | low) << " lane " << l;
        }
      }
    }
  }
}

// --- DS: src2 forms ------------------------------------------------------

TEST_F(GcnExecMem, DsSrc2CombinesTwoLdsWords) {
  for (bool high_mode : {false, true}) {
    for (u32 low : {0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u,
                    0x08u, 0x09u, 0x0au, 0x0bu, 0x0cu, 0x12u, 0x13u}) {
      // 32-bit: A = lane*4, B = A + 4 * 64.
      Inputs in{};
      for (u32 l = 0; l < kLanes; l++) {
        u32 d1;
        Operands32(low == 0x0c ? 0x0d : low, l, in[0][l], in[1][l], d1);
      }
      Asm a;
      a.Ds(0x0d, 1, 2, 0, 0);
      a.Ds16(0x0d, 1, 3, 0, 0, 256);
      u32 offset = 64;
      if (high_mode) {
        // A[31:17] carries the dword delta; offset1[7] selects that form.
        a.AddImm(22, 1, 64u << 17);
        a.Ds16(0x80 | low, 22, 0, 0, 0, 0x8000);
      } else {
        a.Ds16(0x80 | low, 1, 0, 0, 0, offset);
      }
      a.Ds(0x36, 1, 0, 0, 10);
      const Buffer out = Run(a, in, 1);
      for (u32 l = 0; l < kLanes; l++) {
        const u32 want = low == 0x0c ? in[1][l]
                                     : DsRef32(low, in[0][l], in[1][l], 0);
        EXPECT_EQ(out[kOut + l], want) << "src2 op " << Hex(0x80 | low)
                                       << " high " << high_mode << " lane "
                                       << l;
      }
    }
  }
  for (u32 low : {0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u,
                  0x08u, 0x09u, 0x0au, 0x0bu, 0x0cu, 0x12u, 0x13u}) {
    // 64-bit: A = lane*8, B = A + 8 * 64.
    Inputs in{};
    for (u32 l = 0; l < kLanes; l++) {
      u64 old, d0, d1;
      Operands64(low == 0x0c ? 0x0d : low, l, old, d0, d1);
      in[0][l] = u32(old), in[1][l] = u32(old >> 32);
      in[2][l] = u32(d0), in[3][l] = u32(d0 >> 32);
    }
    Asm a;
    a.Ds(0x4d, 20, 2, 0, 0);
    a.Ds16(0x4d, 20, 4, 0, 0, 512);
    a.Ds16(0xc0 | low, 20, 0, 0, 0, 64);
    a.Ds(0x76, 20, 0, 0, 10);
    const Buffer out = Run(a, in, 2);
    for (u32 l = 0; l < kLanes; l++) {
      const u64 old = u64(in[1][l]) << 32 | in[0][l];
      const u64 d0 = u64(in[3][l]) << 32 | in[2][l];
      const u64 want = low == 0x0c ? d0 : DsRef64(low, old, d0, 0);
      const u64 got = u64(out[kOut + kRegion + l]) << 32 | out[kOut + l];
      EXPECT_EQ(got, want) << "src2 op " << Hex(0xc0 | low) << " lane " << l;
    }
  }
}

// --- DS: sub-dword access -------------------------------------------------

TEST_F(GcnExecMem, DsByteAndShortAccessKeepNeighbours) {
  Inputs in{};
  for (u32 l = 0; l < kLanes; l++) {
    in[0][l] = 0x80 + l * 3;          // byte each lane writes at address l
    in[1][l] = 0x8000u + l * 0x101u;  // short each lane writes at 2*l + 256
    in[2][l] = l;                     // byte address
    in[3][l] = 256 + 2 * l;           // short address
  }
  Asm a;
  a.MovImm(23, 0);
  a.Ds(0x0d, 1, 23, 0, 0);
  a.Ds16(0x0d, 1, 23, 0, 0, 256);
  a.Barrier();
  a.Ds(0x1e, 4, 2, 0, 0);  // ds_write_b8 [v4] = v2
  a.Ds(0x1f, 5, 3, 0, 0);  // ds_write_b16 [v5] = v3
  a.Barrier();
  a.Ds(0x3a, 4, 0, 0, 10);  // read_u8
  a.Ds(0x39, 4, 0, 0, 11);  // read_i8
  a.Ds(0x3c, 5, 0, 0, 12);  // read_u16
  a.Ds(0x3b, 5, 0, 0, 13);  // read_i16
  a.Ds(0x36, 1, 0, 0, 14);  // the dword the bytes landed in
  const Buffer out = Run(a, in, 5);
  for (u32 l = 0; l < kLanes; l++) {
    const u8 b = static_cast<u8>(in[0][l]);
    const u16 h = static_cast<u16>(in[1][l]);
    EXPECT_EQ(out[kOut + l], b) << l;
    EXPECT_EQ(out[kOut + kRegion + l], u32(i32(i8(b)))) << l;
    EXPECT_EQ(out[kOut + 2 * kRegion + l], h) << l;
    EXPECT_EQ(out[kOut + 3 * kRegion + l], u32(i32(i16(h)))) << l;
    if (l < 16) {
      u32 word = 0;
      for (u32 k = 0; k < 4; k++)
        word |= u32(u8(in[0][l * 4 + k])) << (k * 8);
      EXPECT_EQ(out[kOut + 4 * kRegion + l], word) << l;
    }
  }
}

// --- DS: two-address exchange and conditional exchange ---------------------

TEST_F(GcnExecMem, DsExchangeFormsReturnPriorValues) {
  for (u32 op : {0x2eu, 0x2fu}) {
    Inputs in{};
    for (u32 l = 0; l < kLanes; l++) {
      in[0][l] = IntValue(l);
      in[1][l] = IntValue(l + 70);
      in[2][l] = IntValue(l + 140);
      in[3][l] = IntValue(l + 210);
    }
    // The second slot sits 256 bytes up: offset1 64 dwords, or 1 x 64 dwords
    // for st64.
    const bool st64 = op == 0x2f;
    Asm a;
    a.Ds(0x0d, 1, 2, 0, 0);
    a.Ds16(0x0d, 1, 3, 0, 0, 256);
    a.Ds(op, 1, 4, 5, 10, 0, st64 ? 1 : 64);
    a.Ds(0x36, 1, 0, 0, 12);
    a.Ds16(0x36, 1, 0, 0, 13, 256);
    const Buffer out = Run(a, in, 4, 16);
    for (u32 l = 0; l < kLanes; l++) {
      EXPECT_EQ(out[kOut + l], in[0][l]) << Hex(op) << " " << l;
      EXPECT_EQ(out[kOut + kRegion + l], in[1][l]) << Hex(op) << " " << l;
      EXPECT_EQ(out[kOut + 2 * kRegion + l], in[2][l]) << Hex(op) << " " << l;
      EXPECT_EQ(out[kOut + 3 * kRegion + l], in[3][l]) << Hex(op) << " " << l;
    }
  }
  for (u32 op : {0x6eu, 0x6fu}) {
    Inputs in{};
    for (u32 l = 0; l < kLanes; l++)
      for (u32 r = 0; r < 8; r++)
        in[r][l] = IntValue(l + r * 64 + 5);
    const bool st64 = op == 0x6f;
    Asm a;
    a.Ds(0x4d, 20, 2, 0, 0);
    a.Ds16(0x4d, 20, 4, 0, 0, 512);
    a.Ds(op, 20, 6, 8, 10, 0, st64 ? 1 : 64);
    a.Ds(0x76, 20, 0, 0, 14);
    a.Ds16(0x76, 20, 0, 0, 16, 512);
    const Buffer out = Run(a, in, 8, 16);
    for (u32 l = 0; l < kLanes; l++) {
      for (u32 k = 0; k < 4; k++)
        EXPECT_EQ(out[kOut + k * kRegion + l], in[k][l]) << Hex(op) << l;
      for (u32 k = 0; k < 4; k++)
        EXPECT_EQ(out[kOut + (4 + k) * kRegion + l], in[4 + k][l])
            << Hex(op) << l;
    }
  }
  {
    // condxchg32_rtn_b64: each dword written (bit 31 cleared) when its bit 31
    // is set.
    Inputs in{};
    for (u32 l = 0; l < kLanes; l++) {
      in[0][l] = IntValue(l);
      in[1][l] = IntValue(l + 64);
      in[2][l] = IntValue(l + 128) | ((l & 1) ? 0x80000000u : 0);
      in[3][l] = IntValue(l + 192) | ((l & 2) ? 0x80000000u : 0);
      if (l & 4)
        in[2][l] &= 0x7fffffff;
    }
    Asm a;
    a.Ds(0x4d, 20, 2, 0, 0);
    a.Ds(0x7e, 20, 4, 0, 10);
    a.Ds(0x76, 20, 0, 0, 12);
    const Buffer out = Run(a, in, 4);
    for (u32 l = 0; l < kLanes; l++) {
      EXPECT_EQ(out[kOut + l], in[0][l]) << l;
      EXPECT_EQ(out[kOut + kRegion + l], in[1][l]) << l;
      for (u32 k = 0; k < 2; k++) {
        const u32 d = in[2 + k][l];
        const u32 want = (d >> 31) ? d & 0x7fffffff : in[k][l];
        EXPECT_EQ(out[kOut + (2 + k) * kRegion + l], want) << l << " " << k;
      }
    }
  }
}

// --- DS: contention ----------------------------------------------------------

TEST_F(GcnExecMem, DsAtomicsSerialiseOnOneAddress) {
  Inputs in{};
  for (u32 l = 0; l < kLanes; l++) {
    in[0][l] = l + 1;
    in[1][l] = 0xffffffffu;
    in[2][l] = 1000;
  }
  Asm a;
  a.MovImm(23, 0);
  a.MovImm(24, 0);
  a.Ds(0x0d, 23, 23, 0, 0);       // LDS[0] = 0
  a.Ds(0x4d, 23, 23, 0, 0, 16);   // LDS[16..17] = 0 (qword at byte 16)
  a.Ds(0x0d, 23, 23, 0, 0, 32);   // LDS[8] = 0
  a.Barrier();
  a.Ds(0x20, 23, 2, 0, 10);        // add_rtn_u32 [0], lane + 1
  a.MovImm(25, 0);
  a.MovV(25, 256 + 3);             // v25 = 0xffffffff
  a.MovImm(26, 0);
  a.Ds(0x60, 23, 25, 0, 11, 16);   // add_rtn_u64 [16], 0xffffffff
  a.Ds(0x23, 23, 4, 0, 13, 32);    // inc_rtn_u32 [32], 1000
  a.Barrier();
  a.Ds(0x36, 23, 0, 0, 14);
  a.Ds(0x76, 23, 0, 0, 15, 16);
  a.Ds(0x36, 23, 0, 0, 17, 32);
  const Buffer out = Run(a, in, 8);
  base::Vector<u32> adds, incs;
  base::Vector<u64> adds64;
  for (u32 l = 0; l < kLanes; l++) {
    adds.push_back(out[kOut + l]);
    adds64.push_back(u64(out[kOut + 2 * kRegion + l]) << 32 |
                     out[kOut + kRegion + l]);
    incs.push_back(out[kOut + 3 * kRegion + l]);
  }
  std::sort(adds.begin(), adds.end());
  std::sort(adds64.begin(), adds64.end());
  std::sort(incs.begin(), incs.end());
  for (u32 l = 0; l < kLanes; l++) {
    EXPECT_EQ(incs[l], l);
    EXPECT_EQ(adds64[l], u64(l) * 0xffffffffull);
    if (l)
      EXPECT_LT(adds[l - 1], adds[l]);
  }
  EXPECT_EQ(out[kOut + 4 * kRegion], 64u * 65u / 2u);
  EXPECT_EQ(u64(out[kOut + 6 * kRegion]) << 32 | out[kOut + 5 * kRegion],
            64ull * 0xffffffffull);
  EXPECT_EQ(out[kOut + 7 * kRegion], 64u);
}

// --- DS: append/consume, GDS, ordered count, GWS -------------------------

TEST_F(GcnExecMem, DsAppendHandsOutDistinctSlots) {
  for (bool gds : {false, true}) {
    for (bool consume : {false, true}) {
      Inputs in{};
      Asm a;
      a.MovImm(23, 0);
      a.MovImm(24, 500);
      a.Ds(0x0d, 23, 24, 0, 0, 8, 0, gds);  // counter at byte 8 = 500
      a.Barrier();
      a.M0(0);
      a.Ds(consume ? 0x3d : 0x3e, 0, 0, 0, 10, 8, 0, gds);
      a.Barrier();
      a.Ds(0x36, 23, 0, 0, 11, 8, 0, gds);
      const Buffer out = Run(a, in, 2);
      base::Vector<u32> slots;
      for (u32 l = 0; l < kLanes; l++)
        slots.push_back(out[kOut + l]);
      std::sort(slots.begin(), slots.end());
      for (u32 l = 0; l < kLanes; l++)
        EXPECT_EQ(slots[l], consume ? 437 + l : 500 + l)
            << "gds " << gds << " consume " << consume;
      EXPECT_EQ(out[kOut + kRegion], consume ? 436u : 564u);
    }
  }
}

TEST_F(GcnExecMem, GdsRmwAndOrderedCount) {
  Inputs in{};
  for (u32 l = 0; l < kLanes; l++) {
    Operands32(0x04, l, in[0][l], in[1][l], in[2][l]);
    in[3][l] = l + 1;
  }
  Asm a;
  a.MovImm(23, 0);
  // GDS[lane] = old; dec_rtn; read back; qword ops at 1024 + lane*8.
  a.Ds(0x0d, 1, 2, 0, 0, 0, 0, true);
  a.Ds(0x24, 1, 3, 0, 10, 0, 0, true);
  a.Ds(0x36, 1, 0, 0, 11, 0, 0, true);
  a.Ds16(0x4d, 20, 2, 0, 0, 1024, true);
  a.Ds16(0x6b, 20, 3, 0, 12, 1024, true);  // xor_rtn_b64 with (d0, d1)
  a.Ds16(0x76, 20, 0, 0, 14, 1024, true);
  // ordered count on GDS dword 2048 (offset0 = index * 4 = 0, M0 base).
  a.Ds16(0x0d, 23, 23, 0, 0, 8192, true);
  a.Barrier();
  a.M0(8192u << 16);
  a.Ds(0x3f, 5, 0, 0, 16, 0, 0, true);
  a.Barrier();
  a.M0(0);
  a.Ds16(0x36, 23, 0, 0, 17, 8192, true);
  const Buffer out = Run(a, in, 8);
  base::Vector<u32> ordered;
  for (u32 l = 0; l < kLanes; l++) {
    EXPECT_EQ(out[kOut + l], in[0][l]) << l;
    EXPECT_EQ(out[kOut + kRegion + l], DsRef32(0x04, in[0][l], in[1][l], 0))
        << l;
    EXPECT_EQ(out[kOut + 2 * kRegion + l], in[0][l]) << l;
    EXPECT_EQ(out[kOut + 3 * kRegion + l], in[1][l]) << l;
    EXPECT_EQ(out[kOut + 4 * kRegion + l], in[0][l] ^ in[1][l]) << l;
    EXPECT_EQ(out[kOut + 5 * kRegion + l], in[1][l] ^ in[2][l]) << l;
    ordered.push_back(out[kOut + 6 * kRegion + l]);
  }
  // Every lane is its own wave in the per-lane model: the prior values are
  // the prefix sums of some order of the lanes' values.
  EXPECT_EQ(out[kOut + 7 * kRegion], 64u * 65u / 2u);
  std::sort(ordered.begin(), ordered.end());
  EXPECT_EQ(ordered[0], 0u);
  for (u32 l = 1; l < kLanes; l++)
    EXPECT_LT(ordered[l - 1], ordered[l]);
}

TEST_F(GcnExecMem, GwsOpsCompleteAndNopRuns) {
  Inputs in{};
  for (u32 l = 0; l < kLanes; l++)
    in[0][l] = 3;
  Asm a;
  a.Ds(0x14, 0, 0, 0, 0);       // ds_nop
  a.Ds(0x19, 2, 0, 0, 0, 1);    // gws_init id 1, count v2
  a.Ds(0x1a, 0, 0, 0, 0, 1);    // sema_v
  a.Ds(0x1b, 2, 0, 0, 0, 1);    // sema_br by 3
  a.Ds(0x1c, 0, 0, 0, 0, 1);    // sema_p
  a.Ds(0x1d, 2, 0, 0, 0, 1);    // barrier
  a.Ds(0x18, 0, 0, 0, 0, 1);    // release all
  a.w.push_back(0xe1c40000);    // buffer_wbinvl1
  a.w.push_back(0);
  a.w.push_back(0xe1c00000);    // buffer_wbinvl1_vol
  a.w.push_back(0);
  a.MovImm(10, 0x600d);
  const Buffer out = Run(a, in, 1);
  for (u32 l = 0; l < kLanes; l++)
    EXPECT_EQ(out[kOut + l], 0x600du);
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

// Buffer: target region 7 (output region index 7 = dword kOut + 7*64);
// FLAT: the same region through its guest address.
void VmemAtomicCase(GcnExecMem* test, bool flat, u32 op, bool wide) {
  Inputs in{};
  for (u32 l = 0; l < kLanes; l++) {
    if (!wide) {
      u32 old, d0, d1;
      Operands32(DsLowFor(op), l, old, d0, d1);
      // DS cmpst models take (cmp=d0, src=d1); buffer takes (src, cmp).
      const bool cmp = op == 0x31 || op == 0x3e;
      in[0][l] = old;
      in[1][l] = cmp ? d1 : d0;
      in[2][l] = cmp ? d0 : d1;
    } else {
      u64 old, d0, d1;
      Operands64(DsLowFor(op), l, old, d0, d1);
      const bool cmp = op == 0x31 || op == 0x3e;
      const u64 src = cmp ? d1 : d0, cmpv = cmp ? d0 : d1;
      in[0][l] = u32(old), in[1][l] = u32(old >> 32);
      in[2][l] = u32(src), in[3][l] = u32(src >> 32);
      in[4][l] = u32(cmpv), in[5][l] = u32(cmpv >> 32);
    }
  }
  const u32 target = (kInputs + 7) * kRegion * 4;  // byte offset of region
  const u32 vop = wide ? op + 0x20 : op;
  Asm a;
  if (!wide) {
    a.Mubuf(0x1c, 1, 2, target);  // target[lane] = old
    a.MovV(10, 256 + 3);
    a.MovV(11, 256 + 4);
    if (flat) {
      a.FlatAddress(kInputs + 7, 1);
      a.Flat(vop, 18, 10, 10, true);
    } else {
      a.Mubuf(vop, 1, 10, target, true);
    }
  } else {
    a.Mubuf(0x1d, 20, 2, target);  // qword target[lane] = old
    for (u32 k = 0; k < 4; k++)
      a.MovV(10 + k, 256 + 4 + k);
    if (flat) {
      a.FlatAddress(kInputs + 7, 20);
      a.Flat(vop, 18, 10, 10, true);
    } else {
      a.Mubuf(vop, 20, 10, target, true);
    }
  }
  const Buffer out = test->Run(a, in, wide ? 2 : 1, 8, flat);
  for (u32 l = 0; l < kLanes; l++) {
    if (!wide) {
      const u32 want = VmemRef32(op, in[0][l], in[1][l], in[2][l]);
      EXPECT_EQ(out[kOut + 7 * kRegion + l], want)
          << (flat ? "flat" : "buffer") << " op " << Hex(vop) << " lane " << l
          << " old " << Hex(in[0][l]) << " src " << Hex(in[1][l]) << " cmp "
          << Hex(in[2][l]);
      EXPECT_EQ(out[kOut + l], in[0][l])
          << (flat ? "flat" : "buffer") << " op " << Hex(vop) << " lane " << l;
    } else {
      if (l >= 32)
        continue;  // the qword region holds 32 lanes
      const u64 old = u64(in[1][l]) << 32 | in[0][l];
      const u64 src = u64(in[3][l]) << 32 | in[2][l];
      const u64 cmp = u64(in[5][l]) << 32 | in[4][l];
      const u64 got = u64(out[kOut + 7 * kRegion + 2 * l + 1]) << 32 |
                      out[kOut + 7 * kRegion + 2 * l];
      EXPECT_EQ(got, VmemRef64(op, old, src, cmp))
          << (flat ? "flat" : "buffer") << " op " << Hex(vop) << " lane " << l
          << " old " << Hex(old) << " src " << Hex(src) << " cmp " << Hex(cmp);
      const u64 ret = u64(out[kOut + kRegion + l]) << 32 | out[kOut + l];
      EXPECT_EQ(ret, old) << (flat ? "flat" : "buffer") << " op " << Hex(vop)
                          << " lane " << l;
    }
  }
}

TEST_F(GcnExecMem, BufferAtomicsMatchModel) {
  for (u32 op : kVmemAtomics)
    VmemAtomicCase(this, false, op, false);
}

TEST_F(GcnExecMem, BufferAtomicsX2MatchModel) {
  for (u32 op : kVmemAtomics)
    VmemAtomicCase(this, false, op, true);
}

// A device without Int64 buffer atomics: the pairs update under a GDS lock.
TEST_F(GcnExecMem, X2AtomicsWithoutInt64AtomicsMatchModel) {
  struct Scope {
    bool was = gpu::gcn::HostInt64Atomics();
    Scope() { gpu::gcn::SetHostInt64Atomics(false); }
    ~Scope() { gpu::gcn::SetHostInt64Atomics(was); }
  } scope;
  for (u32 op : kVmemAtomics) {
    VmemAtomicCase(this, false, op, true);
    VmemAtomicCase(this, true, op, true);
  }
}

TEST_F(GcnExecMem, FlatAtomicsMatchModel) {
  for (u32 op : kVmemAtomics) {
    VmemAtomicCase(this, true, op, false);
    VmemAtomicCase(this, true, op, true);
  }
}

TEST_F(GcnExecMem, FlatLoads) {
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
  const Buffer out = Run(a, in, 8, 8, true);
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

TEST_F(GcnExecMem, FlatStores) {
  Inputs in{};
  for (u32 r = 0; r < kInputs; r++)
    for (u32 l = 0; l < kLanes; l++)
      in[r][l] = IntValue(l + r * 64) ^ (r * 0x01010101u);
  // Targets are the output regions (the epilogue stores none): bytes at
  // 8:lane, shorts at 8:64+2*lane, dwords region 9, x2/x3/x4 at
  // lane*16 in regions 10..12 for lanes 0..15.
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
  a.Vop2(0x1a, 29, 132, 0);  // v29 = lane * 16
  a.ExecBelow(16);
  a.FlatAddress(kInputs + 2, 29);
  a.Flat(0x1d, 18, 5, 0);  // x2: in3, in4
  a.FlatAddress(kInputs + 3, 29);
  a.Flat(0x1f, 18, 5, 0);  // x3: in3..in5
  a.FlatAddress(kInputs + 4, 29);
  a.Flat(0x1e, 18, 5, 0);  // x4: in3..in6
  a.RestoreExec();
  const Buffer out = Run(a, in, 0, 8, true);
  const u8* got = reinterpret_cast<const u8*>(out.data()) + out_byte;
  for (u32 l = 0; l < kLanes; l++) {
    EXPECT_EQ(got[l], u8(in[0][l])) << l;
    u16 h;
    std::memcpy(&h, got + 64 + 2 * l, 2);
    EXPECT_EQ(h, u16(in[1][l])) << l;
    EXPECT_EQ(out[kOut + kRegion + l], in[2][l]) << l;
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
}


// --- Typed buffers: tbuffer_load/store_format and the V#-formatted
// buffer_load/store_format -------------------------------------------------

struct FormatInfo {
  u32 comps;
  u32 widths[4];
  u32 offsets[4];  // bit offsets for packed, else byte offsets * 8
  bool packed;
};

FormatInfo FormatOf(u32 dfmt) {
  switch (dfmt) {
    case 1:
      return {1, {8}, {0}, false};
    case 2:
      return {1, {16}, {0}, false};
    case 3:
      return {2, {8, 8}, {0, 8}, false};
    case 4:
      return {1, {32}, {0}, false};
    case 5:
      return {2, {16, 16}, {0, 16}, false};
    case 6:
      return {3, {11, 11, 10}, {0, 11, 22}, true};
    case 7:
      return {3, {10, 11, 11}, {0, 10, 21}, true};
    case 8:
      return {4, {2, 10, 10, 10}, {0, 2, 12, 22}, true};
    case 9:
      return {4, {10, 10, 10, 2}, {0, 10, 20, 30}, true};
    case 10:
      return {4, {8, 8, 8, 8}, {0, 8, 16, 24}, false};
    case 11:
      return {2, {32, 32}, {0, 32}, false};
    case 12:
      return {4, {16, 16, 16, 16}, {0, 16, 32, 48}, false};
    case 13:
      return {3, {32, 32, 32}, {0, 32, 64}, false};
    case 14:
      return {4, {32, 32, 32, 32}, {0, 32, 64, 96}, false};
  }
  return {0, {}, {}, false};
}

// A 5-bit-exponent float with `mant` fraction bits (and a sign above it when
// `sign`) as a double; NaN for the NaN codes.
double SmallFloatValue(u32 code, u32 mant, bool sign) {
  const u32 e = (code >> mant) & 31, m = code & ((1u << mant) - 1);
  const double s = sign && ((code >> (mant + 5)) & 1) ? -1.0 : 1.0;
  if (e == 31)
    return m ? NAN : s * INFINITY;
  if (e == 0)
    return s * std::ldexp(double(m), -14 - int(mant));
  return s * std::ldexp(1.0 + std::ldexp(double(m), -int(mant)), int(e) - 15);
}

u32 SmallFloatToF32Ref(u32 code, u32 mant, bool sign) {
  const u32 e = (code >> mant) & 31, m = code & ((1u << mant) - 1);
  const u32 s = sign && ((code >> (mant + 5)) & 1) ? 0x80000000u : 0;
  if (e == 31)
    return s | 0x7f800000u | (m << (23 - mant));
  return s | F2U(float(std::fabs(SmallFloatValue(code, mant, false))));
}

// Nearest code to `x`, ties to the even code; past the largest finite value
// the next step up is infinity (2^16), as IEEE rounding has it.
u32 SmallFloatFromF32Ref(float x, u32 mant, bool sign) {
  if (std::isnan(x))
    return ~0u;  // any NaN code
  if (!sign && (x < 0 || (x == 0 && std::signbit(x))))
    return 0;
  const u32 s = std::signbit(x) ? 1u << (mant + 5) : 0;
  const double a = std::fabs(double(x));
  const u32 inf = 31u << mant;
  u32 best = 0;
  double best_d = INFINITY;
  for (u32 c = 0; c <= inf; c++) {
    const double v = c == inf ? 65536.0 : SmallFloatValue(c, mant, false);
    const double d = std::fabs(v - a);
    if (d < best_d || (d == best_d && !(c & 1))) {
      best = c;
      best_d = d;
    }
  }
  if (std::isinf(a))
    best = inf;
  return best | s;
}

u32 FieldOfBits(const u8* bytes, const FormatInfo& fi, u32 i) {
  u64 word = 0;
  if (fi.packed) {
    std::memcpy(&word, bytes, 4);
    return u32(word >> fi.offsets[i]) & ((1u << fi.widths[i]) - 1);
  }
  std::memcpy(&word, bytes + fi.offsets[i] / 8, fi.widths[i] / 8);
  return u32(word);
}

// Expected f32/int bits of component `i` loaded with (dfmt, nfmt).
u32 LoadRef(const u8* bytes, u32 dfmt, u32 nfmt, u32 i) {
  const FormatInfo fi = FormatOf(dfmt);
  if (i >= fi.comps)
    return i == 3 ? (nfmt == 4 || nfmt == 5 ? 1u : F2U(1.f)) : 0u;
  const u32 w = fi.widths[i];
  const u32 raw = FieldOfBits(bytes, fi, i);
  if (w == 32)
    return raw;
  const i32 sraw = i32(raw << (32 - w)) >> (32 - w);
  switch (nfmt) {
    case 0:
      return F2U(float(raw) / float((1u << w) - 1));
    case 1:
      return F2U(std::fmax(float(sraw) / float((1u << (w - 1)) - 1), -1.f));
    case 2:
      return F2U(float(raw));
    case 3:
      return F2U(float(sraw));
    case 4:
      return raw;
    case 5:
      return u32(sraw);
    case 7:
      return w == 16   ? SmallFloatToF32Ref(raw, 10, true)
             : w == 11 ? SmallFloatToF32Ref(raw, 6, false)
                       : SmallFloatToF32Ref(raw, 5, false);
  }
  return raw;
}

bool NfmtValid(u32 dfmt, u32 nfmt) {
  const FormatInfo fi = FormatOf(dfmt);
  if (nfmt == 6)
    return false;  // reserved
  bool has32 = false, has_small = false;
  for (u32 i = 0; i < fi.comps; i++) {
    has32 |= fi.widths[i] == 32;
    has_small |= fi.widths[i] == 8 || fi.widths[i] == 2;
  }
  if (has32)
    return nfmt == 4 || nfmt == 5 || nfmt == 7;
  // No float encoding for 8- and 2-bit fields.
  return !(nfmt == 7 && has_small);
}

// The DS unorm/snorm conversions divide: allow the host's division one ulp.
void ExpectComponent(u32 got, u32 want, u32 nfmt, const char* what, u32 dfmt,
                     u32 lane, u32 i) {
  if (nfmt <= 1 && got != want) {
    const i64 diff = i64(got) - i64(want);
    EXPECT_LE(std::abs(diff), 1)
        << what << " dfmt " << dfmt << " nfmt " << nfmt << " lane " << lane
        << " comp " << i << " got " << Hex(got) << " want " << Hex(want);
    return;
  }
  EXPECT_EQ(got, want) << what << " dfmt " << dfmt << " nfmt " << nfmt
                       << " lane " << lane << " comp " << i;
}

TEST_F(GcnExecMem, TypedLoadsConvertEveryFormat) {
  Inputs in{};
  for (u32 r = 0; r < 4; r++)
    for (u32 l = 0; l < kLanes; l++)
      in[r][l] = IntValue(l * 4 + r + 7) ^ (IntValue(l + r * 64) << 16);
  // Edge patterns: zero, all ones, sign bits, half inf/NaN/denormals,
  // uf11/uf10 inf/NaN/denormals.
  const u32 kEdges[] = {0x00000000, 0xffffffff, 0x80008000, 0x7c007c01,
                        0x03ff0001, 0xfc00fe00, 0x7bff8001, 0x7fffffff,
                        0x0007c0f8, 0x7c0fc03f, 0x00010001, 0xffc007ff};
  for (u32 k = 0; k < sizeof(kEdges) / 4; k++)
    for (u32 r = 0; r < 4; r++)
      in[r][k * 4 / 4] = kEdges[(k + r) % (sizeof(kEdges) / 4)];
  for (u32 dfmt = 1; dfmt <= 14; dfmt++) {
    for (u32 nfmt = 0; nfmt < 8; nfmt++) {
      if (!NfmtValid(dfmt, nfmt))
        continue;
      Asm a;
      a.Vop2(0x1a, 29, 132, 0);  // v29 = lane * 16
      a.Mtbuf(3, dfmt, nfmt, 29, 10, 0);
      const Buffer out = Run(a, in, 4);
      for (u32 l = 0; l < kLanes; l++) {
        const u8* bytes = reinterpret_cast<const u8*>(in.data()) + l * 16;
        for (u32 i = 0; i < 4; i++)
          ExpectComponent(out[kOut + i * kRegion + l],
                          LoadRef(bytes, dfmt, nfmt, i), nfmt, "tbuffer load",
                          dfmt, l, i);
      }
    }
  }
}

TEST_F(GcnExecMem, BufferLoadFormatTakesTheDescriptorFormat) {
  Inputs in{};
  for (u32 r = 0; r < 4; r++)
    for (u32 l = 0; l < kLanes; l++)
      in[r][l] = IntValue(l * 4 + r + 3) ^ (IntValue(l + r * 9) << 13);
  for (u32 dfmt : {3u, 6u, 9u, 10u, 12u}) {
    for (u32 nfmt : {0u, 1u, 4u, 5u, 7u}) {
      if (!NfmtValid(dfmt, nfmt))
        continue;
      // A second V# in s[8:11] with the format, then buffer_load_format_xyzw.
      Asm a;
      a.w.push_back(0xbe880300);  // s_mov_b32 s8, s0
      a.w.push_back(0xbe890301);  // s_mov_b32 s9, s1
      a.w.push_back(0xbe8a0302);  // s_mov_b32 s10, s2
      a.w.push_back(0xbe8b03ff);  // s_mov_b32 s11, format
      a.w.push_back((dfmt << 15) | (nfmt << 12));
      a.Vop2(0x1a, 29, 132, 0);
      a.w.push_back((0x38u << 26) | (0x03u << 18) | (1u << 12));
      a.w.push_back(29u | (10u << 8) | (2u << 16) | (128u << 24));
      const Buffer out = Run(a, in, 4);
      for (u32 l = 0; l < kLanes; l++) {
        const u8* bytes = reinterpret_cast<const u8*>(in.data()) + l * 16;
        for (u32 i = 0; i < 4; i++)
          ExpectComponent(out[kOut + i * kRegion + l],
                          LoadRef(bytes, dfmt, nfmt, i), nfmt,
                          "buffer_load_format", dfmt, l, i);
      }
    }
  }
}

const float kStoreFloats[] = {
    0.f,      -0.f,     1.f,       -1.f,     0.5f,       0.333333f, -0.25f,
    0.999f,   2.f,      255.7f,    65504.f,  65520.f,    65519.f,   1e-5f,
    6.1e-5f,  -2.f,     1e9f,      -1e9f,    1.0039f,    0.00196f,  123.456f,
    4096.5f,  64512.f,  65024.f,   65535.f,  3.0517578e-05f,
    5.9604645e-08f,     2.9802322e-08f,      8.940697e-08f};

// tbuffer_store_format_xyzw with the instruction's format or, with
// `descriptor_format`, buffer_store_format_xyzw through a V# carrying it.
void TypedStoresCase(GcnExecMem* test, bool descriptor_format) {
  Inputs in{};
  const u32 nf = sizeof(kStoreFloats) / 4;
  for (u32 r = 0; r < 4; r++)
    for (u32 l = 0; l < kLanes; l++)
      in[r][l] = F2U(kStoreFloats[(l * 3 + r * 7) % nf]);
  // NaN and the infinities in a few lanes.
  in[0][1] = 0x7fc00000;
  in[1][2] = 0x7f800000;
  in[2][3] = 0xff800000;
  in[3][4] = 0xffc00001;
  for (u32 dfmt = 1; dfmt <= 14; dfmt++) {
    for (u32 nfmt = 0; nfmt < 8; nfmt++) {
      if (!NfmtValid(dfmt, nfmt))
        continue;
      Inputs data = in;
      if (nfmt == 2 || nfmt == 3) {  // scaled: values the field can hold
        for (u32 r = 0; r < 4; r++)
          for (u32 l = 0; l < kLanes; l++)
            data[r][l] = F2U(float(IntValue(l + r) % 3) - (nfmt == 3 ? 1 : 0));
      }
      if (nfmt == 4 || nfmt == 5)
        for (u32 r = 0; r < 4; r++)
          for (u32 l = 0; l < kLanes; l++)
            data[r][l] = IntValue(l * 4 + r);
      Asm a;
      a.Vop2(0x1a, 29, 132, 0);
      a.AddImm(30, 29, kOut * 4);
      if (descriptor_format) {
        a.w.push_back(0xbe880300);  // s_mov_b32 s8, s0
        a.w.push_back(0xbe890301);  // s_mov_b32 s9, s1
        a.w.push_back(0xbe8a0302);  // s_mov_b32 s10, s2
        a.w.push_back(0xbe8b03ff);  // s_mov_b32 s11, format
        a.w.push_back((dfmt << 15) | (nfmt << 12));
        // buffer_store_format_xyzw v[2:5], v30, s[8:11] offen
        a.w.push_back((0x38u << 26) | (0x07u << 18) | (1u << 12));
        a.w.push_back(30u | (2u << 8) | (2u << 16) | (128u << 24));
      } else {
        a.Mtbuf(7, dfmt, nfmt, 30, 2, 0);
      }
      const Buffer out = test->Run(a, data, 0);
      const FormatInfo fi = FormatOf(dfmt);
      for (u32 l = 0; l < kLanes; l++) {
        u8 expect[16];
        std::memset(expect, 0, sizeof(expect));
        for (u32 k = 0; k < 4; k++) {
          const u32 fill = 0xdeadbeef;
          std::memcpy(expect + 4 * k, &fill, 4);
        }
        bool nan_field[4] = {};
        for (u32 i = 0; i < fi.comps; i++) {
          const u32 v = data[i][l];
          const float fv = U2F(v);
          const u32 w = fi.widths[i];
          const float cv = std::isnan(fv) ? 0.f : fv;
          u32 field = v;
          switch (nfmt) {
            case 0:
              field = u32(std::nearbyint(std::fmin(std::fmax(cv, 0.f), 1.f) *
                                         float((1u << w) - 1)));
              break;
            case 1:
              field = u32(i32(std::nearbyint(
                  std::fmin(std::fmax(cv, -1.f), 1.f) *
                  float((1u << (w - 1)) - 1))));
              break;
            case 2:
              field = u32(fv);
              break;
            case 3:
              field = u32(i32(fv));
              break;
            case 7:
              if (w == 32)
                break;
              field = SmallFloatFromF32Ref(fv, w == 16 ? 10 : w == 11 ? 6 : 5,
                                           w == 16);
              nan_field[i] = field == ~0u;
              break;
          }
          const u32 mask = w == 32 ? ~0u : (1u << w) - 1;
          if (nan_field[i])
            continue;
          if (fi.packed) {
            u32 word;
            std::memcpy(&word, expect, 4);
            word = (word & ~(mask << fi.offsets[i])) |
                   ((field & mask) << fi.offsets[i]);
            std::memcpy(expect, &word, 4);
          } else {
            const u32 masked = field & mask;
            std::memcpy(expect + fi.offsets[i] / 8, &masked, w / 8);
          }
        }
        const u8* got =
            reinterpret_cast<const u8*>(out.data()) + kOut * 4 + l * 16;
        for (u32 i = 0; i < fi.comps; i++) {
          const u32 w = fi.widths[i];
          const u32 mask = w == 32 ? ~0u : (1u << w) - 1;
          const u32 g = FieldOfBits(got, fi, i);
          const u32 e = FieldOfBits(expect, fi, i);
          if (nan_field[i]) {
            const u32 mant = w == 16 ? 10 : w == 11 ? 6 : 5;
            EXPECT_EQ((g >> mant) & 31, 31u) << "NaN dfmt " << dfmt;
            EXPECT_NE(g & ((1u << mant) - 1), 0u) << "NaN dfmt " << dfmt;
            continue;
          }
          if (nfmt <= 1 && g != e) {
            // Scaling by 2^n-1 may round the product either way of .5.
            EXPECT_LE(std::abs(i64(g & mask) - i64(e & mask)), 1)
                << "dfmt " << dfmt << " nfmt " << nfmt << " lane " << l
                << " comp " << i << " in " << Hex(data[i][l]);
            continue;
          }
          EXPECT_EQ(g, e) << "dfmt " << dfmt << " nfmt " << nfmt << " lane "
                          << l << " comp " << i << " in " << Hex(data[i][l]);
        }
        // Bytes past the format's footprint stay as they were.
        const u32 footprint =
            fi.packed ? 4 : (fi.offsets[fi.comps - 1] + fi.widths[fi.comps - 1]) / 8;
        for (u32 b = footprint; b < 16; b++)
          EXPECT_EQ(got[b], expect[b]) << "dfmt " << dfmt << " byte " << b;
      }
    }
  }
}

TEST_F(GcnExecMem, TypedStoresConvertEveryFormat) {
  TypedStoresCase(this, false);
}

TEST_F(GcnExecMem, BufferStoreFormatTakesTheDescriptorFormat) {
  TypedStoresCase(this, true);
}

// --- Buffer stores, and graphics stages writing buffers -------------------

// Byte, short, dword and x2/x3/x4 stores land on their bytes only; a load
// after buffer_wbinvl1_vol sees the lane's own store.
void StoresCase(GcnExecMem* test) {
  Inputs in{};
  for (u32 r = 0; r < kInputs; r++)
    for (u32 l = 0; l < kLanes; l++)
      in[r][l] = IntValue(l + r * 64) ^ (r * 0x01010101u);
  const u32 region = kRegion * 4;
  Asm a;
  a.AddImm(27, 0, kOut * 4);
  a.Mubuf(0x18, 27, 2, 0);  // store_byte in0 at out byte lane
  a.Vop2(0x1a, 28, 129, 0);  // v28 = lane * 2
  a.Mubuf(0x1a, 28, 3, kOut * 4 + 64);  // store_short in1
  a.Mubuf(0x1c, 1, 4, (kInputs + 1) * region);  // store_dword in2
  a.Vop2(0x1a, 29, 132, 0);  // v29 = lane * 16
  a.ExecBelow(16);
  a.Mubuf(0x1d, 29, 5, (kInputs + 2) * region);  // x2: in3, in4
  a.Mubuf(0x1f, 29, 5, (kInputs + 3) * region);  // x3: in3..in5
  a.Mubuf(0x1e, 29, 5, (kInputs + 4) * region);  // x4: in3..in6
  a.RestoreExec();
  a.w.push_back(0xe1c40000);  // buffer_wbinvl1_vol
  a.w.push_back(0);
  a.w.push_back(0xe1c00000);  // buffer_wbinvl1
  a.w.push_back(0);
  a.Mubuf(0x0c, 1, 12, (kInputs + 1) * region);
  a.Mubuf(0x1c, 1, 12, (kInputs + 5) * region);
  const Buffer out = test->Run(a, in, 0);
  const u8* got = reinterpret_cast<const u8*>(out.data()) + kOut * 4;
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
  for (u32 i = kOut + 6 * kRegion; i < kBufferDwords; i++)
    EXPECT_EQ(out[i], 0xdeadbeefu) << "untouched dword " << i;
}

TEST_F(GcnExecMem, BufferStoresWriteOnlyTheirBytes) {
  StoresCase(this);
}

// The write-back publishes every dword a dispatch stored, one that kept its
// staged value included, and no other: a CPU write the tracking missed
// survives where the dispatch did not store.
TEST_F(GcnExecMem, WriteBackPublishesExactlyTheStoredDwords) {
  if (!gpu::kCsWriteMask)
    GTEST_SKIP() << "Needs DELTA_GPU_CS_WRITE_MASK";
  Inputs in{};
  for (u32 l = 0; l < kLanes; l++)
    in[0][l] = 0xdeadbeef;
  Asm a;
  a.Mubuf(0x1c, 1, 2, kOut * 4);  // the staged value, back to output 0
  // Compare-swaps: output 2 never matches, output 3 swaps in the same value.
  a.MovImm(10, 0x5);
  a.MovImm(11, 0x12345678);
  a.Mubuf(0x31, 1, 10, (kOut + 2 * kRegion) * 4, true);
  a.MovImm(10, 0xdeadbeef);
  a.MovImm(11, 0xdeadbeef);
  a.Mubuf(0x31, 1, 10, (kOut + 3 * kRegion) * 4, true);
  const Buffer out = Run(a, in, 0, 8, false, [](u32* buf) {
    for (u32 l = 0; l < kLanes; l++)
      for (u32 r = 0; r < 4; r++)
        buf[kOut + r * kRegion + l] = 0x11111111 * (r + 1);
  });
  for (u32 l = 0; l < kLanes; l++) {
    EXPECT_EQ(out[kOut + l], 0xdeadbeefu) << "stored " << l;
    EXPECT_EQ(out[kOut + kRegion + l], 0x22222222u) << "not stored " << l;
    EXPECT_EQ(out[kOut + 2 * kRegion + l], 0x33333333u) << "cas missed " << l;
    EXPECT_EQ(out[kOut + 3 * kRegion + l], 0xdeadbeefu) << "cas matched " << l;
  }
}

class GcnExecMemGfx : public GcnExecMem,
                      public testing::WithParamInterface<Stage> {
 public:
  void SetUp() override {
    GcnExecMem::SetUp();
    stage = GetParam();
  }
};

TEST_P(GcnExecMemGfx, BufferStoresWriteOnlyTheirBytes) {
  StoresCase(this);
}

TEST_P(GcnExecMemGfx, BufferAtomicsMatchModel) {
  for (u32 op : kVmemAtomics)
    VmemAtomicCase(this, false, op, false);
}

TEST_P(GcnExecMemGfx, BufferAtomicsX2MatchModel) {
  for (u32 op : kVmemAtomics)
    VmemAtomicCase(this, false, op, true);
}

// Without Int64 buffer atomics the pairs update under lock words the
// renderer keeps past the staged guest bytes.
TEST_P(GcnExecMemGfx, X2AtomicsWithoutInt64AtomicsMatchModel) {
  struct Scope {
    bool was = gpu::gcn::HostInt64Atomics();
    Scope() { gpu::gcn::SetHostInt64Atomics(false); }
    ~Scope() { gpu::gcn::SetHostInt64Atomics(was); }
  } scope;
  for (u32 op : kVmemAtomics)
    VmemAtomicCase(this, false, op, true);
}

TEST_P(GcnExecMemGfx, TypedStoresConvertEveryFormat) {
  TypedStoresCase(this, false);
}

TEST_P(GcnExecMemGfx, BufferStoreFormatTakesTheDescriptorFormat) {
  TypedStoresCase(this, true);
}

INSTANTIATE_TEST_SUITE_P(Stages,
                         GcnExecMemGfx,
                         testing::Values(Stage::kVs, Stage::kPs),
                         [](const testing::TestParamInfo<Stage>& info) {
                           return info.param == Stage::kVs ? "Vs" : "Ps";
                         });

}  // namespace
