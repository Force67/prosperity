// GPU execution tests for the GCN scalar unit: SOP1/SOP2/SOPC/SOPK, the
// hardware registers behind s_getreg/s_setreg, SOPP state ops, s_memtime,
// and computed control flow (s_setpc/s_swappc/s_rfe, fork/join), each
// checked bit-exact against a CPU reference.
//
// Every case is one compute shader run over many input vectors. Per vector
// it loads s[16:23] from the input buffer, runs the op under test (which
// writes s40..s47 and may set SCC), and stores s40..s47 plus SCC to the
// output record of that vector.

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>

#include "base/arch.h"
#include "base/containers/array.h"
#include "base/containers/vector.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/render/compute/compute.h"
#include "gpu/render/device.h"
#include "gpu/render/renderer.h"
#include "options/options.h"

extern "C" void prosperity_gpu_end_of_pipe() {}

namespace {

using Input = base::Array<u32, 8>;
using Output = base::Array<u32, 9>;  // s40..s47, SCC

constexpr u32 kLit = 255;
constexpr u32 kExecLo = 126, kM0 = 124;
constexpr u32 kSentinel = 0xA5A50000u;
constexpr u32 kRecordDwords = 16;

u32 Sop1(u32 op, u32 sdst, u32 s0) {
  return (0x17du << 23) | (sdst << 16) | (op << 8) | s0;
}
u32 Sop2(u32 op, u32 sdst, u32 s0, u32 s1) {
  return (2u << 30) | (op << 23) | (sdst << 16) | (s1 << 8) | s0;
}
u32 Sopc(u32 op, u32 s0, u32 s1) {
  return (0x17eu << 23) | (op << 16) | (s1 << 8) | s0;
}
u32 Sopk(u32 op, u32 sdst, u32 simm) {
  return (0xbu << 28) | (op << 23) | (sdst << 16) | (simm & 0xFFFF);
}
u32 Sopp(u32 op, u32 simm = 0) {
  return (0x17fu << 23) | (op << 16) | (simm & 0xFFFF);
}
u32 HwReg(u32 id, u32 offset, u32 size) {
  return id | (offset << 6) | ((size - 1) << 11);
}

class Code {
 public:
  void Put(u32 w) { words_.push_back(w); }
  void Put(u32 w, u32 literal) {
    words_.push_back(w);
    words_.push_back(literal);
  }
  u32 Pc() const { return static_cast<u32>(words_.size()); }
  // Patches the SIMM16 of the branch at `at` to land on the current pc.
  void Land(u32 at) {
    const i32 delta = static_cast<i32>(Pc()) - static_cast<i32>(at + 1);
    words_[at] = (words_[at] & 0xFFFF0000u) | (static_cast<u32>(delta) & 0xFFFF);
  }
  void SetWord(u32 at, u32 w) { words_[at] = w; }
  const base::Vector<u32>& words() const { return words_; }

 private:
  base::Vector<u32> words_;
};

// s_getpc_b64 s[p:p+1] (its value: the address of the next dword) followed
// by a 64-bit add making s[p:p+1] the address of dword `target_pc`. Returns
// the pc of the literal so a caller that does not know the target yet can
// patch it; `getpc_next` receives the pc the literal is relative to.
u32 PointAt(Code& c, u32 p, u32* getpc_next) {
  c.Put(Sop1(0x1f, p, 0));
  *getpc_next = c.Pc();
  c.Put(Sop2(0x00, p, p, kLit), 0);
  c.Put(Sop2(0x04, p + 1, p + 1, 128));
  return *getpc_next + 1;
}
void Retarget(Code& c, u32 literal_pc, u32 getpc_next, u32 target_pc) {
  c.SetWord(literal_pc, (target_pc - getpc_next) * 4);
}

bool FlushCsWritesLanded(gpu::render::Renderer& renderer) {
  return gpu::render::FlushCsWrites(renderer) &&
         gpu::render::SettleGuestWrites(0, ~0ull >> 1, "test");
}

void* Aligned(size_t alignment, size_t bytes) {
  void* p = std::aligned_alloc(alignment, (bytes + alignment - 1) &
                                              ~(alignment - 1));
  std::memset(p, 0, bytes);
  return p;
}

// Runs `body` once per input of one dispatch and returns the outputs.
template <typename Body>
bool RunScalarBatch(const base::Vector<Input>& inputs,
                    Body body,
                    base::Vector<Output>& outputs) {
  static const bool options_ready = (options::Init(), true);
  (void)options_ready;
  auto& renderer = gpu::render::DefaultRenderer();
  if (!gpu::render::Init(renderer))
    return false;
  Code c;
  for (u32 k = 0; k < inputs.size(); k++) {
    c.Put(Sop1(0x03, 8, kLit), k * 32);
    // s_buffer_load_dwordx8 s[16:23], s[4:7], s8
    c.Put((0x18u << 27) | (0x0bu << 22) | (16u << 15) | (2u << 9) | 8u);
    c.Put(Sopp(0x0c));
    for (u32 j = 0; j < 8; j++)
      c.Put(Sop1(0x03, 40 + j, kLit), kSentinel + j);
    c.Put(Sopc(0x06, 128, 129));  // SCC = 0
    body(c, k);
    c.Put(Sop2(0x0a, 48, 129, 128));  // s48 = SCC
    c.Put(Sop1(0x03, 9, kLit), k * kRecordDwords * 4);
    for (u32 j = 0; j < 9; j++) {
      c.Put((0x3fu << 25) | (1u << 17) | (1u << 9) | (40 + j));  // v_mov v1
      // buffer_store_dword v1, off, s[0:3], s9 offset:4j
      c.Put((0x38u << 26) | (0x1cu << 18) | (j * 4), (1u << 8) | (9u << 24));
    }
  }
  c.Put(Sopp(0x01));
  const size_t code_dwords = c.words().size() + 64;
  auto* code = static_cast<u32*>(Aligned(256, code_dwords * 4));
  std::memcpy(code, c.words().data(), c.words().size() * 4);

  const u32 out_dwords = static_cast<u32>(inputs.size()) * kRecordDwords;
  auto* out = static_cast<u32*>(Aligned(65536, out_dwords * 4));
  auto* in = static_cast<u32*>(Aligned(65536, inputs.size() * 32 + 64));
  for (u32 k = 0; k < inputs.size(); k++)
    std::memcpy(in + 8 * k, inputs[k].data(), 32);

  auto* program =
      new gpu::gcn::RecompiledCs(gpu::gcn::RecompileCompute({.cs_code = code,
                                                             .num_thread_x = 64,
                                                             .num_thread_y = 1,
                                                             .num_thread_z = 1,
                                                             .user_sgpr = 8,
                                                             .tgid_enable = 0,
                                                             .lds_dwords = 0}));
  EXPECT_TRUE(program->ok);
  if (!program->ok)
    return false;
  gpu::render::ComputeInfo ci;
  ci.cs_addr = reinterpret_cast<u64>(code);
  ci.recomp = program;
  ci.groups[0] = ci.groups[1] = ci.groups[2] = 1;
  const auto v_sharp = [](u32* ud, const void* base, u32 dwords) {
    const u64 b = reinterpret_cast<u64>(base);
    ud[0] = static_cast<u32>(b);
    ud[1] = static_cast<u32>(b >> 32) | (4u << 16);
    ud[2] = dwords;
    ud[3] = (4u << 15) | (4u << 12);
  };
  v_sharp(ci.user_data, out, out_dwords);
  v_sharp(ci.user_data + 4, in, static_cast<u32>(inputs.size()) * 8 + 16);
  ci.num_res = static_cast<u32>(program->resources.size());
  for (u32 i = 0; i < ci.num_res; i++) {
    const gpu::gcn::CsResource& r = program->resources[i];
    auto& res = ci.res[i];
    const bool output = r.base_sgpr == 0;
    res.base = reinterpret_cast<u64>(output ? out : in);
    res.size = res.guest_size =
        output ? out_dwords * 4u : inputs.size() * 32 + 64;
    res.binding = r.binding;
    res.written = res.shader_writes = output;
  }
  EXPECT_TRUE(gpu::render::Dispatch(renderer, ci));
  EXPECT_TRUE(FlushCsWritesLanded(renderer));
  outputs.resize(inputs.size());
  for (u32 k = 0; k < inputs.size(); k++)
    std::memcpy(outputs[k].data(), out + k * kRecordDwords, 36);
  return true;
}

// The CS decoder reads at most 2048 dwords, so long input lists run as
// several dispatches.
template <typename Body>
bool RunScalar(const base::Vector<Input>& inputs,
               Body body,
               base::Vector<Output>& outputs) {
  constexpr u32 kBatch = 12;
  outputs.clear();
  for (u32 first = 0; first < inputs.size(); first += kBatch) {
    base::Vector<Input> batch;
    for (u32 k = first; k < inputs.size() && k < first + kBatch; k++)
      batch.push_back(inputs[k]);
    base::Vector<Output> got;
    if (!RunScalarBatch(batch, body, got))
      return false;
    for (const Output& o : got)
      outputs.push_back(o);
  }
  return true;
}

Output Sentinels(u32 scc = 0) {
  Output o;
  for (u32 j = 0; j < 8; j++)
    o[j] = kSentinel + j;
  o[8] = scc;
  return o;
}

// Runs and compares every output word against `ref`.
template <typename Body, typename Ref>
void ExpectScalar(const char* what,
                  const base::Vector<Input>& inputs,
                  Body body,
                  Ref ref) {
  base::Vector<Output> got;
  if (!RunScalar(inputs, body, got))
    GTEST_SKIP() << "A Vulkan device is required";
  for (u32 k = 0; k < inputs.size(); k++) {
    Output want = Sentinels();
    ref(inputs[k], want);
    for (u32 j = 0; j < 9; j++)
      EXPECT_EQ(got[k][j], want[j])
          << what << " vector " << k << " word " << j << " (in " << std::hex
          << inputs[k][0] << " " << inputs[k][1] << " " << inputs[k][2] << " "
          << inputs[k][3] << ")";
  }
}

u64 Pair(const Input& in, u32 i) {
  return in[i] | (static_cast<u64>(in[i + 1]) << 32);
}
void Put64(Output& o, u32 i, u64 v) {
  o[i] = static_cast<u32>(v);
  o[i + 1] = static_cast<u32>(v >> 32);
}

base::Vector<Input> EdgeInputs() {
  static const u32 kWords[] = {
      0u,          1u,          2u,          0x80000000u, 0x7FFFFFFFu,
      0xFFFFFFFFu, 0xFFFFFFFEu, 0x00010000u, 0x0000FFFFu, 0x12345678u,
      0x87654321u, 0xF0F0F0F0u, 0x0F0F0F0Fu, 0x00800001u, 0x40000000u,
      0xC0000000u, 0x00000100u, 0xFFFF0000u};
  constexpr u32 n = sizeof(kWords) / sizeof(kWords[0]);
  base::Vector<Input> out;
  for (u32 i = 0; i < 36; i++) {
    Input in;
    for (u32 j = 0; j < 8; j++)
      in[j] = kWords[(i * 7 + j * 5 + (i / n) * 3) % n];
    out.push_back(in);
  }
  // Pairs that only differ across the 32-bit boundary.
  out.push_back({0u, 1u, 32u, 0u, 63u, 0u, 0u, 0u});
  out.push_back({0xFFFFFFFFu, 0x7FFFFFFFu, 31u, 0x00200020u, 0x003F0001u, 0, 0,
                 0});
  out.push_back({0x80000000u, 0xFFFFFFFFu, 0x00400000u, 0x00080038u, 1, 0, 0,
                 0});
  return out;
}

u32 BitRev32(u32 x) {
  u32 r = 0;
  for (u32 i = 0; i < 32; i++)
    r |= ((x >> i) & 1u) << (31 - i);
  return r;
}

u32 QuadMaskRef(u64 x, u32 quads) {
  u32 r = 0;
  for (u32 i = 0; i < quads; i++)
    if ((x >> (4 * i)) & 0xF)
      r |= 1u << i;
  return r;
}

u64 WqmRef(u64 x, u32 quads) {
  u64 r = 0;
  for (u32 i = 0; i < quads; i++)
    if ((x >> (4 * i)) & 0xF)
      r |= 0xFull << (4 * i);
  return r;
}

TEST(GcnExecScalar, Sop1BitOps) {
  // s_brev_b64 s[40:41], s[16:17]; s_flbit_i32_i64 s42, s[18:19];
  // s_quadmask_b32 s43, s20 (SCC); s_quadmask_b64 s[44:45], s[16:17] (SCC);
  // s_wqm_b32 s46, s21; s_flbit_i32 s47, s22.
  ExpectScalar(
      "sop1 bit ops", EdgeInputs(),
      [](Code& c, u32) {
        c.Put(Sop1(0x0c, 40, 16));
        c.Put(Sop1(0x18, 42, 18));
        c.Put(Sop1(0x2c, 43, 20));
        c.Put(Sop1(0x2d, 44, 16));
        c.Put(Sop1(0x09, 46, 21));
        c.Put(Sop1(0x17, 47, 22));
      },
      [](const Input& in, Output& o) {
        const u64 a = Pair(in, 0);
        Put64(o, 0, (static_cast<u64>(BitRev32(in[0])) << 32) | BitRev32(in[1]));
        const i64 b = static_cast<i64>(Pair(in, 2));
        u32 flbit64 = ~0u;
        for (u32 i = 0; i < 64; i++)
          if (((b >> (63 - i)) & 1) != ((b >> 63) & 1)) {
            flbit64 = i;
            break;
          }
        o[2] = flbit64;
        o[3] = QuadMaskRef(in[4], 8);
        const u32 q64 = QuadMaskRef(a, 16);
        Put64(o, 4, q64);
        o[6] = static_cast<u32>(WqmRef(in[5], 8));
        const i32 c = static_cast<i32>(in[6]);
        u32 flbit = ~0u;
        for (u32 i = 0; i < 32; i++)
          if (((c >> (31 - i)) & 1) != ((c >> 31) & 1)) {
            flbit = i;
            break;
          }
        o[7] = flbit;
        o[8] = o[6] != 0;  // the last SCC writer is s_wqm_b32
      });
}

TEST(GcnExecScalar, Sop1WqmAndQuadmaskScc) {
  ExpectScalar(
      "s_wqm_b64 / s_quadmask scc", EdgeInputs(),
      [](Code& c, u32) {
        c.Put(Sop1(0x2d, 44, 16));  // s_quadmask_b64 s[44:45], s[16:17]
        c.Put(Sop2(0x0a, 46, 129, 128));  // s46 = SCC
        c.Put(Sop1(0x0a, 40, 18));        // s_wqm_b64 s[40:41], s[18:19]
      },
      [](const Input& in, Output& o) {
        const u32 q = QuadMaskRef(Pair(in, 0), 16);
        Put64(o, 4, q);
        o[6] = q != 0;
        const u64 w = WqmRef(Pair(in, 2), 16);
        Put64(o, 0, w);
        o[8] = w != 0;
      });
}

TEST(GcnExecScalar, Sop1MovRelativeToM0) {
  // M0 = s16 & 7. s_movrels_b32 s40, s24 (reads s[24 + M0]);
  // s_movrels_b64 s[42:43], s[24:25]; s_movreld_b32 s28, s17 (writes
  // s[28 + M0]); s_movreld_b64 s[34:35], s[18:19]; then copy s24..s39 out
  // through a fixed window.
  base::Vector<Input> inputs = EdgeInputs();
  for (u32 k = 0; k < inputs.size(); k++)
    inputs[k][0] = k & 7;
  ExpectScalar(
      "s_movrels / s_movreld", inputs,
      [](Code& c, u32) {
        for (u32 r = 24; r < 48 - 8; r++)
          c.Put(Sop1(0x03, r, kLit), 0x1000u + r);
        c.Put(Sop2(0x0e, kM0, 16, 135));  // s_and_b32 m0, s16, 7
        c.Put(Sop1(0x2e, 40, 24));
        c.Put(Sop1(0x2f, 42, 24));
        c.Put(Sop1(0x30, 28, 17));
        c.Put(Sop1(0x31, 34, 18));
        // s44 = s28 + 3, s45 = s[34 + 1]... read back the regions written.
        c.Put(Sop1(0x2e, 44, 28));  // s44 = s[28 + M0]
        c.Put(Sop1(0x2e, 45, 34));  // s45 = s[34 + M0]
        c.Put(Sop1(0x2e, 46, 35));  // s46 = s[35 + M0]
        c.Put(Sop1(0x03, 47, 29));  // s47 = s29 (fixed)
      },
      [](const Input& in, Output& o) {
        u32 s[64] = {};
        for (u32 j = 0; j < 8; j++)
          s[40 + j] = kSentinel + j;
        for (u32 r = 24; r < 40; r++)
          s[r] = 0x1000u + r;
        const u32 m0 = in[0] & 7;
        s[40] = s[24 + m0];
        const u32 lo = s[24 + m0], hi = s[25 + m0];
        s[42] = lo;
        s[43] = hi;
        s[28 + m0] = in[1];
        s[34 + m0] = in[2];
        s[35 + m0] = in[3];
        s[44] = s[28 + m0];
        s[45] = s[34 + m0];
        s[46] = s[35 + m0];
        s[47] = s[29];
        for (u32 j = 0; j < 8; j++)
          o[j] = s[40 + j];
        o[8] = m0 != 0;  // from s_and_b32 m0
      });
}

TEST(GcnExecScalar, Sop2Bfe64) {
  // s_bfe_i64 s[40:41], s[16:17], s18; s_bfe_u64 s[42:43], s[16:17], s18;
  // s_bfe_i32 s44, s19, s20; s_bfe_u32 s45, s19, s20. SCC from bfe_i64 is
  // kept in s46.
  ExpectScalar(
      "s_bfe_*", EdgeInputs(),
      [](Code& c, u32) {
        c.Put(Sop2(0x2a, 40, 16, 18));
        c.Put(Sop2(0x0a, 46, 129, 128));
        c.Put(Sop2(0x29, 42, 16, 18));
        c.Put(Sop2(0x28, 44, 19, 20));
        c.Put(Sop2(0x27, 45, 19, 20));
      },
      [](const Input& in, Output& o) {
        const u64 a = Pair(in, 0);
        const u32 off64 = in[2] & 63;
        const u32 width64 = (in[2] >> 16) & 0x7F;
        const u32 w64 = width64 < 64 - off64 ? width64 : 64 - off64;
        const u64 sh = a >> off64;
        const u64 mask = w64 >= 64 ? ~0ull : (1ull << w64) - 1;
        const u64 u = sh & mask;
        u64 sx = u;
        if (w64 && w64 < 64 && ((u >> (w64 - 1)) & 1))
          sx |= ~mask;
        Put64(o, 0, sx);
        o[6] = sx != 0;
        Put64(o, 2, u);
        const u32 off = in[4] & 31, width = (in[4] >> 16) & 0x7F;
        const u32 w = width < 32 - off ? width : 32 - off;
        const u32 m32 = w >= 32 ? ~0u : (1u << w) - 1;
        const u32 u32v = (in[3] >> off) & m32;
        u32 s32 = u32v;
        if (w && w < 32 && ((u32v >> (w - 1)) & 1))
          s32 |= ~m32;
        o[4] = s32;
        o[5] = u32v;
        o[8] = u32v != 0;
      });
}

TEST(GcnExecScalar, Sopc64BitTests) {
  // s_bitcmp0_b64 / s_bitcmp1_b64 s[16:17], s18, captured after each.
  ExpectScalar(
      "s_bitcmp*_b64", EdgeInputs(),
      [](Code& c, u32) {
        c.Put(Sopc(0x0e, 16, 18));
        c.Put(Sop2(0x0a, 40, 129, 128));
        c.Put(Sopc(0x0f, 16, 19));
        c.Put(Sop2(0x0a, 41, 129, 128));
        c.Put(Sopc(0x0c, 20, 21));  // s_bitcmp0_b32
        c.Put(Sop2(0x0a, 42, 129, 128));
        c.Put(Sopc(0x0f, 16, 18));
      },
      [](const Input& in, Output& o) {
        const u64 a = Pair(in, 0);
        o[0] = ((a >> (in[2] & 63)) & 1) == 0;
        o[1] = ((a >> (in[3] & 63)) & 1) != 0;
        o[2] = ((in[4] >> (in[5] & 31)) & 1) == 0;
        o[8] = ((a >> (in[2] & 63)) & 1) != 0;
      });
}

TEST(GcnExecScalar, SixtyFourBitOperandsWidenConstants) {
  // A float inline constant in a 64-bit operand is the double; a literal is
  // zero-extended, also for s_ashr_i64.
  ExpectScalar(
      "64-bit constants", EdgeInputs(),
      [](Code& c, u32) {
        c.Put(Sop1(0x04, 40, 242));               // s_mov_b64 1.0
        c.Put(Sop2(0x0f, 42, 16, 240));           // s_and_b64 s[16:17], 0.5
        c.Put(Sop2(0x23, 44, kLit, 18), 0x80000000u);  // s_ashr_i64 lit, s18
        c.Put(Sop1(0x04, 46, 0xC1));              // s_mov_b64 -1
      },
      [](const Input& in, Output& o) {
        Put64(o, 0, 0x3FF0000000000000ull);
        Put64(o, 2, Pair(in, 0) & 0x3FE0000000000000ull);
        const u64 lit = 0x80000000ull;
        const u64 r = static_cast<u64>(static_cast<i64>(lit) >> (in[2] & 63));
        Put64(o, 4, r);
        o[8] = r != 0;
        Put64(o, 6, ~0ull);
      });
}

TEST(GcnExecScalar, MovFedAndMulkScc) {
  // s_mov_fed_b32 s40, s16; SCC = in[1] & 1; s_mulk_i32 s41 (= s17), 3
  // keeps it.
  ExpectScalar(
      "s_mov_fed / s_mulk", EdgeInputs(),
      [](Code& c, u32) {
        c.Put(Sop1(0x35, 40, 16));
        c.Put(Sopc(0x0d, 17, 128));  // SCC = s17 bit 0
        c.Put(Sop1(0x03, 41, 18));
        c.Put(Sopk(0x10, 41, 0xFFFD));  // s_mulk_i32 s41, -3
      },
      [](const Input& in, Output& o) {
        o[0] = in[0];
        o[1] = static_cast<u32>(static_cast<i32>(in[2]) * -3);
        o[8] = in[1] & 1;
      });
}

TEST(GcnExecScalar, HardwareRegisters) {
  // MODE starts at the Orbis default; partial s_setreg merges; the
  // imm32 form writes a field; TRAPSTS keeps what is written; STATUS shows
  // SCC, EXECZ/VCCZ, VALID and EXPORT_RDY plus s_setprio / s_sethalt.
  ExpectScalar(
      "s_getreg / s_setreg", EdgeInputs(),
      [](Code& c, u32 k) {
        // MODE and TRAPSTS persist across the vectors of one dispatch; the
        // first vector reads the initial MODE, the others reset it.
        if (k)
          c.Put(Sopk(0x15, 0, HwReg(1, 0, 32)), 0x1C0u);
        c.Put(Sopk(0x12, 40, HwReg(1, 0, 32)));   // s40 = MODE
        c.Put(Sopk(0x13, 16, HwReg(1, 4, 8)));    // MODE[11:4] = s16[7:0]
        c.Put(Sopk(0x12, 41, HwReg(1, 0, 32)));
        c.Put(Sopk(0x15, 0, HwReg(1, 0, 4)), 0xFFFFFFF5u);  // MODE[3:0] = 5
        c.Put(Sopk(0x12, 42, HwReg(1, 2, 6)));    // MODE[7:2]
        c.Put(Sopk(0x13, 17, HwReg(3, 0, 32)));   // TRAPSTS = s17
        c.Put(Sopk(0x12, 43, HwReg(3, 0, 32)));
        c.Put(Sopp(0x0f, 2));                     // s_setprio 2
        c.Put(Sopp(0x0d, 1));                     // s_sethalt 1
        c.Put(Sopc(0x0d, 18, 128));               // SCC = s18 & 1
        c.Put(Sopk(0x12, 44, HwReg(2, 0, 32)));   // STATUS
        c.Put(Sopk(0x12, 45, HwReg(7, 0, 32)));   // IB_STS
        c.Put(Sopk(0x13, 19, HwReg(4, 0, 32)));   // HW_ID is read-only
        c.Put(Sopk(0x12, 46, HwReg(4, 0, 32)));
        c.Put(Sopk(0x12, 47, HwReg(1, 28, 4)));   // VSKIP + CSP
        c.Put(Sopp(0x0d, 0));
      },
      [](const Input& in, Output& o) {
        u32 mode = 0x1C0;
        o[0] = mode;
        mode = (mode & ~0xFF0u) | ((in[0] & 0xFF) << 4);
        o[1] = mode;
        mode = (mode & ~0xFu) | 5u;
        o[2] = (mode >> 2) & 0x3F;
        o[3] = in[1];
        // VCC was never written, so VCCZ is set; EXEC is not zero.
        o[4] = (in[2] & 1) | (1u << 8) | (1u << 10) | (1u << 16) | (2u << 3) |
               (1u << 13);
        o[5] = 0;
        o[6] = 0;
        o[7] = (mode >> 28) & 0xF;
        o[8] = in[2] & 1;
      });
}

TEST(GcnExecScalar, SetvskipSkipsVectorOps) {
  // VSKIP = s16[s17]; a v_mov while it is set must not land.
  base::Vector<Input> inputs = EdgeInputs();
  for (u32 k = 0; k < inputs.size(); k++)
    inputs[k][1] = k % 5;
  ExpectScalar(
      "s_setvskip", inputs,
      [](Code& c, u32) {
        c.Put((0x3fu << 25) | (2u << 17) | (1u << 9) | kLit, 0x5EEDu);
        c.Put(Sopc(0x10, 16, 17));                         // s_setvskip
        c.Put((0x3fu << 25) | (2u << 17) | (1u << 9) | 18);  // v_mov v2, s18
        c.Put(Sopk(0x12, 41, HwReg(1, 28, 1)));
        c.Put(Sopc(0x10, 128, 128));                       // VSKIP = 0
        c.Put((0x3fu << 25) | (40u << 17) | (2u << 9) | 258);  // readfirstlane
      },
      [](const Input& in, Output& o) {
        const bool skip = (in[0] >> (in[1] & 31)) & 1;
        o[0] = skip ? 0x5EEDu : in[2];
        o[1] = skip;
      });
}

TEST(GcnExecScalar, StateOnlySoppOpsRun) {
  // The SOPP ops with no effect on the program's values translate and run.
  ExpectScalar(
      "sopp no-ops", EdgeInputs(),
      [](Code& c, u32) {
        c.Put(Sopp(0x10, 1));    // s_sendmsg MSG_INTERRUPT
        c.Put(Sopp(0x10, 3));    // s_sendmsg MSG_GS_DONE outside a GS
        c.Put(Sopp(0x10, 15));   // s_sendmsg MSG_SYSMSG
        c.Put(Sopp(0x11, 1));    // s_sendmsghalt
        c.Put(Sopp(0x0b, 0));    // s_setkill
        c.Put(Sopp(0x0e, 2));    // s_sleep
        c.Put(Sopp(0x13));       // s_icache_inv
        c.Put(Sopp(0x14, 1));    // s_incperflevel
        c.Put(Sopp(0x15, 1));    // s_decperflevel
        c.Put(Sopp(0x16));       // s_ttracedata
        c.Put(Sopp(0x17, 1));    // s_cbranch_cdbgsys: never taken
        c.Put(Sop1(0x03, 40, 16));
        c.Put(Sopp(0x1a, 1));    // s_cbranch_cdbgsys_and_user
        c.Put(Sop1(0x03, 41, 17));
        // s_dcache_inv, s_dcache_inv_vol
        c.Put((0x18u << 27) | (0x1fu << 22));
        c.Put((0x18u << 27) | (0x1du << 22));
      },
      [](const Input& in, Output& o) {
        o[0] = in[0];
        o[1] = in[1];
      });
}

TEST(GcnExecScalar, MemtimeIncreases) {
  base::Vector<Output> got;
  if (!RunScalar(EdgeInputs(),
                 [](Code& c, u32) {
                   // s_memtime s[30:31]; s_memtime s[32:33]
                   c.Put((0x18u << 27) | (0x1eu << 22) | (30u << 15));
                   c.Put((0x18u << 27) | (0x1eu << 22) | (32u << 15));
                   c.Put(Sop2(0x01, 40, 32, 30));  // delta lo
                   c.Put(Sop2(0x05, 41, 33, 31));  // delta hi
                   c.Put(Sop2(0x10, 42, 30, 31));  // first != 0
                 },
                 got))
    GTEST_SKIP() << "A Vulkan device is required";
  for (const Output& o : got) {
    const u64 delta = o[0] | (static_cast<u64>(o[1]) << 32);
    EXPECT_GT(delta, 0u);
    EXPECT_LT(delta, 1ull << 40);
    EXPECT_NE(o[2], 0u);
  }
}

// ---- computed control flow -------------------------------------------------

TEST(GcnExecScalar, SetpcToAConstantOffsetIsABranch) {
  // s_getpc + add + s_setpc over an instruction; s_rfe_b64 the same way.
  ExpectScalar(
      "s_setpc / s_rfe constant target", EdgeInputs(),
      [](Code& c, u32) {
        for (u32 op : {0x20u, 0x22u}) {
          u32 next;
          const u32 lit = PointAt(c, 30, &next);
          c.Put(Sop1(op, 0, 30));
          c.Put(Sop1(0x03, op == 0x20 ? 40 : 42, kLit), 0xBAD);
          Retarget(c, lit, next, c.Pc());
          c.Put(Sop1(0x03, op == 0x20 ? 41 : 43, 16));
        }
      },
      [](const Input& in, Output& o) {
        o[1] = in[0];
        o[3] = in[0];
      });
}

TEST(GcnExecScalar, JumpTableThroughSetpc) {
  // s[30:31] = getpc + 16 * (s16 % 4) + table offset; each 4-dword entry
  // sets s40 and branches to the end. A computed target can be any
  // instruction, so every instruction becomes a block: keep it short.
  base::Vector<Input> inputs = EdgeInputs();
  inputs.resize(8);
  for (u32 k = 0; k < inputs.size(); k++)
    inputs[k][0] = k % 4;
  ExpectScalar(
      "jump table", inputs,
      [](Code& c, u32) {
        c.Put(Sop1(0x1f, 30, 0));
        const u32 next = c.Pc();
        c.Put(Sop2(0x0e, 32, 16, 131));        // s32 = s16 & 3
        c.Put(Sop2(0x1e, 32, 32, 132));        // s32 <<= 4
        const u32 lit = c.Pc() + 1;
        c.Put(Sop2(0x00, 32, 32, kLit), 0);    // + table offset
        c.Put(Sop2(0x00, 30, 30, 32));
        c.Put(Sop2(0x04, 31, 31, 128));
        c.Put(Sop1(0x20, 0, 30));
        c.SetWord(lit, (c.Pc() - next) * 4);
        u32 ends[4];
        for (u32 e = 0; e < 4; e++) {
          c.Put(Sop1(0x03, 40, kLit), 0x7000u + e);
          ends[e] = c.Pc();
          c.Put(Sopp(0x02));
          c.Put(Sopp(0x00));
        }
        for (u32 e = 0; e < 4; e++)
          c.Land(ends[e]);
        c.Put(Sop1(0x03, 41, 17));
      },
      [](const Input& in, Output& o) {
        o[0] = 0x7000u + (in[0] & 3);
        o[1] = in[1];
      });
}

TEST(GcnExecScalar, JumpTableBuiltInAnotherPair) {
  // The compiler often adds the table offset into a fresh pair:
  // s_add_u32 s34, s30, s32; s_addc_u32 s35, s31, 0; s_setpc s[34:35].
  base::Vector<Input> inputs = EdgeInputs();
  inputs.resize(8);
  for (u32 k = 0; k < inputs.size(); k++)
    inputs[k][0] = k % 4;
  ExpectScalar(
      "jump table in another pair", inputs,
      [](Code& c, u32) {
        c.Put(Sop1(0x1f, 30, 0));
        const u32 next = c.Pc();
        c.Put(Sop2(0x0e, 32, 16, 131));  // s32 = s16 & 3
        c.Put(Sop2(0x1e, 32, 32, 132));  // s32 <<= 4
        const u32 lit = c.Pc() + 1;
        c.Put(Sop2(0x00, 32, 32, kLit), 0);
        c.Put(Sop2(0x00, 34, 30, 32));
        c.Put(Sop2(0x04, 35, 31, 128));
        c.Put(Sop1(0x20, 0, 34));
        c.SetWord(lit, (c.Pc() - next) * 4);
        u32 ends[4];
        for (u32 e = 0; e < 4; e++) {
          c.Put(Sop1(0x03, 40, kLit), 0x7100u + e);
          ends[e] = c.Pc();
          c.Put(Sopp(0x02));
          c.Put(Sopp(0x00));
        }
        for (u32 e = 0; e < 4; e++)
          c.Land(ends[e]);
        c.Put(Sop1(0x03, 41, 17));
      },
      [](const Input& in, Output& o) {
        o[0] = 0x7100u + (in[0] & 3);
        o[1] = in[1];
      });
}

TEST(GcnExecScalar, ReturnAddressSpilledThroughAVgpr) {
  // The callee spills the return address to lanes of v3 (v_writelane), lets
  // s[28:29] be clobbered, and returns through the pair v_readlane rebuilds
  // in s[36:37].
  const auto vop3 = [](Code& c, u32 op, u32 vdst, u32 src0, u32 src1) {
    c.Put((0x34u << 26) | (op << 17) | vdst, src0 | (src1 << 9));
  };
  ExpectScalar(
      "spilled return address", EdgeInputs(),
      [&](Code& c, u32) {
        u32 next;
        const u32 lit = PointAt(c, 30, &next);
        c.Put(Sop1(0x21, 28, 30));       // s_swappc s[28:29], s[30:31]
        c.Put(Sop1(0x03, 41, 17));       // after the return
        const u32 skip = c.Pc();
        c.Put(Sopp(0x02));
        Retarget(c, lit, next, c.Pc());
        vop3(c, 0x102, 3, 28, 128);      // v_writelane_b32 v3, s28, 0
        vop3(c, 0x102, 3, 29, 129);      // v_writelane_b32 v3, s29, 1
        c.Put(Sop1(0x04, 28, 128));      // clobber s[28:29]
        c.Put(Sop1(0x03, 40, 16));
        vop3(c, 0x101, 36, 259, 128);    // v_readlane_b32 s36, v3, 0
        vop3(c, 0x101, 37, 259, 129);    // v_readlane_b32 s37, v3, 1
        c.Put(Sop1(0x20, 0, 36));        // return
        c.Land(skip);
      },
      [](const Input& in, Output& o) {
        o[0] = in[0];
        o[1] = in[1];
      });
}

TEST(GcnExecScalar, SwappcCallsAndReturns) {
  // Two calls to one subroutine (s40 += s16, s41 += 1) that returns through
  // s_setpc_b64 of the saved address; the return can go to either site.
  ExpectScalar(
      "s_swappc / s_setpc return", EdgeInputs(),
      [](Code& c, u32) {
        c.Put(Sop1(0x03, 40, 128));
        c.Put(Sop1(0x03, 41, 128));
        u32 next[2], lit[2];
        lit[0] = PointAt(c, 30, &next[0]);
        c.Put(Sop1(0x21, 28, 30));  // s_swappc s[28:29], s[30:31]
        c.Put(Sop2(0x00, 42, 41, 128));  // s42 = s41 after the first call
        lit[1] = PointAt(c, 30, &next[1]);
        c.Put(Sop1(0x21, 28, 30));
        c.Put(Sop2(0x00, 43, 41, 128));
        const u32 skip = c.Pc();
        c.Put(Sopp(0x02));
        for (u32 i = 0; i < 2; i++)
          Retarget(c, lit[i], next[i], c.Pc());
        c.Put(Sop2(0x00, 40, 40, 16));
        c.Put(Sop2(0x00, 41, 41, 129));
        c.Put(Sop1(0x20, 0, 28));  // return
        c.Land(skip);
      },
      [](const Input& in, Output& o) {
        o[0] = in[0] + in[0];
        o[1] = 2;
        o[2] = 1;
        o[3] = 2;
        // SCC: the last s_add_u32 to run is s43 = s41 + 0, no carry.
        o[8] = 0;
      });
}

// The ISA's fork/join, run on the CPU over a 64-bit EXEC.
struct ForkModel {
  u64 exec;
  u32 csp = 0;
  u64 stack_pc[8] = {}, stack_mask[8] = {};
  // Returns true when the fork jumps to its target.
  bool Fork(u64 mask, u64 target, u64 fall) {
    const u64 pass = mask & exec, fail = ~mask & exec;
    if (pass == exec)
      return true;
    if (fail == exec)
      return false;
    if (__builtin_popcountll(fail) < __builtin_popcountll(pass)) {
      exec = fail;
      stack_pc[csp & 7] = target;
      stack_mask[csp & 7] = pass;
      csp = (csp + 1) & 7;
      return false;
    }
    exec = pass;
    stack_pc[csp & 7] = fall;
    stack_mask[csp & 7] = fail;
    csp = (csp + 1) & 7;
    return true;
  }
  // Returns the resume address, or 0 to fall through.
  u64 Join(u32 saved) {
    if (csp == saved)
      return 0;
    csp = (csp - 1) & 7;
    exec = stack_mask[csp];
    return stack_pc[csp];
  }
};

base::Vector<Input> ForkInputs() {
  // {exec lo, exec hi, mask lo, mask hi}
  static const u32 kCases[][4] = {
      {3, 0, 1, 0},           {3, 0, 3, 0},
      {3, 0, 0, 0},           {7, 0, 1, 0},
      {7, 0, 3, 0},           {0xFFFFFFFFu, 0xFFFFFFFFu, 0x0000FFFFu, 0},
      {0xFFFFFFFFu, 1, 0, 1}, {0xF0F0F0F0u, 0x0F0F0F0Fu, 0xFF00FF00u, 0x00FF00FFu},
      {1, 0, 1, 0},           {1, 0, 0, 0},
      {0x80000000u, 0x80000000u, 0x80000000u, 0},
  };
  base::Vector<Input> out;
  for (const auto& c : kCases)
    out.push_back({c[0], c[1], c[2], c[3], 0, 0, 0, 0});
  return out;
}

// fork; fall side: s41 |= exec_lo, s43 |= exec_hi, s_branch join;
// taken side: s40 |= exec_lo, s42 |= exec_hi; join: s_cbranch_join s50;
// s[44:45] = EXEC after the join, s46 = CSP after; EXEC back to 1.
template <typename EmitFork>
void ForkJoinBody(Code& c, EmitFork emit_fork) {
  for (u32 r = 40; r < 44; r++)
    c.Put(Sop1(0x03, r, 128));
  c.Put(Sopk(0x12, 50, HwReg(1, 29, 3)));  // s50 = CSP
  c.Put(Sop1(0x04, kExecLo, 16));          // EXEC = s[16:17]
  const u32 fork_at = emit_fork(c);
  c.Put(Sop2(0x10, 41, 41, kExecLo));
  c.Put(Sop2(0x10, 43, 43, kExecLo + 1));
  const u32 to_join = c.Pc();
  c.Put(Sopp(0x02));
  const u32 taken = c.Pc();
  c.Put(Sop2(0x10, 40, 40, kExecLo));
  c.Put(Sop2(0x10, 42, 42, kExecLo + 1));
  c.Land(to_join);
  c.Put(Sop1(0x32, 0, 50));  // s_cbranch_join s50
  c.Put(Sop1(0x04, 44, kExecLo));
  c.Put(Sopk(0x12, 46, HwReg(1, 29, 3)));
  c.Put(Sop1(0x04, kExecLo, 129));         // EXEC = 1
  (void)fork_at;
  (void)taken;
}

void ForkJoinRef(const Input& in, Output& o) {
  ForkModel f{Pair(in, 0)};
  u64 taken_or = 0, fall_or = 0;
  constexpr u64 kTaken = 1, kFall = 2;
  u64 at = f.Fork(Pair(in, 2), kTaken, kFall) ? kTaken : kFall;
  u32 scc = 0;
  // Walk the two sides and the join until the join falls through.
  for (u32 step = 0; step < 4; step++) {
    u64& acc = at == kTaken ? taken_or : fall_or;
    acc |= f.exec;
    scc = (acc >> 32) != 0;  // each side ends with an s_or_b32 on EXEC_HI
    const u64 resume = f.Join(0);
    if (!resume)
      break;
    at = resume;
  }
  Put64(o, 0, 0);
  o[0] = static_cast<u32>(taken_or);
  o[2] = static_cast<u32>(taken_or >> 32);
  o[1] = static_cast<u32>(fall_or);
  o[3] = static_cast<u32>(fall_or >> 32);
  Put64(o, 4, f.exec);
  o[6] = f.csp;
  o[8] = scc;
}

TEST(GcnExecScalar, IForkJoin) {
  ExpectScalar(
      "s_cbranch_i_fork / s_cbranch_join", ForkInputs(),
      [](Code& c, u32) {
        u32 fork = 0;
        ForkJoinBody(c, [&](Code& code) {
          fork = code.Pc();
          code.Put(Sopk(0x11, 18, 0));  // s_cbranch_i_fork s[18:19], taken
          return fork;
        });
        // taken = the instruction after the fall side's 3 dwords.
        c.SetWord(fork, Sopk(0x11, 18, 3));
      },
      [](const Input& in, Output& o) { ForkJoinRef(in, o); });
}

TEST(GcnExecScalar, GForkJoin) {
  ExpectScalar(
      "s_cbranch_g_fork / s_cbranch_join", ForkInputs(),
      [](Code& c, u32) {
        u32 next = 0, lit = 0;
        ForkJoinBody(c, [&](Code& code) {
          lit = PointAt(code, 30, &next);
          const u32 at = code.Pc();
          code.Put(Sop2(0x2b, 0, 18, 30));  // s_cbranch_g_fork s[18:19], s[30:31]
          // taken side starts after the 3 fall-side dwords
          code.SetWord(lit, (at + 4 - next) * 4);
          return at;
        });
      },
      [](const Input& in, Output& o) { ForkJoinRef(in, o); });
}

}  // namespace
