// Sweeps every GFX7 (Liverpool) and Neo opcode the disassembler knows through
// the SPIR-V translator, once per shader stage it can appear in, and records
// what became of it: emitted, rejected (UNSUPPORTED), approximated, or
// dropped without a word of SPIR-V and without saying so.
//
// The sweep writes a table to $DELTA_ISA_COVERAGE_REPORT when that is set.
// The test fails on any opcode that is not translated in every stage where
// the hardware can execute it.

#include "base/arch.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <unistd.h>

#include "base/containers/vector.h"
#include "base/option_file.h"
#include "base/strings/xstring.h"
#include "gpu/gcn/gcn_audit.h"
#include "gpu/gcn/gcn_decode.h"
#include "gpu/gcn/gcn_disasm.h"
#include "gpu/gcn/gcn_translate.h"

namespace {

using gpu::gcn::Enc;
using gpu::gcn::InstFate;
using gpu::gcn::IsaMode;

constexpr u32 kEndPgm = 0xbf810000;

enum Stage : u32 { kVs = 1, kPs = 2, kCs = 4 };

class IsaScope {
 public:
  explicit IsaScope(IsaMode mode) : old_(gpu::gcn::DefaultIsaMode()) {
    gpu::gcn::SetDefaultIsaMode(mode);
  }
  ~IsaScope() { gpu::gcn::SetDefaultIsaMode(old_); }

 private:
  IsaMode old_;
};

struct Case {
  Enc enc;
  u32 op;
  base::Vector<u32> words;  // the instruction under test
  u32 stages;               // where the hardware runs it
  base::Vector<u32> prefix = {};  // set-up run before it
  const char* form = "";          // an operand form (SDWA, DPP, ...)
};

struct Outcome {
  bool accepted = false;
  InstFate fate = InstFate::kUnvisited;
  base::String notes;
  base::Vector<base::Vector<u32>> modules;  // the SPIR-V it produced
};

// The texture types an image op is swept against: every T# slot of the
// shader declared 3D, 1D, cube, or integer (the plain sweep is 2D float).
struct TexVariant {
  const char* name;
  u32 is_3d, is_1d, is_uint, is_cube;
};
constexpr TexVariant kPlain2d = {"", 0, 0, 0, 0};
constexpr TexVariant kTexVariants[] = {
    {"/3d", 0xFF, 0, 0, 0},     {"/1d", 0, 0xFF, 0, 0},
    {"/uint", 0, 0, 0xFF, 0},   {"/cube", 0, 0, 0, 0xFF},
    {"/3d-uint", 0xFF, 0, 0xFF, 0},
};

// spirv-val on PATH (the dev shell has it): every module the sweep produces
// must validate, since an invalid module can crash the driver's compiler.
bool HaveSpirvVal() {
  static const bool kHave = std::system("spirv-val --version >/dev/null 2>&1") == 0;
  return kHave;
}

base::String ValidateSpirv(const base::Vector<u32>& words) {
  if (words.empty() || !HaveSpirvVal())
    return {};
  char path[] = "/tmp/gcn_isa_cov_XXXXXX";
  const int fd = ::mkstemp(path);
  if (fd < 0)
    return {};
  std::FILE* f = ::fdopen(fd, "wb");
  std::fwrite(words.data(), 4, words.size(), f);
  std::fclose(f);
  const base::String cmd = base::String("spirv-val --target-env vulkan1.3 "
                                        "--scalar-block-layout ") +
                           path + " 2>&1";
  base::String out;
  if (std::FILE* p = ::popen(cmd.c_str(), "r")) {
    char buf[512];
    while (std::fgets(buf, sizeof(buf), p))
      out += buf;
    if (::pclose(p) == 0)
      out.clear();
  }
  ::unlink(path);
  return out;
}

// VS that only exports a position, for the PS sweep.
const u32 kTrivialVs[] = {
    0xf80008cf, 0x00000000,  // exp pos0 v0, v0, v0, v0 done
    kEndPgm,
};

Outcome Run(const Case& c, Stage stage, const TexVariant& tex = kPlain2d) {
  base::Vector<u32> code;
  // s_mov_b32 m0, 0 so M0-relative forms see a defined value.
  code.push_back(0xbefc0380);
  for (u32 w : c.prefix)
    code.push_back(w);
  const u32 first = static_cast<u32>(code.size());
  for (u32 w : c.words)
    code.push_back(w);
  if (stage == kCs) {
    // A compute shader with no resource is declined outright: give it a
    // store, buffer_store_dword v8, v0, s[0:3], 0 offen.
    code.push_back((0x38u << 26) | (0x1cu << 18) | (1u << 12));
    code.push_back(0u | (8u << 8) | (0u << 16) | (128u << 24));
  }
  code.push_back(kEndPgm);
  code.resize(4096);
  const u32 user_data[16] = {};
  bool ok = false;
  Outcome o;
  const auto keep = [&](const gpu::gcn::Recompiled& r) {
    for (const auto* m : {&r.vs_spirv, &r.fs_spirv, &r.gs_spirv, &r.mesh_spirv})
      if (!m->empty())
        o.modules.push_back(*m);
    return r.ok;
  };
  switch (stage) {
    case kVs:
      ok = keep(gpu::gcn::Recompile({.vs_code = code.data(),
                                     .ps_code = nullptr,
                                     .vs_user_data = user_data,
                                     .ps_user_data = user_data,
                                     .ps_input_ena = 0,
                                     .ps_in_cntl = nullptr,
                                     .ps_num_interp = 0,
                                     .tex_3d_mask = tex.is_3d,
                                     .tex_1d_mask = tex.is_1d,
                                     .tex_uint_mask = tex.is_uint,
                                     .mrt_uint_mask = 0,
                                     .mrt_bound_mask = 0xFF,
                                     .gl_clip_space = false,
                                     .gs = nullptr,
                                     .int_attr_mask = 0,
                                     .col_format = gpu::gcn::kColFormatUnknown,
                                     .tex_cube_mask = tex.is_cube}));
      break;
    case kPs: {
      base::Vector<u32> vs(kTrivialVs, kTrivialVs + 3);
      vs.resize(4096);
      // Inputs 0..3 enabled, interpolated via the PS_INPUT_CNTL default.
      const u32 in_cntl[32] = {0, 1, 2, 3};
      ok = keep(gpu::gcn::Recompile({.vs_code = vs.data(),
                                     .ps_code = code.data(),
                                     .vs_user_data = user_data,
                                     .ps_user_data = user_data,
                                     .ps_input_ena = 0x2,
                                     .ps_in_cntl = in_cntl,
                                     .ps_num_interp = 4,
                                     .tex_3d_mask = tex.is_3d,
                                     .tex_1d_mask = tex.is_1d,
                                     .tex_uint_mask = tex.is_uint,
                                     .mrt_uint_mask = 0,
                                     .mrt_bound_mask = 0xFF,
                                     .gl_clip_space = false,
                                     .gs = nullptr,
                                     .int_attr_mask = 0,
                                     .col_format = gpu::gcn::kColFormatUnknown,
                                     .tex_cube_mask = tex.is_cube}));
      break;
    }
    case kCs: {
      const auto r = gpu::gcn::RecompileCompute({.cs_code = code.data(),
                                                 .num_thread_x = 64,
                                                 .num_thread_y = 1,
                                                 .num_thread_z = 1,
                                                 .user_sgpr = 16,
                                                 .tgid_enable = 0x1,
                                                 .lds_dwords = 1024,
                                                 .native_mask = 0,
                                                 .uint_mask = tex.is_uint,
                                                 .shared_mask = 0,
                                                 .cube_mask = tex.is_cube});
      if (!r.spirv.empty())
        o.modules.push_back(r.spirv);
      ok = r.ok;
      break;
    }
  }
  o.accepted = ok;
  for (const auto& ai : gpu::gcn::LastAuditedShader())
    if (ai.pc == first) {
      o.fate = ai.fate;
      o.notes = ai.notes;
    }
  return o;
}

// Encodings overlap at their edges (SOP2 ops >= 0x60 are SOPK, SOPK
// 0x1d-0x1f are SOP1/SOPC/SOPP): a case that does not decode back to the
// encoding and opcode it was built as is not that instruction.
bool Named(const base::String& n) {
  return n.find("_op") == base::String::npos && n != "<undecodable>";
}

// Branches are lowered by the control-flow pass, never visited one by one.
bool IsControlFlow(const Case& c, const base::String& name) {
  return c.enc == Enc::kSopp &&
         (name == "s_branch" || name.find("s_cbranch_") == 0);
}

base::String NameOf(const Case& c, IsaMode mode) {
  const gpu::gcn::Program p = gpu::gcn::Decode(c.words.data(),
                                               static_cast<u32>(c.words.size()),
                                               false, mode);
  if (p.empty() || p[0].enc != c.enc || p[0].opcode != c.op)
    return "<undecodable>";
  return gpu::gcn::Mnemonic(p[0]);
}

// The VOP1/VOP2/VOPC ops with SDWA, DPP and LDS_DIRECT forms: 32-bit VGPR
// operands and result, no literal, no scalar or VGPR-indexed operand.
bool HasOperandForms(Enc enc, u32 op, IsaMode mode) {
  switch (enc) {
    case Enc::kVop1:
      switch (op) {
        case 0x02:  // v_readfirstlane_b32
        case 0x03: case 0x04: case 0x0f: case 0x10: case 0x15: case 0x16:
        case 0x17: case 0x18: case 0x19: case 0x1a: case 0x2f: case 0x30:
        case 0x31: case 0x32: case 0x34: case 0x3c: case 0x3d: case 0x3e:
        case 0x42: case 0x43: case 0x44:  // v_movrel*
        case 0x65:  // v_swap_b32
          return false;
        default:
          return true;
      }
    case Enc::kVop2:
      return op != 0x01 && op != 0x02 && op != 0x20 && op != 0x21 &&
             !(mode == IsaMode::kNeo && (op == 0x37 || op == 0x38));
    case Enc::kVopc: {
      const bool neo16 =
          mode == IsaMode::kNeo &&
          ((op >= 0x89 && op <= 0x8f) || (op >= 0x99 && op <= 0x9f) ||
           (op >= 0xa9 && op <= 0xae) || (op >= 0xb9 && op <= 0xbe) ||
           (op >= 0xc8 && op <= 0xcf) || (op >= 0xd8 && op <= 0xdf) ||
           (op >= 0xe8 && op <= 0xef) || (op >= 0xf8 && op <= 0xff));
      const bool wide = (op >= 0x20 && op <= 0x3f) ||
                        (op >= 0x60 && op <= 0x7f) ||
                        (op >= 0xa0 && op <= 0xbf) || op >= 0xe0;
      return neo16 || !wide;
    }
    default:
      return false;
  }
}

// SDWA control dwords: dst_sel[10:8] dst_unused[12:11] clamp[13]
// src0_sel[18:16] sext[19] neg[20] abs[21] src1_sel[26:24] sext[27] neg[28]
// abs[29]; src0 VGPR in [7:0].
u32 Sdwa(u32 src0, u32 dst_sel, u32 dst_unused, bool clamp, u32 src0_sel,
         bool src0_sext, bool src0_neg, bool src0_abs, u32 src1_sel,
         bool src1_sext, bool src1_neg, bool src1_abs) {
  return src0 | (dst_sel << 8) | (dst_unused << 11) | (u32(clamp) << 13) |
         (src0_sel << 16) | (u32(src0_sext) << 19) | (u32(src0_neg) << 20) |
         (u32(src0_abs) << 21) | (src1_sel << 24) | (u32(src1_sext) << 27) |
         (u32(src1_neg) << 28) | (u32(src1_abs) << 29);
}

// DPP control dwords: dpp_ctrl[16:8] bound_ctrl[19] src0 neg/abs [20]/[21]
// src1 neg/abs [22]/[23] bank_mask[27:24] row_mask[31:28].
u32 Dpp(u32 src0, u32 ctrl, bool bound_ctrl, u32 mods, u32 bank_mask,
        u32 row_mask) {
  return src0 | (ctrl << 8) | (u32(bound_ctrl) << 19) | (mods << 20) |
         (bank_mask << 24) | (row_mask << 28);
}

void AddOperandForms(base::Vector<Case>& cases, IsaMode mode) {
  const u32 all = kVs | kPs | kCs;
  base::Vector<Case> forms;
  u32 op_index = 0;
  for (const Case& c : cases) {
    if ((c.enc != Enc::kVop1 && c.enc != Enc::kVop2 && c.enc != Enc::kVopc) ||
        c.words.size() != 1 || !HasOperandForms(c.enc, c.op, mode))
      continue;
    const u32 w = c.words[0] & ~0x1ffu;  // src0 cleared
    // LDS_DIRECT as src0. A pixel shader's LDS holds attribute parameters
    // (declined), so VS and CS.
    forms.push_back({c.enc, c.op, {w | 254u}, kVs | kCs, {}, "lds_direct"});
    if (mode != IsaMode::kNeo)
      continue;
    const struct {
      const char* name;
      u32 control;
    } sdwa[] = {
        {"sdwa:dword", Sdwa(0, 6, 2, false, 6, false, false, false, 6, false,
                            false, false)},
        {"sdwa:w1-preserve/b1-sext/w1",
         Sdwa(0, 5, 2, false, 1, true, false, false, 5, false, false, false)},
        {"sdwa:b2-sext/w0/b3-sext", Sdwa(0, 2, 1, false, 4, false, false,
                                         false, 3, true, false, false)},
        {"sdwa:b0-pad/neg-abs/clamp", Sdwa(0, 0, 0, true, 6, false, true,
                                           false, 2, false, false, true)},
    };
    // v_cvt_pkrtz_f16_f32 declines output modifiers in every form (its
    // VOP3 too): the clamp variant is swept without the clamp.
    const bool no_clamp = c.enc == Enc::kVop2 && c.op == 0x2f;
    for (const auto& v : sdwa)
      forms.push_back({c.enc, c.op,
                       {w | 249u, no_clamp ? v.control & ~(1u << 13)
                                           : v.control},
                       all, {}, v.name});
    const struct {
      const char* name;
      u32 control;
    } dpp[] = {
        {"dpp:quad_perm", Dpp(0, 0x1b, false, 0, 0xf, 0xf)},
        {"dpp:row_shr1-bound", Dpp(0, 0x111, true, 0x5, 0xf, 0xf)},
        {"dpp:row_shl15", Dpp(0, 0x10f, false, 0, 0xf, 0xf)},
        {"dpp:row_ror7", Dpp(0, 0x127, false, 0xa, 0xf, 0xf)},
        {"dpp:wave_shl1", Dpp(0, 0x130, true, 0, 0xf, 0xf)},
        {"dpp:wave_rol1", Dpp(0, 0x134, false, 0, 0xf, 0xf)},
        {"dpp:wave_shr1", Dpp(0, 0x138, false, 0, 0xf, 0xf)},
        {"dpp:wave_ror1", Dpp(0, 0x13c, false, 0, 0xf, 0xf)},
        {"dpp:row_mirror", Dpp(0, 0x140, false, 0, 0x5, 0xf)},
        {"dpp:row_half_mirror", Dpp(0, 0x141, false, 0, 0xf, 0x3)},
        {"dpp:row_bcast15", Dpp(0, 0x142, false, 0, 0xf, 0xa)},
        {"dpp:row_bcast31", Dpp(0, 0x143, true, 0, 0xf, 0xc)},
    };
    // Every op under four controls (rotating through the list so each
    // control meets every kind of op), plus the masked bcast forms.
    const u32 index = op_index++;
    for (u32 k = 0; k < 4; k++) {
      const auto& v = dpp[(index + k * 3) % (sizeof(dpp) / sizeof(dpp[0]))];
      forms.push_back({c.enc, c.op, {w | 250u, v.control}, all, {}, v.name});
    }
  }
  for (Case& f : forms)
    cases.push_back(base::move(f));
}

// Register choices: v0..v7 sources (pairs for 64-bit), v8.. destinations,
// s0..s15 user data (V#/T#/S# for memory ops), s20.. scalar destinations.
base::Vector<Case> BuildCases(IsaMode mode) {
  base::Vector<Case> cases;
  const u32 all = kVs | kPs | kCs;
  const auto add = [&](Enc e, u32 op, base::Vector<u32> w, u32 stages) {
    cases.push_back({e, op, base::move(w), stages});
  };
  // SOP2: 10 op7 sdst7 ssrc1 ssrc0.  s[20:21] = s[4:5] op s[6:7]
  for (u32 op = 0; op < 0x80; op++)
    add(Enc::kSop2, op, {(2u << 30) | (op << 23) | (20u << 16) | (6u << 8) | 4u},
        all);

  // SOPK: 1011 op5 sdst7 simm16.
  for (u32 op = 0; op < 0x20; op++) {
    base::Vector<u32> w = {(0xbu << 28) | (op << 23) | (20u << 16) | 0x0004u};
    if (op == 0x11)  // s_cbranch_i_fork: branch target 0 (next inst)
      w[0] = (0xbu << 28) | (op << 23) | (20u << 16);
    if (op == 0x12 || op == 0x13)  // s_getreg/s_setreg: HW_REG_MODE, all bits
      w[0] = (0xbu << 28) | (op << 23) | (20u << 16) | (31u << 11) | 1u;
    if (op == 0x15)
      w = {(0xbu << 28) | (op << 23) | (31u << 11) | 1u, 0u};
    add(Enc::kSopk, op, base::move(w), all);
  }
  // SOP1: 101111101 sdst7 op8 ssrc0.
  for (u32 op = 0; op < 0x100; op++)
    add(Enc::kSop1, op, {(0x17du << 23) | (20u << 16) | (op << 8) | 4u}, all);
  // Computed jumps need an address inside the program; user data would send
  // them to address 0. s_getpc_b64 s[p:p+1] (pc 1) + s_add_u32 sp, sp, lit
  // + s_addc_u32 sp+1, sp+1, 0 points s[p:p+1] at dword `pc` of the case.
  const auto code_pointer = [](u32 p, u32 pc) {
    return base::Vector<u32>{(0x17du << 23) | (p << 16) | (0x1fu << 8),
                             (2u << 30) | (p << 16) | (255u << 8) | p,
                             (pc - 2) * 4,
                             (2u << 30) | (4u << 23) | ((p + 1) << 16) |
                                 (128u << 8) | (p + 1)};
  };
  for (Case& c : cases) {
    if (c.enc == Enc::kSop2 && c.op == 0x2b) {
      // s_cbranch_g_fork s[4:5], s[6:7] with s[6:7] -> the next instruction.
      c.prefix = code_pointer(6, 6);
      c.words = {(2u << 30) | (0x2bu << 23) | (6u << 8) | 4u};
    }
    if (c.enc != Enc::kSop1)
      continue;
    if (c.op == 0x20 || c.op == 0x22) {  // s_setpc / s_rfe s[20:21] -> next
      c.prefix = code_pointer(20, 6);
      c.words = {(0x17du << 23) | (c.op << 8) | 20u};
    } else if (c.op == 0x21) {
      // s_swappc s[20:21], s[22:23] to a subroutine at pc 7 that returns
      // with s_setpc s[20:21]; s_branch over it at pc 6.
      c.prefix = code_pointer(22, 7);
      c.words = {(0x17du << 23) | (20u << 16) | (0x21u << 8) | 22u,
                 (0x17fu << 23) | (0x02u << 16) | 1u,
                 (0x17du << 23) | (0x20u << 8) | 20u};
    }
  }
  // SOPC: 101111110 op7 ssrc1 ssrc0.
  for (u32 op = 0; op < 0x80; op++)
    add(Enc::kSopc, op, {(0x17eu << 23) | (op << 16) | (6u << 8) | 4u}, all);
  // SOPP: 101111111 op7 simm16 (branch offsets 0: fall through).
  for (u32 op = 0; op < 0x80; op++)
    if (op != 0x01)  // s_endpgm ends every case anyway
      add(Enc::kSopp, op, {(0x17fu << 23) | (op << 16)}, all);
  // SMRD: 11000 op5 sdst7 sbase6 imm offset8.  sbase s[0:1] (s_load) or
  // s[0:3] (s_buffer_load), offset 0.
  for (u32 op = 0; op < 0x20; op++)
    add(Enc::kSmrd, op,
        {(0x18u << 27) | (op << 22) | (20u << 15) | (0u << 9) | (1u << 8)},
        all);
  // VOP2: 0 op6 vdst8 vsrc1 src0.  v8 = v0 op v1.
  for (u32 op = 0; op < 0x40; op++) {
    base::Vector<u32> w = {(op << 25) | (8u << 17) | (1u << 9) | 256u};
    if (op == 0x01)  // v_readlane_b32 s20, v0, s4
      w[0] = (op << 25) | (20u << 17) | (4u << 9) | 256u;
    if (op == 0x02)  // v_writelane_b32 v8, s4, s5
      w[0] = (op << 25) | (8u << 17) | (5u << 9) | 4u;
    const bool k = op == 0x20 || op == 0x21 ||
                   (mode == IsaMode::kNeo && (op == 0x37 || op == 0x38));
    if (k)
      w.push_back(0x3f800000);
    add(Enc::kVop2, op, base::move(w), all);
  }
  // VOP1: 0111111 vdst8 op8 src0.
  for (u32 op = 0; op < 0x100; op++) {
    u32 vdst = 8, src = 256;
    if (op == 0x02)  // v_readfirstlane_b32 s20, v0
      vdst = 20;
    add(Enc::kVop1, op, {(0x3fu << 25) | (vdst << 17) | (op << 9) | src}, all);
  }
  // VOPC: 0111110 op8 vsrc1 src0.
  for (u32 op = 0; op < 0x100; op++)
    add(Enc::kVopc, op, {(0x3eu << 25) | (op << 17) | (2u << 9) | 256u}, all);
  // Operand forms of the 32-bit VOP1/VOP2/VOPC ops (every op that has them):
  // LDS_DIRECT as src0 (GFX7), and on Neo the SDWA and DPP extensions under
  // several control settings each. Built from the plain sweep cases above.
  AddOperandForms(cases, mode);
  // VOP3a/b: 110100 op9 (Neo: op bit 9 at 16) ... ; v8 = f(v0, v2, v4)
  const u32 vop3_ops = mode == IsaMode::kNeo ? 0x400 : 0x200;
  for (u32 op = 0; op < vop3_ops; op++) {
    // The VOPC/VOP1/VOP2 promotions are swept through their own encodings;
    // VOP3 sweeps them too so the promoted path is covered.
    const u32 w0 = (0x34u << 26) | ((op & 0x1ff) << 17) | ((op >> 9) << 16) |
                   (op < 0x100 ? 20u : 8u);  // VOPC in VOP3: sdst s[20:21]
    const u32 w1 = 256u | (258u << 9) | (260u << 18);
    // The VOP3-encoded f16 interpolations read the PS attribute setup, like
    // VINTRP: they only run in a pixel shader.
    const bool interp = mode == IsaMode::kNeo && (op == 0x342 || op == 0x35a);
    add(Enc::kVop3, op, {w0, w1}, interp ? kPs : all);
  }
  if (mode == IsaMode::kNeo) {
    for (u32 op = 0; op < 0x80; op++)
      add(Enc::kVop3p, op,
          {(0x33u << 26) | (op << 16) | 8u, 256u | (258u << 9) | (260u << 18)},
          all);
  }
  // VINTRP: 110010 vdst8 op2 attr6 chan2 vsrc8.  v8 = interp(attr0.x, v0)
  for (u32 op = 0; op < 4; op++)
    add(Enc::kVintrp, op, {(0x32u << 26) | (8u << 18) | (op << 16) | 0u}, kPs);
  // DS: 110110 op8 gds offset1 offset0 ; addr v0 data0 v2 data1 v4 vdst v8.
  for (u32 op = 0; op < 0x100; op++)
    add(Enc::kDs, op,
        {(0x36u << 26) | (op << 18), 0u | (2u << 8) | (4u << 16) | (8u << 24)},
        kCs);
  // MUBUF: 111000 op7 ... offen ; vaddr v0 vdata v8 srsrc s[0:3] soffset 0.
  for (u32 op = 0; op < 0x80; op++)
    add(Enc::kMubuf, op,
        {(0x38u << 26) | (op << 18) | (1u << 12), 0u | (8u << 8) | (0u << 16) |
                                                      (128u << 24)},
        all);
  // MTBUF: 111010 nfmt3 dfmt4 op3 ... offen ; fmt 32_32_32_32 float.
  for (u32 op = 0; op < 8 + (mode == IsaMode::kNeo ? 8 : 0); op++)
    add(Enc::kMtbuf, op,
        {(0x3au << 26) | (7u << 23) | (14u << 19) | (op << 16) | (1u << 12),
         0u | (8u << 8) | (0u << 16) | (128u << 24)},
        all);
  // MIMG: 111100 op7 ... dmask 0xf ; vaddr v0 vdata v8 srsrc s[4:11]
  // ssamp s[12:15]. An atomic's dmask is its data size: 32-bit atomics,
  // one dword (two for the compare-swaps), with GLC to return the old value.
  // Image ops run in every stage; atomics in PS and CS.
  for (u32 op = 0; op < 0x80; op++) {
    const bool atomic = op >= 0x0f && op <= 0x1f;
    const u32 dmask = !atomic ? 0xfu : (op == 0x10 || op == 0x1d) ? 0x3u : 0x1u;
    add(Enc::kMimg, op,
        {(0x3cu << 26) | (op << 18) | (dmask << 8) | (atomic ? 1u << 13 : 0u),
         0u | (8u << 8) | (1u << 16) | (3u << 21)},
        atomic ? kPs | kCs : all);
  }
  // FLAT: 110111 op7 ; addr v[0:1] data v2 vdst v8. Every stage runs it.
  for (u32 op = 0; op < 0x80; op++)
    add(Enc::kFlat, op, {(0x37u << 26) | (op << 18), 0u | (2u << 8) | (8u << 24)},
        all);
  // EXP: param0 from the VS, mrt0 from the PS.
  add(Enc::kExp, 0, {0xf800020f, 0x03020100}, kVs);
  add(Enc::kExp, 0, {0xf800000f, 0x03020100}, kPs);
  return cases;
}

const char* FateName(InstFate f) {
  switch (f) {
    case InstFate::kDead:
      return "dead";
    case InstFate::kUnvisited:
      return "unvisited";
    case InstFate::kEmitted:
      return "ok";
    case InstFate::kSilent:
      return "SILENT";
    case InstFate::kNoted:
      return "noted";
  }
  return "?";
}

void Sweep(IsaMode mode, const char* label) {
  const IsaScope scope(mode);
  base::SetOptionValue("DELTA_GPU_SHAUDIT", "1");
  ASSERT_TRUE(gpu::gcn::ShaderDebugEnabled());

  std::FILE* report = nullptr;
  if (const char* path = std::getenv("DELTA_ISA_COVERAGE_REPORT")) {
    base::String p = base::String(path) + "." + label;
    report = std::fopen(p.c_str(), "w");
  }
  u32 named = 0, forms = 0, failing = 0;
  for (const Case& c : BuildCases(mode)) {
    const base::String mnemonic = NameOf(c, mode);
    if (!Named(mnemonic))
      continue;
    if (*c.form)
      forms++;
    else
      named++;
    const base::String name =
        *c.form ? mnemonic + "/" + c.form : mnemonic;
    base::Vector<const TexVariant*> variants = {&kPlain2d};
    if (c.enc == Enc::kMimg)
      for (const TexVariant& v : kTexVariants)
        variants.push_back(&v);
    for (const TexVariant* tex : variants)
    for (Stage s : {kVs, kPs, kCs}) {
      if (!(c.stages & s))
        continue;
      // Compute learns 3D/1D from the descriptor at run time, not a mask.
      if (s == kCs && (tex->is_3d || tex->is_1d))
        continue;
      // No GFX7 3D format takes a depth compare (no 3D depth formats) or a
      // gather (2D, cube and array only): undefined on hardware.
      if (tex->is_3d && (name.find("image_gather4") == 0 ||
                         name == "image_sample_c" ||
                         name.find("image_sample_c_") == 0))
        continue;
      Outcome o = Run(c, s, *tex);
      bool good =
          o.accepted &&
          (o.fate == InstFate::kEmitted || o.fate == InstFate::kDead ||
           (o.fate == InstFate::kUnvisited && IsControlFlow(c, name)));
      if (o.accepted)
        for (const auto& m : o.modules)
          if (const base::String err = ValidateSpirv(m); !err.empty()) {
            good = false;
            o.notes += " INVALID-SPIRV: " + err.substr(0, 240);
            break;
          }
      const base::String stage_name =
          base::String(s == kVs ? "vs" : s == kPs ? "ps" : "cs") + tex->name;
      const char* stage = stage_name.c_str();
      if (report)
        std::fprintf(report, "%-30s %s %-9s %-6s enc=%u op=%#x %s\n",
                     name.c_str(), stage, o.accepted ? "accepted" : "REJECTED",
                     FateName(o.fate), static_cast<u32>(c.enc), c.op,
                     o.notes.c_str());
      if (!good) {
        failing++;
        ADD_FAILURE() << label << " " << name.c_str() << " (" << stage
                      << "): " << (o.accepted ? "accepted" : "rejected") << ", "
                      << FateName(o.fate) << " " << o.notes.c_str();
      }
    }
  }
  if (report) {
    std::fprintf(report,
                 "# %u named opcodes, %u operand-form variants, %u failing "
                 "stage cases\n",
                 named, forms, failing);
    std::fclose(report);
  }
}

TEST(GcnIsaCoverage, BaseLiverpool) {
  Sweep(IsaMode::kBase, "base");
}

TEST(GcnIsaCoverage, Neo) {
  Sweep(IsaMode::kNeo, "neo");
}

}  // namespace
