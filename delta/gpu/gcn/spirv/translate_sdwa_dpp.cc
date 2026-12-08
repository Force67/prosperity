/*
 * PS4Delta : the Neo (PS4 Pro) SDWA and DPP operand forms of VOP1, VOP2 and
 * VOPC, and the LDS_DIRECT source.
 *
 * Neo keeps the GFX7 opcode numbering and takes these encodings from GFX8:
 * src0 = 249 (SDWA) or 250 (DPP) in the compact word, with a second dword
 * of controls. Each form is emitted as the plain VOP3 instruction, whose
 * src0/src1 fields name the operands prepared here (SDWA byte/word
 * selection, DPP lane fetch, neg/abs), and then the result is placed per
 * SDWA dst_sel/dst_unused or kept per the DPP row/bank mask and bound_ctrl.
 */

#include "base/arch.h"
#include "gpu/gcn/gcn_audit.h"
#include "gpu/gcn/spirv/translator.h"

#ifdef DELTA_HAVE_SPIRV_BACKEND

namespace gpu::gcn {
namespace {

// VOP3 source fields 249/250 are the SDWA/DPP markers of the compact
// encodings, never a VOP3 source: here they name the prepared operands.
constexpr u32 kPreparedSrc0 = 249, kPreparedSrc1 = 250;
constexpr u32 kVcc = 106, kExecLo = 126, kM0 = 124;

bool Is64BitCompare(u32 op) {
  return (op >= 0x20 && op <= 0x3f) || (op >= 0x60 && op <= 0x7f) ||
         (op >= 0xa0 && op <= 0xbf) || op >= 0xe0;
}

// The 16-bit compares Neo adds in the gaps of the GFX7 VOPC map.
bool NeoCompare16(u32 op) {
  return (op >= 0x89 && op <= 0x8f) || (op >= 0x99 && op <= 0x9f) ||
         (op >= 0xa9 && op <= 0xae) || (op >= 0xb9 && op <= 0xbe) ||
         (op >= 0xc8 && op <= 0xcf) || (op >= 0xd8 && op <= 0xdf) ||
         (op >= 0xe8 && op <= 0xef) || (op >= 0xf8 && op <= 0xff);
}

// Where the sign of operand `index` sits for neg/abs: bit 15 for the Neo
// 16-bit ops, bit 31 otherwise.
u32 SignBit(Enc enc, u32 op, u32 index) {
  bool half = false;
  switch (enc) {
    case Enc::kVop1:
      half = op == 0x0b || (op >= 0x50 && op <= 0x64 && op != 0x62);
      break;
    case Enc::kVop2:
      half = op >= 0x32 && op <= 0x3b && !(op == 0x3b && index == 1);
      break;
    case Enc::kVopc:
      half = NeoCompare16(op);
      break;
    default:
      break;
  }
  return half ? 0x8000u : 0x80000000u;
}

// The ops with no SDWA/DPP form: 64-bit operands or results, a scalar
// operand or result, a literal, or VGPR-indexed operands (the GFX8 rules).
const char* Ineligible(Enc enc, u32 op) {
  switch (enc) {
    case Enc::kVop1:
      switch (op) {
        case 0x02:
          return "vopx.readfirstlane";
        case 0x03:
        case 0x04:
        case 0x0f:
        case 0x10:
        case 0x15:
        case 0x16:
        case 0x17:
        case 0x18:
        case 0x19:
        case 0x1a:
        case 0x2f:
        case 0x30:
        case 0x31:
        case 0x32:
        case 0x34:
        case 0x3c:
        case 0x3d:
        case 0x3e:
          return "vopx.64-bit";
        case 0x42:
        case 0x43:
        case 0x44:
          return "vopx.movrel";
        case 0x65:
          return "vopx.swap";
        default:
          return nullptr;
      }
    case Enc::kVop2:
      switch (op) {
        case 0x01:
        case 0x02:
          return "vopx.lane-access";
        case 0x20:
        case 0x21:
        case 0x37:
        case 0x38:
          return "vopx.literal";
        default:
          return nullptr;
      }
    case Enc::kVopc:
      return !NeoCompare16(op) && Is64BitCompare(op) ? "vopx.64-bit" : nullptr;
    default:
      return "vopx.encoding";
  }
}

Id SignMods(Translator& t, Id value, bool neg, bool abs, u32 sign) {
  if (abs)
    value = t.And(value, t.U32(~sign));
  if (neg)
    value = t.Xor(value, t.U32(sign));
  return value;
}

// SDWA source selection: a byte or word of the dword, zero- or
// sign-extended; DWORD (6) passes the dword through.
Id SdwaSelect(Translator& t, Id value, u32 sel, bool sext) {
  if (sel >= 6)
    return value;
  const u32 bits = sel < 4 ? 8 : 16;
  const u32 offset = sel < 4 ? sel * 8 : (sel - 4) * 16;
  if (sext)
    return t.m.Bitcast(
        t.t_u, t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_i,
                        {t.m.Bitcast(t.t_i, value), t.U32(offset),
                         t.U32(bits)}));
  return t.m.Emit(spv::Op::OpBitFieldUExtract, t.t_u,
                  {value, t.U32(offset), t.U32(bits)});
}

// The instruction as its VOP3 form, with src0/src1 reading the prepared
// operands. VCC is the carry-in / condition source and carry-out
// destination, as in the compact form.
Inst AsVop3(const Inst& inst, u32 dst, bool clamp, u32 omod) {
  const u32 op = inst.opcode;
  const u32 op3 = inst.enc == Enc::kVop1   ? 0x180 + op
                  : inst.enc == Enc::kVop2 ? 0x100 + op
                                           : op;
  Inst v3 = inst;
  v3.enc = Enc::kVop3;
  v3.extension = InstExtension::kNone;
  v3.opcode = op3;
  v3.has_literal = false;
  v3.literal = 0;
  u32 w0 = (0x34u << 26) | ((op3 & 0x1ff) << 17) | ((op3 >> 9) << 16) |
           (dst & 0xff);
  if (IsVop3b(op3))
    w0 |= kVcc << 8;
  else if (clamp)
    w0 |= 1u << 11;
  const bool reads_vcc = op3 == 0x100 || (op3 >= 0x128 && op3 <= 0x12a);
  const u32 src2 = reads_vcc ? kVcc : 128u;
  v3.raw[0] = w0;
  v3.raw[1] = kPreparedSrc0 | (kPreparedSrc1 << 9) | (src2 << 18) |
              ((omod & 3) << 27);
  return v3;
}

// --- DPP lane movement ---

struct DppSource {
  Id lane = 0;   // source lane in the wave
  Id valid = 0;  // inside the row / wave
};

// The lane each control reads. Rows are 16 lanes, banks 4 lanes of a row.
// The aligned group a control moves data within, for split-wave checks.
u32 DppReach(u32 ctrl) {
  if (ctrl <= 0xff)
    return 4;
  if (ctrl == 0x141)
    return 8;
  if (ctrl < 0x130 || ctrl == 0x140)
    return 16;
  return 64;
}

bool DppControlDefined(u32 ctrl) {
  if (ctrl <= 0xff)
    return true;
  if (ctrl >= 0x101 && ctrl <= 0x12f)
    return (ctrl & 0xf) != 0;
  switch (ctrl) {
    case 0x130:
    case 0x134:
    case 0x138:
    case 0x13c:
    case 0x140:
    case 0x141:
    case 0x142:
    case 0x143:
      return true;
    default:
      return false;
  }
}

DppSource DppLane(Translator& t, Id lane, u32 ctrl, u32 wave) {
  DppSource s;
  s.valid = t.True();
  if (ctrl <= 0xff) {
    const Id sel = t.And(t.Shr(t.U32(ctrl), t.Shl(t.And(lane, t.U32(3)),
                                                   t.U32(1))),
                         t.U32(3));
    s.lane = t.Or(t.And(lane, t.U32(~3u)), sel);
    return s;
  }
  const Id in_row = t.And(lane, t.U32(15));
  const Id row = t.And(lane, t.U32(~15u));
  const u32 n = ctrl & 0xf;
  if (ctrl >= 0x101 && ctrl <= 0x10f) {  // row_shl: lane + n in the row
    s.lane = t.Add(lane, t.U32(n));
    s.valid = t.Ule(t.Add(in_row, t.U32(n)), t.U32(15));
    return s;
  }
  if (ctrl >= 0x111 && ctrl <= 0x11f) {  // row_shr: lane - n in the row
    s.lane = t.Sub(lane, t.U32(n));
    s.valid = t.Uge(in_row, t.U32(n));
    return s;
  }
  if (ctrl >= 0x121 && ctrl <= 0x12f) {  // row_ror: rotate within the row
    s.lane = t.Or(row, t.And(t.Sub(lane, t.U32(n)), t.U32(15)));
    return s;
  }
  switch (ctrl) {
    case 0x130:  // wave_shl:1
      s.lane = t.Add(lane, t.U32(1));
      s.valid = t.Ult(lane, t.U32(wave - 1));
      break;
    case 0x134:  // wave_rol:1
      s.lane = t.And(t.Add(lane, t.U32(1)), t.U32(wave - 1));
      break;
    case 0x138:  // wave_shr:1
      s.lane = t.Sub(lane, t.U32(1));
      s.valid = t.Uge(lane, t.U32(1));
      break;
    case 0x13c:  // wave_ror:1
      s.lane = t.And(t.Sub(lane, t.U32(1)), t.U32(wave - 1));
      break;
    case 0x140:  // row_mirror
      s.lane = t.Or(row, t.Sub(t.U32(15), in_row));
      break;
    case 0x141:  // row_half_mirror
      s.lane = t.Or(t.And(lane, t.U32(~7u)),
                    t.Sub(t.U32(7), t.And(lane, t.U32(7))));
      break;
    case 0x142:  // row_bcast:15, the last lane of the previous row
      s.lane = t.Sub(row, t.U32(1));
      s.valid = t.Uge(lane, t.U32(16));
      break;
    case 0x143:  // row_bcast:31, lane 31 to rows 2 and 3
      s.lane = t.U32(31);
      s.valid = t.Uge(lane, t.U32(32));
      break;
  }
  // Out-of-range lanes are masked off by `valid`; keep the index in range.
  s.lane = t.SelectB(s.valid, s.lane, lane);
  return s;
}

struct Fetched {
  Id value = 0;
  Id valid = 0;  // the source lane exists and is active
};

// `value` of lane `source` and whether that lane is active. A 64-lane wave
// that spans host subgroups goes through the workgroup exchange array
// where every lane reaches the instruction; otherwise a subgroup shuffle.
Fetched FetchLane(Translator& t,
                  Id value,
                  Id own_exec,
                  Id source,
                  u32 ctrl) {
  Fetched f;
  if (t.CanExchange()) {
    t.WavePublish(value, 0);
    t.WavePublish(own_exec, 1);
    t.Barrier();
    const Id at = t.Add(t.wave_base, source);
    const Id exists = t.Ult(at, t.U32(t.xchg_lanes));
    const Id index = t.UMin(at, t.U32(t.xchg_lanes - 1));
    f.value = t.m.Load(t.t_u, t.XchgAt(index));
    const Id exec =
        t.m.Load(t.t_u, t.XchgAt(t.Add(t.U32(t.xchg_lanes), index)));
    t.Barrier();
    f.valid = t.LAnd(exists, t.IsNonZero(exec));
    return f;
  }
  const u32 host = HostSubgroupSize();
  if (t.lane_id && host < DppReach(ctrl))
    NoteApproximated("dpp.no-sync-point", ctrl);
  t.RequireSubgroup(spv::Capability::GroupNonUniformBallot);
  const Id scope = t.U32(static_cast<u32>(spv::Scope::Subgroup));
  const Id in_subgroup = t.And(source, t.U32(host - 1));
  f.value = t.SubgroupShuffle(value, source);
  const Id exec = t.SubgroupShuffle(own_exec, source);
  // A lane outside this branch of divergent control flow is not active.
  const Id present = t.m.Emit(spv::Op::OpGroupNonUniformBallot, t.TypeV4u(),
                              {scope, t.True()});
  const Id participates =
      t.m.Emit(spv::Op::OpGroupNonUniformBallotBitExtract, t.t_bool,
               {scope, present, in_subgroup});
  f.valid = t.LAnd(participates, t.IsNonZero(exec));
  return f;
}

// --- the forms ---

struct Prepared {
  u32 dst = 0;
  bool clamp = false;
  u32 omod = 0;
  u32 dst_sel = 6, dst_unused = 0;
  Id src0 = 0, src1 = 0;
  Id write = 0;  // DPP: the lanes that write their result
};

bool PrepareSdwa(Translator& t, const Inst& inst, Prepared& p) {
  const u32 w = inst.raw[0], m = inst.raw[1], op = inst.opcode;
  const bool vopc = inst.enc == Enc::kVopc;
  const u32 src0_sel = (m >> 16) & 7, src1_sel = (m >> 24) & 7;
  if (!vopc) {
    p.dst_sel = (m >> 8) & 7;
    p.dst_unused = (m >> 11) & 3;
    p.clamp = (m >> 13) & 1;
    p.omod = (m >> 14) & 3;
  } else if ((m >> 15) & 1) {
    // GFX9 form: SD picks the SGPR pair in [14:8] instead of VCC. Zero in
    // GFX8 encodings, where these bits are reserved.
    p.dst = (m >> 8) & 0x7f;
  }
  if (p.dst_sel == 7 || p.dst_unused == 3 || src0_sel == 7 ||
      (inst.enc != Enc::kVop1 && src1_sel == 7)) {
    WarnUnsupported("sdwa.reserved-select", op, w, m);
    return false;
  }
  // S0/S1 (GFX9): the 8-bit field names a scalar source; reserved (zero)
  // in GFX8. Fields past the inline constants have no meaning here.
  const auto field = [&](u32 reg, bool scalar) -> u32 {
    if (!scalar)
      return 256 + reg;
    return reg >= 249 ? ~0u : reg;
  };
  const u32 f0 = field(m & 0xff, (m >> 23) & 1);
  const u32 f1 = field((w >> 9) & 0xff, (m >> 31) & 1);
  if (f0 == ~0u || (inst.enc != Enc::kVop1 && f1 == ~0u)) {
    WarnUnsupported("sdwa.scalar-source", op, w, m);
    return false;
  }
  p.src0 = SignMods(t, SdwaSelect(t, t.SrcRaw(f0, 0), src0_sel, (m >> 19) & 1),
                    (m >> 20) & 1, (m >> 21) & 1, SignBit(inst.enc, op, 0));
  if (inst.enc != Enc::kVop1)
    p.src1 =
        SignMods(t, SdwaSelect(t, t.SrcRaw(f1, 0), src1_sel, (m >> 27) & 1),
                 (m >> 28) & 1, (m >> 29) & 1, SignBit(inst.enc, op, 1));
  return true;
}

bool PrepareDpp(Translator& t,
                const Inst& inst,
                StageContext& sc,
                Prepared& p) {
  const u32 w = inst.raw[0], m = inst.raw[1], op = inst.opcode;
  const u32 ctrl = (m >> 8) & 0x1ff;
  if (!DppControlDefined(ctrl)) {
    WarnUnsupported("dpp.reserved-control", ctrl, w, m);
    return false;
  }
  // The wave: 64 lanes of the workgroup in compute; in a graphics stage,
  // whose waves the host packs its own way, the host subgroup.
  Id lane;
  u32 wave = kGcnWave;
  if (t.lane_id) {
    lane = t.WaveLane();
  } else if (sc.subgroup_local_id) {
    lane = t.m.Load(t.t_u, sc.subgroup_local_id);
    wave = base::Min(kGcnWave, HostSubgroupSize());
  } else {
    WarnUnsupported("dpp.no-lane-id", op, w, m);
    return false;
  }
  const bool bound_ctrl = (m >> 19) & 1;
  const u32 bank_mask = (m >> 24) & 0xf, row_mask = (m >> 28) & 0xf;
  const Id own_exec = t.SelectB(t.LaneActive(t.Exec()), t.U32(1), t.U32(0));
  const DppSource source = DppLane(t, lane, ctrl, wave);
  const Fetched fetched =
      FetchLane(t, t.Vg(m & 0xff), own_exec, source.lane, ctrl);
  const Id valid = t.LAnd(source.valid, fetched.valid);
  // bound_ctrl: an out-of-range or inactive source reads 0; without it the
  // lane does not write.
  Id value = bound_ctrl ? t.SelectB(valid, fetched.value, t.U32(0))
                        : fetched.value;
  p.src0 = SignMods(t, value, (m >> 20) & 1, (m >> 21) & 1,
                    SignBit(inst.enc, op, 0));
  if (inst.enc != Enc::kVop1)
    p.src1 = SignMods(t, t.Vg((w >> 9) & 0xff), (m >> 22) & 1, (m >> 23) & 1,
                      SignBit(inst.enc, op, 1));
  Id write = bound_ctrl ? t.True() : valid;
  if (row_mask != 0xf) {
    const Id row = t.And(t.Shr(lane, t.U32(4)), t.U32(3));
    write = t.LAnd(write, t.IsNonZero(t.And(t.Shr(t.U32(row_mask), row),
                                            t.U32(1))));
  }
  if (bank_mask != 0xf) {
    const Id bank = t.And(t.Shr(lane, t.U32(2)), t.U32(3));
    write = t.LAnd(write, t.IsNonZero(t.And(t.Shr(t.U32(bank_mask), bank),
                                            t.U32(1))));
  }
  p.write = write;
  return true;
}

// SDWA dst_sel / dst_unused: the low byte or word of `result` placed in
// that byte or word of the register; the rest zero, sign or `old`.
Id PlaceSdwaResult(Translator& t, Id result, Id old, u32 sel, u32 unused) {
  const u32 bits = sel < 4 ? 8 : 16;
  const u32 offset = sel < 4 ? sel * 8 : (sel - 4) * 16;
  switch (unused) {
    case 1:
      return t.Shl(t.m.Bitcast(t.t_u,
                               t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_i,
                                        {t.m.Bitcast(t.t_i, result),
                                         t.U32(0), t.U32(bits)})),
                   t.U32(offset));
    case 2:
      return t.m.Emit(spv::Op::OpBitFieldInsert, t.t_u,
                      {old, result, t.U32(offset), t.U32(bits)});
    default:
      return t.Shl(t.m.Emit(spv::Op::OpBitFieldUExtract, t.t_u,
                            {result, t.U32(0), t.U32(bits)}),
                   t.U32(offset));
  }
}

bool IsCompareX(const Inst& inst) {
  return inst.enc == Enc::kVopc && (inst.opcode & 0x10);
}

}  // namespace

void EmitSdwaDpp(Translator& t,
                 const Inst& inst,
                 StageContext& sc,
                 InstEmitter emit) {
  const bool sdwa = inst.extension == InstExtension::kSdwa;
  const u32 w = inst.raw[0], m = inst.raw[1], op = inst.opcode;
  if (t.wave_masks || t.lane_masks || t.full_wave_masks || t.dual) {
    WarnUnsupported(sdwa ? "sdwa.wave-masks" : "dpp.wave-masks", op, w, m);
    return;
  }
  if (const char* why = Ineligible(inst.enc, op)) {
    WarnUnsupported(why, op, w, m);
    return;
  }
  // v_nop / v_clrexcp have no operand for the controls to act on.
  if (inst.enc == Enc::kVop1 && (op == 0x00 || op == 0x41)) {
    Inst plain = inst;
    plain.extension = InstExtension::kNone;
    emit(t, plain, sc);
    return;
  }
  Prepared p;
  p.dst = inst.enc == Enc::kVopc ? kVcc : (w >> 17) & 0xff;
  if (sdwa ? !PrepareSdwa(t, inst, p) : !PrepareDpp(t, inst, sc, p))
    return;

  const bool vopc = inst.enc == Enc::kVopc;
  const bool place = !vopc && p.dst_sel < 6;
  const Id old = place ? t.Vg(p.dst) : 0;
  // A lane the DPP masks off runs the instruction as if EXEC excluded it:
  // its VGPR keeps its value and its compare bit is 0.
  Id saved_exec = 0;
  if (p.write) {
    saved_exec = t.Sg(kExecLo);
    t.SetSg(kExecLo, t.SelectB(p.write, saved_exec, t.U32(0)));
  }
  {
    OperandOverrideScope scope(t);
    t.OverrideOperand(kPreparedSrc0, p.src0);
    if (p.src1)
      t.OverrideOperand(kPreparedSrc1, p.src1);
    emit(t, AsVop3(inst, p.dst, p.clamp, p.omod), sc);
  }
  if (p.write && !IsCompareX(inst))
    t.SetSg(kExecLo, saved_exec);

  // Integer clamp saturates the carry ops (GFX8 VOP3 / SDWA clamp).
  if (p.clamp && inst.enc == Enc::kVop2 && op >= 0x25 && op <= 0x2a) {
    const Id saturated = t.U32(op == 0x25 || op == 0x28 ? ~0u : 0u);
    t.SetVg(p.dst, t.SelectB(t.IsNonZero(t.LaneFlag(kVcc)), saturated,
                             t.Vg(p.dst)));
  }
  if (place)
    t.SetVg(p.dst,
            PlaceSdwaResult(t, t.Vg(p.dst), old, p.dst_sel, p.dst_unused));
}

bool UsesLdsDirect(const Inst& inst) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  switch (inst.enc) {
    case Enc::kVop1:
    case Enc::kVop2:
    case Enc::kVopc:
      return inst.extension != InstExtension::kSdwa &&
             inst.extension != InstExtension::kDpp && (w & 0x1ff) == 254;
    case Enc::kVop3:
    case Enc::kVop3p:
      return (w1 & 0x1ff) == 254 || ((w1 >> 9) & 0x1ff) == 254 ||
             ((w1 >> 18) & 0x1ff) == 254;
    default:
      return false;
  }
}

// LDS_DIRECT: one LDS value, the same for every lane. M0[15:0] is its byte
// address, M0[18:16] the type: 0 u8, 1 u16, 2 dword, 4 i8, 5 i16. An
// address past the allocation reads 0, as LDS does.
Id LdsDirectValue(Translator& t, StageContext& sc, u32 op) {
  if (!sc.lds_dwords || (!sc.lds_var && !sc.lds_wave_base))
    return t.U32(0);
  if (!sc.is_cs)
    // One private LDS copy per invocation: the broadcast is exact when
    // every lane stored the same value there.
    NoteApproximated("lds_direct.private", op);
  const Id m0 = t.Sg(kM0);
  const Id address = t.And(m0, t.U32(0xffff));
  const Id type = t.And(t.Shr(m0, t.U32(16)), t.U32(7));
  const Id index = t.Shr(address, t.U32(2));
  const Id in_range = t.Ult(index, t.U32(sc.lds_dwords));
  // The same placement DS uses: the group's Workgroup array, or its region
  // of the per-wave LDS buffer when a wave spans host subgroups.
  const Id clamped = t.UMin(index, t.U32(sc.lds_dwords - 1));
  const Id p_lds = t.m.TypePointer(sc.lds_storage, t.t_u);
  const Id ptr =
      sc.lds_wave_base
          ? t.m.AccessChain(p_lds, t.lds_buf_var,
                            {t.U32(0), t.Add(sc.lds_wave_base, clamped)})
          : t.m.AccessChain(p_lds, sc.lds_var, {clamped});
  const Id word = t.SelectB(in_range, t.m.Load(t.t_u, ptr), t.U32(0));
  const auto extract = [&](u32 bits, bool sign) {
    const Id shift = t.Shl(t.And(address, t.U32(bits == 8 ? 3 : 2)), t.U32(3));
    if (!sign)
      return t.m.Emit(spv::Op::OpBitFieldUExtract, t.t_u,
                      {word, shift, t.U32(bits)});
    return t.m.Bitcast(t.t_u, t.m.Emit(spv::Op::OpBitFieldSExtract, t.t_i,
                                       {t.m.Bitcast(t.t_i, word), shift,
                                        t.U32(bits)}));
  };
  Id value = word;
  value = t.SelectB(t.Eq(type, t.U32(0)), extract(8, false), value);
  value = t.SelectB(t.Eq(type, t.U32(1)), extract(16, false), value);
  value = t.SelectB(t.Eq(type, t.U32(4)), extract(8, true), value);
  value = t.SelectB(t.Eq(type, t.U32(5)), extract(16, true), value);
  return value;
}

}  // namespace gpu::gcn

#endif
