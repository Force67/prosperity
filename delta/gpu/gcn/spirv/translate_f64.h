#pragma once

/*
 * PS4Delta : 64-bit float VALU semantics and the divide-helper family.
 *
 * GCN keeps doubles in register pairs and gives 64-bit operands their own
 * constant rules: a float inline constant denotes the double, an integer one
 * is sign-extended, and a literal supplies the high dword of a double (the low
 * dword is zero). The arithmetic runs on host Float64 when the device has it
 * and on an exact software implementation (32-bit integer SPIR-V only)
 * otherwise; operations whose result the host would not reproduce bit for bit
 * (denormal f32 conversions, ldexp, the output modifiers) take the software
 * route on both.
 */

#include "base/arch.h"
#include "gpu/gcn/spirv/translator.h"

namespace gpu::gcn {

struct Bits64 {
  Id lo = 0, hi = 0;
};

// A 64-bit VALU source: register pair or constant with its 64-bit meaning.
// `float_operand` picks the literal rule (high dword for doubles; for integer
// operands the dword is sign- or zero-extended per `signed_operand`).
Bits64 Src64(Translator& t,
             u32 field,
             u32 literal,
             bool float_operand,
             bool signed_operand = true);
// VOP3 abs/neg on a double: abs clears bit 63, then neg flips it.
Bits64 ApplyF64Mods(Translator& t, Bits64 v, bool neg, bool abs);
// v_cmp_class_f64: does `x` fall in one of the classes set in `mask`?
Id F64ClassPredicate(Translator& t, Bits64 x, Id mask);

// The 64-bit float ops, VOP1 ones promoted to their VOP3 opcode (0x180 + op).
// `fields` are the 9-bit source fields; returns false for any other opcode.
bool EmitVopF64(Translator& t,
                u32 op,
                u32 vdst,
                const u32 fields[3],
                u32 literal,
                u32 neg,
                u32 abs,
                bool clamp,
                u32 omod,
                u32 sdst);

// v_div_scale_f32 / v_div_fixup_f32 / v_div_fmas_f32 on raw f32 bits (input
// modifiers already applied). DivScaleF32 also returns the VCC lane flag.
struct DivScaleResult {
  Id value, flag;
};
DivScaleResult DivScaleF32(Translator& t, Id s0, Id s1, Id s2);
Id DivFixupF32(Translator& t, Id s0, Id s1, Id s2);
Id DivFmasF32(Translator& t, Id s0, Id s1, Id s2, Id vcc_flag);
// v_div_fixup_f16 on the low 16 bits of each operand.
Id DivFixupF16(Translator& t, Id s0, Id s1, Id s2);

}  // namespace gpu::gcn
