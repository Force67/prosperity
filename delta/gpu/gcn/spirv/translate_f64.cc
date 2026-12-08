/*
 * PS4Delta : 64-bit float VALU ops (native Float64 or exact emulation) and
 * the f32/f16 divide helpers that share their exponent arithmetic.
 */

#include "gpu/gcn/spirv/translate_f64.h"

#ifdef DELTA_HAVE_SPIRV_BACKEND

namespace gpu::gcn {
namespace {

using spv::Op;

// 128-bit unsigned integer, least significant word first.
struct U128 {
  Id w[4];
};

constexpr u32 kSignBit = 0x80000000u;
constexpr u32 kQuietBit64 = 0x00080000u;  // in the high dword
constexpr u32 kDefaultNanHi = 0x7ff80000u;

// SPIR-V builders over 32-bit words: wide shifts, carries, compares and the
// IEEE-754 binary64 round-and-pack every emulated operation ends in.
class Wide {
 public:
  explicit Wide(Translator& t) : t(t) {}
  Translator& t;

  Id U(u32 v) { return t.U32(v); }
  Id Bool(Id c) { return t.SelectB(c, U(1), U(0)); }
  Id Sel(Id c, Id a, Id b) { return t.SelectB(c, a, b); }
  Bits64 Sel(Id c, Bits64 a, Bits64 b) {
    return {Sel(c, a.lo, b.lo), Sel(c, a.hi, b.hi)};
  }
  U128 Sel(Id c, const U128& a, const U128& b) {
    return {{Sel(c, a.w[0], b.w[0]), Sel(c, a.w[1], b.w[1]),
             Sel(c, a.w[2], b.w[2]), Sel(c, a.w[3], b.w[3])}};
  }
  Id LOr(Id a, Id b) { return t.m.Emit(Op::OpLogicalOr, t.t_bool, {a, b}); }
  Id LNot(Id a) { return t.m.Emit(Op::OpLogicalNot, t.t_bool, {a}); }
  Id LAnd(Id a, Id b) { return t.LAnd(a, b); }
  Id Ne(Id a, Id b) { return t.m.Emit(Op::OpINotEqual, t.t_bool, {a, b}); }
  Id Ugt(Id a, Id b) { return t.m.Emit(Op::OpUGreaterThan, t.t_bool, {a, b}); }
  Id Slt(Id a, Id b) {
    return t.m.Emit(Op::OpSLessThan, t.t_bool,
                    {t.m.Bitcast(t.t_i, a), t.m.Bitcast(t.t_i, b)});
  }
  Id Sgt(Id a, Id b) { return Slt(b, a); }
  Id SClamp(Id v, i32 lo, i32 hi) {
    return t.m.Bitcast(
        t.t_u, t.m.ExtInst(t.t_i, GLSLstd450SClamp,
                           {t.m.Bitcast(t.t_i, v), t.m.ConstI32(lo),
                            t.m.ConstI32(hi)}));
  }
  Id Neg(Id v) { return t.Sub(U(0), v); }
  Id Msb(Id v) { return t.m.ExtInst(t.t_u, GLSLstd450FindUMsb, {v}); }
  Id Clz32(Id v) {
    return Sel(t.IsZero(v), U(32), t.Sub(U(31), Msb(v)));
  }

  // Shifts by any amount (counts of 32 or more shift everything out).
  Id ShlW(Id x, Id n) { return Sel(t.Uge(n, U(32)), U(0), t.Shl(x, n)); }
  Id ShrW(Id x, Id n) { return Sel(t.Uge(n, U(32)), U(0), t.Shr(x, n)); }

  // --- 64-bit ---
  Bits64 Make(u64 v) {
    return {U(static_cast<u32>(v)), U(static_cast<u32>(v >> 32))};
  }
  Id IsZero64(Bits64 x) { return t.IsZero(t.Or(x.lo, x.hi)); }
  Id Eq64(Bits64 a, Bits64 b) {
    return LAnd(t.Eq(a.lo, b.lo), t.Eq(a.hi, b.hi));
  }
  Id Lt64(Bits64 a, Bits64 b) {
    return LOr(t.Ult(a.hi, b.hi), LAnd(t.Eq(a.hi, b.hi), t.Ult(a.lo, b.lo)));
  }
  Bits64 Add64(Bits64 a, Bits64 b) {
    const Id lo = t.m.Emit(Op::OpIAddCarry, t.PairType(), {a.lo, b.lo});
    return {t.m.CompositeExtract(t.t_u, lo, 0),
            t.Add(t.Add(a.hi, b.hi), t.m.CompositeExtract(t.t_u, lo, 1))};
  }
  Bits64 Sub64(Bits64 a, Bits64 b) {
    const Id lo = t.m.Emit(Op::OpISubBorrow, t.PairType(), {a.lo, b.lo});
    return {t.m.CompositeExtract(t.t_u, lo, 0),
            t.Sub(t.Sub(a.hi, b.hi), t.m.CompositeExtract(t.t_u, lo, 1))};
  }
  Bits64 And64(Bits64 a, Bits64 b) {
    return {t.And(a.lo, b.lo), t.And(a.hi, b.hi)};
  }
  Bits64 Or64(Bits64 a, Bits64 b) {
    return {t.Or(a.lo, b.lo), t.Or(a.hi, b.hi)};
  }
  Bits64 Not64(Bits64 a) { return {t.Not(a.lo), t.Not(a.hi)}; }
  Bits64 Shl64(Bits64 x, Id n) {
    const Id nb = t.And(n, U(31));
    const Id cross = Sel(t.IsZero(nb), U(0), t.Shr(x.lo, t.Sub(U(32), nb)));
    const Id small = t.Ult(n, U(32));
    return {Sel(small, t.Shl(x.lo, nb), U(0)),
            Sel(small, t.Or(t.Shl(x.hi, nb), cross),
                Sel(t.Ult(n, U(64)), t.Shl(x.lo, nb), U(0)))};
  }
  Bits64 Shr64(Bits64 x, Id n) {
    const Id nb = t.And(n, U(31));
    const Id cross = Sel(t.IsZero(nb), U(0), t.Shl(x.hi, t.Sub(U(32), nb)));
    const Id small = t.Ult(n, U(32));
    return {Sel(small, t.Or(t.Shr(x.lo, nb), cross),
                Sel(t.Ult(n, U(64)), t.Shr(x.hi, nb), U(0))),
            Sel(small, t.Shr(x.hi, nb), U(0))};
  }
  Id Clz64(Bits64 x) {
    return Sel(t.IsZero(x.hi), t.Add(U(32), Clz32(x.lo)), Clz32(x.hi));
  }

  // --- 128-bit ---
  U128 Zero128() { return {{U(0), U(0), U(0), U(0)}}; }
  U128 From64(Bits64 v) { return {{v.lo, v.hi, U(0), U(0)}}; }
  Id IsZero128(const U128& x) {
    return t.IsZero(t.Or(t.Or(x.w[0], x.w[1]), t.Or(x.w[2], x.w[3])));
  }
  Id Eq128(const U128& a, const U128& b) {
    return LAnd(LAnd(t.Eq(a.w[0], b.w[0]), t.Eq(a.w[1], b.w[1])),
                LAnd(t.Eq(a.w[2], b.w[2]), t.Eq(a.w[3], b.w[3])));
  }
  Id Lt128(const U128& a, const U128& b) {
    Id lt = t.Ult(a.w[0], b.w[0]);
    for (u32 i = 1; i < 4; i++)
      lt = LOr(t.Ult(a.w[i], b.w[i]), LAnd(t.Eq(a.w[i], b.w[i]), lt));
    return lt;
  }
  U128 Add128(const U128& a, const U128& b) {
    U128 r;
    Id carry = U(0);
    for (u32 i = 0; i < 4; i++) {
      const Id s = t.m.Emit(Op::OpIAddCarry, t.PairType(), {a.w[i], b.w[i]});
      const Id v = t.m.CompositeExtract(t.t_u, s, 0);
      const Id c1 = t.m.CompositeExtract(t.t_u, s, 1);
      if (i == 0) {
        r.w[i] = v;
        carry = c1;
        continue;
      }
      const Id s2 = t.m.Emit(Op::OpIAddCarry, t.PairType(), {v, carry});
      r.w[i] = t.m.CompositeExtract(t.t_u, s2, 0);
      carry = t.Or(c1, t.m.CompositeExtract(t.t_u, s2, 1));
    }
    return r;
  }
  U128 Sub128(const U128& a, const U128& b) {
    U128 r;
    Id borrow = U(0);
    for (u32 i = 0; i < 4; i++) {
      const Id s = t.m.Emit(Op::OpISubBorrow, t.PairType(), {a.w[i], b.w[i]});
      const Id v = t.m.CompositeExtract(t.t_u, s, 0);
      const Id b1 = t.m.CompositeExtract(t.t_u, s, 1);
      if (i == 0) {
        r.w[i] = v;
        borrow = b1;
        continue;
      }
      const Id s2 = t.m.Emit(Op::OpISubBorrow, t.PairType(), {v, borrow});
      r.w[i] = t.m.CompositeExtract(t.t_u, s2, 0);
      borrow = t.Or(b1, t.m.CompositeExtract(t.t_u, s2, 1));
    }
    return r;
  }
  // Shift by a constant, at translation time.
  U128 ShlConst(const U128& x, u32 n) {
    U128 r = Zero128();
    const u32 ws = n / 32, bs = n % 32;
    for (u32 i = 0; i < 4; i++) {
      if (i < ws)
        continue;
      Id v = bs ? t.Shl(x.w[i - ws], U(bs)) : x.w[i - ws];
      if (bs && i > ws)
        v = t.Or(v, t.Shr(x.w[i - ws - 1], U(32 - bs)));
      r.w[i] = v;
    }
    return r;
  }
  // Variable shifts; any count of 128 or more yields zero.
  U128 Shl128(const U128& x, Id n) {
    const Id ws = t.Shr(n, U(5)), bs = t.And(n, U(31));
    U128 s;
    for (u32 i = 0; i < 4; i++) {
      Id v = U(0);
      for (u32 k = 0; k <= i; k++)
        v = Sel(t.Eq(ws, U(k)), x.w[i - k], v);
      s.w[i] = v;
    }
    const Id inv = t.Sub(U(32), bs), none = t.IsZero(bs);
    U128 r;
    for (u32 i = 0; i < 4; i++) {
      Id v = t.Shl(s.w[i], bs);
      if (i)
        v = t.Or(v, Sel(none, U(0), t.Shr(s.w[i - 1], inv)));
      r.w[i] = v;
    }
    return Sel(t.Uge(n, U(128)), Zero128(), r);
  }
  U128 Shr128(const U128& x, Id n) {
    const Id ws = t.Shr(n, U(5)), bs = t.And(n, U(31));
    U128 s;
    for (u32 i = 0; i < 4; i++) {
      Id v = U(0);
      for (u32 k = 0; i + k < 4; k++)
        v = Sel(t.Eq(ws, U(k)), x.w[i + k], v);
      s.w[i] = v;
    }
    const Id inv = t.Sub(U(32), bs), none = t.IsZero(bs);
    U128 r;
    for (u32 i = 0; i < 4; i++) {
      Id v = t.Shr(s.w[i], bs);
      if (i < 3)
        v = t.Or(v, Sel(none, U(0), t.Shl(s.w[i + 1], inv)));
      r.w[i] = v;
    }
    return Sel(t.Uge(n, U(128)), Zero128(), r);
  }
  // Right shift that ORs every bit shifted out into bit 0 ("jamming"), so
  // the rounding step still sees an inexact tail.
  U128 ShrJam128(const U128& x, Id n) {
    U128 y = Shr128(x, n);
    const Id lost = LNot(Eq128(Shl128(y, n), x));
    y.w[0] = t.Or(y.w[0], Bool(lost));
    return y;
  }
  Id Clz128(const U128& x) {
    Id r = t.Add(U(96), Clz32(x.w[0]));
    for (u32 i = 1; i < 4; i++)
      r = Sel(t.IsZero(x.w[i]), r, t.Add(U(96 - 32 * i), Clz32(x.w[i])));
    return r;
  }
  U128 Mul64(Bits64 a, Bits64 b) {
    const auto mul = [&](Id x, Id y) {
      const Id p = t.m.Emit(Op::OpUMulExtended, t.PairType(), {x, y});
      return Bits64{t.m.CompositeExtract(t.t_u, p, 0),
                    t.m.CompositeExtract(t.t_u, p, 1)};
    };
    const Bits64 p00 = mul(a.lo, b.lo), p01 = mul(a.lo, b.hi);
    const Bits64 p10 = mul(a.hi, b.lo), p11 = mul(a.hi, b.hi);
    U128 r = {{p00.lo, p00.hi, p11.lo, p11.hi}};
    r = Add128(r, U128{{U(0), p01.lo, p01.hi, U(0)}});
    return Add128(r, U128{{U(0), p10.lo, p10.hi, U(0)}});
  }

  // --- binary64 fields ---
  struct Unpacked {
    Id sign;  // 0 or kSignBit
    Id exp;   // biased exponent field
    Bits64 frac;
    Id is_nan, is_inf, is_zero, is_denorm;
  };
  Unpacked Unpack(Bits64 x) {
    Unpacked u;
    u.sign = t.And(x.hi, U(kSignBit));
    u.exp = t.And(t.Shr(x.hi, U(20)), U(0x7ff));
    u.frac = {x.lo, t.And(x.hi, U(0xfffff))};
    const Id frac_zero = IsZero64(u.frac);
    const Id exp_max = t.Eq(u.exp, U(0x7ff)), exp_zero = t.IsZero(u.exp);
    u.is_nan = LAnd(exp_max, LNot(frac_zero));
    u.is_inf = LAnd(exp_max, frac_zero);
    u.is_zero = LAnd(exp_zero, frac_zero);
    u.is_denorm = LAnd(exp_zero, LNot(frac_zero));
    return u;
  }
  // Finite nonzero value as m * 2^(e - 1075) with m in [2^52, 2^53); e is a
  // signed exponent that goes below 1 for denormals.
  struct Normal {
    Bits64 m;
    Id e;
  };
  Normal Normalize(const Unpacked& u) {
    const Id denorm = t.IsZero(u.exp);
    const Bits64 m0 = {u.frac.lo,
                       Sel(denorm, u.frac.hi, t.Or(u.frac.hi, U(0x100000)))};
    const Id shift = Sel(denorm, t.Sub(Clz64(m0), U(11)), U(0));
    return {Shl64(m0, shift), t.Sub(Sel(denorm, U(1), u.exp), shift)};
  }
  Bits64 Quiet(Bits64 x) { return {x.lo, t.Or(x.hi, U(kQuietBit64))}; }
  Bits64 DefaultNan() { return {U(0), U(kDefaultNanHi)}; }
  Bits64 Inf(Id sign) { return {U(0), t.Or(sign, U(0x7ff00000))}; }
  Bits64 SignedZero(Id sign) { return {U(0), sign}; }
  Id IsNan(Bits64 x) {
    return Ugt(t.Or(t.And(x.hi, U(0x7fffffff)), Bool(t.IsNonZero(x.lo))),
               U(0x7ff00000));
  }
  Id IsZeroF(Bits64 x) {
    return t.IsZero(t.Or(t.And(x.hi, U(0x7fffffff)), x.lo));
  }
  Bits64 Abs(Bits64 x) { return {x.lo, t.And(x.hi, U(0x7fffffff))}; }
  Bits64 Negate(Bits64 x) { return {x.lo, t.Xor(x.hi, U(kSignBit))}; }

  // Rounds `z` (leading one at bit 127, value z / 2^127 * 2^(be - 1023)) to
  // nearest even and packs it, with denormal and overflow handling.
  Bits64 RoundPack64(Id sign, Id be, const U128& z) {
    const Id tiny = Slt(be, U(1));
    const U128 zs = ShrJam128(z, Sel(tiny, t.Sub(U(1), be), U(0)));
    const Bits64 sig = {t.Or(t.Shl(zs.w[3], U(21)), t.Shr(zs.w[2], U(11))),
                        t.Shr(zs.w[3], U(11))};
    const Id round = t.And(t.Shr(zs.w[2], U(10)), U(1));
    const Id sticky = t.IsNonZero(
        t.Or(t.And(zs.w[2], U(0x3ff)), t.Or(zs.w[1], zs.w[0])));
    const Id inc = LAnd(t.IsNonZero(round),
                        LOr(sticky, t.IsNonZero(t.And(sig.lo, U(1)))));
    const Id be_eff = Sel(tiny, U(1), be);
    Bits64 packed = {sig.lo,
                     t.Add(sig.hi, t.Shl(t.Sub(be_eff, U(1)), U(20)))};
    packed = Add64(packed, {Bool(inc), U(0)});
    const Id overflow = LOr(Sgt(be, U(2046)), t.Uge(packed.hi, U(0x7ff00000)));
    packed = Sel(overflow, Bits64{U(0), U(0x7ff00000)}, packed);
    return {packed.lo, t.Or(packed.hi, sign)};
  }
  // As RoundPack64, to binary32 (value z / 2^127 * 2^(be - 127)).
  Id RoundPack32(Id sign, Id be, const U128& z) {
    const Id tiny = Slt(be, U(1));
    const U128 zs = ShrJam128(z, Sel(tiny, t.Sub(U(1), be), U(0)));
    const Id sig = t.Shr(zs.w[3], U(8));
    const Id round = t.And(t.Shr(zs.w[3], U(7)), U(1));
    const Id sticky = t.IsNonZero(
        t.Or(t.And(zs.w[3], U(0x7f)), t.Or(zs.w[2], t.Or(zs.w[1], zs.w[0]))));
    const Id inc = LAnd(t.IsNonZero(round),
                        LOr(sticky, t.IsNonZero(t.And(sig, U(1)))));
    const Id be_eff = Sel(tiny, U(1), be);
    Id packed = t.Add(t.Add(sig, t.Shl(t.Sub(be_eff, U(1)), U(23))), Bool(inc));
    const Id overflow = LOr(Sgt(be, U(254)), t.Uge(packed, U(0x7f800000)));
    packed = Sel(overflow, U(0x7f800000), packed);
    return t.Or(packed, sign);
  }
  // A normalized mantissa placed with its leading one at bit 127.
  U128 Top(Bits64 m53) { return ShlConst(From64(m53), 75); }

  // fma(a, b, c) with a single rounding, IEEE-754 special cases, the NaN
  // operand quieted in a, b, c order and 0 * inf giving the default NaN.
  Bits64 Fma(Bits64 a, Bits64 b, Bits64 c) {
    const Unpacked ua = Unpack(a), ub = Unpack(b), uc = Unpack(c);
    const Normal na = Normalize(ua), nb = Normalize(ub), nc = Normalize(uc);
    const Id sp = t.Xor(ua.sign, ub.sign);
    // Product: [2^104, 2^106) with scale ea + eb - 2150; the addend is put on
    // the same footing as mc << 52 with scale ec - 1127. Both move up 21
    // bits so the jammed tail of an alignment shift sits below the guard.
    const U128 x = ShlConst(Mul64(na.m, nb.m), 21);
    const U128 y = ShlConst(From64(nc.m), 73);
    const Id sx = t.Sub(t.Add(na.e, nb.e), U(2150));
    const Id sy = t.Sub(nc.e, U(1127));
    const Id d = t.Sub(sx, sy);
    const Id x_ahead = LOr(LNot(Slt(d, U(0))), uc.is_zero);
    const U128 big = Sel(x_ahead, x, y);
    U128 small = Sel(x_ahead, y, x);
    small = ShrJam128(small, Sel(x_ahead, d, Neg(d)));
    small = Sel(uc.is_zero, Zero128(), small);
    const Id s = Sel(x_ahead, sx, sy);
    const Id big_sign = Sel(x_ahead, sp, uc.sign);
    const Id small_sign = Sel(x_ahead, uc.sign, sp);
    const Id same = t.Eq(sp, uc.sign);
    const Id big_ge = LNot(Lt128(big, small));
    const U128 diff = Sel(big_ge, Sub128(big, small), Sub128(small, big));
    const U128 z = Sel(same, Add128(big, small), diff);
    const Id zsign = Sel(same, big_sign, Sel(big_ge, big_sign, small_sign));
    const Id lead = Clz128(z);
    const U128 zn = Shl128(z, lead);
    Bits64 r = RoundPack64(zsign, t.Add(t.Sub(s, lead), U(1129)), zn);
    r = Sel(IsZero128(z), SignedZero(U(0)), r);

    const Id pz = LOr(ua.is_zero, ub.is_zero);
    const Id pinf = LOr(ua.is_inf, ub.is_inf);
    r = Sel(pz, Sel(uc.is_zero, SignedZero(t.And(sp, uc.sign)), c), r);
    r = Sel(uc.is_inf, c, r);
    const Id invalid =
        LOr(pz, LAnd(uc.is_inf, t.m.Emit(Op::OpINotEqual, t.t_bool,
                                         {sp, uc.sign})));
    r = Sel(pinf, Sel(invalid, DefaultNan(), Inf(sp)), r);
    r = Sel(uc.is_nan, Quiet(c), r);
    r = Sel(ub.is_nan, Quiet(b), r);
    r = Sel(ua.is_nan, Quiet(a), r);
    return r;
  }

  // x * 2^n, rounded once (n is a signed dword).
  Bits64 Ldexp(Bits64 x, Id n) {
    const Unpacked u = Unpack(x);
    const Normal nx = Normalize(u);
    const Id be = t.Add(nx.e, SClamp(n, -4096, 4096));
    Bits64 r = RoundPack64(u.sign, be, Top(nx.m));
    r = Sel(LOr(u.is_zero, u.is_inf), x, r);
    return Sel(u.is_nan, Quiet(x), r);
  }

  // Unsigned integer (any width up to 64 bits) times 2^scale, rounded once.
  Bits64 FromU64Scaled(Bits64 v, Id scale) {
    const Id lead = Clz64(v);
    const U128 zn = Shl128(From64(v), t.Add(U(64), lead));
    const Id be = t.Add(t.Sub(U(63 + 1023), lead), scale);
    return Sel(IsZero64(v), SignedZero(U(0)), RoundPack64(U(0), be, zn));
  }

  Bits64 FromF32(Id f) {
    const Id sign = t.And(f, U(kSignBit));
    const Id e = t.And(t.Shr(f, U(23)), U(0xff));
    const Id frac = t.And(f, U(0x7fffff));
    // Normal: rebias; denormal: normalize the fraction first.
    const Id p = Msb(frac);
    const Id den_shift = t.Sub(U(52), p);
    const Bits64 den_frac = And64(Shl64({frac, U(0)}, den_shift),
                                  Make(0x000fffffffffffffull));
    const Id den_exp = t.Add(p, U(1023 - 149));
    const Bits64 norm_frac = Shl64({frac, U(0)}, U(29));
    const Id norm_exp = t.Add(e, U(1023 - 127));
    const Id denorm = t.IsZero(e);
    const Bits64 mag = Sel(denorm, den_frac, norm_frac);
    const Id ex = Sel(denorm, den_exp, norm_exp);
    Bits64 r = {mag.lo, t.Or(t.Or(sign, t.Shl(ex, U(20))), mag.hi)};
    r = Sel(t.IsZero(t.And(f, U(0x7fffffff))), SignedZero(sign), r);
    const Id special = t.Eq(e, U(0xff));
    const Bits64 inf_nan = {
        t.Shl(frac, U(29)),
        t.Or(t.Or(sign, U(0x7ff00000)), t.Shr(frac, U(3)))};
    r = Sel(special, inf_nan, r);
    return Sel(LAnd(special, t.IsNonZero(frac)), Quiet(inf_nan), r);
  }

  Id ToF32(Bits64 x) {
    const Unpacked u = Unpack(x);
    const Normal nx = Normalize(u);
    Id r = RoundPack32(u.sign, t.Sub(nx.e, U(1023 - 127)), Top(nx.m));
    r = Sel(u.is_zero, u.sign, r);
    r = Sel(u.is_inf, t.Or(u.sign, U(0x7f800000)), r);
    const Id nan = t.Or(t.Or(u.sign, U(0x7fc00000)),
                        t.Or(t.Shl(u.frac.hi, U(3)), t.Shr(u.frac.lo, U(29))));
    return Sel(u.is_nan, nan, r);
  }

  Bits64 FromU32(Id v) { return FromU64Scaled({v, U(0)}, U(0)); }
  Bits64 FromI32(Id v) {
    const Id neg = Slt(v, U(0));
    const Bits64 mag = FromU32(Sel(neg, Neg(v), v));
    return {mag.lo, t.Or(mag.hi, Sel(neg, U(kSignBit), U(0)))};
  }

  // Integer part magnitude of |x| for 1023 <= exp < 1075+.
  Id TruncMagnitude(const Unpacked& u) {
    const Bits64 m = Or64(u.frac, {U(0), U(0x100000)});
    return Shr64(m, t.Sub(U(1075), u.exp)).lo;
  }
  Id ToI32(Bits64 x) {
    const Unpacked u = Unpack(x);
    const Id neg = t.IsNonZero(u.sign);
    const Id mag = TruncMagnitude(u);
    Id r = Sel(neg, Neg(mag), mag);
    r = Sel(t.Ult(u.exp, U(1023)), U(0), r);
    r = Sel(t.Uge(u.exp, U(1023 + 31)),
            Sel(neg, U(0x80000000u), U(0x7fffffffu)), r);
    return Sel(u.is_nan, U(0), r);
  }
  Id ToU32(Bits64 x) {
    const Unpacked u = Unpack(x);
    Id r = Sel(t.Ult(u.exp, U(1023)), U(0), TruncMagnitude(u));
    r = Sel(t.Uge(u.exp, U(1023 + 32)), U(0xffffffffu), r);
    return Sel(LOr(u.is_nan, t.IsNonZero(u.sign)), U(0), r);
  }

  // Integer rounding of doubles in the bit domain. `mode`: 0 trunc,
  // 1 floor, 2 ceil, 3 nearest even.
  Bits64 RoundInt(Bits64 x, u32 mode) {
    const Unpacked u = Unpack(x);
    const Id neg = t.IsNonZero(u.sign);
    // |x| >= 2^52 (or inf/NaN): already integral.
    const Id integral = t.Uge(u.exp, U(1075));
    const Id n = t.Sub(U(1075), u.exp);  // fraction bits, 1..52 here
    const Bits64 one_ulp = Shl64({U(1), U(0)}, n);
    const Bits64 mask = Sub64(one_ulp, {U(1), U(0)});
    const Bits64 tr = And64(x, Not64(mask));
    const Bits64 frac = And64(x, mask);
    const Id has_frac = LNot(IsZero64(frac));
    Id up;
    switch (mode) {
      case 0:
        up = t.m.ConstBool(false);
        break;
      case 1:
        up = LAnd(neg, has_frac);
        break;
      case 2:
        up = LAnd(LNot(neg), has_frac);
        break;
      default: {
        const Bits64 half = Shr64(one_ulp, U(1));
        const Id odd = LNot(IsZero64(And64(x, one_ulp)));
        up = LOr(Lt64(half, frac), LAnd(Eq64(half, frac), odd));
        break;
      }
    }
    Bits64 r = Sel(up, Add64(tr, one_ulp), tr);
    // |x| < 1: the result is 0 or 1 with the sign of x.
    const Bits64 one = {U(0), t.Or(u.sign, U(0x3ff00000))};
    Id small_up;
    switch (mode) {
      case 0:
        small_up = t.m.ConstBool(false);
        break;
      case 1:
        small_up = LAnd(neg, LNot(u.is_zero));
        break;
      case 2:
        small_up = LAnd(LNot(neg), LNot(u.is_zero));
        break;
      default:
        small_up = LAnd(t.Eq(u.exp, U(1022)), LNot(IsZero64(u.frac)));
        break;
    }
    r = Sel(t.Ult(u.exp, U(1023)), Sel(small_up, one, SignedZero(u.sign)),
            r);
    r = Sel(integral, x, r);
    return Sel(u.is_nan, Quiet(x), r);
  }

  // Ordered compare for non-NaN values (-0 == +0).
  Bits64 OrderKey(Bits64 x) {
    const Id neg = t.IsNonZero(t.And(x.hi, U(kSignBit)));
    return {Sel(neg, t.Not(x.lo), x.lo),
            Sel(neg, t.Not(x.hi), t.Xor(x.hi, U(kSignBit)))};
  }
  Id FLt(Bits64 a, Bits64 b) {
    return LAnd(Lt64(OrderKey(a), OrderKey(b)),
                LNot(LAnd(IsZeroF(a), IsZeroF(b))));
  }
  Id FEq(Bits64 a, Bits64 b) {
    return LAnd(LNot(LOr(IsNan(a), IsNan(b))),
                LOr(Eq64(a, b), LAnd(IsZeroF(a), IsZeroF(b))));
  }
};

class F64 : public Wide {
 public:
  explicit F64(Translator& t) : Wide(t), native_(HostFloat64()) {
    if (native_) {
      if (!t.float64) {
        t.m.Capability(spv::Capability::Float64);
        t.float64 = true;
      }
      t_d_ = t.m.TypeFloat(64);
      t_v2u_ = t.m.TypeVec(t.t_u, 2);
    }
  }

  Bits64 Const(u64 v) { return Make(v); }

  Bits64 Add(Bits64 a, Bits64 b) {
    if (native_)
      return Out(Precise(t.m.Emit(Op::OpFAdd, t_d_, {In(a), In(b)})));
    return Wide::Fma(a, Const(0x3ff0000000000000ull), b);
  }
  Bits64 Mul(Bits64 a, Bits64 b) {
    if (native_)
      return Out(Precise(t.m.Emit(Op::OpFMul, t_d_, {In(a), In(b)})));
    return Wide::Fma(a, b, Const(0x8000000000000000ull));
  }
  Bits64 Fma(Bits64 a, Bits64 b, Bits64 c) {
    if (native_)
      return Out(t.m.ExtInst(t_d_, GLSLstd450Fma, {In(a), In(b), In(c)}));
    return Wide::Fma(a, b, c);
  }
  Bits64 RoundInt(Bits64 x, u32 mode) {
    if (!native_)
      return Wide::RoundInt(x, mode);
    static constexpr u32 kOps[] = {GLSLstd450Trunc, GLSLstd450Floor,
                                   GLSLstd450Ceil, GLSLstd450RoundEven};
    return Sel(IsNan(x), Quiet(x), Out(t.m.ExtInst(t_d_, kOps[mode], {In(x)})));
  }
  Bits64 FromI32(Id v) {
    if (!native_)
      return Wide::FromI32(v);
    return Out(t.m.Emit(Op::OpConvertSToF, t_d_, {t.m.Bitcast(t.t_i, v)}));
  }
  Bits64 FromU32(Id v) {
    if (!native_)
      return Wide::FromU32(v);
    return Out(t.m.Emit(Op::OpConvertUToF, t_d_, {v}));
  }

  // The hardware reciprocal, reciprocal square root and square root are
  // approximations (about 2^-26 relative error per the ISA notes); these
  // are within an ulp or two of the exact result, which is closer.
  Bits64 Rcp(Bits64 x) {
    if (native_) {
      const Id one = In(Const(0x3ff0000000000000ull));
      const Unpacked u = Unpack(x);
      Bits64 r = Out(t.m.Emit(Op::OpFDiv, t_d_, {one, In(x)}));
      r = Sel(u.is_zero, Inf(u.sign), r);
      return Fix(x, Sel(u.is_inf, SignedZero(u.sign), r));
    }
    const Unpacked u = Unpack(x);
    const Normal nx = Normalize(u);
    // m in [1, 2): seed from f32, then Newton-Raphson with fused steps.
    const Bits64 m = Mantissa(nx.m, U(1023));
    Bits64 y = FromF32Normal(t.m.Bitcast(
        t.t_u, t.FDiv(t.F32(1.0f), t.m.Bitcast(t.t_f, Seed32(nx.m, U(127))))));
    for (u32 i = 0; i < 2; i++) {
      const Bits64 e = Wide::Fma(Negate(m), y, Const(0x3ff0000000000000ull));
      y = Wide::Fma(y, e, y);
    }
    y = RoundReciprocal(m, y);
    Bits64 r = Ldexp(y, t.Sub(U(1023), nx.e));
    r = {r.lo, t.Or(r.hi, u.sign)};
    r = Sel(u.is_zero, Inf(u.sign), r);
    r = Sel(u.is_inf, SignedZero(u.sign), r);
    return Sel(u.is_nan, Quiet(x), r);
  }
  Bits64 Rsq(Bits64 x) {
    if (native_) {
      const Unpacked u = Unpack(x);
      Bits64 r = Out(t.m.ExtInst(t_d_, GLSLstd450InverseSqrt, {In(x)}));
      r = Sel(u.is_zero, Inf(u.sign), r);
      r = Sel(LAnd(u.is_inf, t.IsZero(u.sign)), SignedZero(U(0)), r);
      return Fix(x, r);
    }
    Id k;
    Bits64 m;
    const Unpacked u = Unpack(x);
    const Bits64 y = RsqCore(u, m, k);
    Bits64 r = Ldexp(y, Neg(k));
    r = Sel(u.is_zero, Inf(u.sign), r);
    r = Sel(u.is_inf, SignedZero(U(0)), r);
    r = Sel(LAnd(t.IsNonZero(u.sign), LNot(u.is_zero)),
            Bits64{U(0), U(0xfff80000u)}, r);
    return Sel(u.is_nan, Quiet(x), r);
  }
  Bits64 Sqrt(Bits64 x) {
    if (native_) {
      const Unpacked u = Unpack(x);
      const Bits64 r = Out(t.m.ExtInst(t_d_, GLSLstd450Sqrt, {In(x)}));
      return Fix(x, Sel(LOr(u.is_zero, LAnd(u.is_inf, t.IsZero(u.sign))), x,
                        r));
    }
    Id k;
    Bits64 m;
    const Unpacked u = Unpack(x);
    const Bits64 y = RsqCore(u, m, k);
    Bits64 s = Wide::Fma(m, y, Const(0x8000000000000000ull));
    const Bits64 h = Wide::Fma(y, Const(0x3fe0000000000000ull),
                               Const(0x8000000000000000ull));
    const Bits64 r0 = Wide::Fma(Negate(s), s, m);
    s = Wide::Fma(r0, h, s);
    Bits64 r = Ldexp(s, k);
    r = Sel(LOr(u.is_zero, LAnd(u.is_inf, LNot(t.IsNonZero(u.sign)))), x, r);
    r = Sel(LAnd(t.IsNonZero(u.sign), LNot(u.is_zero)),
            Bits64{U(0), U(0xfff80000u)}, r);
    return Sel(u.is_nan, Quiet(x), r);
  }

 private:
  Id In(Bits64 v) {
    return t.m.Bitcast(t_d_, t.m.CompositeConstruct(t_v2u_, {v.lo, v.hi}));
  }
  Bits64 Out(Id d) {
    const Id v = t.m.Bitcast(t_v2u_, d);
    return {t.m.CompositeExtract(t.t_u, v, 0),
            t.m.CompositeExtract(t.t_u, v, 1)};
  }
  Id Precise(Id v) {
    t.m.Decorate(v, spv::Decoration::NoContraction);
    return v;
  }
  // Host results with the NaN cases pinned down: a quieted NaN input, the
  // negative default NaN for the root of a negative number.
  Bits64 Fix(Bits64 x, Bits64 r) {
    const Unpacked u = Unpack(x);
    r = Sel(LAnd(t.IsNonZero(u.sign), LAnd(LNot(u.is_zero), IsNan(r))),
            Bits64{U(0), U(0xfff80000u)}, r);
    return Sel(u.is_nan, Quiet(x), r);
  }
  // Newton iterations alone can settle a rounding tie the wrong way (for
  // m = 2 - 2^-52, y = 1/2 + 2^-54 rounds to even, 1/2, every time). With y
  // within an ulp of 1/m, the residual r = 1 - m*y is exact, and y moves to
  // a neighbour when that neighbour is nearer: |r| > m * spacing / 2.
  Bits64 RoundReciprocal(Bits64 m, Bits64 y) {
    const Bits64 r = Wide::Fma(Negate(m), y, Const(0x3ff0000000000000ull));
    const Id r_neg = t.IsNonZero(t.And(r.hi, U(kSignBit)));
    const Id r_zero = IsZeroF(r);
    const Bits64 two_r = Abs(Ldexp(r, U(1)));
    const Id ey = t.And(t.Shr(y.hi, U(20)), U(0x7ff));
    const Id pow2 = IsZero64({y.lo, t.And(y.hi, U(0xfffff))});
    // m * 2^(ey - 1075) is m times the spacing above y; below a power of two
    // the spacing halves.
    const Bits64 gap_up = Ldexp(m, t.Sub(ey, U(1075)));
    const Bits64 gap_down =
        Ldexp(m, t.Sub(ey, Sel(pow2, U(1076), U(1075))));
    const Id up = LAnd(LNot(LOr(r_neg, r_zero)), FLt(gap_up, two_r));
    const Id down = LAnd(r_neg, FLt(gap_down, two_r));
    return Sel(up, Add64(y, {U(1), U(0)}),
               Sel(down, Sub64(y, {U(1), U(0)}), y));
  }
  // m (53-bit, leading one at bit 52) as a double with biased exponent `e`.
  Bits64 Mantissa(Bits64 m53, Id e) {
    return {m53.lo, t.Or(t.And(m53.hi, U(0xfffff)), t.Shl(e, U(20)))};
  }
  // Top 24 bits of m as an f32 with biased exponent `e`.
  Id Seed32(Bits64 m53, Id e) {
    const Id top = t.Or(t.Shl(t.And(m53.hi, U(0xfffff)), U(3)),
                        t.Shr(m53.lo, U(29)));
    return t.Or(top, t.Shl(e, U(23)));
  }
  // A normal f32 (bits) as a double.
  Bits64 FromF32Normal(Id f) {
    const Id e = t.Add(t.And(t.Shr(f, U(23)), U(0xff)), U(1023 - 127));
    return {t.Shl(f, U(29)),
            t.Or(t.Or(t.And(f, U(kSignBit)), t.Shl(e, U(20))),
                 t.And(t.Shr(f, U(3)), U(0xfffff)))};
  }
  // x = m * 2^(2k), m in [1, 4); returns an rsqrt(m) refined twice.
  Bits64 RsqCore(const Unpacked& u, Bits64& m, Id& k) {
    const Normal nx = Normalize(u);
    const Id e = t.Sub(nx.e, U(1023));  // unbiased exponent of x
    const Id odd = t.IsNonZero(t.And(e, U(1)));
    const Id me = Sel(odd, U(1024), U(1023));
    k = t.Sar(t.Sub(e, Sel(odd, U(1), U(0))), U(1));
    m = Mantissa(nx.m, me);
    const Id seed = t.Ext1(GLSLstd450InverseSqrt,
                           t.m.Bitcast(t.t_f, Seed32(nx.m, Sel(odd, U(128),
                                                                U(127)))));
    Bits64 y = FromF32Normal(t.m.Bitcast(t.t_u, seed));
    y = RsqStep(m, y);
    return RsqStep(m, y);
  }
  // y += y/2 * (1 - m*y*y)
  Bits64 RsqStep(Bits64 m, Bits64 y) {
    const Bits64 my = Wide::Fma(m, y, Const(0x8000000000000000ull));
    const Bits64 e = Wide::Fma(Negate(my), y, Const(0x3ff0000000000000ull));
    const Bits64 h = Wide::Fma(y, Const(0x3fe0000000000000ull),
                               Const(0x8000000000000000ull));
    return Wide::Fma(h, e, y);
  }

  bool native_;
  Id t_d_ = 0, t_v2u_ = 0;
};

// 2/pi to 1201 fractional bits, least significant word first, with two zero
// words below and one above so a 96-bit window anywhere inside reads zeros
// past either end.
constexpr u32 kTwoOverPi[] = {
    0x00000000, 0x00000000, 0x608df8f6, 0xba10ac06, 0xbf623f1a, 0x25d4d7f6,
    0x73ef14a5, 0xe2f67a0e, 0x758fd7cb, 0xd45aea4f, 0x7ecd3cbf, 0x136e9e8c,
    0xfd9e4f96, 0xda3eda6c, 0x2316b414, 0x301fde5e, 0x2fffbc0b, 0x50763ff1,
    0xbf177bf2, 0x73e93908, 0xac7306a6, 0xfc827323, 0xe04d68be, 0x8909d338,
    0x6bea5d76, 0x4e7dd104, 0xd6396253, 0x2439fc3b, 0x5dd413a3, 0xa5c00c92,
    0xdc74849b, 0x8ac36e48, 0xc757bd77, 0x2083fca2, 0x2b327887, 0xbb81b6c5,
    0xafa3ea69, 0x2a53f84e, 0x06dc9c88, 0x000145f3, 0x00000000,
};

}  // namespace

Bits64 Src64(Translator& t,
             u32 field,
             u32 literal,
             bool float_operand,
             bool signed_operand) {
  if (field <= 127) {
    const Id lo = t.Sg(field);
    return {lo, field < 127 ? t.SrcRawHi(field, literal, false) : t.U32(0)};
  }
  if (field >= 256)
    return {t.Vg(field - 256), t.Vg(base::Min(field - 255, 255u))};
  if (field >= 128 && field <= 208) {
    const Id lo = t.SrcRaw(field, literal);
    return {lo, t.Sar(lo, t.U32(31))};
  }
  if (field >= 240 && field <= 248) {
    static constexpr u32 kHi[] = {0x3fe00000, 0xbfe00000, 0x3ff00000,
                                  0xbff00000, 0x40000000, 0xc0000000,
                                  0x40100000, 0xc0100000, 0x3fc45f30};
    return {t.U32(field == 248 ? 0x6dc9c882u : 0u), t.U32(kHi[field - 240])};
  }
  if (field == 255) {
    if (float_operand)
      return {t.U32(0), t.U32(literal)};
    return {t.U32(literal),
            t.U32(signed_operand && (literal & kSignBit) ? ~0u : 0u)};
  }
  return {t.SrcRaw(field, literal), t.U32(0)};
}

Bits64 ApplyF64Mods(Translator& t, Bits64 v, bool neg, bool abs) {
  Id hi = v.hi;
  if (abs)
    hi = t.And(hi, t.U32(0x7fffffff));
  if (neg)
    hi = t.Xor(hi, t.U32(kSignBit));
  return {v.lo, hi};
}

Id F64ClassPredicate(Translator& t, Bits64 x, Id mask) {
  Wide w(t);
  const Wide::Unpacked u = w.Unpack(x);
  const Id neg = t.IsNonZero(u.sign);
  const Id quiet = t.IsNonZero(t.And(x.hi, w.U(kQuietBit64)));
  const Id normal = w.LNot(w.LOr(t.IsZero(u.exp), t.Eq(u.exp, w.U(0x7ff))));
  const Id cls[10] = {
      w.LAnd(u.is_nan, w.LNot(quiet)),   w.LAnd(u.is_nan, quiet),
      w.LAnd(u.is_inf, neg),             w.LAnd(normal, neg),
      w.LAnd(u.is_denorm, neg),          w.LAnd(u.is_zero, neg),
      w.LAnd(u.is_zero, w.LNot(neg)),    w.LAnd(u.is_denorm, w.LNot(neg)),
      w.LAnd(normal, w.LNot(neg)),       w.LAnd(u.is_inf, w.LNot(neg)),
  };
  Id bits = w.U(0);
  for (u32 i = 0; i < 10; i++)
    bits = t.Or(bits, w.Sel(cls[i], w.U(1u << i), w.U(0)));
  return t.IsNonZero(t.And(bits, mask));
}

namespace {

// divWouldBeDenorm: the correctly rounded |n / d| is a nonzero denormal.
// Exact comparisons on the normalized mantissas: with q = (mn/md) 2^(en-ed),
// the rounded quotient is a denormal iff 2^(min-F-1) < q < 2^min - 2^(min-F-1)
// (ties round to the even neighbour, 0 or 2^min).
Id QuotientIsDenorm(Wide& w,
                    Bits64 mn,
                    Id en,
                    Bits64 md,
                    Id ed,
                    u32 frac_bits,
                    i32 min_exp) {
  Translator& t = w.t;
  // k: q * 2^(F + 1 - min) = (mn/md) * 2^k
  const Id k = t.Add(t.Sub(en, ed),
                     w.U(static_cast<u32>(static_cast<i32>(frac_bits) + 1 -
                                          min_exp)));
  const Id k_ok = w.LAnd(w.LNot(w.Slt(k, w.U(0))),
                         w.Slt(k, w.U(frac_bits + 2)));
  const U128 n_scaled = w.Shl128(w.From64(mn), w.Sel(k_ok, k, w.U(0)));
  const U128 d = w.From64(md);
  const U128 d_limit =
      w.Sub128(w.ShlConst(d, frac_bits + 1), d);  // md * (2^(F+1) - 1)
  return w.LAnd(k_ok, w.LAnd(w.Lt128(d, n_scaled), w.Lt128(n_scaled, d_limit)));
}

// The "normalized" view used by the divide helpers, in f64 terms for both
// widths: a finite nonzero value as m * 2^(e - 1075).
Wide::Normal NormalOf(Wide& w, Bits64 x) {
  return w.Normalize(w.Unpack(x));
}

struct DivScale {
  Bits64 value;
  Id flag;
};

// v_div_scale per the ISA pseudocode; `wide` selects binary64.
// The f32 form arrives as exact doubles (`a`, `b`, `c` = S0, S1, S2) with
// the original binary32 exponent fields in `exp1`/`exp2`.
DivScale DivScaleCore(F64& f,
                      Bits64 s0,
                      Bits64 s1,
                      Bits64 s2,
                      Id exp1,
                      Id exp2,
                      bool wide) {
  Translator& t = f.t;
  const u32 frac_bits = wide ? 52 : 23;
  const i32 min_exp = wide ? -1022 : -126;
  const Id up = f.U(wide ? 128 : 64);
  const Id down = f.U(static_cast<u32>(wide ? -128 : -64));
  const Wide::Unpacked u1 = f.Unpack(s1), u2 = f.Unpack(s2);
  const Wide::Normal n1 = NormalOf(f, s1), n2 = NormalOf(f, s2);
  const Id s0_eq_s1 = f.FEq(s0, s1), s0_eq_s2 = f.FEq(s0, s2);
  const Bits64 s0_up = f.Ldexp(s0, up), s0_down = f.Ldexp(s0, down);
  const Id d_denorm =
      wide ? u1.is_denorm
           : f.LAnd(t.IsZero(exp1), f.LNot(u1.is_zero));
  const Id r_denorm =
      wide ? f.LOr(t.Eq(u1.exp, f.U(2046)),
                   f.LAnd(t.Eq(u1.exp, f.U(2045)), f.LNot(f.IsZero64(u1.frac))))
           : t.m.ConstBool(false);
  const Id finite = f.LNot(f.LOr(f.LOr(u1.is_inf, u1.is_nan),
                                 f.LOr(u2.is_inf, u2.is_nan)));
  const Id q_denorm = f.LAnd(
      finite, QuotientIsDenorm(f, n2.m, n2.e, n1.m, n1.e, frac_bits, min_exp));
  const Id gap = t.Sub(exp2, exp1);
  // Evaluated last-branch-first so the first true condition wins.
  Bits64 value = s0;
  Id flag = f.U(0);
  const auto branch = [&](Id cond, Bits64 v, Id fl) {
    value = f.Sel(cond, v, value);
    flag = f.Sel(cond, fl, flag);
  };
  branch(f.LNot(f.Ugt(exp2, f.U(wide ? 53 : 23))), s0_up, f.U(0));
  branch(q_denorm, f.Sel(s0_eq_s2, s0_up, s0), f.U(1));
  branch(r_denorm, s0_down, f.U(0));
  // The pseudocode scales the denominator up here, which overflows it (it is
  // above 2^1022): only scaling it down lifts the quotient out of the
  // denormal range for v_div_fmas to scale back, as in the other VCC cases.
  branch(f.LAnd(r_denorm, q_denorm), f.Sel(s0_eq_s1, s0_down, s0), f.U(1));
  branch(d_denorm, s0_up, f.U(0));
  branch(f.LNot(f.Slt(gap, f.U(wide ? 768 : 96))),
         f.Sel(s0_eq_s1, s0_up, s0), f.U(1));
  branch(f.LOr(f.IsZeroF(s2), f.IsZeroF(s1)), f.DefaultNan(), f.U(0));
  return {value, flag};
}

// v_div_fixup per the ISA pseudocode on doubles; the f32/f16 callers pass
// exact doubles and convert back (every result is exact or a constant).
// The pseudocode's UNDERFLOW result is taken as a signed zero: the exponent
// gap that selects it puts the quotient below half the smallest denormal,
// and AMD's double division is correctly rounded.
Bits64 DivFixupCore(Wide& w,
                    Bits64 s0,
                    Bits64 s1,
                    Bits64 s2,
                    Id exp1,
                    Id exp2,
                    Id exp_max,
                    i32 underflow_gap,
                    Bits64 underflow,
                    Bits64 overflow,
                    Bits64 default_nan,
                    bool has_range_cases) {
  Translator& t = w.t;
  const Wide::Unpacked u1 = w.Unpack(s1), u2 = w.Unpack(s2);
  const Id sign = t.Xor(u1.sign, u2.sign);
  Bits64 r = {s0.lo, t.Or(t.And(s0.hi, w.U(0x7fffffff)), sign)};
  if (has_range_cases) {
    // A quotient that overflows even after v_div_scale reaches here as the
    // NaN of inf - inf in the refinement; the hardware returns the
    // infinity (observed on hardware; the pseudocode omits it).
    r = w.Sel(w.IsNan(s0), w.Inf(sign), r);
    r = w.Sel(t.Eq(exp1, exp_max), Bits64{overflow.lo, t.Or(overflow.hi, sign)},
              r);
    r = w.Sel(w.Slt(t.Sub(exp2, exp1), w.U(static_cast<u32>(underflow_gap))),
              Bits64{underflow.lo, t.Or(underflow.hi, sign)}, r);
  }
  r = w.Sel(w.LOr(u1.is_inf, u2.is_zero), w.SignedZero(sign), r);
  r = w.Sel(w.LOr(u1.is_zero, u2.is_inf), w.Inf(sign), r);
  r = w.Sel(w.LOr(w.LAnd(u1.is_zero, u2.is_zero), w.LAnd(u1.is_inf, u2.is_inf)),
            default_nan, r);
  r = w.Sel(u1.is_nan, w.Quiet(s1), r);
  return w.Sel(u2.is_nan, w.Quiet(s2), r);
}

// Clamp to [0, 1] (NaN and negatives give +0), on double bits.
Bits64 Clamp01(Wide& w, Bits64 x) {
  Translator& t = w.t;
  const Id neg = t.IsNonZero(t.And(x.hi, w.U(kSignBit)));
  const Id above = w.LOr(w.Ugt(x.hi, w.U(0x3ff00000)),
                         w.LAnd(t.Eq(x.hi, w.U(0x3ff00000)),
                                t.IsNonZero(x.lo)));
  Bits64 r = w.Sel(above, w.Make(0x3ff0000000000000ull), x);
  return w.Sel(w.LOr(neg, w.IsNan(x)), w.Make(0), r);
}

Bits64 MinMax(Wide& w, Bits64 a, Bits64 b, bool is_max) {
  Translator& t = w.t;
  const Id a_neg = t.IsNonZero(t.And(a.hi, w.U(kSignBit)));
  const Id both_zero = w.LAnd(w.IsZeroF(a), w.IsZeroF(b));
  const Id pick_a = is_max ? w.FLt(b, a) : w.FLt(a, b);
  // -0 < +0 here: min keeps the negative zero, max the positive one.
  const Id zero_pick_a = is_max ? w.LNot(a_neg) : a_neg;
  const Id take_a = w.LOr(w.LAnd(both_zero, zero_pick_a),
                          w.LAnd(w.LNot(both_zero), pick_a));
  Bits64 r = w.Sel(take_a, a, b);
  r = w.Sel(w.IsNan(b), a, r);
  return w.Sel(w.IsNan(a), b, r);
}

}  // namespace

bool EmitVopF64(Translator& t,
                u32 op,
                u32 vdst,
                const u32 fields[3],
                u32 literal,
                u32 neg,
                u32 abs,
                bool clamp,
                u32 omod,
                u32 sdst) {
  switch (op) {
    case 0x14c:
    case 0x160:
    case 0x164:
    case 0x165:
    case 0x166:
    case 0x167:
    case 0x168:
    case 0x16e:
    case 0x170:
    case 0x174:
    case 0x183:
    case 0x184:
    case 0x18f:
    case 0x190:
    case 0x195:
    case 0x196:
    case 0x197:
    case 0x198:
    case 0x199:
    case 0x19a:
    case 0x1af:
    case 0x1b0:
    case 0x1b1:
    case 0x1b2:
    case 0x1b4:
    case 0x1bc:
    case 0x1bd:
    case 0x1be:
      break;
    default:
      return false;
  }
  F64 f(t);
  const auto src = [&](u32 i) {
    return ApplyF64Mods(t, Src64(t, fields[i], literal, true), neg & (1u << i),
                        abs & (1u << i));
  };
  const auto src32 = [&](u32 i) { return t.SrcRaw(fields[i], literal); };
  const auto src_f32 = [&](u32 i) {
    Id v = src32(i);
    if (abs & (1u << i))
      v = t.And(v, t.U32(0x7fffffff));
    if (neg & (1u << i))
      v = t.Xor(v, t.U32(kSignBit));
    return v;
  };
  const auto set_d = [&](Bits64 v) {
    if (omod)
      v = f.Ldexp(v, t.U32(omod == 1 ? 1u : omod == 2 ? 2u : ~0u));
    if (clamp)
      v = Clamp01(f, v);
    t.SetVg(vdst, v.lo);
    if (vdst + 1 < 256)
      t.SetVg(vdst + 1, v.hi);
  };
  const auto set_u = [&](Id v) { t.SetVg(vdst, v); };
  switch (op) {
    case 0x183:  // v_cvt_i32_f64
      set_u(f.ToI32(src(0)));
      break;
    case 0x184:  // v_cvt_f64_i32
      set_d(f.FromI32(src32(0)));
      break;
    case 0x18f: {  // v_cvt_f32_f64
      Id r = f.ToF32(src(0));
      if (omod || clamp) {
        Id v = t.m.Bitcast(t.t_f, r);
        if (omod)
          v = t.m.ExtInst(t.t_f, GLSLstd450Ldexp,
                          {v, t.m.ConstI32(omod == 1 ? 1 : omod == 2 ? 2 : -1)});
        if (clamp)
          v = t.FClamp01(v);
        r = t.m.Bitcast(t.t_u, v);
      }
      set_u(r);
      break;
    }
    case 0x190:  // v_cvt_f64_f32
      set_d(f.FromF32(src_f32(0)));
      break;
    case 0x195:  // v_cvt_u32_f64
      set_u(f.ToU32(src(0)));
      break;
    case 0x196:  // v_cvt_f64_u32
      set_d(f.FromU32(src32(0)));
      break;
    case 0x197:  // v_trunc_f64
      set_d(f.RoundInt(src(0), 0));
      break;
    case 0x198:  // v_ceil_f64
      set_d(f.RoundInt(src(0), 2));
      break;
    case 0x199:  // v_rndne_f64
      set_d(f.RoundInt(src(0), 3));
      break;
    case 0x19a:  // v_floor_f64
      set_d(f.RoundInt(src(0), 1));
      break;
    case 0x1af:  // v_rcp_f64
    case 0x1b0: {  // v_rcp_clamp_f64
      Bits64 r = f.Rcp(src(0));
      if (op == 0x1b0) {
        const Wide::Unpacked u = f.Unpack(r);
        r = f.Sel(u.is_inf, Bits64{f.U(0xffffffff), t.Or(u.sign, f.U(0x7fefffff))},
                  r);
      }
      set_d(r);
      break;
    }
    case 0x1b1:  // v_rsq_f64
    case 0x1b2: {  // v_rsq_clamp_f64
      Bits64 r = f.Rsq(src(0));
      if (op == 0x1b2) {
        const Wide::Unpacked u = f.Unpack(r);
        r = f.Sel(u.is_inf, Bits64{f.U(0xffffffff), t.Or(u.sign, f.U(0x7fefffff))},
                  r);
      }
      set_d(r);
      break;
    }
    case 0x1b4:  // v_sqrt_f64
      set_d(f.Sqrt(src(0)));
      break;
    case 0x1bc: {  // v_frexp_exp_i32_f64
      const Bits64 x = src(0);
      const Wide::Unpacked u = f.Unpack(x);
      const Wide::Normal n = f.Normalize(u);
      const Id e = t.Sub(n.e, f.U(1022));
      set_u(f.Sel(f.LOr(f.LOr(u.is_nan, u.is_inf), u.is_zero), f.U(0), e));
      break;
    }
    case 0x1bd: {  // v_frexp_mant_f64
      const Bits64 x = src(0);
      const Wide::Unpacked u = f.Unpack(x);
      const Wide::Normal n = f.Normalize(u);
      Bits64 r = {n.m.lo, t.Or(t.Or(u.sign, f.U(0x3fe00000)),
                               t.And(n.m.hi, f.U(0xfffff)))};
      r = f.Sel(u.is_zero, x, r);
      r = f.Sel(u.is_inf, x, r);
      set_d(f.Sel(u.is_nan, f.Quiet(x), r));
      break;
    }
    case 0x1be: {  // v_fract_f64: x - floor(x), below 1.0, NaN for inf/NaN
      const Bits64 x = src(0);
      const Wide::Unpacked u = f.Unpack(x);
      Bits64 r = f.Add(x, f.Negate(f.RoundInt(x, 1)));
      r = MinMax(f, r, f.Make(0x3fefffffffffffffull), false);
      r = f.Sel(u.is_inf, Bits64{f.U(0), t.Or(u.sign, f.U(kDefaultNanHi))}, r);
      set_d(f.Sel(u.is_nan, f.Quiet(x), r));
      break;
    }
    case 0x14c:  // v_fma_f64
      set_d(f.Fma(src(0), src(1), src(2)));
      break;
    case 0x164:  // v_add_f64
      set_d(f.Add(src(0), src(1)));
      break;
    case 0x165:  // v_mul_f64
      set_d(f.Mul(src(0), src(1)));
      break;
    case 0x166:  // v_min_f64
    case 0x167:  // v_max_f64
      set_d(MinMax(f, src(0), src(1), op == 0x167));
      break;
    case 0x168:  // v_ldexp_f64
      set_d(f.Ldexp(src(0), src32(1)));
      break;
    case 0x16e: {  // v_div_scale_f64
      const Bits64 s1 = src(1), s2 = src(2);
      const DivScale r = DivScaleCore(f, src(0), s1, s2, f.Unpack(s1).exp,
                                      f.Unpack(s2).exp, true);
      set_d(r.value);
      t.SetLaneFlag(sdst, r.flag);
      break;
    }
    case 0x170: {  // v_div_fmas_f64
      const Bits64 s2 = src(2);
      const Bits64 r = f.Fma(src(0), src(1), s2);
      const Id scale = f.Sel(f.Ugt(f.Unpack(s2).exp, f.U(1023)), f.U(128),
                             f.U(static_cast<u32>(-128)));
      set_d(f.Sel(t.IsNonZero(t.LaneFlag(106)), f.Ldexp(r, scale), r));
      break;
    }
    case 0x160: {  // v_div_fixup_f64
      const Bits64 s1 = src(1), s2 = src(2);
      set_d(DivFixupCore(f, src(0), s1, s2, f.Unpack(s1).exp, f.Unpack(s2).exp,
                         f.U(2047), -1075, f.Make(0),
                         f.Make(0x7fefffffffffffffull),
                         f.Make(0xfff8000000000000ull), true));
      break;
    }
    case 0x174: {  // v_trig_preop_f64
      const Bits64 x = src(0);
      const Id ex = f.Unpack(x).exp;
      Id shift = t.Mul(t.And(src32(1), f.U(31)), f.U(53));
      shift = t.Add(shift, f.Sel(f.Ugt(ex, f.U(1077)), t.Sub(ex, f.U(1077)),
                                 f.U(0)));
      // 53 bits of 2/pi starting `shift` bits below its 1148th bit.
      constexpr u32 kWords = sizeof(kTwoOverPi) / sizeof(kTwoOverPi[0]);
      const Id arr_t = t.m.TypeArray(t.t_u, kWords);
      base::Vector<Id> words;
      for (u32 w : kTwoOverPi)
        words.push_back(f.U(w));
      const Id table = t.m.Variable(
          t.m.TypePointer(spv::StorageClass::Private, arr_t),
          spv::StorageClass::Private, t.m.ConstComposite(arr_t, words));
      const Id pos = t.Sub(f.U(1148 + 64), shift);  // >= 0 unless all zero
      const Id inside = f.LNot(f.Slt(pos, f.U(0)));
      const Id p = f.Sel(inside, pos, f.U(0));
      const Id wi = t.Shr(p, f.U(5)), bit = t.And(p, f.U(31));
      const auto word = [&](u32 k) {
        return t.m.Load(t.t_u, t.m.AccessChain(t.p_priv_u, table,
                                               {t.Add(wi, f.U(k))}));
      };
      U128 bits = {{word(0), word(1), word(2), f.U(0)}};
      bits = f.Shr128(bits, bit);
      Bits64 m = {bits.w[0], t.And(bits.w[1], f.U(0x1fffff))};
      m = f.Sel(inside, m, f.Make(0));
      Id scale = t.Sub(f.U(static_cast<u32>(-53)), shift);
      scale = t.Add(scale, f.Sel(t.Uge(ex, f.U(1968)), f.U(128), f.U(0)));
      set_d(f.FromU64Scaled(m, scale));
      break;
    }
    default:
      return false;
  }
  return true;
}

DivScaleResult DivScaleF32(Translator& t, Id s0, Id s1, Id s2) {
  F64 f(t);
  const Id exp1 = t.And(t.Shr(s1, t.U32(23)), t.U32(0xff));
  const Id exp2 = t.And(t.Shr(s2, t.U32(23)), t.U32(0xff));
  const Bits64 d0 = f.FromF32(s0), d1 = f.FromF32(s1), d2 = f.FromF32(s2);
  const DivScale r = DivScaleCore(f, d0, d1, d2, exp1, exp2, false);
  // Back to f32: a scaled-down value may round as a denormal, and the
  // default NaN comes out as 0x7fc00000.
  return {f.ToF32(r.value), r.flag};
}

Id DivFixupF32(Translator& t, Id s0, Id s1, Id s2) {
  F64 f(t);
  const Id exp1 = t.And(t.Shr(s1, t.U32(23)), t.U32(0xff));
  const Id exp2 = t.And(t.Shr(s2, t.U32(23)), t.U32(0xff));
  // Doubles carrying f32 payloads: the f32 constants are exact in f64.
  const Bits64 r = DivFixupCore(
      f, f.FromF32(s0), f.FromF32(s1), f.FromF32(s2), exp1, exp2, f.U(255),
      -150, f.Make(0), f.FromF32(f.U(0x7f7fffff)),
      f.Make(0xfff8000000000000ull), true);
  return f.ToF32(r);
}

Id DivFixupF16(Translator& t, Id s0, Id s1, Id s2) {
  // f16 -> f32 -> f64 is exact; every result is an input or a constant.
  F64 f(t);
  const auto widen = [&](Id h) {
    const Id f32 = t.m.CompositeExtract(
        t.t_f, t.m.ExtInst(t.t_v2, GLSLstd450UnpackHalf2x16, {h}), 0);
    return f.FromF32(t.m.Bitcast(t.t_u, f32));
  };
  const auto quiet16 = [&](Id h) { return t.Or(h, t.U32(0x200)); };
  const auto is_nan16 = [&](Id h) {
    return f.Ugt(t.And(h, t.U32(0x7fff)), t.U32(0x7c00));
  };
  const Bits64 d0 = widen(s0), d1 = widen(s1), d2 = widen(s2);
  const Bits64 r = DivFixupCore(f, d0, d1, d2, f.U(0), f.U(0), f.U(0), 0,
                                f.Make(0), f.Make(0),
                                f.Make(0xfff8000000000000ull), false);
  // Back to f16 bits: exact for every non-NaN outcome.
  const Id f32 = f.ToF32(r);
  Id h = t.And(t.m.ExtInst(t.t_u, GLSLstd450PackHalf2x16,
                           {t.m.CompositeConstruct(
                               t.t_v2, {t.m.Bitcast(t.t_f, f32), t.F32(0.f)})}),
               t.U32(0xffff));
  const Wide::Unpacked u1 = f.Unpack(d1), u2 = f.Unpack(d2);
  h = f.Sel(f.LOr(f.LAnd(u1.is_zero, u2.is_zero), f.LAnd(u1.is_inf, u2.is_inf)),
            t.U32(0xfe00), h);
  h = f.Sel(is_nan16(s1), quiet16(t.And(s1, t.U32(0xffff))), h);
  return f.Sel(is_nan16(s2), quiet16(t.And(s2, t.U32(0xffff))), h);
}

Id DivFmasF32(Translator& t, Id s0, Id s1, Id s2, Id vcc_flag) {
  const Id fused = t.m.ExtInst(
      t.t_f, GLSLstd450Fma,
      {t.m.Bitcast(t.t_f, s0), t.m.Bitcast(t.t_f, s1), t.m.Bitcast(t.t_f, s2)});
  // Scaled up when the addend (the quotient) is at least 2, down otherwise.
  const Id big = t.Uge(t.And(t.Shr(s2, t.U32(23)), t.U32(0xff)), t.U32(128));
  const Id scaled = t.m.ExtInst(
      t.t_f, GLSLstd450Ldexp,
      {fused, t.m.Bitcast(t.t_i, t.SelectB(big, t.U32(64),
                                           t.U32(static_cast<u32>(-64))))});
  return t.m.Bitcast(t.t_u,
                     t.SelectF(t.IsNonZero(vcc_flag), scaled, fused));
}

}  // namespace gpu::gcn

#endif
