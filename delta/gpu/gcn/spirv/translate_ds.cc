/*
 * PS4Delta : PS4 emulation and research project
 */

// LDS/GDS instructions (DS) and the read-modify-write machinery the buffer
// and FLAT atomics share with them.
//
// Every RMW is expressed as "new = f(old, a, b)". Where SPIR-V has the exact
// atomic (add, min, and, exchange, ...) that is what is emitted; the rest
// (inc/dec with their wrap rules, mskor, rsub, float compare-swap/min/max,
// wrap, condxchg) run a compare-exchange loop on the word. 64-bit RMW on a
// buffer uses Int64 atomics; on LDS, which has no 64-bit view, a per-address
// spin lock in workgroup memory serialises the two dword accesses. Storage
// that is private to the invocation (graphics-stage LDS) just loads, computes
// and stores.


#include "base/arch.h"

#include "base/containers/vector.h"
#include "gpu/gcn/gcn_audit.h"
#include "gpu/gcn/spirv/translator.h"

namespace gpu::gcn {

namespace {

constexpr u32 kSemAcquire = 0x2, kSemRelease = 0x4, kSemAcqRel = 0x8;
constexpr u32 kSemUniform = 0x40, kSemWorkgroup = 0x100;

// The weaker semantics a load or a failed compare-exchange may carry: no
// release half, and nothing at all for a relaxed access.
u32 AcquireOnly(u32 semantics) {
  if (!(semantics & (kSemAcquire | kSemRelease | kSemAcqRel)))
    return 0;
  return (semantics & ~(kSemRelease | kSemAcqRel)) | kSemAcquire;
}

Id Not1(Translator& t, Id b) {
  return t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {b});
}
Id LOr(Translator& t, Id a, Id b) {
  return t.m.Emit(spv::Op::OpLogicalOr, t.t_bool, {a, b});
}
Id Slt(Translator& t, Id a, Id b) {
  return t.m.Emit(spv::Op::OpSLessThan, t.t_bool,
                  {t.m.Bitcast(t.t_i, a), t.m.Bitcast(t.t_i, b)});
}

AtomicPair Sel64(Translator& t, Id c, AtomicPair a, AtomicPair b) {
  return {t.SelectB(c, a.lo, b.lo), t.SelectB(c, a.hi, b.hi)};
}
Id Eq64(Translator& t, AtomicPair a, AtomicPair b) {
  return t.LAnd(t.Eq(a.lo, b.lo), t.Eq(a.hi, b.hi));
}
Id Ult64(Translator& t, AtomicPair a, AtomicPair b) {
  return LOr(t, t.Ult(a.hi, b.hi), t.LAnd(t.Eq(a.hi, b.hi), t.Ult(a.lo, b.lo)));
}
Id Slt64(Translator& t, AtomicPair a, AtomicPair b) {
  return LOr(t, Slt(t, a.hi, b.hi), t.LAnd(t.Eq(a.hi, b.hi), t.Ult(a.lo, b.lo)));
}
AtomicPair Add64(Translator& t, AtomicPair a, AtomicPair b) {
  const Id lo = t.Add(a.lo, b.lo);
  const Id carry = t.SelectB(t.Ult(lo, a.lo), t.U32(1), t.U32(0));
  return {lo, t.Add(t.Add(a.hi, b.hi), carry)};
}
AtomicPair Sub64(Translator& t, AtomicPair a, AtomicPair b) {
  const Id borrow = t.SelectB(t.Ult(a.lo, b.lo), t.U32(1), t.U32(0));
  return {t.Sub(a.lo, b.lo), t.Sub(t.Sub(a.hi, b.hi), borrow)};
}

// IEEE ordering on raw bits, so denormals compare as themselves whatever the
// host's float controls are. NaN is unordered, +0 == -0.
Id IsNan32(Translator& t, Id v) {
  return t.Ult(t.U32(0x7f800000), t.And(v, t.U32(0x7fffffff)));
}
Id OrderKey32(Translator& t, Id v) {
  return t.SelectB(t.IsNonZero(t.Shr(v, t.U32(31))), t.Not(v),
                   t.Or(v, t.U32(0x80000000u)));
}
Id Ordered32(Translator& t, Id a, Id b) {
  return t.LAnd(Not1(t, IsNan32(t, a)), Not1(t, IsNan32(t, b)));
}
Id BothZero32(Translator& t, Id a, Id b) {
  return t.IsZero(t.And(t.Or(a, b), t.U32(0x7fffffff)));
}
Id FLess32(Translator& t, Id a, Id b) {
  return t.LAnd(t.LAnd(Ordered32(t, a, b), Not1(t, BothZero32(t, a, b))),
                t.Ult(OrderKey32(t, a), OrderKey32(t, b)));
}
Id FEqual32(Translator& t, Id a, Id b) {
  return t.LAnd(Ordered32(t, a, b), LOr(t, t.Eq(a, b), BothZero32(t, a, b)));
}

Id IsNan64(Translator& t, AtomicPair v) {
  const Id mag = t.And(v.hi, t.U32(0x7fffffff));
  return LOr(t, t.Ult(t.U32(0x7ff00000), mag),
             t.LAnd(t.Eq(mag, t.U32(0x7ff00000)), t.IsNonZero(v.lo)));
}
AtomicPair OrderKey64(Translator& t, AtomicPair v) {
  const Id neg = t.IsNonZero(t.Shr(v.hi, t.U32(31)));
  return {t.SelectB(neg, t.Not(v.lo), v.lo),
          t.SelectB(neg, t.Not(v.hi), t.Or(v.hi, t.U32(0x80000000u)))};
}
Id Ordered64(Translator& t, AtomicPair a, AtomicPair b) {
  return t.LAnd(Not1(t, IsNan64(t, a)), Not1(t, IsNan64(t, b)));
}
Id BothZero64(Translator& t, AtomicPair a, AtomicPair b) {
  return t.LAnd(t.IsZero(t.And(t.Or(a.hi, b.hi), t.U32(0x7fffffff))),
                t.IsZero(t.Or(a.lo, b.lo)));
}
Id FLess64(Translator& t, AtomicPair a, AtomicPair b) {
  return t.LAnd(t.LAnd(Ordered64(t, a, b), Not1(t, BothZero64(t, a, b))),
                Ult64(t, OrderKey64(t, a), OrderKey64(t, b)));
}
Id FEqual64(Translator& t, AtomicPair a, AtomicPair b) {
  return t.LAnd(Ordered64(t, a, b), LOr(t, Eq64(t, a, b), BothZero64(t, a, b)));
}

Id NewValue32(Translator& t, AtomicOp op, Id old, Id a, Id b) {
  switch (op) {
    case AtomicOp::kSwap:
      return a;
    case AtomicOp::kCmpSwap:
      return t.SelectB(t.Eq(old, b), a, old);
    case AtomicOp::kAdd:
      return t.Add(old, a);
    case AtomicOp::kSub:
      return t.Sub(old, a);
    case AtomicOp::kRsub:
      return t.Sub(a, old);
    case AtomicOp::kSMin:
      return t.SMin(old, a);
    case AtomicOp::kUMin:
      return t.UMin(old, a);
    case AtomicOp::kSMax:
      return t.SMax(old, a);
    case AtomicOp::kUMax:
      return t.UMax(old, a);
    case AtomicOp::kAnd:
      return t.And(old, a);
    case AtomicOp::kOr:
      return t.Or(old, a);
    case AtomicOp::kXor:
      return t.Xor(old, a);
    case AtomicOp::kInc:
      return t.SelectB(t.Uge(old, a), t.U32(0), t.Add(old, t.U32(1)));
    case AtomicOp::kDec:
      return t.SelectB(LOr(t, t.IsZero(old), t.Ult(a, old)), a,
                       t.Sub(old, t.U32(1)));
    case AtomicOp::kFCmpSwap:
      return t.SelectB(FEqual32(t, old, b), a, old);
    case AtomicOp::kFMin:
      return t.SelectB(FLess32(t, a, old), a, old);
    case AtomicOp::kFMax:
      return t.SelectB(FLess32(t, old, a), a, old);
    case AtomicOp::kMskor:
      return t.Or(t.And(old, t.Not(a)), b);
    case AtomicOp::kWrap:
      return t.SelectB(t.Uge(old, a), t.Sub(old, a), t.Add(old, b));
    case AtomicOp::kCondXchg:
      return t.SelectB(t.IsNonZero(t.Shr(a, t.U32(31))),
                       t.And(a, t.U32(0x7fffffff)), old);
  }
  return old;
}

AtomicPair NewValue64(Translator& t,
                      AtomicOp op,
                      AtomicPair old,
                      AtomicPair a,
                      AtomicPair b) {
  const AtomicPair zero{t.U32(0), t.U32(0)}, one{t.U32(1), t.U32(0)};
  switch (op) {
    case AtomicOp::kSwap:
      return a;
    case AtomicOp::kCmpSwap:
      return Sel64(t, Eq64(t, old, b), a, old);
    case AtomicOp::kAdd:
      return Add64(t, old, a);
    case AtomicOp::kSub:
      return Sub64(t, old, a);
    case AtomicOp::kRsub:
      return Sub64(t, a, old);
    case AtomicOp::kSMin:
      return Sel64(t, Slt64(t, a, old), a, old);
    case AtomicOp::kUMin:
      return Sel64(t, Ult64(t, a, old), a, old);
    case AtomicOp::kSMax:
      return Sel64(t, Slt64(t, old, a), a, old);
    case AtomicOp::kUMax:
      return Sel64(t, Ult64(t, old, a), a, old);
    case AtomicOp::kAnd:
      return {t.And(old.lo, a.lo), t.And(old.hi, a.hi)};
    case AtomicOp::kOr:
      return {t.Or(old.lo, a.lo), t.Or(old.hi, a.hi)};
    case AtomicOp::kXor:
      return {t.Xor(old.lo, a.lo), t.Xor(old.hi, a.hi)};
    case AtomicOp::kInc:
      return Sel64(t, Not1(t, Ult64(t, old, a)), zero, Add64(t, old, one));
    case AtomicOp::kDec:
      return Sel64(t, LOr(t, Eq64(t, old, zero), Ult64(t, a, old)), a,
                   Sub64(t, old, one));
    case AtomicOp::kFCmpSwap:
      return Sel64(t, FEqual64(t, old, b), a, old);
    case AtomicOp::kFMin:
      return Sel64(t, FLess64(t, a, old), a, old);
    case AtomicOp::kFMax:
      return Sel64(t, FLess64(t, old, a), a, old);
    case AtomicOp::kMskor:
      return {t.Or(t.And(old.lo, t.Not(a.lo)), b.lo),
              t.Or(t.And(old.hi, t.Not(a.hi)), b.hi)};
    case AtomicOp::kWrap:
      return Sel64(t, Not1(t, Ult64(t, old, a)), Sub64(t, old, a),
                   Add64(t, old, b));
    case AtomicOp::kCondXchg:
      return {NewValue32(t, op, old.lo, a.lo, 0),
              NewValue32(t, op, old.hi, a.hi, 0)};
  }
  return old;
}

spv::Op NativeOp(AtomicOp op) {
  switch (op) {
    case AtomicOp::kSwap:
      return spv::Op::OpAtomicExchange;
    case AtomicOp::kAdd:
      return spv::Op::OpAtomicIAdd;
    case AtomicOp::kSub:
      return spv::Op::OpAtomicISub;
    case AtomicOp::kSMin:
      return spv::Op::OpAtomicSMin;
    case AtomicOp::kUMin:
      return spv::Op::OpAtomicUMin;
    case AtomicOp::kSMax:
      return spv::Op::OpAtomicSMax;
    case AtomicOp::kUMax:
      return spv::Op::OpAtomicUMax;
    case AtomicOp::kAnd:
      return spv::Op::OpAtomicAnd;
    case AtomicOp::kOr:
      return spv::Op::OpAtomicOr;
    case AtomicOp::kXor:
      return spv::Op::OpAtomicXor;
    default:
      return spv::Op::OpNop;
  }
}

Id Wide(Translator& t, AtomicPair v) {
  const Id u64 = t.m.TypeInt(64, false);
  const auto widen = [&](Id x) {
    return t.m.Emit(spv::Op::OpUConvert, u64, {x});
  };
  return t.m.Emit(
      spv::Op::OpBitwiseOr, u64,
      {widen(v.lo), t.m.Emit(spv::Op::OpShiftLeftLogical, u64,
                             {widen(v.hi), t.U32(32)})});
}
AtomicPair Split(Translator& t, Id v) {
  const Id u64 = t.m.TypeInt(64, false);
  return {t.m.Emit(spv::Op::OpUConvert, t.t_u, {v}),
          t.m.Emit(spv::Op::OpUConvert, t.t_u,
                   {t.m.Emit(spv::Op::OpShiftRightLogical, u64,
                             {v, t.U32(32)})})};
}

// One compare-exchange retry loop: `value(expected)` is the word to install.
template <typename Value>
Id CompareExchangeLoop(Translator& t,
                       Id type,
                       Id ptr,
                       Id scope,
                       u32 semantics,
                       const Value& value) {
  const Id rounds = t.BeginRetry();
  const Id entry = t.m.CurrentBlock();
  const Id initial = t.m.Emit(spv::Op::OpAtomicLoad, type,
                              {ptr, scope, t.U32(AcquireOnly(semantics))});
  const Id header = t.m.NewBlock(), retry = t.m.NewBlock(),
           done = t.m.NewBlock();
  const Id returned = t.m.Alloc();
  t.m.Branch(header);
  t.m.OpenBlock(header);
  const Id expected =
      t.m.Emit(spv::Op::OpPhi, type, {initial, entry, returned, retry});
  const Id desired = value(expected);
  t.m.EmitVoid(spv::Op::OpAtomicCompareExchange,
               {type, returned, ptr, scope, t.U32(semantics),
                t.U32(AcquireOnly(semantics)), desired, expected});
  const Id success = t.m.Emit(spv::Op::OpIEqual, t.t_bool, {returned, expected});
  const Id stop = t.RetryStop(rounds, success);
  t.m.LoopMerge(done, retry);
  t.m.BranchConditional(stop, done, retry);
  t.m.OpenBlock(retry);
  t.m.Branch(header);
  t.m.OpenBlock(done);
  return returned;
}

}  // namespace

// Whether a float compare-swap that returned `old` stored.
Id FloatCasMatched32(Translator& t, Id old, Id cmp) {
  return FEqual32(t, old, cmp);
}
Id FloatCasMatched64(Translator& t, AtomicPair old, AtomicPair cmp) {
  return FEqual64(t, old, cmp);
}

u32 AtomicMemorySemantics(spv::StorageClass storage) {
  return storage == spv::StorageClass::Workgroup ? kSemWorkgroup : kSemUniform;
}

bool DecodeVmemAtomic(u32 op, AtomicOp* kind, bool* wide) {
  // MUBUF and FLAT share the numbering: 0x30-0x40, then +0x20 for _x2.
  *wide = op >= 0x50 && op <= 0x60;
  switch (*wide ? op - 0x20 : op) {
    case 0x30:
      *kind = AtomicOp::kSwap;
      return true;
    case 0x31:
      *kind = AtomicOp::kCmpSwap;
      return true;
    case 0x32:
      *kind = AtomicOp::kAdd;
      return true;
    case 0x33:
      *kind = AtomicOp::kSub;
      return true;
    case 0x35:
      *kind = AtomicOp::kSMin;
      return true;
    case 0x36:
      *kind = AtomicOp::kUMin;
      return true;
    case 0x37:
      *kind = AtomicOp::kSMax;
      return true;
    case 0x38:
      *kind = AtomicOp::kUMax;
      return true;
    case 0x39:
      *kind = AtomicOp::kAnd;
      return true;
    case 0x3a:
      *kind = AtomicOp::kOr;
      return true;
    case 0x3b:
      *kind = AtomicOp::kXor;
      return true;
    case 0x3c:
      *kind = AtomicOp::kInc;
      return true;
    case 0x3d:
      *kind = AtomicOp::kDec;
      return true;
    case 0x3e:
      *kind = AtomicOp::kFCmpSwap;
      return true;
    case 0x3f:
      *kind = AtomicOp::kFMin;
      return true;
    case 0x40:
      *kind = AtomicOp::kFMax;
      return true;
    default:
      return false;
  }
}

Id EmitAtomic32(Translator& t,
                Id ptr,
                spv::StorageClass storage,
                spv::Scope scope,
                AtomicOp op,
                Id a,
                Id b,
                u32 semantics) {
  if (storage == spv::StorageClass::Private ||
      storage == spv::StorageClass::Function) {
    const Id old = t.m.Load(t.t_u, ptr);
    t.m.Store(ptr, NewValue32(t, op, old, a, b));
    return old;
  }
  if (semantics)
    semantics |= AtomicMemorySemantics(storage);
  const Id scope_id = t.U32(static_cast<u32>(scope));
  if (op == AtomicOp::kCmpSwap)
    return t.m.Emit(spv::Op::OpAtomicCompareExchange, t.t_u,
                    {ptr, scope_id, t.U32(semantics),
                     t.U32(AcquireOnly(semantics)), a, b});
  const spv::Op native = NativeOp(op);
  if (native != spv::Op::OpNop)
    return t.m.Emit(native, t.t_u, {ptr, scope_id, t.U32(semantics), a});
  return CompareExchangeLoop(t, t.t_u, ptr, scope_id, semantics, [&](Id old) {
    return NewValue32(t, op, old, a, b);
  });
}

AtomicPair EmitAtomic64(Translator& t,
                        Id ptr64,
                        spv::StorageClass storage,
                        spv::Scope scope,
                        AtomicOp op,
                        AtomicPair a,
                        AtomicPair b) {
  t.m.Capability(spv::Capability::Int64);
  t.m.Capability(spv::Capability::Int64Atomics);
  const Id u64 = t.m.TypeInt(64, false);
  const u32 semantics = 0;
  (void)storage;
  const Id scope_id = t.U32(static_cast<u32>(scope));
  if (op == AtomicOp::kCmpSwap)
    return Split(t, t.m.Emit(spv::Op::OpAtomicCompareExchange, u64,
                             {ptr64, scope_id, t.U32(semantics),
                              t.U32(semantics), Wide(t, a), Wide(t, b)}));
  const spv::Op native = NativeOp(op);
  if (native != spv::Op::OpNop)
    return Split(t, t.m.Emit(native, u64,
                             {ptr64, scope_id, t.U32(semantics), Wide(t, a)}));
  return Split(t, CompareExchangeLoop(t, u64, ptr64, scope_id, semantics,
                                      [&](Id old) {
                                        return Wide(t, NewValue64(t, op,
                                                                  Split(t, old),
                                                                  a, b));
                                      }));
}

AtomicPair EmitLockedRmw64(Translator& t,
                           Id lo_ptr,
                           Id hi_ptr,
                           Id lock_ptr,
                           spv::StorageClass storage,
                           spv::Scope scope,
                           AtomicOp op,
                           AtomicPair a,
                           AtomicPair b) {
  if (!lock_ptr) {
    const AtomicPair old{t.m.Load(t.t_u, lo_ptr), t.m.Load(t.t_u, hi_ptr)};
    const AtomicPair value = NewValue64(t, op, old, a, b);
    t.m.Store(lo_ptr, value.lo);
    t.m.Store(hi_ptr, value.hi);
    return old;
  }
  // The whole acquire / update / release runs inside one iteration, so lanes
  // of one SIMD group that lose the lock simply go round again once the
  // winner has left: no lane waits on another that cannot run.
  const u32 memory = AtomicMemorySemantics(storage);
  const Id scope_id = t.U32(static_cast<u32>(scope));
  const Id relaxed = t.U32(0);
  const Id rounds = t.BeginRetry();
  const Id header = t.m.NewBlock(), body = t.m.NewBlock(),
           critical = t.m.NewBlock(), joined = t.m.NewBlock(),
           retry = t.m.NewBlock(), done = t.m.NewBlock();
  t.m.Branch(header);
  t.m.OpenBlock(header);
  t.m.LoopMerge(done, retry);
  t.m.Branch(body);
  t.m.OpenBlock(body);
  const Id previous = t.m.Emit(
      spv::Op::OpAtomicCompareExchange, t.t_u,
      {lock_ptr, scope_id, t.U32(memory | kSemAcquire), relaxed, t.U32(1),
       t.U32(0)});
  const Id won = t.IsZero(previous);
  t.m.SelectionMerge(joined);
  t.m.BranchConditional(won, critical, joined);
  t.m.OpenBlock(critical);
  const AtomicPair old{
      t.m.Emit(spv::Op::OpAtomicLoad, t.t_u, {lo_ptr, scope_id, relaxed}),
      t.m.Emit(spv::Op::OpAtomicLoad, t.t_u, {hi_ptr, scope_id, relaxed})};
  const AtomicPair value = NewValue64(t, op, old, a, b);
  t.m.EmitVoid(spv::Op::OpAtomicStore, {lo_ptr, scope_id, relaxed, value.lo});
  t.m.EmitVoid(spv::Op::OpAtomicStore, {hi_ptr, scope_id, relaxed, value.hi});
  // The release is an exchange whose result decides the exit: a driver may
  // delay a plain store past the loop, until the lanes it locks out have
  // given up spinning, which they never do.
  const Id released = t.m.Emit(
      spv::Op::OpAtomicExchange, t.t_u,
      {lock_ptr, scope_id, t.U32(memory | kSemRelease), t.U32(0)});
  const Id critical_end = t.m.CurrentBlock();
  t.m.Branch(joined);
  t.m.OpenBlock(joined);
  const AtomicPair result{
      t.m.Emit(spv::Op::OpPhi, t.t_u, {old.lo, critical_end, t.U32(0), body}),
      t.m.Emit(spv::Op::OpPhi, t.t_u, {old.hi, critical_end, t.U32(0), body})};
  const Id left = t.m.Emit(spv::Op::OpPhi, t.t_u,
                           {released, critical_end, t.U32(0), body});
  t.m.BranchConditional(t.RetryStop(rounds, t.IsNonZero(left)), done, retry);
  t.m.OpenBlock(retry);
  t.m.Branch(header);
  t.m.OpenBlock(done);
  return result;
}

Id GdsLock(Translator& t, StageContext& sc, Id qword) {
  if (!sc.gds_var) {
    WarnUnsupported("atomic64.no-lock", 0);
    sc.cs_unsupported = true;
    return 0;
  }
  return t.m.AccessChain(
      t.m.TypePointer(spv::StorageClass::StorageBuffer, t.t_u), sc.gds_var,
      {t.U32(0), t.Add(t.U32(kGdsLockBase),
                       t.And(qword, t.U32(kGdsLockDwords - 1)))});
}

namespace {
// The lock word of a 64-bit guest RMW: the GDS lock in compute; a graphics
// stage has no GDS, so its address map's first record carries the device
// address of lock words the renderer keeps (kGdsLockDwords of them).
Id GuestLock(Translator& t, StageContext& sc, Id qword) {
  if (sc.gds_var || !sc.cs_guest_table || sc.is_cs)
    return GdsLock(t, sc, qword);
  const Id u64 = t.m.TypeInt(64, false);
  const Id locks = t.m.Load(
      u64, t.m.AccessChain(t.m.TypePointer(spv::StorageClass::StorageBuffer, u64),
                           sc.cs_guest_table, {t.U32(0), t.U32(3)}));
  const Id offset = t.Shl(t.And(qword, t.U32(kGdsLockDwords - 1)), t.U32(2));
  return t.m.Emit(
      spv::Op::OpConvertUToPtr,
      t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, t.t_u),
      {t.m.Emit(spv::Op::OpIAdd, u64,
                {locks, t.m.Emit(spv::Op::OpUConvert, u64, {offset})})});
}
}  // namespace

AtomicPair EmitGuestAtomic(Translator& t,
                           StageContext& sc,
                           Id address,
                           AtomicOp op,
                           bool wide,
                           AtomicPair a,
                           AtomicPair b) {
  const Id u64 = t.m.TypeInt(64, false);
  const Id physical = CsGuestAddress(t, sc, address, t.U32(wide ? 8 : 4), true);
  const Id mapped = t.m.Emit(spv::Op::OpINotEqual, t.t_bool,
                             {physical, t.m.ConstNull(u64)});
  const Id from = t.m.CurrentBlock(), access = t.m.NewBlock(),
           done = t.m.NewBlock();
  t.m.SelectionMerge(done);
  t.m.BranchConditional(mapped, access, done);
  t.m.OpenBlock(access);
  AtomicPair old;
  const spv::StorageClass storage = spv::StorageClass::PhysicalStorageBuffer;
  if (!wide) {
    const Id ptr = t.m.Emit(spv::Op::OpConvertUToPtr,
                            t.m.TypePointer(storage, t.t_u), {physical});
    old.lo = EmitAtomic32(t, ptr, storage, spv::Scope::Device, op, a.lo, b.lo);
    old.hi = t.U32(0);
  } else if (!HostInt64Atomics()) {
    const Id p_u = t.m.TypePointer(storage, t.t_u);
    const Id lo = t.m.Emit(spv::Op::OpConvertUToPtr, p_u, {physical});
    const Id hi = t.m.Emit(
        spv::Op::OpConvertUToPtr, p_u,
        {t.m.Emit(spv::Op::OpIAdd, u64,
                  {physical, t.m.Emit(spv::Op::OpUConvert, u64, {t.U32(4)})})});
    const Id qword = t.m.Emit(
        spv::Op::OpUConvert, t.t_u,
        {t.m.Emit(spv::Op::OpShiftRightLogical, u64, {address, t.U32(3)})});
    old = EmitLockedRmw64(t, lo, hi, GuestLock(t, sc, qword),
                          spv::StorageClass::StorageBuffer, spv::Scope::Device,
                          op, a, b);
  } else {
    const Id ptr =
        t.m.Emit(spv::Op::OpConvertUToPtr, t.m.TypePointer(storage, u64),
                 {physical});
    old = EmitAtomic64(t, ptr, storage, spv::Scope::Device, op, a, b);
  }
  const Id end = t.m.CurrentBlock();
  t.m.Branch(done);
  t.m.OpenBlock(done);
  return {t.m.Emit(spv::Op::OpPhi, t.t_u, {old.lo, end, t.U32(0), from}),
          t.m.Emit(spv::Op::OpPhi, t.t_u, {old.hi, end, t.U32(0), from})};
}

bool FlatTranslatable(u32 op) {
  AtomicOp kind;
  bool wide;
  return (op >= 0x08 && op <= 0x0f) || op == 0x18 || op == 0x1a ||
         (op >= 0x1c && op <= 0x1f) || DecodeVmemAtomic(op, &kind, &wide);
}

bool FlatWrites(u32 op) {
  return op >= 0x18 && FlatTranslatable(op);
}

// FLAT on Sea Islands: a 64-bit address in v[addr:addr+1]; the flat aperture
// holds no LDS/scratch window in what PS4 code addresses, so every access is
// to global memory, resolved through the guest address map. A graphics
// stage has a map of its own (the draw's staged guest windows), used in
// place of the direct-mode map its other loads may go through.
void EmitFlat(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 op = (w >> 18) & 0x7F;
  const Id translate = sc.is_cs ? sc.cs_guest_translate : sc.gfx_guest_translate;
  if (!translate || !FlatTranslatable(op)) {
    WarnUnsupported("flat", op, w, w1);
    sc.cs_unsupported = true;
    return;
  }
  struct GfxMap {
    StageContext& sc;
    const Id table = sc.cs_guest_table, translate = sc.cs_guest_translate;
    const bool direct = sc.direct;
    explicit GfxMap(StageContext& s) : sc(s) {
      if (sc.is_cs)
        return;
      sc.cs_guest_table = sc.gfx_guest_table;
      sc.cs_guest_translate = sc.gfx_guest_translate;
      sc.direct = false;
    }
    ~GfxMap() {
      sc.cs_guest_table = table;
      sc.cs_guest_translate = translate;
      sc.direct = direct;
    }
  } gfx_map(sc);
  const u32 addr = w1 & 0xFF, data = (w1 >> 8) & 0xFF, vdst = (w1 >> 24) & 0xFF;
  AtomicOp kind;
  bool wide;
  if (!DecodeVmemAtomic(op, &kind, &wide)) {
    // Loads and stores share the global encoding's opcodes; with no scalar
    // base (saddr off) and no immediate the address is the VGPR pair.
    Inst global = inst;
    global.raw[0] = w & ~0xFFFu;
    global.raw[1] = (w1 & ~(0x7Fu << 16)) | (125u << 16);
    EmitGuestGlobal(t, global, sc);
    return;
  }
  const bool glc = (w >> 16) & 1;
  const bool cmp = kind == AtomicOp::kCmpSwap || kind == AtomicOp::kFCmpSwap;
  const AtomicPair a{t.Vg(data), wide ? t.Vg(data + 1) : 0};
  AtomicPair b = a;
  if (cmp)
    b = wide ? AtomicPair{t.Vg(data + 2), t.Vg(data + 3)}
             : AtomicPair{t.Vg(data + 1), 0};
  const Id address = Wide(t, {t.Vg(addr), t.Vg(addr + 1)});
  const Id from = t.m.CurrentBlock(), run = t.m.NewBlock(),
           done = t.m.NewBlock();
  // A pixel quad's helper lanes leave memory alone.
  const Id active =
      t.LAnd(t.LaneActive(t.Exec()),
             t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {IsHelper(t, sc)}));
  t.m.SelectionMerge(done);
  t.m.BranchConditional(active, run, done);
  t.m.OpenBlock(run);
  const AtomicPair old = EmitGuestAtomic(t, sc, address, kind, wide, a, b);
  const Id end = t.m.CurrentBlock();
  t.m.Branch(done);
  t.m.OpenBlock(done);
  // Inactive lanes keep their VGPRs: SetVg is EXEC-predicated in compute.
  const Id lo = t.m.Emit(spv::Op::OpPhi, t.t_u, {old.lo, end, t.U32(0), from});
  const Id hi = t.m.Emit(spv::Op::OpPhi, t.t_u, {old.hi, end, t.U32(0), from});
  if (glc) {
    t.SetVg(vdst, lo);
    if (wide)
      t.SetVg(vdst + 1, hi);
  }
}

namespace {

// Where a DS instruction's address lands: the LDS (workgroup, per-wave buffer
// or per-invocation private array) or the GDS buffer.
struct DsSpace {
  Translator& t;
  StageContext& sc;
  bool gds = false;
  spv::StorageClass storage = spv::StorageClass::Workgroup;
  spv::Scope scope = spv::Scope::Workgroup;

  DsSpace(Translator& tr, StageContext& s, bool global)
      : t(tr), sc(s), gds(global) {
    if (gds) {
      storage = spv::StorageClass::StorageBuffer;
      scope = spv::Scope::Device;
    } else {
      storage = sc.lds_storage;
      scope = storage == spv::StorageClass::StorageBuffer
                  ? spv::Scope::Device
                  : spv::Scope::Workgroup;
    }
  }

  bool Atomic() const { return storage != spv::StorageClass::Private; }

  Id Index(Id byte_addr) {
    if (gds) {
      // M0[31:16] is the GDS base of the wave; M0[15:0] its size.
      const Id address = t.Add(t.Shr(t.Sg(124), t.U32(16)), byte_addr);
      return t.UMin(t.Shr(address, t.U32(2)), t.U32(kGdsDwords - 1));
    }
    // A private copy per invocation is sized a power of two and folds
    // addresses into it.
    if (storage == spv::StorageClass::Private &&
        !(sc.lds_dwords & (sc.lds_dwords - 1)))
      return t.And(t.Shr(byte_addr, t.U32(2)), t.U32(sc.lds_dwords - 1));
    return t.UMin(t.Shr(byte_addr, t.U32(2)), t.U32(sc.lds_dwords - 1));
  }

  Id Ptr(Id byte_addr, bool store = false) {
    const Id idx = Index(byte_addr);
    if (gds)
      return t.m.AccessChain(
          t.m.TypePointer(spv::StorageClass::StorageBuffer, t.t_u), sc.gds_var,
          {t.U32(0), idx});
    const Id p_lds = t.m.TypePointer(sc.lds_storage, t.t_u);
    if (sc.lds_wave_base) {
      Id abs = t.Add(sc.lds_wave_base, idx);
      if (store && t.wave_masks)
        abs = t.SelectB(t.LaneActive(t.Exec()), abs, t.U32(kLdsTrashDword));
      return t.m.AccessChain(p_lds, t.lds_buf_var, {t.U32(0), abs});
    }
    return t.m.AccessChain(p_lds, sc.lds_var, {idx});
  }

  // The lock serialising 64-bit RMW of the qword holding `byte_addr`, or 0
  // where the storage needs none (private) or has none (a per-wave LDS
  // buffer, whose memory nothing zeroes).
  Id Lock(Id byte_addr) {
    if (gds) {
      const Id slot = t.And(t.Shr(Index(byte_addr), t.U32(1)),
                            t.U32(kGdsLockDwords - 1));
      return t.m.AccessChain(
          t.m.TypePointer(spv::StorageClass::StorageBuffer, t.t_u), sc.gds_var,
          {t.U32(0), t.Add(t.U32(kGdsLockBase), slot)});
    }
    if (!sc.lds_lock_var || sc.lds_wave_base)
      return 0;
    const Id slot =
        t.And(t.Shr(Index(byte_addr), t.U32(1)), t.U32(kLdsLockCount - 1));
    return t.m.AccessChain(t.m.TypePointer(spv::StorageClass::Workgroup, t.t_u),
                           sc.lds_lock_var, {slot});
  }

  Id Load(Id byte_addr) { return t.m.Load(t.t_u, Ptr(byte_addr)); }
  void Store(Id byte_addr, Id value) { t.m.Store(Ptr(byte_addr, true), value); }

  Id Rmw32(Id byte_addr, AtomicOp op, Id a, Id b) {
    return EmitAtomic32(t, Ptr(byte_addr, true), storage, scope, op, a, b,
                        gds ? 0 : kSemAcqRel);
  }

  AtomicPair Rmw64(Id byte_addr, AtomicOp op, AtomicPair a, AtomicPair b) {
    const Id lo = Ptr(byte_addr, true);
    const Id hi = Ptr(t.Add(byte_addr, t.U32(4)), true);
    if (!Atomic())
      return EmitLockedRmw64(t, lo, hi, 0, storage, scope, op, a, b);
    const Id lock = Lock(byte_addr);
    if (!lock) {
      // No lock word to serialise with: each half atomically, which is exact
      // for the bitwise ops and exchange-free arithmetic only when lanes do
      // not race on the same qword.
      NoteApproximated("ds.64-unlocked", static_cast<u32>(op));
      return EmitLockedRmw64(t, lo, hi, 0, storage, scope, op, a, b);
    }
    return EmitLockedRmw64(t, lo, hi, lock, storage, scope, op, a, b);
  }
};

// The DS RMW opcodes: the 32-bit set at 0x00-0x13 (+0x20 with return) and its
// 64-bit twin at +0x40.
bool DsRmwKind(u32 op, AtomicOp* kind) {
  switch (op & 0x1f) {
    case 0x00:
      *kind = AtomicOp::kAdd;
      return true;
    case 0x01:
      *kind = AtomicOp::kSub;
      return true;
    case 0x02:
      *kind = AtomicOp::kRsub;
      return true;
    case 0x03:
      *kind = AtomicOp::kInc;
      return true;
    case 0x04:
      *kind = AtomicOp::kDec;
      return true;
    case 0x05:
      *kind = AtomicOp::kSMin;
      return true;
    case 0x06:
      *kind = AtomicOp::kSMax;
      return true;
    case 0x07:
      *kind = AtomicOp::kUMin;
      return true;
    case 0x08:
      *kind = AtomicOp::kUMax;
      return true;
    case 0x09:
      *kind = AtomicOp::kAnd;
      return true;
    case 0x0a:
      *kind = AtomicOp::kOr;
      return true;
    case 0x0b:
      *kind = AtomicOp::kXor;
      return true;
    case 0x0c:
      *kind = AtomicOp::kMskor;
      return true;
    case 0x0d:
      *kind = AtomicOp::kSwap;
      return (op & 0x20) != 0;  // ds_write_b32/b64 are plain stores
    case 0x10:
      *kind = AtomicOp::kCmpSwap;
      return true;
    case 0x11:
      *kind = AtomicOp::kFCmpSwap;
      return true;
    case 0x12:
      *kind = AtomicOp::kFMin;
      return true;
    case 0x13:
      *kind = AtomicOp::kFMax;
      return true;
    case 0x14:
      *kind = AtomicOp::kWrap;
      return op == 0x34;
    default:
      return false;
  }
}

// The src2 forms (0x80-0x93, 64-bit at 0xc0-0xd3): DS[A] = DS[A] op DS[B].
bool DsSrc2Kind(u32 op, AtomicOp* kind) {
  if (op < 0x80)
    return false;
  const u32 low = op & 0x3f;
  // write_src2: DS[A] = DS[B]. The Sea Islands document puts it at 0x0c,
  // LLVM's gfx7 tables at 0x0d; the other slot is free, so both decode.
  if (low == 0x0c || low == 0x0d) {
    *kind = AtomicOp::kSwap;
    return true;
  }
  return (low <= 0x0b || low == 0x12 || low == 0x13) && DsRmwKind(low, kind);
}

// One counter update for the wave: append/consume move the counter by the
// number of active lanes and hand every lane the value before the move.
void EmitWaveCounter(Translator& t,
                     Id ptr,
                     spv::StorageClass storage,
                     spv::Scope scope,
                     bool consume,
                     u32 vdst) {
  const Id scope_id = t.U32(static_cast<u32>(scope));
  const Id semantics = t.U32(0);
  (void)storage;
  const spv::Op update =
      consume ? spv::Op::OpAtomicISub : spv::Op::OpAtomicIAdd;
  if (t.CanExchange() && (t.wave_masks || t.lane_masks || t.full_wave_masks)) {
    t.WavePublish(t.SelectB(t.LaneActive(t.Exec()), t.U32(1), t.U32(0)));
    t.Barrier();
    const Id leader = t.m.NewBlock(), merge = t.m.NewBlock();
    const Id is_leader = t.Eq(t.WaveLane(), t.U32(0));
    t.m.SelectionMerge(merge);
    t.m.BranchConditional(is_leader, leader, merge);
    t.m.OpenBlock(leader);
    Id count = t.U32(0);
    for (u32 lane = 0; lane < base::Min(t.xchg_lanes, t.wave_size); ++lane) {
      const Id at = t.Add(t.wave_base, t.U32(lane));
      const Id safe_at = t.UMin(at, t.U32(t.xchg_lanes - 1));
      const Id active = t.m.Load(t.t_u, t.XchgAt(safe_at));
      count = t.Add(
          count, t.SelectB(t.Ult(at, t.U32(t.xchg_lanes)), active, t.U32(0)));
    }
    const Id old = t.m.Emit(update, t.t_u, {ptr, scope_id, semantics, count});
    t.WavePublish(old, 1);
    t.m.Branch(merge);
    t.m.OpenBlock(merge);
    t.Barrier();
    const Id result = t.WaveFetch(t.U32(0), 1);
    t.Barrier();
    t.SetVg(vdst, result);
    return;
  }
  // One lane is its own wave: each moves the counter by its own EXEC bit, so
  // every lane still owns a distinct slot.
  const Id step = t.SelectB(t.LaneActive(t.Exec()), t.U32(1), t.U32(0));
  t.SetVg(vdst, t.m.Emit(update, t.t_u, {ptr, scope_id, semantics, step}));
}

// The wave-level ops run once per wave, on its first lane.
Id WaveLeader(Translator& t) {
  return t.lane_id ? t.Eq(t.And(t.WaveLane(), t.U32(kGcnWave - 1)), t.U32(0))
                   : t.True();
}

template <typename Body>
void IfLeader(Translator& t, const Body& body) {
  // The condition first: OpSelectionMerge must directly precede its branch.
  const Id leader = WaveLeader(t);
  const Id run = t.m.NewBlock(), merge = t.m.NewBlock();
  t.m.SelectionMerge(merge);
  t.m.BranchConditional(leader, run, merge);
  t.m.OpenBlock(run);
  body();
  t.m.Branch(merge);
  t.m.OpenBlock(merge);
}

// Global wave sync (GWS). Resources live past the guest-visible GDS bytes;
// the id is offset0[5:0] + M0[21:16].
void EmitGws(Translator& t, StageContext& sc, u32 op, u32 offset, u32 data) {
  const Id device = t.U32(static_cast<u32>(spv::Scope::Device));
  const Id sem = t.U32(kSemUniform | kSemAcqRel);
  const Id load_sem = t.U32(kSemUniform | kSemAcquire);
  const Id store_sem = t.U32(kSemUniform | kSemRelease);
  if (op == 0x1d) {
    // gws_barrier: every wave of the dispatch would wait for the count set by
    // gws_init. Waiting across workgroups can deadlock when they are not all
    // resident, so this orders device memory and synchronises the workgroup
    // only.
    t.m.EmitVoid(spv::Op::OpMemoryBarrier, {device, sem});
    t.Barrier();
    return;
  }
  if (!sc.gds_var) {
    sc.cs_unsupported = true;
    WarnUnsupported("ds.gws-without-gds", op);
    return;
  }
  const Id id = t.And(t.Add(t.U32(offset & 0x3f),
                            t.And(t.Shr(t.Sg(124), t.U32(16)), t.U32(0x3f))),
                      t.U32(0x3f));
  const Id ptr = t.m.AccessChain(
      t.m.TypePointer(spv::StorageClass::StorageBuffer, t.t_u), sc.gds_var,
      {t.U32(0), t.Add(t.U32(kGwsBase), id)});
  const Id value = t.Vg(data);
  IfLeader(t, [&] {
    switch (op) {
      case 0x18:  // sema_release_all: every waiter passes
        t.m.EmitVoid(spv::Op::OpAtomicStore,
                     {ptr, device, store_sem, t.U32(0x40000000u)});
        break;
      case 0x19:  // init
        t.m.EmitVoid(spv::Op::OpAtomicStore, {ptr, device, store_sem, value});
        break;
      case 0x1a:  // sema_v
        t.m.Emit(spv::Op::OpAtomicIAdd, t.t_u, {ptr, device, sem, t.U32(1)});
        break;
      case 0x1b:  // sema_br: bulk release of data0 waiters
        t.m.Emit(spv::Op::OpAtomicIAdd, t.t_u, {ptr, device, sem, value});
        break;
      case 0x1c: {
        // sema_p: wait for a positive count and take one. The wait is bounded
        // so a V from a workgroup that cannot become resident does not hang
        // the device; past the bound the wave proceeds.
        const Id tries = t.m.Variable(t.p_priv_u, spv::StorageClass::Private,
                                      t.m.ConstNull(t.t_u));
        t.m.Store(tries, t.U32(0));
        const Id header = t.m.NewBlock(), body = t.m.NewBlock(),
                 retry = t.m.NewBlock(), done = t.m.NewBlock();
        t.m.Branch(header);
        t.m.OpenBlock(header);
        t.m.LoopMerge(done, retry);
        t.m.Branch(body);
        t.m.OpenBlock(body);
        const Id count =
            t.m.Emit(spv::Op::OpAtomicLoad, t.t_u, {ptr, device, load_sem});
        const Id positive = Slt(t, t.U32(0), count);
        const Id taken = t.LAnd(
            positive,
            t.Eq(t.m.Emit(spv::Op::OpAtomicCompareExchange, t.t_u,
                          {ptr, device, sem, load_sem,
                           t.Sub(count, t.U32(1)), count}),
                 count));
        const Id spent = t.Add(t.m.Load(t.t_u, tries), t.U32(1));
        t.m.Store(tries, spent);
        t.m.BranchConditional(LOr(t, taken, t.Uge(spent, t.U32(1u << 20))),
                              done, retry);
        t.m.OpenBlock(retry);
        t.m.Branch(header);
        t.m.OpenBlock(done);
        break;
      }
    }
  });
}

}  // namespace

void EmitGdsCounter(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const u32 op = (w >> 18) & 0xFF;
  if (!sc.gds_var)
    return;
  DsSpace gds(t, sc, true);
  EmitWaveCounter(t, gds.Ptr(t.U32(w & 0xFFFF)), gds.storage, gds.scope,
                  op == 0x3d, (w1 >> 24) & 0xFF);
}

void PrepareDsLocks(Translator& t,
                    StageContext& sc,
                    const Program& program,
                    const u8* reachable) {
  if (sc.lds_storage != spv::StorageClass::Workgroup || !sc.lds_var)
    return;
  bool needed = false;
  for (size_t i = 0; i < program.size() && !needed; i++) {
    const Inst& inst = program[i];
    if (inst.enc != Enc::kDs || (reachable && !reachable[i]) ||
        ((inst.raw[0] >> 17) & 1))
      continue;
    AtomicOp kind;
    const u32 op = inst.opcode;
    needed = ((op & 0xc0) == 0x40 && DsRmwKind(op, &kind)) ||
             ((op & 0xc0) == 0xc0 && DsSrc2Kind(op, &kind)) || op == 0x6e ||
             op == 0x6f;
  }
  if (!needed)
    return;
  const Id locks = t.m.TypeArrayUndecorated(t.t_u, kLdsLockCount);
  sc.lds_lock_var =
      t.m.Variable(t.m.TypePointer(spv::StorageClass::Workgroup, locks),
                   spv::StorageClass::Workgroup);
  t.m.Name(sc.lds_lock_var, "lds_locks");
  // Workgroup memory starts undefined: the first invocation clears the locks
  // before anything can take one.
  const Id first = t.IsZero(t.Or(t.Vg(0), t.Or(t.Vg(1), t.Vg(2))));
  const Id clear = t.m.NewBlock(), cleared = t.m.NewBlock();
  t.m.SelectionMerge(cleared);
  t.m.BranchConditional(first, clear, cleared);
  t.m.OpenBlock(clear);
  const Id p = t.m.TypePointer(spv::StorageClass::Workgroup, t.t_u);
  for (u32 i = 0; i < kLdsLockCount; i++)
    t.m.Store(t.m.AccessChain(p, sc.lds_lock_var, {t.U32(i)}), t.U32(0));
  t.m.Branch(cleared);
  t.m.OpenBlock(cleared);
  t.m.EmitVoid(spv::Op::OpControlBarrier,
               {t.U32(static_cast<u32>(spv::Scope::Workgroup)),
                t.U32(static_cast<u32>(spv::Scope::Workgroup)),
                t.U32(kSemAcqRel | kSemWorkgroup)});
}

u32 DsReturnDwords(u32 op) {
  if (op == 0x2e || op == 0x2f || op == 0x37 || op == 0x38 || op == 0x76 ||
      op == 0x7e)
    return 2;
  if ((op >= 0x20 && op <= 0x36) || (op >= 0x39 && op <= 0x3f) ||
      op == 0xb1 || op == 0xb2 || op == 0xb3)
    return 1;
  if (op == 0x6e || op == 0x6f || op == 0x77 || op == 0x78 || op == 0xfd ||
      op == 0xff)
    return 4;
  if (op >= 0x60 && op <= 0x73)
    return 2;
  return op == 0xfe ? 3 : 0;
}

bool DsReadsLds(u32 op) {
  AtomicOp kind;
  return (op >= 0x20 && op <= 0x34) || (op >= 0x36 && op <= 0x3e) ||
         (op >= 0x60 && op <= 0x73) || (op >= 0x76 && op <= 0x78) ||
         op == 0x7e || op == 0xb1 || op >= 0xfd || DsSrc2Kind(op, &kind);
}

bool DsWritesLds(u32 op) {
  AtomicOp kind;
  return op <= 0x13 || op == 0x1e || op == 0x1f || (op >= 0x20 && op <= 0x34) ||
         op == 0x3d || op == 0x3e || (op >= 0x40 && op <= 0x53) ||
         (op >= 0x60 && op <= 0x73) || op == 0x7e || op == 0xb0 ||
         op == 0xde || op == 0xdf || op == 0xfd || DsSrc2Kind(op, &kind);
}

bool DsNeedsLds(const Inst& inst) {
  const u32 op = inst.opcode;
  if ((inst.raw[0] >> 17) & 1)
    return false;
  return op != 0x14 && op != 0x35 && op != 0x3f && op != 0xb3 &&
         !(op >= 0x18 && op <= 0x1d);
}

bool DsUsesGds(const Inst& inst) {
  const u32 op = inst.opcode;
  return ((inst.raw[0] >> 17) & 1) || op == 0x3f || (op >= 0x18 && op <= 0x1c);
}

bool DsIsWaveLevel(u32 op) {
  return op == 0x3d || op == 0x3e || op == 0x3f || (op >= 0x18 && op <= 0x1d);
}

void EmitDs(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1], op = inst.opcode;
  const bool gds = (w >> 17) & 1;
  const u32 offset0 = w & 0xFF, offset1 = (w >> 8) & 0xFF;
  const u32 offset16 = w & 0xFFFF;
  const u32 addr_reg = w1 & 0xFF, data0 = (w1 >> 8) & 0xFF;
  const u32 data1 = (w1 >> 16) & 0xFF, vdst = (w1 >> 24) & 0xFF;

  if (op == 0x14) {  // ds_nop
    AuditInstTag("nop");
    return;
  }
  if (op >= 0x18 && op <= 0x1d) {
    // GWS: the data operand rides in the ADDR field.
    EmitGws(t, sc, op, offset0, addr_reg);
    return;
  }
  if (op == 0x3f) {
    // ds_ordered_count: the wave adds (or, with offset1 bit 4, swaps in) the
    // first lane's ADDR value to the GDS counter offset0[7:2] and every lane
    // gets the prior value. Waves are not ordered against each other here;
    // the updates stay atomic.
    if (!sc.gds_var) {
      sc.cs_unsupported = true;
      WarnUnsupported("ds.ordered-without-gds", op, w, w1);
      return;
    }
    DsSpace space(t, sc, true);
    const Id ptr = space.Ptr(t.U32(offset0 & 0xFC), true);
    const Id value = t.Vg(addr_reg);
    const Id scope = t.U32(static_cast<u32>(spv::Scope::Device));
    const Id sem = t.U32(kSemUniform | kSemAcqRel);
    t.SetVg(vdst, t.m.Emit((offset1 >> 4) & 1 ? spv::Op::OpAtomicExchange
                                               : spv::Op::OpAtomicIAdd,
                           t.t_u, {ptr, scope, sem, value}));
    return;
  }
  if (gds && !sc.gds_var) {
    WarnUnsupported("ds.gds", op, w, w1);
    sc.cs_unsupported = true;
    return;
  }
  if (!gds && op != 0x35 && op != 0xb3 &&
      ((!sc.lds_var && !sc.lds_wave_base) || !sc.lds_dwords)) {
    sc.cs_unsupported = true;
    return;
  }
  DsSpace space(t, sc, gds);
  const Id addr = t.Vg(addr_reg);
  if (DsMark() && sc.lds_wave_base) {
    const Id p = t.m.TypePointer(spv::StorageClass::StorageBuffer, t.t_u);
    const u32 slot = kLdsTraceBase + (inst.pc & 0x1FF) * 2;
    t.m.Store(t.m.AccessChain(p, t.lds_buf_var, {t.U32(0), t.U32(slot)}),
              t.U32(0xD5000000u | (inst.pc & 0xFFFF)));
    t.m.Store(t.m.AccessChain(p, t.lds_buf_var, {t.U32(0), t.U32(slot + 1)}),
              t.Sg(106));
  }
  const auto single_addr = [&] { return t.Add(addr, t.U32(offset16)); };
  const auto pair_addr = [&](u32 which, u32 elem_bytes, bool st64) {
    const u32 off =
        (which == 0 ? offset0 : offset1) * elem_bytes * (st64 ? 64u : 1u);
    return t.Add(addr, t.U32(off));
  };
  const auto pair_of = [&](u32 reg) { return AtomicPair{t.Vg(reg), t.Vg(reg + 1)}; };
  const auto set_pair = [&](u32 reg, AtomicPair v) {
    t.SetVg(reg, v.lo);
    t.SetVg(reg + 1, v.hi);
  };

  AtomicOp kind;
  if (op < 0x80 && DsRmwKind(op, &kind)) {
    const bool wide = (op & 0x40) != 0, rtn = (op & 0x20) != 0;
    // Compare-store takes the comparand in data0 and the new value in data1;
    // mskor the mask in data0 and the bits in data1; wrap data0 and data1.
    const bool cmp =
        kind == AtomicOp::kCmpSwap || kind == AtomicOp::kFCmpSwap;
    const u32 a_reg = cmp ? data1 : data0, b_reg = cmp ? data0 : data1;
    if (!wide) {
      const Id old = space.Rmw32(single_addr(), kind, t.Vg(a_reg), t.Vg(b_reg));
      if (rtn)
        t.SetVg(vdst, old);
    } else {
      const AtomicPair old =
          space.Rmw64(single_addr(), kind, pair_of(a_reg), pair_of(b_reg));
      if (rtn)
        set_pair(vdst, old);
    }
    return;
  }
  if (op >= 0x80 && DsSrc2Kind(op, &kind)) {
    // B = A + stride * (offset1[7] ? {A[31], A[31:17]} : {offset1[6],
    // offset1[6:0], offset0}), both sign-extended 16-bit dword counts.
    const bool wide = (op & 0x40) != 0;
    Id a = addr;
    Id delta;
    if (offset16 & 0x8000) {
      delta = t.Sar(addr, t.U32(16));
      delta = t.Or(t.And(t.Shr(addr, t.U32(17)), t.U32(0x7FFF)),
                   t.And(delta, t.U32(0xFFFF8000u)));
      a = t.And(addr, t.U32(0xFFFF));
    } else {
      const u32 low = offset16 & 0x7FFF;
      delta = t.U32((low & 0x4000) ? low | 0xFFFF8000u : low);
    }
    const Id b = t.Add(a, t.Shl(delta, t.U32(wide ? 3 : 2)));
    if (!wide) {
      const Id source = space.Load(b);
      space.Rmw32(a, kind, source, source);
    } else {
      const AtomicPair source{space.Load(b), space.Load(t.Add(b, t.U32(4)))};
      space.Rmw64(a, kind, source, source);
    }
    return;
  }

  switch (op) {
    case 0x2e:
    case 0x2f:
    case 0x6e:
    case 0x6f: {
      // wrxchg2(st64)_rtn: two independent exchanges.
      const bool wide = op >= 0x6e, st64 = op & 1;
      const u32 bytes = wide ? 8 : 4;
      const u32 src[2] = {data0, data1};
      for (u32 i = 0; i < 2; i++) {
        const Id a = pair_addr(i, bytes, st64);
        if (!wide)
          t.SetVg(vdst + i,
                  space.Rmw32(a, AtomicOp::kSwap, t.Vg(src[i]), t.U32(0)));
        else
          set_pair(vdst + i * 2, space.Rmw64(a, AtomicOp::kSwap,
                                             pair_of(src[i]), pair_of(src[i])));
      }
      return;
    }
    case 0x7e:
    case 0xfd: {
      // condxchg32_rtn_b64/b128: per dword, write data[30:0] where data[31]
      // is set; every dword returns its prior value.
      const u32 n = op == 0x7e ? 2 : 4;
      base::Vector<Id> values;
      for (u32 i = 0; i < n; i++)
        values.push_back(t.Vg(data0 + i));
      const Id a = single_addr();
      base::Vector<Id> old;
      for (u32 i = 0; i < n; i++)
        old.push_back(space.Rmw32(t.Add(a, t.U32(i * 4)), AtomicOp::kCondXchg,
                                  values[i], t.U32(0)));
      for (u32 i = 0; i < n; i++)
        t.SetVg(vdst + i, old[i]);
      return;
    }
    case 0x3d:
    case 0x3e: {
      if (gds) {
        EmitGdsCounter(t, inst, sc);
        return;
      }
      // LDS append/consume: the counter sits at M0[15:0] + offset.
      const Id at = t.Add(t.And(t.Sg(124), t.U32(0xFFFF)), t.U32(offset16));
      EmitWaveCounter(t, space.Ptr(at, true), space.storage, space.scope,
                      op == 0x3d, vdst);
      return;
    }
    case 0x1e:
    case 0x1f:
    case 0xa0:
    case 0xa1: {
      // write_b8/b16 (and the RDNA d16_hi forms, which store data0's high
      // half): insert into the dword without disturbing its neighbours'
      // bytes, which other lanes may be writing.
      const u32 bits = op == 0x1e || op == 0xa0 ? 8 : 16;
      const Id a = single_addr();
      const Id shift = t.Shl(t.And(a, t.U32(bits == 8 ? 3 : 2)), t.U32(3));
      const Id mask = t.Shl(t.U32((1u << bits) - 1), shift);
      const Id data =
          op >= 0xa0 ? t.Shr(t.Vg(data0), t.U32(16)) : t.Vg(data0);
      const Id ins = t.And(t.Shl(data, shift), mask);
      const Id ptr = space.Ptr(a, true);
      if (!space.Atomic()) {
        t.m.Store(ptr, t.Or(t.And(t.m.Load(t.t_u, ptr), t.Not(mask)), ins));
        return;
      }
      EmitAtomic32(t, ptr, space.storage, space.scope, AtomicOp::kMskor, mask,
                   ins, kSemAcqRel);
      return;
    }
    case 0x39:
    case 0x3a:
    case 0x3b:
    case 0x3c:
    case 0xa2:
    case 0xa3:
    case 0xa4:
    case 0xa5:
    case 0xa6:
    case 0xa7: {
      // read_i8/u8/i16/u16, and the RDNA d16 forms (u8, i8, u16, each with a
      // _hi variant), which fill one half of vdst and keep the other.
      const bool d16 = op >= 0xa2;
      const u32 bits = op <= 0x3a || (op >= 0xa2 && op <= 0xa5) ? 8 : 16;
      const bool sign = op == 0x39 || op == 0x3b || op == 0xa4 || op == 0xa5;
      const Id a = single_addr();
      const Id shift = t.Shl(t.And(a, t.U32(bits == 8 ? 3 : 2)), t.U32(3));
      const Id word = space.Load(a);
      Id value = sign ? t.m.Bitcast(t.t_u, t.m.Emit(spv::Op::OpBitFieldSExtract,
                                                    t.t_i,
                                                    {t.m.Bitcast(t.t_i, word),
                                                     shift, t.U32(bits)}))
                      : t.m.Emit(spv::Op::OpBitFieldUExtract, t.t_u,
                                 {word, shift, t.U32(bits)});
      if (d16) {
        const bool high = op & 1;
        value = t.And(value, t.U32(0xffff));
        const Id keep = t.And(t.Vg(vdst), t.U32(high ? 0xffffu : 0xffff0000u));
        value = t.Or(keep, high ? t.Shl(value, t.U32(16)) : value);
      }
      t.SetVg(vdst, value);
      return;
    }
    case 53: {
      if (!sc.subgroup_local_id) {
        if (sc.is_cs)
          sc.cs_unsupported = true;
        break;
      }
      const Id lane = t.CanExchange() ? t.WaveLane()
                                      : t.m.Load(t.t_u, sc.subgroup_local_id);
      Id source_lane;
      if (offset16 & 0x8000) {
        const Id quad_lane = t.And(lane, t.U32(3));
        const Id selector =
            t.And(t.Shr(t.U32(offset16), t.Mul(quad_lane, t.U32(2))), t.U32(3));
        source_lane = t.Or(t.And(lane, t.U32(~3u)), selector);
      } else {
        const u32 and_mask = offset16 & 0x1f;
        const u32 or_mask = (offset16 >> 5) & 0x1f;
        const u32 xor_mask = (offset16 >> 10) & 0x1f;
        Id low = t.And(lane, t.U32(and_mask));
        low = t.Or(low, t.U32(or_mask));
        low = t.Xor(low, t.U32(xor_mask));
        source_lane = t.Or(t.And(lane, t.U32(~31u)), low);
      }
      const Id scope = t.U32(static_cast<u32>(spv::Scope::Subgroup));
      const Id own_exec = t.SelectB(t.LaneActive(t.Exec()), t.U32(1), t.U32(0));
      Id value, source_exec;
      if (t.CanExchange()) {
        t.WavePublish(t.Vg(addr_reg), 0);
        t.WavePublish(own_exec, 1);
        t.Barrier();
        value = t.WaveFetch(source_lane, 0);
        source_exec = t.WaveFetch(source_lane, 1);
        t.Barrier();
      } else {
        value = t.m.Emit(spv::Op::OpGroupNonUniformShuffle, t.t_u,
                         {scope, t.Vg(addr_reg), source_lane});
        source_exec = t.m.Emit(spv::Op::OpGroupNonUniformShuffle, t.t_u,
                               {scope, own_exec, source_lane});
      }
      t.SetVg(vdst, t.SelectB(t.IsNonZero(source_exec), value, t.U32(0)));
      break;
    }
    case 179: {
      if (!sc.subgroup_local_id) {
        if (sc.is_cs)
          sc.cs_unsupported = true;
        break;
      }
      const Id source_lane =
          t.And(t.Shr(t.Add(addr, t.U32(offset16)), t.U32(2)), t.U32(63));
      const Id own_exec = t.SelectB(t.LaneActive(t.Exec()), t.U32(1), t.U32(0));
      Id value, source_exec;
      if (t.CanExchange()) {
        t.WavePublish(t.Vg(data0), 0);
        t.WavePublish(own_exec, 1);
        t.Barrier();
        value = t.WaveFetch(source_lane, 0);
        source_exec = t.WaveFetch(source_lane, 1);
        t.Barrier();
      } else {
        value = t.SubgroupShuffle(t.Vg(data0), source_lane);
        source_exec = t.SubgroupShuffle(own_exec, source_lane);
      }
      t.SetVg(vdst, t.SelectB(t.IsNonZero(source_exec), value, t.U32(0)));
      break;
    }
    case 13:
      space.Store(single_addr(), t.Vg(data0));
      break;
    case 14:
    case 15: {
      const bool st64 = op == 15;
      space.Store(pair_addr(0, 4, st64), t.Vg(data0));
      space.Store(pair_addr(1, 4, st64), t.Vg(data1));
      break;
    }
    case 54:
      t.SetVg(vdst, space.Load(single_addr()));
      break;
    case 55:
    case 56: {
      const bool st64 = op == 56;
      const Id first = space.Load(pair_addr(0, 4, st64));
      const Id second = space.Load(pair_addr(1, 4, st64));
      t.SetVg(vdst, first);
      t.SetVg(vdst + 1, second);
      break;
    }
    case 77: {
      const Id a = single_addr();
      space.Store(a, t.Vg(data0));
      space.Store(t.Add(a, t.U32(4)), t.Vg(data0 + 1));
      break;
    }
    case 222:
    case 223: {
      const u32 n = op == 222 ? 3u : 4u;
      const Id a = single_addr();
      for (u32 i = 0; i < n; i++)
        space.Store(t.Add(a, t.U32(i * 4)), t.Vg(data0 + i));
      break;
    }
    case 254:
    case 255: {
      const u32 n = op == 254 ? 3u : 4u;
      const Id a = single_addr();
      base::Vector<Id> values;
      for (u32 i = 0; i < n; i++)
        values.push_back(space.Load(t.Add(a, t.U32(i * 4))));
      for (u32 i = 0; i < n; i++)
        t.SetVg(vdst + i, values[i]);
      break;
    }
    case 118: {
      const Id a = single_addr();
      const Id lo = space.Load(a), hi = space.Load(t.Add(a, t.U32(4)));
      t.SetVg(vdst, lo);
      t.SetVg(vdst + 1, hi);
      break;
    }
    case 78:
    case 79: {
      const u32 src[2] = {data0, data1};
      for (u32 i = 0; i < 2; i++) {
        const Id a = t.And(pair_addr(i, 8, op == 79), t.U32(~7u));
        space.Store(a, t.Vg(src[i]));
        space.Store(t.Add(a, t.U32(4)), t.Vg(src[i] + 1));
      }
      break;
    }
    case 119:
    case 120: {
      base::Vector<Id> values;
      for (u32 i = 0; i < 2; i++) {
        const Id a = t.And(pair_addr(i, 8, op == 120), t.U32(~7u));
        values.push_back(space.Load(a));
        values.push_back(space.Load(t.Add(a, t.U32(4))));
      }
      for (u32 i = 0; i < 4; i++)
        t.SetVg(vdst + i, values[i]);
      break;
    }
    case 176:
    case 177: {
      // In a private copy the invocation is the only lane, at slot 0.
      const Id lane = space.Atomic() ? t.Mul(t.WaveLane(), t.U32(4)) : t.U32(0);
      const Id a = t.Add(t.And(t.Sg(124), t.U32(0xffff)),
                         t.Add(t.U32(offset16), lane));
      if (op == 176)
        space.Store(a, t.Vg(data0));
      else
        t.SetVg(vdst, space.Load(a));
      break;
    }
    default:
      WarnUnsupported("ds", op, w, w1);
      sc.cs_unsupported = true;
      break;
  }
}

}  // namespace gpu::gcn

