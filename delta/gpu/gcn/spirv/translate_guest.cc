/* PS4Delta: checked guest-address reads and writes for runtime compute. */
#include "base/algorithm.h"
#include "base/containers/vector.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/spirv/translator.h"
#include "gpu/guest_memory.h"
#include "options/options.h"

namespace gpu::gcn {

DELTA_OPTION(bool,
             kGuestDirectFallback,
             "DELTA_GPU_GUEST_DIRECT_FALLBACK",
             true,
             "Guest-pointer reads no window holds fall back to the direct page "
             "table instead of reading zero");
u32 ReadableDwords(u64 address, u32 max_dwords) {
  constexpr u64 kPage = 4096;
  const u64 want = static_cast<u64>(max_dwords) * 4;
  u64 bytes = 0;
  while (bytes < want) {
    const u64 at = address + bytes;
    const u64 to_page_end = kPage - (at & (kPage - 1));
    const u64 chunk = want - bytes < to_page_end ? want - bytes : to_page_end;
    if (!IsReadableRangeCached(at, chunk))
      break;
    bytes += chunk;
  }
  return static_cast<u32>(bytes / 4);
}

namespace {
Id Wide(Translator& t, Id value) {
  return t.m.Emit(spv::Op::OpUConvert, t.m.TypeInt(64, false), {value});
}
Id Pair(Translator& t, Id lo, Id hi) {
  const Id wide = t.m.TypeInt(64, false);
  return t.m.Emit(spv::Op::OpBitwiseOr, wide,
                  {Wide(t, lo), t.m.Emit(spv::Op::OpShiftLeftLogical, wide,
                                         {Wide(t, hi), t.U32(32)})});
}
}  // namespace

void DeclareGuestMemory(Translator& t,
                        StageContext& sc,
                        u32 binding,
                        u32 set) {
  t.m.PhysicalStorageBuffers();
  const Id wide = t.m.TypeInt(64, false);
  const Id block = t.EnsureRawBlockType(64);
  sc.cs_guest_table =
      t.m.Variable(t.m.TypePointer(spv::StorageClass::StorageBuffer, block),
                   spv::StorageClass::StorageBuffer);
  t.m.Decorate(sc.cs_guest_table, spv::Decoration::DescriptorSet, {set});
  t.m.Decorate(sc.cs_guest_table, spv::Decoration::Binding, {binding});
  t.m.Decorate(sc.cs_guest_table, spv::Decoration::NonWritable);
  t.m.Name(sc.cs_guest_table, "guest_address_map");
  const Id p_wide = t.m.TypePointer(spv::StorageClass::Private, wide);
  for (Id* cache : {&sc.cs_guest_lo, &sc.cs_guest_hi, &sc.cs_guest_delta})
    *cache = t.m.Variable(p_wide, spv::StorageClass::Private,
                          t.m.ConstNull(wide));
  // A read no window holds (a pointer only the GPU resolved) goes through
  // the direct page table, straight to guest memory.
  Id direct_translate = 0;
  if (kGuestDirectFallback && g_direct_table) {
    DeclareDirectMemory(t, sc);
    direct_translate = sc.cs_guest_translate;
  }
  base::Vector<Id> args;
  sc.cs_guest_translate = t.m.BeginFunction(
      wide, t.m.TypeFunction(wide, {wide, t.t_u, t.t_u}), {wide, t.t_u, t.t_u},
      &args, spv::FunctionControlMask::DontInline);
  t.m.Name(sc.cs_guest_translate, "translate_guest_address");
  sc.cs_guest_cached = sc.cs_guest_translate;
  const Id function_ptr = t.m.TypePointer(spv::StorageClass::Function, t.t_u);
  const Id lo = t.m.Emit(spv::Op::OpVariable, function_ptr,
                         {static_cast<u32>(spv::StorageClass::Function)});
  const Id hi = t.m.Emit(spv::Op::OpVariable, function_ptr,
                         {static_cast<u32>(spv::StorageClass::Function)});
  const Id zero = t.U32(0), zero64 = Wide(t, zero);
  const Id count =
      t.Shr(t.m.Emit(spv::Op::OpArrayLength, t.t_u, {sc.cs_guest_table, 0}),
            t.U32(2));
  // Compute reserves record zero for the current device addresses.
  t.m.Store(lo, sc.is_cs ? t.U32(1) : zero);
  t.m.Store(hi, count);
  const Id ptr = t.m.TypePointer(spv::StorageClass::StorageBuffer, wide);
  const auto field = [&](Id record, u32 member) {
    return t.m.Load(
        wide,
        t.m.AccessChain(ptr, sc.cs_guest_table,
                        {zero, t.Add(t.Mul(record, t.U32(4)), t.U32(member))}));
  };
  const Id header = t.m.NewBlock(), body = t.m.NewBlock();
  const Id next = t.m.NewBlock(), done = t.m.NewBlock();
  t.m.Branch(header);
  t.m.OpenBlock(header);
  const Id left = t.m.Load(t.t_u, lo), right = t.m.Load(t.t_u, hi);
  const Id more = t.Ult(left, right);
  t.m.LoopMerge(done, next);
  t.m.BranchConditional(more, body, done);
  t.m.OpenBlock(body);
  const Id mid = t.Add(left, t.Shr(t.Sub(right, left), t.U32(1)));
  const Id before =
      t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool, {field(mid, 0), args[0]});
  t.m.Store(lo, t.SelectB(before, t.Add(mid, t.U32(1)), left));
  t.m.Store(hi, t.SelectB(before, right, mid));
  t.m.Branch(next);
  t.m.OpenBlock(next);
  t.m.Branch(header);
  t.m.OpenBlock(done);
  const Id upper = t.m.Load(t.t_u, lo);
  const Id record = t.SelectB(t.IsNonZero(upper), t.Sub(upper, t.U32(1)), zero);
  const Id base = field(record, 0), end = field(record, 1),
           host = field(record, 2);
  Id valid = t.LAnd(t.IsNonZero(upper), t.IsNonZero(args[1]));
  valid = t.LAnd(
      valid, t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool, {base, args[0]}));
  valid = t.LAnd(valid,
                 t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool, {args[0], end}));
  valid = t.LAnd(valid,
                 t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool,
                          {Wide(t, args[1]),
                           t.m.Emit(spv::Op::OpISub, wide, {end, args[0]})}));
  const Id low_address = t.m.Emit(spv::Op::OpUConvert, t.t_u, {args[0]});
  valid = t.LAnd(valid, t.IsZero(t.And(low_address, t.U32(3))));
  const Id dirty = field(record, 3);
  const Id writing = t.IsNonZero(args[2]);
  const Id can_write =
      t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {dirty, zero64});
  valid = t.LAnd(valid, t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                                 {t.IsZero(args[2]), can_write}));
  {
    const Id wide_size = Wide(t, args[1]);
    Id inside = t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool, {base, args[0]});
    inside = t.LAnd(
        inside, t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool, {args[0], end}));
    inside = t.LAnd(
        inside,
        t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool,
                 {wide_size, t.m.Emit(spv::Op::OpISub, wide, {end, args[0]})}));
    const Id misses = field(zero, 2);
    const Id report = t.LAnd(
        t.LAnd(t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {inside}),
               t.IsNonZero(args[1])),
        t.LAnd(t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {args[0], zero64}),
               t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {misses, zero64})));
    const Id record_miss = t.m.NewBlock(), store_miss = t.m.NewBlock(),
             stored = t.m.NewBlock(), reported = t.m.NewBlock();
    t.m.SelectionMerge(reported);
    t.m.BranchConditional(report, record_miss, reported);
    t.m.OpenBlock(record_miss);
    const Id u32_ptr =
        t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, t.t_u);
    const auto at = [&](Id byte) {
      return t.m.Emit(
          spv::Op::OpConvertUToPtr, u32_ptr,
          {t.m.Emit(spv::Op::OpIAdd, wide, {misses, Wide(t, byte)})});
    };
    const Id device = t.U32(static_cast<u32>(spv::Scope::Device));
    const Id slot = t.m.Emit(spv::Op::OpAtomicIAdd, t.t_u,
                             {at(zero), device, zero, t.U32(1)});
    const Id has_slot = t.Ult(slot, t.U32(63));
    t.m.SelectionMerge(stored);
    t.m.BranchConditional(has_slot, store_miss, stored);
    t.m.OpenBlock(store_miss);
    const Id offset = t.Add(t.U32(8), t.Mul(slot, t.U32(8)));
    t.m.Emit(spv::Op::OpAtomicExchange, t.t_u,
             {at(offset), device, zero,
              t.m.Emit(spv::Op::OpUConvert, t.t_u, {args[0]})});
    t.m.Emit(spv::Op::OpAtomicExchange, t.t_u,
             {at(t.Add(offset, t.U32(4))), device, zero,
              t.m.Emit(spv::Op::OpUConvert, t.t_u,
                       {t.m.Emit(spv::Op::OpShiftRightLogical, wide,
                                 {args[0], t.U32(32)})})});
    t.m.Branch(stored);
    t.m.OpenBlock(stored);
    t.m.Branch(reported);
    t.m.OpenBlock(reported);
  }
  const Id mark = t.m.NewBlock(), marked = t.m.NewBlock();
  const Id mark_valid = t.LAnd(valid, writing);
  t.m.SelectionMerge(marked);
  t.m.BranchConditional(mark_valid, mark, marked);
  t.m.OpenBlock(mark);
  const Id flag =
      t.m.Emit(spv::Op::OpConvertUToPtr,
               t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, t.t_u),
               {dirty});
  t.m.Emit(spv::Op::OpAtomicOr, t.t_u,
           {flag, t.U32(static_cast<u32>(spv::Scope::Device)), zero, t.U32(1)});
  t.m.Branch(marked);
  t.m.OpenBlock(marked);
  const Id delta = t.m.Emit(spv::Op::OpISub, wide, {host, base});
  const Id translated = t.m.Emit(spv::Op::OpIAdd, wide, {args[0], delta});
  const auto keep = [&](Id cache, Id value) {
    t.m.Store(cache, t.m.Emit(spv::Op::OpSelect, wide,
                              {valid, value, t.m.Load(wide, cache)}));
  };
  keep(sc.cs_guest_lo, base);
  keep(sc.cs_guest_hi, end);
  keep(sc.cs_guest_delta, delta);
  Id result =
      t.m.Emit(spv::Op::OpSelect, wide, {valid, translated, zero64});
  if (direct_translate) {
    const Id fallback = t.LAnd(t.m.Emit(spv::Op::OpLogicalNot, t.t_bool,
                                        {valid}),
                               t.m.Emit(spv::Op::OpLogicalNot, t.t_bool,
                                        {writing}));
    const Id from = t.m.CurrentBlock();
    const Id call = t.m.NewBlock(), joined = t.m.NewBlock();
    t.m.SelectionMerge(joined);
    t.m.BranchConditional(fallback, call, joined);
    t.m.OpenBlock(call);
    const Id direct = t.m.Emit(spv::Op::OpFunctionCall, wide,
                               {direct_translate, args[0], args[1], args[2]});
    const Id call_end = t.m.CurrentBlock();
    t.m.Branch(joined);
    t.m.OpenBlock(joined);
    result =
        t.m.Emit(spv::Op::OpPhi, wide, {result, from, direct, call_end});
  }
  t.m.EmitVoid(spv::Op::OpReturnValue, {result});
  t.m.EndFunction();
}

void DeclareDirectMemory(Translator& t, StageContext& sc) {
  constexpr u64 kBase = kDirectBase;
  constexpr u32 kShift = kDirectBlockShift;
  t.m.PhysicalStorageBuffers();
  const Id wide = t.m.TypeInt(64, false);
  const auto constant = [&](u64 v) {
    return Pair(t, t.U32(static_cast<u32>(v)),
                t.U32(static_cast<u32>(v >> 32)));
  };
  base::Vector<Id> args;
  sc.cs_guest_translate = t.m.BeginFunction(
      wide, t.m.TypeFunction(wide, {wide, t.t_u, t.t_u}), {wide, t.t_u, t.t_u},
      &args, spv::FunctionControlMask::DontInline);
  t.m.Name(sc.cs_guest_translate, "translate_direct_address");
  const auto device_address = [&](u32 field, u64 address) {
    if (!sc.is_cs && t.indirect_cbufs) {
      const u32 word = field == 0 ? kIndirectDirectTable : kIndirectDirectMisses;
      return Pair(t, t.DrawDataDword(word), t.DrawDataDword(word + 1));
    }
    if (!sc.is_cs || !sc.cs_guest_table)
      return constant(address);
    const Id ptr = t.m.TypePointer(spv::StorageClass::StorageBuffer, wide);
    return t.m.Load(wide, t.m.AccessChain(ptr, sc.cs_guest_table,
                                         {t.U32(0), t.U32(field)}));
  };
  const Id rel = t.m.Emit(spv::Op::OpISub, wide, {args[0], constant(kBase)});
  const Id inside =
      t.m.Emit(spv::Op::OpULessThan, t.t_bool, {rel, constant(kDirectSize)});
  const Id flat = t.m.Emit(spv::Op::OpULessThan, t.t_bool,
                           {rel, constant(kDirectFlatSize)});
  const Id root_index = t.m.Emit(
      spv::Op::OpSelect, wide,
      {flat, t.m.Emit(spv::Op::OpShiftRightLogical, wide, {rel, t.U32(kShift)}),
       t.m.Emit(spv::Op::OpIAdd, wide,
                {constant(kDirectFlatBlocks),
                 t.m.Emit(spv::Op::OpShiftRightLogical, wide,
                          {rel, t.U32(kDirectDirectoryShift)})})});
  const Id index =
      t.m.Emit(spv::Op::OpSelect, wide, {inside, root_index, constant(0)});
  const Id u64_ptr =
      t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, wide);
  const Id slot = t.m.Emit(
      spv::Op::OpIAdd, wide,
      {device_address(0, g_direct_table),
       t.m.Emit(spv::Op::OpShiftLeftLogical, wide, {index, t.U32(3)})});
  const Id root =
      t.m.Emit(spv::Op::OpLoad, wide,
               {t.m.Emit(spv::Op::OpConvertUToPtr, u64_ptr, {slot}),
                static_cast<u32>(spv::MemoryAccessMask::Aligned), 8});
  const Id directory = t.m.Emit(spv::Op::OpINotEqual, t.t_bool,
                                {t.m.Emit(spv::Op::OpBitwiseAnd, wide,
                                          {root, constant(kDirectDirectory)}),
                                 constant(0)});
  const Id high = t.m.NewBlock(), low = t.m.NewBlock(),
           resolved = t.m.NewBlock();
  t.m.SelectionMerge(resolved);
  t.m.BranchConditional(directory, high, low);
  t.m.OpenBlock(high);
  const Id inner = t.m.Emit(
      spv::Op::OpBitwiseAnd, wide,
      {t.m.Emit(spv::Op::OpShiftRightLogical, wide, {rel, t.U32(kShift)}),
       constant(kDirectDirectoryBlocks - 1)});
  const Id high_slot = t.m.Emit(
      spv::Op::OpIAdd, wide,
      {t.m.Emit(spv::Op::OpBitwiseAnd, wide,
                {root, constant(~kDirectDirectory)}),
       t.m.Emit(spv::Op::OpShiftLeftLogical, wide, {inner, t.U32(3)})});
  const Id high_entry =
      t.m.Emit(spv::Op::OpLoad, wide,
               {t.m.Emit(spv::Op::OpConvertUToPtr, u64_ptr, {high_slot}),
                static_cast<u32>(spv::MemoryAccessMask::Aligned), 8});
  t.m.Branch(resolved);
  t.m.OpenBlock(low);
  t.m.Branch(resolved);
  t.m.OpenBlock(resolved);
  const Id entry =
      t.m.Emit(spv::Op::OpPhi, wide, {high_entry, high, root, low});
  const Id held =
      t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {entry, constant(0)});
  const Id reading = t.IsZero(args[2]);
  const Id within = t.m.Emit(spv::Op::OpBitwiseAnd, wide,
                             {args[0], constant((1ull << kShift) - 1)});
  const Id leaf = t.m.Emit(
      spv::Op::OpINotEqual, t.t_bool,
      {t.m.Emit(spv::Op::OpBitwiseAnd, wide, {entry, constant(kDirectLeaf)}),
       constant(0)});
  const Id paged = t.m.NewBlock(), direct = t.m.NewBlock(),
           translated = t.m.NewBlock();
  t.m.SelectionMerge(translated);
  t.m.BranchConditional(leaf, paged, direct);
  t.m.OpenBlock(paged);
  const Id page = t.m.Emit(spv::Op::OpShiftRightLogical, wide,
                           {within, t.U32(kDirectPageShift)});
  const Id record = t.m.Emit(
      spv::Op::OpIAdd, wide,
      {t.m.Emit(spv::Op::OpBitwiseAnd, wide, {entry, constant(~kDirectLeaf)}),
       t.m.Emit(spv::Op::OpShiftLeftLogical, wide, {page, t.U32(4)})});
  const auto field = [&](u64 offset) {
    const Id pointer =
        t.m.Emit(spv::Op::OpConvertUToPtr, u64_ptr,
                 {t.m.Emit(spv::Op::OpIAdd, wide, {record, constant(offset)})});
    return t.m.Emit(
        spv::Op::OpLoad, wide,
        {pointer, static_cast<u32>(spv::MemoryAccessMask::Aligned), 8});
  };
  const Id physical = field(0), end = field(8);
  Id paged_valid =
      t.LAnd(t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {physical, constant(0)}),
             t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool, {args[0], end}));
  paged_valid = t.LAnd(
      paged_valid, t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool,
                            {Wide(t, args[1]),
                             t.m.Emit(spv::Op::OpISub, wide, {end, args[0]})}));
  const Id paged_address =
      t.m.Emit(spv::Op::OpIAdd, wide,
               {physical,
                t.m.Emit(spv::Op::OpBitwiseAnd, wide,
                         {args[0], constant((1ull << kDirectPageShift) - 1)})});
  t.m.Branch(translated);
  t.m.OpenBlock(direct);
  const Id direct_valid = t.m.Emit(spv::Op::OpUGreaterThan, t.t_bool,
                                   {entry, constant(kDirectUnmapped)});
  const Id direct_address = t.m.Emit(spv::Op::OpIAdd, wide, {entry, within});
  t.m.Branch(translated);
  t.m.OpenBlock(translated);
  const Id mapped = t.m.Emit(spv::Op::OpPhi, t.t_bool,
                             {paged_valid, paged, direct_valid, direct});
  const Id address = t.m.Emit(spv::Op::OpPhi, wide,
                              {paged_address, paged, direct_address, direct});
  const Id valid = t.LAnd(t.LAnd(inside, mapped), reading);
  {
    const Id report = t.LAnd(
        t.LAnd(inside, t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {held})),
        t.LAnd(reading, t.m.Emit(spv::Op::OpINotEqual, t.t_bool,
                                 {args[0], constant(0)})));
    const Id record = t.m.NewBlock(), store = t.m.NewBlock(),
             stored = t.m.NewBlock(), reported = t.m.NewBlock();
    t.m.SelectionMerge(reported);
    t.m.BranchConditional(report, record, reported);
    t.m.OpenBlock(record);
    const Id u32_ptr =
        t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, t.t_u);
    const auto at = [&](Id byte) {
      return t.m.Emit(
          spv::Op::OpConvertUToPtr, u32_ptr,
          {t.m.Emit(spv::Op::OpIAdd, wide,
                    {device_address(3, g_direct_misses), Wide(t, byte)})});
    };
    const Id device = t.U32(static_cast<u32>(spv::Scope::Device));
    const Id zero = t.U32(0);
    const Id count =
        t.m.Emit(spv::Op::OpAtomicLoad, t.t_u, {at(zero), device, zero});
    const Id reserve = t.m.NewBlock(), reserved = t.m.NewBlock();
    const Id has_room = t.Ult(count, t.U32(kDirectMissSlots));
    t.m.SelectionMerge(stored);
    t.m.BranchConditional(has_room, reserve, stored);
    t.m.OpenBlock(reserve);
    const Id n = t.m.Emit(spv::Op::OpAtomicIAdd, t.t_u,
                          {at(zero), device, zero, t.U32(1)});
    const Id has_slot = t.Ult(n, t.U32(kDirectMissSlots));
    t.m.SelectionMerge(reserved);
    t.m.BranchConditional(has_slot, store, reserved);
    t.m.OpenBlock(store);
    const Id offset = t.Add(t.U32(8), t.Mul(n, t.U32(8)));
    t.m.Emit(spv::Op::OpAtomicExchange, t.t_u,
             {at(offset), device, zero,
              t.m.Emit(spv::Op::OpUConvert, t.t_u, {args[0]})});
    t.m.Emit(spv::Op::OpAtomicExchange, t.t_u,
             {at(t.Add(offset, t.U32(4))), device, zero,
              t.m.Emit(spv::Op::OpUConvert, t.t_u,
                       {t.m.Emit(spv::Op::OpShiftRightLogical, wide,
                                 {args[0], t.U32(32)})})});
    t.m.Branch(reserved);
    t.m.OpenBlock(reserved);
    t.m.Branch(stored);
    t.m.OpenBlock(stored);
    t.m.Branch(reported);
    t.m.OpenBlock(reported);
  }
  t.m.EmitVoid(
      spv::Op::OpReturnValue,
      {t.m.Emit(spv::Op::OpSelect, wide, {valid, address, constant(0)})});
  t.m.EndFunction();
}

Id CsGuestBase(Translator& t, StageContext& sc, u32 binding) {
  const auto [kind, sgpr] = sc.cs_runtime_resources.at(binding);
  const Id base = Pair(t, t.Sg(sgpr),
                       t.And(t.Sg(sgpr + 1), t.U32(kind == 3 ? 255 : 65535)));
  if (kind == 3)
    return t.m.Emit(spv::Op::OpShiftLeftLogical, t.m.TypeInt(64, false),
                    {base, t.U32(8)});
  return base;
}

Id CsGuestAddress(Translator& t,
                  StageContext& sc,
                  Id address,
                  Id bytes,
                  bool write) {
  if (sc.direct && !write)
    sc.r->direct_reads = true;
  const Id wide = t.m.TypeInt(64, false);
  if (write || sc.cs_guest_translate != sc.cs_guest_cached)
    return t.m.Emit(spv::Op::OpFunctionCall, wide,
                    {sc.cs_guest_translate, address, bytes, t.U32(write)});
  // Writes always search: the search also marks the window written.
  const Id end = t.m.Emit(spv::Op::OpIAdd, wide, {address, Wide(t, bytes)});
  Id hit = t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool,
                    {t.m.Load(wide, sc.cs_guest_lo), address});
  hit = t.LAnd(hit, t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool,
                             {end, t.m.Load(wide, sc.cs_guest_hi)}));
  hit = t.LAnd(hit, t.IsNonZero(bytes));
  hit = t.LAnd(hit, t.IsZero(t.And(t.m.Emit(spv::Op::OpUConvert, t.t_u,
                                            {address}),
                                   t.U32(3))));
  const Id fast = t.m.NewBlock(), slow = t.m.NewBlock(),
           merge = t.m.NewBlock();
  t.m.SelectionMerge(merge);
  t.m.BranchConditional(hit, fast, slow);
  t.m.OpenBlock(fast);
  const Id near = t.m.Emit(spv::Op::OpIAdd, wide,
                           {address, t.m.Load(wide, sc.cs_guest_delta)});
  const Id fast_end = t.m.CurrentBlock();
  t.m.Branch(merge);
  t.m.OpenBlock(slow);
  const Id far = t.m.Emit(spv::Op::OpFunctionCall, wide,
                          {sc.cs_guest_translate, address, bytes, t.U32(0)});
  const Id slow_end = t.m.CurrentBlock();
  t.m.Branch(merge);
  t.m.OpenBlock(merge);
  return t.m.Emit(spv::Op::OpPhi, wide, {near, fast_end, far, slow_end});
}

Id CsPhysicalLoad(Translator& t, StageContext& sc, Id address) {
  const Id wide = t.m.TypeInt(64, false);
  const Id valid =
      t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {address, t.m.ConstNull(wide)});
  const Id fallback =
      sc.cs_guest_table
          ? t.m.Load(wide, t.m.AccessChain(
                               t.m.TypePointer(spv::StorageClass::StorageBuffer,
                                               wide),
                               sc.cs_guest_table, {t.U32(0), t.U32(2)}))
          : Pair(t, t.U32(u32(g_direct_misses)),
                 t.U32(u32(g_direct_misses >> 32)));
  address = t.m.Emit(spv::Op::OpSelect, wide, {valid, address, fallback});
  const Id pointer =
      t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, t.t_u);
  const Id p = t.m.Emit(spv::Op::OpConvertUToPtr, pointer, {address});
  const Id value =
      t.m.Emit(spv::Op::OpLoad, t.t_u,
               {p, static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
  return t.SelectB(valid, value, t.U32(0));
}

Id CsGuestLoad(Translator& t,
               StageContext& sc,
               u32 binding,
               Id dword_idx,
               Id required_end) {
  const Id wide = t.m.TypeInt(64, false);
  const Id offset = t.m.Emit(spv::Op::OpShiftLeftLogical, wide,
                             {Wide(t, dword_idx), t.U32(2)});
  const Id address = CsGuestAddress(
      t, sc,
      t.m.Emit(spv::Op::OpIAdd, wide, {CsGuestBase(t, sc, binding), offset}),
      t.U32(4));
  Id valid =
      t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {address, Wide(t, t.U32(0))});
  const auto [kind, sgpr] = sc.cs_runtime_resources.at(binding);
  if (kind == 0) {
    const Id stride = t.And(t.Shr(t.Sg(sgpr + 1), t.U32(16)), t.U32(0x3fff));
    const Id bytes =
        t.m.Emit(spv::Op::OpIMul, wide,
                 {Wide(t, t.UMax(stride, t.U32(1))), Wide(t, t.Sg(sgpr + 2))});
    valid = t.LAnd(
        valid, t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool,
                        {required_end ? Wide(t, required_end)
                                      : t.m.Emit(spv::Op::OpIAdd, wide,
                                                 {offset, Wide(t, t.U32(4))}),
                         bytes}));
  }
  const Id value = CsPhysicalLoad(t, sc, address);
  return t.SelectB(valid, value, t.U32(0));
}

base::Vector<Id> CsGuestLoads(Translator& t,
                              StageContext& sc,
                              u32 binding,
                              Id dword_idx,
                              u32 n) {
  const Id wide = t.m.TypeInt(64, false);
  const Id offset = t.m.Emit(spv::Op::OpShiftLeftLogical, wide,
                             {Wide(t, dword_idx), t.U32(2)});
  const auto [kind, sgpr] = sc.cs_runtime_resources.at(binding);
  Id bytes = 0;
  Id span = t.U32(4 * n);
  if (kind == 0) {
    const Id stride = t.And(t.Shr(t.Sg(sgpr + 1), t.U32(16)), t.U32(0x3fff));
    bytes =
        t.m.Emit(spv::Op::OpIMul, wide,
                 {Wide(t, t.UMax(stride, t.U32(1))), Wide(t, t.Sg(sgpr + 2))});
    // Translate only the in-bounds part, so a load running off the end of
    // the buffer still returns the dwords before it.
    const Id full = Wide(t, t.U32(4 * n));
    const Id left = t.m.Emit(spv::Op::OpISub, wide, {bytes, offset});
    const Id inside =
        t.m.Emit(spv::Op::OpULessThan, t.t_bool, {offset, bytes});
    const Id shorter =
        t.LAnd(inside, t.m.Emit(spv::Op::OpULessThan, t.t_bool, {left, full}));
    span = t.SelectB(
        shorter, t.m.Emit(spv::Op::OpUConvert, t.t_u, {left}), t.U32(4 * n));
  }
  // Mappings and windows never cross a boundary of the load's own aligned
  // size, so the part before it and the part after each translate whole.
  u32 block = 4;
  while (block < 4 * n)
    block <<= 1;
  const Id start =
      t.m.Emit(spv::Op::OpIAdd, wide, {CsGuestBase(t, sc, binding), offset});
  const Id to_boundary = t.Sub(
      t.U32(block),
      t.And(t.m.Emit(spv::Op::OpUConvert, t.t_u, {start}), t.U32(block - 1)));
  const Id head = t.UMin(span, to_boundary);
  const Id tail = t.Sub(span, head);
  const Id first = CsGuestAddress(t, sc, start, head);
  const Id second = CsGuestAddress(
      t, sc, t.m.Emit(spv::Op::OpIAdd, wide, {start, Wide(t, head)}),
      t.UMax(tail, t.U32(4)));
  const Id null = Wide(t, t.U32(0));
  base::Vector<Id> values;
  for (u32 i = 0; i < n; i++) {
    const Id in_head = t.Ult(t.U32(4 * i), head);
    const Id part = t.m.Emit(spv::Op::OpSelect, wide, {in_head, first, second});
    const Id within = t.SelectB(in_head, t.U32(4 * i),
                                t.Sub(t.U32(4 * i), head));
    Id valid =
        t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {part, null});
    if (kind == 0)
      valid = t.LAnd(valid, t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool,
                                     {t.m.Emit(spv::Op::OpIAdd, wide,
                                               {offset,
                                                Wide(t, t.U32(4 * (i + 1)))}),
                                      bytes}));
    // Past the translated span is not ours to touch, keep it null.
    const Id at = t.m.Emit(
        spv::Op::OpSelect, wide,
        {valid, t.m.Emit(spv::Op::OpIAdd, wide, {part, Wide(t, within)}),
         null});
    values.push_back(t.SelectB(valid, CsPhysicalLoad(t, sc, at), t.U32(0)));
  }
  return values;
}

namespace {
Id PhysicalPointer(Translator& t, Id address) {
  return t.m.Emit(
      spv::Op::OpConvertUToPtr,
      t.m.TypePointer(spv::StorageClass::PhysicalStorageBuffer, t.t_u),
      {address});
}
void PhysicalStore(Translator& t, Id address, Id value) {
  t.m.EmitVoid(spv::Op::OpStore,
               {PhysicalPointer(t, address), value,
                static_cast<u32>(spv::MemoryAccessMask::Aligned), 4});
}
Id NonNull(Translator& t, Id address) {
  return t.m.Emit(spv::Op::OpINotEqual, t.t_bool, {address, Wide(t, t.U32(0))});
}
}  // namespace

void CsGuestStore(Translator& t,
                  StageContext& sc,
                  u32 binding,
                  Id dword_idx,
                  Id value) {
  const Id wide = t.m.TypeInt(64, false);
  const Id offset = t.m.Emit(spv::Op::OpShiftLeftLogical, wide,
                             {Wide(t, dword_idx), t.U32(2)});
  Id allowed = t.LaneActive(t.Exec());
  const auto [kind, sgpr] = sc.cs_runtime_resources.at(binding);
  if (kind == 0) {
    const Id stride = t.And(t.Shr(t.Sg(sgpr + 1), t.U32(16)), t.U32(0x3fff));
    const Id bytes =
        t.m.Emit(spv::Op::OpIMul, wide,
                 {Wide(t, t.UMax(stride, t.U32(1))), Wide(t, t.Sg(sgpr + 2))});
    allowed = t.LAnd(
        allowed,
        t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool,
                 {t.m.Emit(spv::Op::OpIAdd, wide, {offset, Wide(t, t.U32(4))}),
                  bytes}));
  }
  const Id write = t.m.NewBlock(), done = t.m.NewBlock();
  t.m.SelectionMerge(done);
  t.m.BranchConditional(allowed, write, done);
  t.m.OpenBlock(write);
  const Id address = CsGuestAddress(
      t, sc,
      t.m.Emit(spv::Op::OpIAdd, wide, {CsGuestBase(t, sc, binding), offset}),
      t.U32(4), true);
  const Id store = t.m.NewBlock(), stored = t.m.NewBlock();
  const Id mapped = NonNull(t, address);
  t.m.SelectionMerge(stored);
  t.m.BranchConditional(mapped, store, stored);
  t.m.OpenBlock(store);
  PhysicalStore(t, address, value);
  t.m.Branch(stored);
  t.m.OpenBlock(stored);
  t.m.Branch(done);
  t.m.OpenBlock(done);
}

void EmitGuestGlobal(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1], op = (w >> 18) & 0x7f;
  const bool store = op >= 0x18;
  const u32 vaddr = w1 & 255, raw_saddr = (w1 >> 16) & 127;
  const u32 saddr = raw_saddr == 127 ? 125 : raw_saddr;
  const u32 data = store ? (w1 >> 8) & 255 : w1 >> 24;
  const bool flat = ((w >> 14) & 3) == 0;
  const i32 immediate = flat ? static_cast<i32>(w & 0x7ff)
                             : static_cast<i32>((w & 0xfff) << 20) >> 20;
  const Id wide = t.m.TypeInt(64, false);
  Id address = saddr == 125 ? Pair(t, t.Vg(vaddr), t.Vg(vaddr + 1))
                            : t.m.Emit(spv::Op::OpIAdd, wide,
                                       {Pair(t, t.Sg(saddr), t.Sg(saddr + 1)),
                                        Wide(t, t.Vg(vaddr))});
  address = t.m.Emit(spv::Op::OpIAdd, wide,
                     {address, Pair(t, t.U32(static_cast<u32>(immediate)),
                                    t.U32(immediate < 0 ? ~0u : 0))});
  const u32 minor = op & 15;
  const bool subword = minor < 12;
  const u32 count = subword       ? 1
                    : minor == 14 ? 4
                    : minor == 15 ? 3
                                  : minor - 11;
  const u32 bits = subword ? ((minor & 2) ? 16 : 8) : 32;
  if (data + count > 256 || (saddr == 125 && vaddr == 255)) {
    sc.cs_unsupported = true;
    return;
  }
  base::Vector<Id> values;
  if (store)
    for (u32 i = 0; i < count; ++i)
      values.push_back(t.Vg(data + i));
  const Id active_done = store ? t.m.NewBlock() : 0;
  if (store) {
    // A pixel quad's helper lanes store nothing.
    const Id active = t.LAnd(
        t.LaneActive(t.Exec()),
        t.m.Emit(spv::Op::OpLogicalNot, t.t_bool, {IsHelper(t, sc)}));
    const Id body = t.m.NewBlock();
    t.m.SelectionMerge(active_done);
    t.m.BranchConditional(active, body, active_done);
    t.m.OpenBlock(body);
  }
  for (u32 i = 0; i < count; ++i) {
    const Id guest =
        t.m.Emit(spv::Op::OpIAdd, wide, {address, Wide(t, t.U32(i * 4))});
    const Id low = t.m.Emit(spv::Op::OpUConvert, t.t_u, {guest});
    const Id aligned = subword
                           ? t.m.Emit(spv::Op::OpBitwiseAnd, wide,
                                      {guest, Pair(t, t.U32(~3u), t.U32(~0u))})
                           : guest;
    const Id checked = bits == 16 ? t.m.Emit(spv::Op::OpSelect, wide,
                                             {t.IsZero(t.And(low, t.U32(1))),
                                              aligned, Wide(t, t.U32(0))})
                                  : aligned;
    const Id phys = CsGuestAddress(t, sc, checked, t.U32(4), store);
    Id valid = NonNull(t, phys);
    if (bits == 16)
      valid = t.LAnd(valid, t.IsZero(t.And(low, t.U32(1))));
    const Id from = t.m.CurrentBlock(), access = t.m.NewBlock(),
             done = t.m.NewBlock();
    t.m.SelectionMerge(done);
    t.m.BranchConditional(store ? valid : t.m.ConstBool(true), access, done);
    t.m.OpenBlock(access);
    Id result = 0;
    if (!store) {
      result = CsPhysicalLoad(t, sc, phys);
      if (subword) {
        const Id shift = t.Mul(t.And(low, t.U32(3)), t.U32(8));
        result = t.And(t.Shr(result, shift), t.U32((1u << bits) - 1));
        if (minor & 1)
          result = t.Sar(t.Shl(result, t.U32(32 - bits)), t.U32(32 - bits));
      }
    } else if (!subword) {
      PhysicalStore(t, phys, values[i]);
    } else {
      const Id ptr = PhysicalPointer(t, phys);
      const Id scope = t.U32(static_cast<u32>(spv::Scope::Device)),
               zero = t.U32(0);
      const Id shift = t.Mul(t.And(low, t.U32(3)), t.U32(8));
      const Id mask = t.Shl(t.U32((1u << bits) - 1), shift);
      const Id insert = t.And(t.Shl(values[i], shift), mask);
      const Id rounds = t.BeginRetry();
      const Id initial =
          t.m.Emit(spv::Op::OpAtomicLoad, t.t_u, {ptr, scope, zero});
      const Id header = t.m.NewBlock(), retry = t.m.NewBlock(),
               complete = t.m.NewBlock();
      const Id returned = t.m.Alloc();
      t.m.Branch(header);
      t.m.OpenBlock(header);
      const Id expected =
          t.m.Emit(spv::Op::OpPhi, t.t_u, {initial, access, returned, retry});
      const Id replacement = t.Or(t.And(expected, t.Not(mask)), insert);
      t.m.EmitVoid(
          spv::Op::OpAtomicCompareExchange,
          {t.t_u, returned, ptr, scope, zero, zero, replacement, expected});
      const Id stop = t.RetryStop(rounds, t.Eq(returned, expected));
      t.m.LoopMerge(complete, retry);
      t.m.BranchConditional(stop, complete, retry);
      t.m.OpenBlock(retry);
      t.m.Branch(header);
      t.m.OpenBlock(complete);
    }
    const Id end = t.m.CurrentBlock();
    t.m.Branch(done);
    t.m.OpenBlock(done);
    if (!store)
      values.push_back(t.SelectB(
          valid, t.m.Emit(spv::Op::OpPhi, t.t_u, {result, end, t.U32(0), from}),
          t.U32(0)));
  }
  if (!store)
    for (u32 i = 0; i < count; ++i)
      t.SetVg(data + i, values[i]);
  else {
    t.m.Branch(active_done);
    t.m.OpenBlock(active_done);
  }
}
void CsGuestStoreMasked(Translator& t,
                        StageContext& sc,
                        Id guest,
                        Id value,
                        Id mask) {
  const Id address = CsGuestAddress(t, sc, guest, t.U32(4), true);
  const Id valid = NonNull(t, address);
  const Id access = t.m.NewBlock(), done = t.m.NewBlock();
  t.m.SelectionMerge(done);
  t.m.BranchConditional(valid, access, done);
  t.m.OpenBlock(access);
  const Id ptr = PhysicalPointer(t, address);
  const Id scope = t.U32(static_cast<u32>(spv::Scope::Device)), zero = t.U32(0);
  const Id rounds = t.BeginRetry();
  const Id initial = t.m.Emit(spv::Op::OpAtomicLoad, t.t_u, {ptr, scope, zero});
  const Id header = t.m.NewBlock(), retry = t.m.NewBlock(),
           complete = t.m.NewBlock();
  const Id returned = t.m.Alloc();
  t.m.Branch(header);
  t.m.OpenBlock(header);
  const Id expected =
      t.m.Emit(spv::Op::OpPhi, t.t_u, {initial, access, returned, retry});
  const Id replacement = t.Or(t.And(expected, t.Not(mask)), t.And(value, mask));
  t.m.EmitVoid(
      spv::Op::OpAtomicCompareExchange,
      {t.t_u, returned, ptr, scope, zero, zero, replacement, expected});
  const Id stop = t.RetryStop(rounds, t.Eq(returned, expected));
  t.m.LoopMerge(complete, retry);
  t.m.BranchConditional(stop, complete, retry);
  t.m.OpenBlock(retry);
  t.m.Branch(header);
  t.m.OpenBlock(complete);
  t.m.Branch(done);
  t.m.OpenBlock(done);
}

namespace {
constexpr std::initializer_list<u32> kLinearFormats = {
    5, 18, 20, 21, 27, 28, 60, 61, 62, 63, 69, 70, 75, 76};
constexpr std::initializer_list<u32> kLinearTypes = {8, 9, 12, 13};

struct LinearImage {
  Translator& t;
  u32 sgpr;
  Id Field(u32 word, u32 shift, u32 mask) {
    return t.And(t.Shr(t.Sg(sgpr + word), t.U32(shift)), t.U32(mask));
  }
  Id Any(Id value, std::initializer_list<u32> options) {
    Id result = t.m.ConstBool(false);
    for (u32 option : options)
      result = t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
                        {result, t.Eq(value, t.U32(option))});
    return result;
  }
};
}  // namespace

bool CsLinearImageEligible(const u32* d) {
  const u32 type = d[3] >> 28;
  const auto contains = [](std::initializer_list<u32> values, u32 v) {
    return base::Find(values.begin(), values.end(), v) != values.end();
  };
  return contains(kLinearFormats, (d[1] >> 20) & 511) &&
         contains(kLinearTypes, type) && !(d[3] & 0x1fff000) &&
         !(d[5] & 0xf0) && !(d[4] & 0xe000c000) &&
         (type < 12 || ((d[4] >> 16) & 8191) <= (d[4] & 8191));
}

Id CsLinearImageEligible(Translator& t, const Inst& inst) {
  LinearImage im{t, ((inst.raw[1] >> 16) & 31) * 4};
  const Id format = im.Field(1, 20, 511), type = im.Field(3, 28, 15);
  Id valid = im.Any(format, kLinearFormats);
  valid = t.LAnd(valid, im.Any(type, kLinearTypes));
  valid = t.LAnd(valid, t.IsZero(im.Field(3, 12, 0x1fff)));
  valid = t.LAnd(valid, t.IsZero(im.Field(5, 4, 15)));
  valid = t.LAnd(valid, t.IsZero(t.And(t.Sg(im.sgpr + 4), t.U32(0xe000c000))));
  const Id array_ok =
      t.m.Emit(spv::Op::OpLogicalOr, t.t_bool,
               {t.Ult(type, t.U32(12)),
                t.m.Emit(spv::Op::OpULessThanEqual, t.t_bool,
                         {im.Field(4, 16, 8191), im.Field(4, 0, 8191)})});
  return t.LAnd(valid, array_ok);
}

void EmitCsLinearImage(Translator& t,
                       const Inst& inst,
                       StageContext& sc,
                       const Id* address) {
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  const bool store = ((w >> 18) & 127) == 8;
  const u32 dmask = (w >> 8) & 15, vdata = (w1 >> 8) & 255;
  LinearImage im{t, ((w1 >> 16) & 31) * 4};
  const auto coord = [&](u32 i) {
    return address ? address[i] : t.Vg((w1 & 255) + i);
  };
  const Id format = im.Field(1, 20, 511), type = im.Field(3, 28, 15);
  const Id bits = t.SelectB(
      im.Any(format, {5, 18, 60, 61}), t.U32(8),
      t.SelectB(im.Any(format, {27, 28, 69, 70}), t.U32(16), t.U32(32)));
  const Id channels = t.SelectB(
      im.Any(format, {5, 20, 21}), t.U32(1),
      t.SelectB(im.Any(format, {18, 27, 28, 62, 63}), t.U32(2), t.U32(4)));
  const Id component_bytes = t.Shr(bits, t.U32(3));
  const Id texel_bytes = t.Mul(component_bytes, channels);
  const Id width =
      t.Add(t.Or(im.Field(1, 30, 3), t.Shl(im.Field(2, 0, 4095), t.U32(2))),
            t.U32(1));
  const Id height = t.Add(im.Field(2, 14, 16383), t.U32(1));
  const Id one_d = im.Any(type, {8, 12});
  const Id arrayed = im.Any(type, {12, 13});
  const Id x = coord(0), y = t.SelectB(one_d, t.U32(0), coord(1));
  const Id layer = t.SelectB(
      arrayed,
      t.Add(im.Field(4, 16, 8191), t.SelectB(one_d, coord(1), coord(2))),
      t.U32(0));
  const Id layers =
      t.SelectB(arrayed, t.Add(im.Field(4, 0, 8191), t.U32(1)), t.U32(1));
  const Id rows = t.SelectB(one_d, t.U32(1), height);
  const Id pitch =
      t.And(t.Add(t.Mul(width, texel_bytes), t.U32(255)), t.U32(~255u));
  const Id wide = t.m.TypeInt(64, false);
  const Id base =
      t.m.Emit(spv::Op::OpShiftLeftLogical, wide,
               {Pair(t, t.Sg(im.sgpr), im.Field(1, 0, 255)), t.U32(8)});
  const Id row = t.m.Emit(
      spv::Op::OpIAdd, wide,
      {t.m.Emit(spv::Op::OpIMul, wide, {Wide(t, layer), Wide(t, rows)}),
       Wide(t, y)});
  const Id offset =
      t.m.Emit(spv::Op::OpIAdd, wide,
               {t.m.Emit(spv::Op::OpIMul, wide, {row, Wide(t, pitch)}),
                Wide(t, t.Mul(x, texel_bytes))});
  const Id pixel = t.m.Emit(spv::Op::OpIAdd, wide, {base, offset});
  Id valid =
      t.LAnd(t.Ult(x, width), t.LAnd(t.Ult(y, rows), t.Ult(layer, layers)));
  valid = t.LAnd(valid, t.LaneActive(t.Exec()));
  Id source[4] = {}, result[4] = {};
  u32 packed = 0;
  for (u32 c = 0; c < 4; ++c)
    if (dmask & (1u << c))
      source[c] = t.Vg(vdata + packed++);
  const Id access = t.m.NewBlock(), done = t.m.NewBlock();
  const Id from = t.m.CurrentBlock();
  t.m.SelectionMerge(done);
  t.m.BranchConditional(valid, access, done);
  t.m.OpenBlock(access);
  const Id value_mask = t.Shr(t.U32(~0u), t.Sub(t.U32(32), bits));
  for (u32 c = 0; c < 4; ++c) {
    if (!(dmask & (1u << c)))
      continue;
    const Id selector = store ? t.U32(c + 4) : im.Field(3, c * 3, 7);
    const Id channel = t.Sub(selector, t.U32(4));
    const Id channel_valid = t.Ult(channel, channels);
    const Id channel_from = t.m.CurrentBlock();
    const Id component = t.m.NewBlock(), component_done = t.m.NewBlock();
    t.m.SelectionMerge(component_done);
    t.m.BranchConditional(channel_valid, component, component_done);
    t.m.OpenBlock(component);
    const Id guest =
        t.m.Emit(spv::Op::OpIAdd, wide,
                 {pixel, Wide(t, t.Mul(channel, component_bytes))});
    const Id low = t.m.Emit(spv::Op::OpUConvert, t.t_u, {guest});
    const Id aligned = t.m.Emit(spv::Op::OpBitwiseAnd, wide,
                                {guest, Pair(t, t.U32(~3u), t.U32(~0u))});
    const Id shift = t.Mul(t.And(low, t.U32(3)), t.U32(8));
    Id value = 0;
    if (store) {
      CsGuestStoreMasked(t, sc, aligned, t.Shl(source[c], shift),
                         t.Shl(value_mask, shift));
    } else {
      const Id physical = CsGuestAddress(t, sc, aligned, t.U32(4));
      const Id mapped = NonNull(t, physical), mapped_from = t.m.CurrentBlock();
      const Id read = t.m.NewBlock(), read_done = t.m.NewBlock();
      t.m.SelectionMerge(read_done);
      t.m.BranchConditional(mapped, read, read_done);
      t.m.OpenBlock(read);
      const Id raw =
          t.And(t.Shr(CsPhysicalLoad(t, sc, physical), shift), value_mask);
      t.m.Branch(read_done);
      t.m.OpenBlock(read_done);
      value =
          t.m.Emit(spv::Op::OpPhi, t.t_u, {raw, read, t.U32(0), mapped_from});
      const Id sign_shift = t.Sub(t.U32(32), bits);
      value = t.SelectB(im.Any(format, {21, 28, 61, 63, 70, 76}),
                        t.Sar(t.Shl(value, sign_shift), sign_shift), value);
    }
    const Id component_end = t.m.CurrentBlock();
    t.m.Branch(component_done);
    t.m.OpenBlock(component_done);
    if (!store) {
      result[c] = t.m.Emit(spv::Op::OpPhi, t.t_u,
                           {value, component_end, t.U32(0), channel_from});
      const Id fallback =
          t.SelectB(t.Eq(selector, t.U32(1)), t.U32(1), t.U32(0));
      result[c] = t.SelectB(channel_valid, result[c], fallback);
    }
  }
  const Id access_end = t.m.CurrentBlock();
  t.m.Branch(done);
  t.m.OpenBlock(done);
  if (!store) {
    Id merged[4] = {};
    for (u32 c = 0; c < 4; ++c)
      if (dmask & (1u << c))
        merged[c] = t.m.Emit(spv::Op::OpPhi, t.t_u,
                             {result[c], access_end, t.U32(0), from});
    packed = 0;
    for (u32 c = 0; c < 4; ++c)
      if (dmask & (1u << c))
        t.SetVg(vdata + packed++, merged[c]);
  }
}
}  // namespace gpu::gcn
