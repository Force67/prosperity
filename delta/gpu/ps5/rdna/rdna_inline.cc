/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "gpu/ps5/rdna/rdna_inline.h"
#include "base/arch.h"
#include "guest/session.h"

#include "base/algorithm.h"
#include "base/containers/hash_map.h"
#include "base/logging.h"
#include "hash/fnv.h"
#include "options/options.h"
#include "base/strings/xstring.h"
#include "gpu/ps5/rdna/rdna_compute.h"
#include "gpu/ps5/rdna/rdna_decode.h"
#include "gpu/ps5/rdna/rdna_resource.h"

namespace gpu::rdna {
// DELTA_GPU_RDNA_DUMP_CALLEES: log the code words of the first inlined
// callees, for disassembly when a call pattern is not understood.
DELTA_OPTION(bool, kDumpCallees, "DELTA_GPU_RDNA_DUMP_CALLEES", false);

namespace {

using gpu::gcn::Enc;
using gpu::gcn::Inst;
using gpu::gcn::Program;

constexpr u32 kMaxDepth = 4;
// Within the reach of a relative branch. Kernels this large compile for
// seconds; declining them instead leaves whatever they produce unwritten.
constexpr u32 kMaxDwords = 0x8000;
constexpr u32 kNone = ~0u;
constexpr u64 kHashSeed = 1469598103934665603ull;

bool IsSop1(const Inst& inst, u32 op) {
  return inst.enc == Enc::kSop1 && inst.opcode == op;
}

bool IsRelativeBranch(const Inst& inst) {
  const u32 op = inst.opcode;
  if (inst.enc == Enc::kSopp)
    return op == 0x02 || (op >= 0x04 && op <= 0x09) ||
           (op >= 0x17 && op <= 0x1a);
  if (inst.enc == Enc::kSopk)
    return op == 0x16 || op == 0x1b || op == 0x1c;
  return false;
}

bool IsReturn(const Inst& inst) {
  return IsSop1(inst, 0x20) ||
         (IsSop1(inst, 0x21) && ((inst.raw[0] >> 16) & 0x7f) == 125);
}

bool EndsFunction(const Inst& inst) {
  if (IsReturn(inst))
    return true;
  const u32 op = inst.opcode;
  return inst.enc == Enc::kSopp &&
         (op == 0x01 || op == 0x02 || op == 0x1b || op == 0x1e);
}

u32 BranchTarget(const Inst& inst) {
  return static_cast<u32>(static_cast<i32>(inst.pc) +
                          static_cast<i32>(inst.size) +
                          static_cast<i16>(inst.raw[0] & 0xffff));
}

u64 HashDwords(const u32* code, u32 dwords) {
  u64 h = kHashSeed;
  for (u32 i = 0; i < dwords; i++)
    h = hash::Fnv1a64Mix(h, code[i]);
  return h;
}

class Inliner {
 public:
  Inliner(const u32* user_data, u32 user_sgprs, u32 user_sgpr_base)
      : user_data_(user_data),
        user_count_(base::Min(user_sgprs, 32u)),
        user_base_(user_sgpr_base) {}

  bool Run(const Program& program, InlinedCalls& out) {
    out.hash = kHashSeed;
    out_ = &out;
    if (!Expand(program, 0))
      return false;
    for (const Inst& inst : out.program)
      if (IsSop1(inst, 0x30) || IsSop1(inst, 0x31))
        return Fail("rfe/movrel");
    return true;
  }

  const char* why() const { return why_; }
  u64 detail() const { return detail_; }

 private:
  u32 UserIndex(u32 sgpr) const {
    return sgpr >= user_base_ && sgpr - user_base_ < user_count_
               ? sgpr - user_base_
               : kNone;
  }

  bool DecodeCallee(u64 address, Program& callee) {
    if (!address || (address & 3))
      return Fail("bad target");
    const auto* code = reinterpret_cast<const u32*>(address);
    const u32 dwords = ComputeCodeDwords(code);
    if (!dwords)
      return Fail("target not code");
    callee = Decode(code, dwords, true, true);
    if (callee.empty())
      return Fail("callee decode");
    const u32 length = callee.back().pc + callee.back().size;
    const u64 hash = HashDwords(code, length);
    out_->hash = hash::Fnv1a64Mix(out_->hash, address);
    out_->hash = hash::Fnv1a64Mix(out_->hash, hash);
    out_->callees.push_back({code, length, hash});
    static base::HashSet<u64> dumped;
    if (kDumpCallees && dumped.insert(address).second && dumped.size() <= 8) {
      for (u32 i = 0; i < length; i += 8) {
        base::String line;
        for (u32 k = i; k < i + 8 && k < length; k++)
          base::FormatTo(line, " {:08x}", code[k]);
        BASE_LOGI("rdnainline", "callee {:#x}+{:#x}:{}", address, i * 4,
                  line.c_str());
      }
    }
    return true;
  }

  // Emits `fn` at the end of the output. A callee's returns branch to the
  // instruction after its body, which is where its caller continues.
  bool Expand(const Program& fn, u32 depth) {
    if (fn.empty())
      return false;
    Program& out = out_->program;
    base::HashSet<u32> leaders;
    for (const Inst& inst : fn) {
      if (IsRelativeBranch(inst))
        leaders.insert(BranchTarget(inst));
      if (IsRelativeBranch(inst) || EndsFunction(inst) || IsSop1(inst, 0x21))
        leaders.insert(inst.pc + inst.size);
    }
    // A user-data register still holds its dispatch value at a block start
    // only if nothing earlier in program order, or inside a loop, wrote it.
    // Inside a callee nothing is known to hold user data.
    bool clobbered[128] = {};
    const auto clobber = [&](const Inst& inst) {
      for (const ScalarWrites::Range& range : PossibleScalarWrites(inst).range)
        for (u32 k = 0; k < range.count && range.first + k < 128; k++)
          clobbered[range.first + k] = true;
    };
    for (const Inst& inst : fn)
      if (IsRelativeBranch(inst) && BranchTarget(inst) <= inst.pc)
        for (const Inst& body : fn)
          if (body.pc >= BranchTarget(inst) && body.pc <= inst.pc)
            clobber(body);
    u32 source[128];
    const auto reset = [&] {
      for (u32 s = 0; s < 128; s++)
        source[s] = depth || clobbered[s] ? kNone : UserIndex(s);
    };
    reset();

    struct Fixup {
      u32 index;
      u32 target;
      bool ret;
    };
    base::Vector<Fixup> fixups;
    base::HashMap<u32, u32> moved;
    for (u32 n = 0; n < fn.size(); n++) {
      const Inst& inst = fn[n];
      if (leaders.contains(inst.pc))
        reset();
      moved[inst.pc] = next_pc_;
      if (IsSop1(inst, 0x1f) || IsSop1(inst, 0x22) ||
          (depth && inst.enc == Enc::kSopk && inst.opcode == 0x16))
        return Fail("getpc/rfe/call in callee");
      if (IsSop1(inst, 0x21) && !(depth && IsReturn(inst))) {
        const u32 src = inst.raw[0] & 0xff;
        if (depth >= kMaxDepth || src >= 127)
          return Fail("depth");
        const u32 lo = source[src], hi = source[src + 1];
        detail_ = u64{depth} << 56 | u64{inst.pc} << 32 | src;
        if (lo == kNone || hi != lo + 1)
          return Fail("target not from user data");
        out_->sources.push_back(lo);
        out_->sources.push_back(hi);
        const u64 target = user_data_[lo] | u64{user_data_[hi]} << 32;
        detail_ = target;
        Program callee;
        if (!DecodeCallee(target, callee) || !Expand(callee, depth + 1))
          return false;
        const u32 link = (inst.raw[0] >> 16) & 0x7f;
        if (link + 1 < 128)
          clobbered[link] = clobbered[link + 1] = true;
        reset();
        continue;
      }
      Inst emitted = inst;
      emitted.pc = next_pc_;
      if (depth && IsReturn(inst)) {
        if (n + 1 == fn.size())
          continue;
        emitted = Inst{};
        emitted.enc = Enc::kSopp;
        emitted.opcode = 0x02;
        emitted.raw[0] = 0xbf820000;
        emitted.pc = next_pc_;
        fixups.push_back({static_cast<u32>(out.size()), 0, true});
      } else if (IsRelativeBranch(inst)) {
        fixups.push_back(
            {static_cast<u32>(out.size()), BranchTarget(inst), false});
      }

      u32 copied[2] = {kNone, kNone};
      const u32 dst = (inst.raw[0] >> 16) & 0x7f, src = inst.raw[0] & 0xff;
      const bool mov32 = IsSop1(inst, 0x03), mov64 = IsSop1(inst, 0x04);
      if ((mov32 || mov64) && src + mov64 < 128) {
        copied[0] = source[src];
        if (mov64)
          copied[1] = source[src + 1];
      }
      for (const ScalarWrites::Range& range : PossibleScalarWrites(inst).range)
        for (u32 k = 0; k < range.count && range.first + k < 128; k++)
          source[range.first + k] = kNone;
      clobber(inst);
      if ((mov32 || mov64) && dst + mov64 < 128) {
        source[dst] = copied[0];
        if (mov64)
          source[dst + 1] = copied[1];
      }

      out.push_back(emitted);
      next_pc_ += emitted.size;
      if (next_pc_ > kMaxDwords)
        return Fail("size");
    }
    if (depth && !EndsFunction(fn.back()))
      return Fail("callee end");
    moved[fn.back().pc + fn.back().size] = next_pc_;
    for (const Fixup& fixup : fixups) {
      u32 target = next_pc_;
      if (!fixup.ret) {
        const auto it = moved.find(fixup.target);
        if (it == moved.end())
          return Fail("branch target");
        target = it->second;
      }
      Inst& branch = out[fixup.index];
      const i32 simm = static_cast<i32>(target) -
                       static_cast<i32>(branch.pc + branch.size);
      if (simm < -32768 || simm > 32767)
        return Fail("branch range");
      branch.raw[0] = (branch.raw[0] & 0xffff0000u) | (u32(simm) & 0xffff);
    }
    return true;
  }

  const u32* user_data_;
  u32 user_count_;
  u32 user_base_;
  bool Fail(const char* why) {
    why_ = why;
    return false;
  }

  InlinedCalls* out_ = nullptr;
  const char* why_ = "";
  u64 detail_ = 0;
  u32 next_pc_ = 0;
};

}  // namespace

bool HasIndirectCalls(const Program& program) {
  return base::AnyOf(program.begin(), program.end(),
                     [](const Inst& inst) { return IsSop1(inst, 0x21); });
}

InlinedCalls InlineCalls(const Program& program,
                         const u32* user_data,
                         u32 user_sgprs,
                         u32 user_sgpr_base) {
  InlinedCalls out;
  if (!user_data || !HasIndirectCalls(program))
    return out;
  Inliner inliner(user_data, user_sgprs, user_sgpr_base);
  out.ok = inliner.Run(program, out);
  if (!out.ok) {
    static base::HashSet<u64> reported;
    const u64 key = program.empty() ? 0 : program.front().raw[0] ^
                    (u64{user_data[0]} << 32) ^ program.size();
    if (reported.insert(key).second && reported.size() < 64)
      BASE_LOGI("rdnainline",
                "call inlining declined ({} insts): {} detail={:#x}",
                program.size(), inliner.why(), inliner.detail());
  }
  if (out.ok)
    out.program = ReachableProgram(out.program);
  base::Sort(out.sources.begin(), out.sources.end());
  out.sources.erase(base::Unique(out.sources.begin(), out.sources.end()),
                    out.sources.end());
  return out;
}

base::SharedPointer<const Program> CachedInlinedProgram(const u32* code,
                                                        u32 max_dwords,
                                                        const u32* user_data,
                                                        u32 user_sgprs,
                                                        u32 user_sgpr_base,
                                                        u64* calls_hash) {
  if (calls_hash)
    *calls_hash = 0;
  auto base = CachedReachableProgram(code, max_dwords);
  if (!user_data)
    return base;

  struct Variant {
    u64 key = 0;
    u64 generation = 0;
    InlinedCalls calls;
    base::SharedPointer<const Program> program;
  };
  struct Entry {
    base::SharedPointer<const Program> base;
    bool calls = false;
    base::Vector<u32> sources;
    base::Vector<Variant> variants;
  };
  static base::HashMap<u64, Entry> cache;
  static const guest::SessionReset reset_cache(
      [] { guest::ResetResource(cache); });

  const u64 address = reinterpret_cast<u64>(code);
  if (cache.size() > 16384 && cache.find(address) == cache.end())
    cache.clear();
  Entry& entry = cache[address];
  if (entry.base != base) {
    entry = {};
    entry.base = base;
    entry.calls = HasIndirectCalls(*base);
  }
  if (!entry.calls)
    return base;

  const u32 count = base::Min(user_sgprs, 32u);
  const auto key_of = [&] {
    u64 key = kHashSeed;
    key = hash::Fnv1a64Mix(key, u64{count} << 32 | user_sgpr_base);
    for (u32 source : entry.sources)
      key = hash::Fnv1a64Mix(key, source < count ? user_data[source] : 0);
    return key;
  };
  const u64 generation = ProgramGeneration();
  u64 key = key_of();
  for (u32 i = 0; i < entry.variants.size(); i++) {
    Variant& variant = entry.variants[i];
    if (variant.key != key)
      continue;
    bool fresh = variant.generation == generation;
    if (!fresh && variant.calls.ok) {
      fresh = true;
      for (const InlinedCalls::Callee& callee : variant.calls.callees)
        fresh = fresh && HashDwords(callee.code, callee.dwords) == callee.hash;
    }
    if (!fresh) {
      entry.variants.erase(entry.variants.begin() + i);
      break;
    }
    variant.generation = generation;
    if (calls_hash && variant.calls.ok)
      *calls_hash = variant.calls.hash;
    return variant.program;
  }

  Variant variant;
  variant.calls = InlineCalls(*base, user_data, user_sgprs, user_sgpr_base);
  variant.generation = generation;
  variant.program =
      variant.calls.ok
          ? base::MakeShared<const Program>(base::move(variant.calls.program))
          : base;
  variant.calls.program.clear();
  base::Vector<u32> sources = entry.sources;
  sources.insert(sources.end(), variant.calls.sources.begin(),
                 variant.calls.sources.end());
  base::Sort(sources.begin(), sources.end());
  sources.erase(base::Unique(sources.begin(), sources.end()), sources.end());
  if (sources != entry.sources || entry.variants.size() >= 16) {
    entry.sources = base::move(sources);
    entry.variants.clear();
    key = key_of();
  }
  variant.key = key;
  if (calls_hash && variant.calls.ok)
    *calls_hash = variant.calls.hash;
  entry.variants.push_back(base::move(variant));
  return entry.variants.back().program;
}

}  // namespace gpu::rdna
