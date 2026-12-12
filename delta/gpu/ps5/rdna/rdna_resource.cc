/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "gpu/ps5/rdna/rdna_resource.h"
#include "base/arch.h"
#include "guest/session.h"

#include "gpu/gcn/gcn_detile.h"
#include "gpu/guest_memory.h"
#include "gpu/ps5/rdna/rdna_inline.h"
#include "gpu/gcn/translate_options.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "base/algorithm.h"
#include "base/containers/array.h"
#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/pair.h"
#include "base/containers/vector.h"
#include "base/logging.h"
#include "base/math/value_bounds.h"
#include "base/memory/move.h"
#include "base/memory/shared_pointer.h"
#include "base/strings/xstring.h"
#include "options/options.h"

namespace {
DELTA_OPTION(bool, kDbg, "DELTA_AGC_RESTRACE", false);
DELTA_OPTION(bool, kGpuSwcensus, "DELTA_GPU_SWCENSUS", false);
DELTA_OPTION(bool, kGpuTexresolve, "DELTA_GPU_TEXRESOLVE", false);
}  // namespace

namespace gpu::rdna {
namespace {

using gpu::gcn::Enc;
using gpu::gcn::Inst;
using gpu::gcn::MimgBindingPlan;
using gpu::gcn::Program;
using gpu::gcn::TImage;

bool InGuest(u64 a) {
  return a >= 0x10000ull && a < 0x1000000000000ull;
}

bool GuestRange(u64 address, u64 bytes) {
  return bytes && InGuest(address) && bytes <= 0x1000000000000ull - address &&
         gpu::IsReadableRangeCached(address, bytes);
}

bool MimgArrayed(u32 dim) {
  return dim == 3 || dim == 5;
}

void Gfx10ImgFormat(u32 gfmt, u32& dfmt, u32& nfmt) {
  switch (gfmt) {
    case 1:
      dfmt = 1;
      nfmt = 0;
      break;
    case 2:
      dfmt = 1;
      nfmt = 1;
      break;
    case 5:
      dfmt = 1;
      nfmt = 4;
      break;
    case 6:
      dfmt = 1;
      nfmt = 5;
      break;
    case 7:
      dfmt = 2;
      nfmt = 0;
      break;
    case 11:
      dfmt = 2;
      nfmt = 4;
      break;
    case 12:
      dfmt = 2;
      nfmt = 5;
      break;
    case 13:
      dfmt = 2;
      nfmt = 7;
      break;
    case 14:
      dfmt = 3;
      nfmt = 0;
      break;
    case 18:
      dfmt = 3;
      nfmt = 4;
      break;
    case 20:
      dfmt = 4;
      nfmt = 4;
      break;
    case 21:
      dfmt = 4;
      nfmt = 5;
      break;
    case 22:
      dfmt = 4;
      nfmt = 7;
      break;
    case 23:
      dfmt = 5;
      nfmt = 0;
      break;
    case 27:
      dfmt = 5;
      nfmt = 4;
      break;
    case 28:
      dfmt = 5;
      nfmt = 5;
      break;
    case 29:
      dfmt = 5;
      nfmt = 7;
      break;
    case 36:
      dfmt = 6;
      nfmt = 7;
      break;
    case 43:
      dfmt = 7;
      nfmt = 7;
      break;
    case 44:
      dfmt = 8;
      nfmt = 0;
      break;
    case 50:
      dfmt = 9;
      nfmt = 0;
      break;
    case 56:
      dfmt = 10;
      nfmt = 0;
      break;
    case 62:
      dfmt = 11;
      nfmt = 4;
      break;
    case 63:
      dfmt = 11;
      nfmt = 5;
      break;
    case 64:
      dfmt = 11;
      nfmt = 7;
      break;
    case 65:
      dfmt = 12;
      nfmt = 0;
      break;
    case 69:
      dfmt = 12;
      nfmt = 4;
      break;
    case 70:
      dfmt = 12;
      nfmt = 5;
      break;
    case 71:
      dfmt = 12;
      nfmt = 7;
      break;
    case 74:
      dfmt = 13;
      nfmt = 7;
      break;
    case 75:
      dfmt = 14;
      nfmt = 4;
      break;
    case 76:
      dfmt = 14;
      nfmt = 5;
      break;
    case 77:
      dfmt = 14;
      nfmt = 7;
      break;
    case 57:
      dfmt = 10;
      nfmt = 1;
      break;
    case 60:
      dfmt = 10;
      nfmt = 4;
      break;
    case 61:
      dfmt = 10;
      nfmt = 5;
      break;
    case 130:
      dfmt = 10;
      nfmt = 9;
      break;
    case 132:
      dfmt = 34;
      nfmt = 7;
      break;
    case 134:
      dfmt = 17;
      nfmt = 0;
      break;
    case 169:
      dfmt = 35;
      nfmt = 0;
      break;
    case 170:
      dfmt = 35;
      nfmt = 9;
      break;
    case 171:
      dfmt = 36;
      nfmt = 0;
      break;
    case 172:
      dfmt = 36;
      nfmt = 9;
      break;
    case 173:
      dfmt = 37;
      nfmt = 0;
      break;
    case 174:
      dfmt = 37;
      nfmt = 9;
      break;
    case 175:
      dfmt = 38;
      nfmt = 0;
      break;
    case 176:
      dfmt = 38;
      nfmt = 1;
      break;
    case 177:
      dfmt = 39;
      nfmt = 0;
      break;
    case 178:
      dfmt = 39;
      nfmt = 1;
      break;
    case 179:
      dfmt = 40;
      nfmt = 0;
      break;
    case 180:
      dfmt = 40;
      nfmt = 1;
      break;
    case 181:
      dfmt = 41;
      nfmt = 0;
      break;
    case 182:
      dfmt = 41;
      nfmt = 9;
      break;
    default:
      dfmt = 0;
      nfmt = 0;
      break;
  }
}

DELTA_OPTION(bool, kResolveMemo, "DELTA_GPU_RESOLVE_MEMO", true);
DELTA_OPTION(bool, kResolveMemoStats, "DELTA_GPU_RESOLVE_MEMO_STATS", false);

struct ReplayLoad {
  u64 address = 0;
  u32 dwords = 0;
  u32 values[16] = {};
};

bool IsBitSet(u32 op) {
  return op >= 0x1b && op <= 0x1e;
}

bool Sop1Exact(u32 op) {
  return op == 0x03 || op == 0x04 || op == 0x0b || op == 0x0c || IsBitSet(op);
}

u32 ReverseBits(u32 word) {
  u32 reversed = 0;
  for (u32 i = 0; i < 32; i++) {
    reversed = (reversed << 1) | (word & 1);
    word >>= 1;
  }
  return reversed;
}

struct ScalarEval {
  static constexpr u32 kRegs = 136;
  base::Vector<ReplayLoad>* loads = nullptr;
  u32 sgpr[kRegs] = {};
  bool known[kRegs] = {};
  bool scc = false;
  bool scc_known = false;
  u64 code_addr = 0;

  ScalarEval(const u32* user_data,
             u32 user_sgprs,
             u32 user_sgpr_base,
             u64 system_user_data_addr = 0) {
    const u32 count = base::Min(user_sgprs, 32u);
    for (u32 i = 0; i < count && user_sgpr_base + i < kRegs; i++) {
      sgpr[user_sgpr_base + i] = user_data[i];
      known[user_sgpr_base + i] = true;
    }
    if (user_sgpr_base == 8) {
      sgpr[3] = 0x0101;
      known[3] = true;
      if (system_user_data_addr || user_sgprs >= 2) {
        sgpr[0] = system_user_data_addr
                      ? static_cast<u32>(system_user_data_addr)
                      : user_data[0];
        sgpr[1] = system_user_data_addr
                      ? static_cast<u32>(system_user_data_addr >> 32)
                      : user_data[1];
        known[0] = known[1] = true;
      }
    }
    sgpr[126] = 1;
    sgpr[127] = 0;
    known[126] = known[127] = true;
  }

  bool AllKnown(u32 s, u32 n) const {
    if (s + n > kRegs)
      return false;
    for (u32 i = 0; i < n; i++)
      if (!known[s + i])
        return false;
    return true;
  }
  u64 Ptr(u32 s) const {
    return sgpr[s] | (static_cast<u64>(sgpr[s + 1] & 0xFFFF) << 32);
  }
  void Set(u32 s, u32 value) {
    if (s < kRegs) {
      sgpr[s] = value;
      known[s] = true;
      src_addr[s] = 0;
    }
  }
  u32 cur_pc = 0;
  u32 clear_pc[kRegs] = {};
  u64 src_addr[kRegs] = {};
  void Clear(u32 s) {
    if (s < kRegs) {
      known[s] = false;
      clear_pc[s] = cur_pc;
      src_addr[s] = 0;
    }
  }
  void SetDest(u32 base, u32 offset, u32 value) {
    if (base != 125)
      Set(base + offset, value);
  }
  void ClearDest(u32 base, u32 offset) {
    if (base != 125)
      Clear(base + offset);
  }

  bool Source(u32 field, u32 literal, u32& value) const {
    if (field == 125) {
      value = 0;
      return true;
    }
    if (field <= 127) {
      if (!known[field])
        return false;
      value = sgpr[field];
      return true;
    }
    if (field == 128)
      value = 0;
    else if (field >= 129 && field <= 192)
      value = field - 128;
    else if (field >= 193 && field <= 208)
      value = static_cast<u32>(-static_cast<i32>(field - 192));
    else if (field == 240)
      value = 0x3f000000u;
    else if (field == 241)
      value = 0xbf000000u;
    else if (field == 242)
      value = 0x3f800000u;
    else if (field == 243)
      value = 0xbf800000u;
    else if (field == 244)
      value = 0x40000000u;
    else if (field == 245)
      value = 0xc0000000u;
    else if (field == 246)
      value = 0x40800000u;
    else if (field == 247)
      value = 0xc0800000u;
    else if (field == 255)
      value = literal;
    else
      return false;
    return true;
  }
  bool SourceHi(u32 field, u32& value) const {
    if (field == 125) {
      value = 0;
      return true;
    }
    if (field <= 126)
      return Source(field + 1, 0, value);
    value = 0;
    return true;
  }

  base::HashMap<u32, u32> spills;

  void Step(const Inst& inst, u32 spill = ~0u) {
    cur_pc = inst.pc;
    if (inst.enc == Enc::kVop3 && inst.opcode == 0x361) {
      u32 value;
      if (spill != ~0u && Source(inst.raw[1] & 0x1ff, inst.literal, value))
        spills[spill] = value;
      return;
    }
    if (inst.enc == Enc::kVop3 && inst.opcode == 0x360) {
      const u32 dst = inst.raw[0] & 0xff;
      if (const auto it = spills.find(spill); it != spills.end())
        SetDest(dst, 0, it->second);
      else
        ClearDest(dst, 0);
      return;
    }
    if (inst.enc == Enc::kSop1) {
      const u32 sdst = (inst.raw[0] >> 16) & 0x7F, ssrc = inst.raw[0] & 0xFF;
      if (inst.opcode == 0x03 || inst.opcode == 0x0b) {
        u32 value;
        if (Source(ssrc, inst.literal, value))
          SetDest(sdst, 0, inst.opcode == 0x0b ? ReverseBits(value) : value);
        else
          ClearDest(sdst, 0);
      } else if (inst.opcode == 0x04 || inst.opcode == 0x0c) {
        u32 lo, hi;
        if (Source(ssrc, inst.literal, lo) && SourceHi(ssrc, hi)) {
          SetDest(sdst, 0, inst.opcode == 0x0c ? ReverseBits(hi) : lo);
          SetDest(sdst, 1, inst.opcode == 0x0c ? ReverseBits(lo) : hi);
        } else {
          ClearDest(sdst, 0);
          ClearDest(sdst, 1);
        }
      } else if (IsBitSet(inst.opcode)) {
        const u32 count = Sop1WriteDwords(inst.opcode);
        u32 index;
        if (Source(ssrc, inst.literal, index)) {
          const u32 word = (index >> 5) & (count - 1);
          const u32 bit = 1u << (index & 31);
          if (known[sdst + word]) {
            const u32 old = sgpr[sdst + word];
            SetDest(sdst, word, inst.opcode <= 0x1c ? old & ~bit : old | bit);
          }
        } else {
          for (u32 i = 0; i < count; i++)
            ClearDest(sdst, i);
        }
      } else if (inst.opcode == 0x1F && code_addr) {
        const u64 next = code_addr + static_cast<u64>(inst.pc + 1) * 4;
        SetDest(sdst, 0, static_cast<u32>(next));
        SetDest(sdst, 1, static_cast<u32>(next >> 32));
      } else {
        const u32 dwords = Sop1WriteDwords(inst.opcode);
        for (u32 i = 0; i < dwords; i++)
          ClearDest(sdst, i);
      }
      return;
    }
    if (inst.enc == Enc::kSop2) {
      const u32 sdst = (inst.raw[0] >> 16) & 0x7F;
      if (inst.opcode == 0x0A || inst.opcode == 0x0B) {
        if (!scc_known) {
          if (kDbg) {
            static int n = 0;
            if (n++ < 20)
              BASE_LOGI("restrace", "cselect pc={:#x} clears s{} (scc unknown)",
                        inst.pc, sdst);
          }
          ClearDest(sdst, 0);
          if (inst.opcode == 0x0B)
            ClearDest(sdst, 1);
          return;
        }
        const u32 source = scc ? inst.raw[0] & 0xFF : (inst.raw[0] >> 8) & 0xFF;
        u32 value;
        if (Source(source, inst.literal, value)) {
          SetDest(sdst, 0, value);
        } else {
          if (kDbg) {
            static int n = 0;
            if (n++ < 20)
              BASE_LOGI("restrace",
                        "cselect pc={:#x} s{} <- src{} UNKNOWN "
                        "(scc={})",
                        inst.pc, sdst, source, (int)scc);
          }
          ClearDest(sdst, 0);
        }
        if (inst.opcode == 0x0B) {
          if (SourceHi(source, value))
            SetDest(sdst, 1, value);
          else
            ClearDest(sdst, 1);
        }
        return;
      }
      u32 a, b;
      if (!Source(inst.raw[0] & 0xFF, inst.literal, a) ||
          !Source((inst.raw[0] >> 8) & 0xFF, inst.literal, b)) {
        ClearDest(sdst, 0);
        if (DecodeScalarWrite(inst).count == 2)
          ClearDest(sdst, 1);
        scc_known = false;
        return;
      }
      if (inst.opcode == 0x29 || inst.opcode == 0x2A) {
        u32 a_hi;
        if (!SourceHi(inst.raw[0] & 0xFF, a_hi)) {
          ClearDest(sdst, 0);
          ClearDest(sdst, 1);
          scc_known = false;
          return;
        }
        const u64 wide = a | (static_cast<u64>(a_hi) << 32);
        const u32 off = b & 0x3F, width = (b >> 16) & 0x7F;
        u64 r = 0;
        if (width) {
          r = wide >> off;
          if (width < 64)
            r &= (u64{1} << width) - 1;
          if (inst.opcode == 0x2A && width < 64 &&
              (r & (u64{1} << (width - 1))))
            r |= ~((u64{1} << width) - 1);
        }
        SetDest(sdst, 0, static_cast<u32>(r));
        SetDest(sdst, 1, static_cast<u32>(r >> 32));
        scc = r != 0;
        scc_known = true;
        return;
      }
      if (inst.opcode == 0x1F || inst.opcode == 0x21 || inst.opcode == 0x23) {
        u32 a_hi;
        if (!SourceHi(inst.raw[0] & 0xFF, a_hi)) {
          ClearDest(sdst, 0);
          ClearDest(sdst, 1);
          scc_known = false;
          return;
        }
        const u64 wide = a | (static_cast<u64>(a_hi) << 32);
        const u32 n = b & 63;
        const u64 r = inst.opcode == 0x1F ? wide << n
                      : inst.opcode == 0x21
                          ? wide >> n
                          : static_cast<u64>(static_cast<i64>(wide) >> n);
        SetDest(sdst, 0, static_cast<u32>(r));
        SetDest(sdst, 1, static_cast<u32>(r >> 32));
        scc = r != 0;
        scc_known = true;
        return;
      }
      u32 value;
      bool carry = false, carry_known = false;
      switch (inst.opcode) {
        case 0x00:
          value = a + b;
          carry = (static_cast<u64>(a) + b) >> 32;
          carry_known = true;
          break;
        case 0x01:
          value = a - b;
          carry = b > a;
          carry_known = true;
          break;
        case 0x04:
        case 0x05: {
          if (!scc_known) {
            ClearDest(sdst, 0);
            return;
          }
          const u64 c = scc ? 1 : 0;
          if (inst.opcode == 0x04) {
            const u64 wide = static_cast<u64>(a) + b + c;
            value = static_cast<u32>(wide);
            carry = wide >> 32;
          } else {
            value = a - b - static_cast<u32>(c);
            carry = static_cast<u64>(b) + c > a;
          }
          carry_known = true;
          break;
        }
        case 0x02:
          value = a + b;
          break;
        case 0x03:
          value = a - b;
          break;
        case 0x0e:
          value = a & b;
          break;
        case 0x10:
          value = a | b;
          break;
        case 0x12:
          value = a ^ b;
          break;
        case 0x14:
          value = a & ~b;
          break;
        case 0x16:
          value = a | ~b;
          break;
        case 0x18:
          value = ~(a & b);
          break;
        case 0x1a:
          value = ~(a | b);
          break;
        case 0x1c:
          value = ~(a ^ b);
          break;
        case 0x1e:
          value = a << (b & 31);
          break;
        case 0x20:
          value = a >> (b & 31);
          break;
        case 0x22:
          value = static_cast<u32>(static_cast<i32>(a) >> (b & 31));
          break;
        case 0x26:
          value = a * b;
          break;
        case 0x27: {
          const u32 offset = b & 31;
          const u32 width = (b >> 16) & 0x7F;
          value = width >= 32 - offset
                      ? a >> offset
                      : (a >> offset) & ((u32{1} << width) - 1);
          break;
        }
        case 0x2e:
        case 0x2f:
        case 0x30:
        case 0x31:
          value = (a << (inst.opcode - 0x2d)) + b;
          break;
        case 0x32:
          value = (a & 0xffff) | (b << 16);
          break;
        case 0x33:
          value = (a & 0xffff) | (b & 0xffff0000u);
          break;
        case 0x34:
          value = (a >> 16) | (b & 0xffff0000u);
          break;
        default:
          ClearDest(sdst, 0);
          if (inst.opcode == 0x0B || inst.opcode == 0x29 ||
              (inst.opcode >= 0x0F && inst.opcode <= 0x23 && (inst.opcode & 1)))
            ClearDest(sdst, 1);
          scc_known = false;
          return;
      }
      SetDest(sdst, 0, value);
      if (inst.opcode <= 0x05 || (inst.opcode >= 0x2f && inst.opcode <= 0x32))
        scc_known = false;
      if (carry_known) {
        scc = carry;
        scc_known = true;
      }
      switch (inst.opcode) {
        case 0x0e:
        case 0x10:
        case 0x12:
        case 0x14:
        case 0x16:
        case 0x18:
        case 0x1a:
        case 0x1c:
        case 0x1e:
        case 0x20:
        case 0x22:
        case 0x27:
          scc = value != 0;
          scc_known = true;
          break;
      }
      return;
    }
    if (inst.enc == Enc::kSopk) {
      const u32 sdst = (inst.raw[0] >> 16) & 0x7F;
      const u32 imm = inst.raw[0] & 0xFFFF;
      const u32 simm =
          static_cast<u32>(static_cast<i32>(static_cast<i16>(imm)));
      if (inst.opcode == 0x00) {
        SetDest(sdst, 0, simm);
      } else if (inst.opcode == 0x02) {
        if (!scc_known)
          ClearDest(sdst, 0);
        else if (scc)
          SetDest(sdst, 0, simm);
      } else if (inst.opcode >= 0x03 && inst.opcode <= 0x0E) {
        u32 value;
        if (!Source(sdst, 0, value)) {
          scc_known = false;
          return;
        }
        const i32 a = static_cast<i32>(value);
        const i32 b = static_cast<i32>(simm);
        switch (inst.opcode) {
          case 0x03:
            scc = a == b;
            break;
          case 0x04:
            scc = a != b;
            break;
          case 0x05:
            scc = a > b;
            break;
          case 0x06:
            scc = a >= b;
            break;
          case 0x07:
            scc = a < b;
            break;
          case 0x08:
            scc = a <= b;
            break;
          case 0x09:
            scc = value == imm;
            break;
          case 0x0A:
            scc = value != imm;
            break;
          case 0x0B:
            scc = value > imm;
            break;
          case 0x0C:
            scc = value >= imm;
            break;
          case 0x0D:
            scc = value < imm;
            break;
          case 0x0E:
            scc = value <= imm;
            break;
        }
        scc_known = true;
      } else if (inst.opcode == 0x0F || inst.opcode == 0x10) {
        u32 value;
        if (Source(sdst, 0, value))
          SetDest(sdst, 0, inst.opcode == 0x0F ? value + simm : value * simm);
        if (inst.opcode == 0x0F)
          scc_known = false;
      } else if (inst.opcode == 0x12) {
        SetDest(sdst, 0, 0);
      }
      return;
    }
    if (inst.enc == Enc::kSopc) {
      u32 a, b;
      if (!Source(inst.raw[0] & 0xFF, inst.literal, a) ||
          !Source((inst.raw[0] >> 8) & 0xFF, inst.literal, b)) {
        scc_known = false;
        return;
      }
      switch (inst.opcode) {
        case 0x00:
        case 0x06:
          scc = a == b;
          break;
        case 0x01:
        case 0x07:
          scc = a != b;
          break;
        case 0x02:
          scc = static_cast<i32>(a) > static_cast<i32>(b);
          break;
        case 0x03:
          scc = static_cast<i32>(a) >= static_cast<i32>(b);
          break;
        case 0x04:
          scc = static_cast<i32>(a) < static_cast<i32>(b);
          break;
        case 0x05:
          scc = static_cast<i32>(a) <= static_cast<i32>(b);
          break;
        case 0x08:
          scc = a > b;
          break;
        case 0x09:
          scc = a >= b;
          break;
        case 0x0a:
          scc = a < b;
          break;
        case 0x0b:
          scc = a <= b;
          break;
        case 0x0c:
          scc = ((a >> (b & 31)) & 1) == 0;
          break;
        case 0x0d:
          scc = ((a >> (b & 31)) & 1) != 0;
          break;
        case 0x12:
        case 0x13: {
          u32 a_hi, b_hi;
          if (!SourceHi(inst.raw[0] & 0xFF, a_hi) ||
              !SourceHi((inst.raw[0] >> 8) & 0xFF, b_hi)) {
            scc_known = false;
            return;
          }
          const bool equal = a == b && a_hi == b_hi;
          scc = inst.opcode == 0x12 ? equal : !equal;
          break;
        }
        default:
          scc_known = false;
          return;
      }
      scc_known = true;
      return;
    }
    if (inst.enc != Enc::kSmrd)
      return;
    const Smem smem = DecodeSmem(inst);
    const u32 dwords = SmemLoadCount(smem.op);
    if (!dwords)
      return;
    const bool buffer = smem.op >= 0x08;
    const bool base_known = AllKnown(smem.sbase, buffer ? 4 : 2);
    const u64 base = base_known ? Ptr(smem.sbase) : 0;
    u32 soffset = 0;
    const bool offset_known = Source(smem.soffset, 0, soffset);
    const i64 immediate = buffer ? static_cast<i64>(inst.raw[1] & 0xFFFFF)
                                 : static_cast<i64>(smem.offset);
    const i64 byte_offset =
        static_cast<i64>(soffset & ~3u) + (immediate & ~i64{3});
    for (u32 i = 0; i < dwords; i++)
      ClearDest(smem.sdst, i);
    if (!base_known || !offset_known || byte_offset < 0 ||
        static_cast<u64>(byte_offset) > UINT64_MAX - base) {
      if (kDbg) {
        static int n = 0;
        if (n++ < 24)
          BASE_LOGI("restrace",
                    "smem pc={:#x} -> s{}..{} SKIPPED sbase=s{} known={}{} "
                    "clearedby={:#x}/{:#x} vals={:08x}/{:08x} off_known={}",
                    inst.pc, smem.sdst, smem.sdst + dwords - 1, smem.sbase,
                    (int)known[smem.sbase], (int)known[smem.sbase + 1],
                    clear_pc[smem.sbase], clear_pc[smem.sbase + 1],
                    sgpr[smem.sbase], sgpr[smem.sbase + 1], (int)offset_known);
      }
      return;
    }
    const u64 address = base + static_cast<u64>(byte_offset);
    if (!GuestRange(address, static_cast<u64>(dwords) * 4)) {
      if (kDbg) {
        static int n = 0;
        if (n++ < 24)
          BASE_LOGI("restrace",
                    "smem pc={:#x} -> s{}..{} UNMAPPED addr={:#x} ({} dwords)",
                    inst.pc, smem.sdst, smem.sdst + dwords - 1, address,
                    dwords);
      }
      return;
    }
    if (gpu::gcn::g_flush_guest_range)
      gpu::gcn::g_flush_guest_range(address, static_cast<u64>(dwords) * 4);
    const auto* src = reinterpret_cast<const u32*>(address);
    for (u32 i = 0; i < dwords; i++) {
      SetDest(smem.sdst, i, src[i]);
      if (smem.sdst != 125 && smem.sdst + i < kRegs)
        src_addr[smem.sdst + i] = address + i * 4;
    }
    if (loads) {
      ReplayLoad& load = loads->emplace_back();
      load.address = address;
      load.dwords = base::Min(dwords, 16u);
      std::memcpy(load.values, src, load.dwords * 4);
    }
  }
};

int BranchKind(const Inst& inst) {
  if (inst.enc == Enc::kSopk)
    return inst.opcode == 0x16 || inst.opcode == 0x1b || inst.opcode == 0x1c
               ? 2
               : 0;
  if (inst.enc == Enc::kSop1)
    return inst.opcode >= 0x20 && inst.opcode <= 0x22 ? 4 : 0;
  if (inst.enc != Enc::kSopp)
    return 0;
  switch (inst.opcode) {
    case 0x01:
    case 0x1b:
    case 0x1e:
    case 0x1f:
      return 3;
    case 0x02:
      return 1;
    case 0x04:
    case 0x05:
    case 0x06:
    case 0x07:
    case 0x08:
    case 0x09:
    case 0x17:
    case 0x18:
    case 0x19:
    case 0x1a:
      return 2;
    default:
      return 0;
  }
}

// Index of the first instruction at or past branch `i`'s target; a binary
// search when the program is in pc order, as decoded programs are.
class BranchTargets {
 public:
  explicit BranchTargets(const Program& program) : program_(program) {
    for (u32 i = 1; i < program.size() && sorted_; i++)
      sorted_ = program[i - 1].pc <= program[i].pc;
  }

  u32 operator()(u32 i) const {
    const i32 simm = static_cast<i16>(program_[i].raw[0] & 0xFFFF);
    const i64 target = static_cast<i64>(program_[i].pc) +
                       static_cast<i64>(program_[i].size) + simm;
    const u32 n = static_cast<u32>(program_.size());
    if (sorted_) {
      const Inst* at = base::LowerBound(
          program_.data(), program_.data() + n, target,
          [](const Inst& inst, i64 v) {
            return static_cast<i64>(inst.pc) < v;
          });
      return static_cast<u32>(at - program_.data());
    }
    for (u32 j = 0; j < n; j++)
      if (static_cast<i64>(program_[j].pc) >= target)
        return j;
    return n;
  }

 private:
  const Program& program_;
  bool sorted_ = true;
};

u32 Sop2WriteDwords(u32 op) {
  if (op <= 0x0A || op == 0x26 || op == 0x27 || op == 0x28 || op == 0x2c ||
      (op >= 0x2e && op <= 0x37))
    return 1;
  if (op >= 0x0e && op <= 0x28)
    return (op & 1) ? 2u : 1u;
  return 2;
}

bool Sop2Exact(u32 op, bool scc_trusted) {
  if (op == 0x0A || op == 0x0B || op == 0x04 || op == 0x05)
    return scc_trusted;
  switch (op) {
    case 0x00:
    case 0x01:
    case 0x02:
    case 0x03:
    case 0x0E:
    case 0x10:
    case 0x12:
    case 0x14:
    case 0x16:
    case 0x18:
    case 0x1A:
    case 0x1C:
    case 0x1E:
    case 0x1F:
    case 0x20:
    case 0x21:
    case 0x22:
    case 0x23:
    case 0x26:
    case 0x27:
    case 0x29:
    case 0x2A:
    case 0x2E:
    case 0x2F:
    case 0x30:
    case 0x31:
    case 0x32:
    case 0x33:
    case 0x34:
      return true;
    default:
      return false;
  }
}

bool Vop3HasSdst(u32 op) {
  return op == 0x128 || op == 0x129 || op == 0x12A || op == 0x30F ||
         op == 0x310 || op == 0x319 || op == 0x16D || op == 0x16E ||
         op == 0x176 || op == 0x177;
}

bool WritesSccUnmodelled(const Inst& inst) {
  return inst.enc == Enc::kSop1 && !Sop1Exact(inst.opcode);
}

bool RestoresScc(const Inst& inst) {
  if (inst.enc == Enc::kSopc)
    return true;
  if (inst.enc == Enc::kSop2)
    return inst.opcode != 0x0A && inst.opcode != 0x0B;
  if (inst.enc == Enc::kSopk)
    return inst.opcode >= 0x03 && inst.opcode <= 0x0F;
  return false;
}

}  // namespace

ScalarWrites PossibleScalarWrites(const Inst& inst,
                                  bool scc_trusted,
                                  bool wave32) {
  const u32 mask_words = wave32 ? 1 : 2;
  const u32 w = inst.raw[0], w1 = inst.raw[1];
  switch (inst.enc) {
    case Enc::kSmrd: {
      const Smem smem = DecodeSmem(inst);
      const u32 n = SmemLoadCount(smem.op);
      return {{{smem.sdst, n ? n : 2u, n != 0}}};
    }
    case Enc::kSop1:
      return {{{(w >> 16) & 0x7F, Sop1WriteDwords(inst.opcode),
                Sop1Exact(inst.opcode)}}};
    case Enc::kSop2:
      return {{{(w >> 16) & 0x7F, Sop2WriteDwords(inst.opcode),
                Sop2Exact(inst.opcode, scc_trusted)}}};
    case Enc::kSopk: {
      const u32 sdst = (w >> 16) & 0x7F;
      if (inst.opcode == 0x16)
        return {{{sdst, 2, false}}};
      const bool exact = inst.opcode == 0x00 || inst.opcode == 0x0F ||
                         inst.opcode == 0x10 ||
                         (inst.opcode == 0x02 && scc_trusted);
      if (exact || inst.opcode == 0x02 || inst.opcode == 0x12)
        return {{{sdst, 1, exact}}};
      return {};
    }
    case Enc::kVop1:
      if (inst.opcode == 0x02)
        return {{{(w >> 17) & 0xFF, 1, false}}};
      return {};
    case Enc::kVop2:
      if (inst.opcode >= 0x28 && inst.opcode <= 0x2A)
        return {{{106, mask_words, false}}};
      return {};
    case Enc::kVopc:
      if (inst.opcode & 0x10)
        return {{{126, mask_words, false}}};
      if (inst.extension == gpu::gcn::InstExtension::kSdwa && (w1 & 0x8000))
        return {{{(w1 >> 8) & 0x7F, mask_words, false}}};
      return {{{106, mask_words, false}}};
    case Enc::kVop3: {
      ScalarWrites out;
      if (inst.opcode < 0x100)
        out.range[0] = {(inst.opcode & 0x10) ? 126u : w & 0xFF, mask_words,
                        false};
      else if (inst.opcode == 0x182 || inst.opcode == 0x360)
        out.range[0] = {w & 0xFF, 1, false};
      if (Vop3HasSdst(inst.opcode))
        out.range[1] = {(w >> 8) & 0x7F, mask_words, false};
      return out;
    }
    default:
      return {};
  }
}

ScalarReplayPlan::Loss ScalarReplayPlan::LossAt(u32 sgpr,
                                                u32 dwords,
                                                u32 use_index) const {
  if (sgpr + dwords > kRegs)
    return kUnmodelled;
  if (sgpr < 128 && sgpr + dwords > 126)
    return kUnmodelled;
  const auto skippable = [&](u32 write) {
    if (!Dominates(write, use_index))
      return kConditional;
    for (const BackEdge& edge : back_edges)
      if (edge.target <= write && write <= edge.source) {
        for (const Write* w = FirstWriteAt(write);
             w != writes.data() + writes.size() && w->index == write; ++w)
          if (w->loop_invariant)
            return kCovered;
        return kLoopBody;
      }
    return kCovered;
  };
  const auto carried = [&](u32 write, const Write* last) {
    for (const BackEdge& edge : back_edges) {
      if (edge.target > use_index || edge.source < write)
        continue;
      const bool killed = last && last->index >= edge.target &&
                          Dominates(last->index, use_index);
      if (!killed)
        return true;
    }
    return false;
  };

  Loss worst = kCovered;
  const auto note = [&](Loss loss) { worst = base::Max(worst, loss); };
  for (u32 reg = sgpr; reg < sgpr + dwords; reg++) {
    const Write* last = nullptr;
    for (u32 w : reg_writes[reg])
      if (writes[w].index < use_index)
        last = &writes[w];
    for (u32 w : reg_writes[reg]) {
      const Write& write = writes[w];
      if (write.index >= use_index && (indirect || carried(write.index, last)))
        note(kLoopCarried);
    }
    if (!last)
      continue;
    if (!last->exact)
      note(kUnmodelled);
    else if (indirect)
      note(kConditional);
    else
      note(skippable(last->index));
  }
  return worst;
}

bool ScalarSourceRegs(const Inst& inst, u32 out[6], u32& n) {
  n = 0;
  const auto add = [&](u32 reg) {
    if (reg < ScalarReplayPlan::kRegs && n < 6)
      out[n++] = reg;
  };
  switch (inst.enc) {
    case Enc::kSmrd: {
      const Smem smem = DecodeSmem(inst);
      add(smem.sbase);
      add(smem.sbase + 1);
      if (smem.soffset < 102)
        add(smem.soffset);
      return true;
    }
    case Enc::kSop1: {
      if (IsBitSet(inst.opcode)) {
        const u32 sdst = (inst.raw[0] >> 16) & 0x7F;
        for (u32 i = 0; i < Sop1WriteDwords(inst.opcode); i++)
          add(sdst + i);
      }
      const u32 ssrc = inst.raw[0] & 0xFF;
      if (ssrc < 102) {
        add(ssrc);
        add(ssrc + 1);
      }
      return true;
    }
    case Enc::kSop2: {
      const u32 ssrc0 = inst.raw[0] & 0xFF;
      const u32 ssrc1 = (inst.raw[0] >> 8) & 0xFF;
      for (u32 ssrc : {ssrc0, ssrc1})
        if (ssrc < 102) {
          add(ssrc);
          add(ssrc + 1);
        }
      return true;
    }
    case Enc::kSopk:
      add((inst.raw[0] >> 16) & 0x7F);
      return true;
    default:
      return false;
  }
}

bool ScalarReplayPlan::Dominates(u32 write_index, u32 use_index) const {
  if (write_index >= block_of.size() || use_index >= block_of.size())
    return false;
  const u32 write_block = block_of[write_index];
  const u32 use_block = block_of[use_index];
  if (write_block == use_block)
    return write_index <= use_index;
  for (u32 block = use_block;;) {
    if (block == write_block)
      return true;
    const u32 next = idom[block];
    if (next == block || next == kNoBlock)
      return false;
    block = next;
  }
}

// A sibling branch can reuse the descriptor registers and jump over the
// store. Find an earlier image instruction that sees the store's descriptor
// even in straight-line replay. Only consider acyclic control flow.
u32 ScalarReplayPlan::ReachingImageUse(const Program& program,
                                       u32 sgpr,
                                       u32 use_index) const {
  if (indirect || !back_edges.empty())
    return use_index;
  const BranchTargets target(program);
  base::Vector<bool> reaches(program.size(), false);
  reaches[use_index] = true;
  for (u32 i = use_index; i-- > 0;) {
    const Inst& inst = program[i];
    const int kind = BranchKind(inst);
    reaches[i] = (kind == 0 || kind == 2) && reaches[i + 1];
    if (kind == 1 || kind == 2) {
      const u32 dest = target(i);
      reaches[i] = reaches[i] || (dest <= use_index && reaches[dest]);
    }
    if (!reaches[i])
      continue;
    for (const auto& w : PossibleScalarWrites(inst).range)
      if (w.count && w.first < sgpr + 8 && w.first + w.count > sgpr)
        return use_index;
    if (inst.enc == Enc::kMimg && !(inst.raw[0] & 0x8000) &&
        ((inst.raw[1] >> 16) & 31) * 4 == sgpr && Dominates(i, use_index) &&
        Covers(sgpr, 8, i))
      return i;
  }
  return use_index;
}

const ScalarReplayPlan::Write* ScalarReplayPlan::FirstWriteAt(
    u32 index) const {
  return base::LowerBound(
      writes.data(), writes.data() + writes.size(), index,
      [](const Write& write, u32 v) { return write.index < v; });
}

void BuildBlockDominators(const Program& program, ScalarReplayPlan& plan) {
  const u32 n = static_cast<u32>(program.size());
  if (!n)
    return;
  base::Vector<u8> leader(n, 0);
  leader[0] = 1;
  for (u32 target : plan.targets)
    if (target < n)
      leader[target] = 1;
  for (u32 i = 0; i + 1 < n; i++)
    if (BranchKind(program[i]) != 0)
      leader[i + 1] = 1;

  const BranchTargets branch_target(program);
  plan.block_of.assign(n, 0);
  base::Vector<u32> start;
  for (u32 i = 0; i < n; i++) {
    if (leader[i])
      start.push_back(i);
    plan.block_of[i] = static_cast<u32>(start.size() - 1);
  }
  const u32 blocks = static_cast<u32>(start.size());
  base::Vector<base::Vector<u32>> preds(blocks);
  for (u32 b = 0; b < blocks; b++) {
    const u32 last = (b + 1 < blocks ? start[b + 1] : n) - 1;
    const int kind = BranchKind(program[last]);
    if (kind == 1 || kind == 2) {
      const u32 target = branch_target(last);
      if (target < n)
        preds[plan.block_of[target]].push_back(b);
    }
    if ((kind == 0 || kind == 2) && last + 1 < n)
      preds[plan.block_of[last + 1]].push_back(b);
  }

  plan.idom.assign(blocks, ScalarReplayPlan::kNoBlock);
  plan.idom[0] = 0;
  const auto intersect = [&](u32 a, u32 b) {
    while (a != b) {
      while (a > b) {
        const u32 next = plan.idom[a];
        if (next == a || next == ScalarReplayPlan::kNoBlock)
          return b;
        a = next;
      }
      while (b > a) {
        const u32 next = plan.idom[b];
        if (next == b || next == ScalarReplayPlan::kNoBlock)
          return a;
        b = next;
      }
    }
    return a;
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (u32 b = 1; b < blocks; b++) {
      u32 candidate = ScalarReplayPlan::kNoBlock;
      for (u32 pred : preds[b]) {
        if (plan.idom[pred] == ScalarReplayPlan::kNoBlock)
          continue;
        candidate = candidate == ScalarReplayPlan::kNoBlock
                        ? pred
                        : intersect(pred, candidate);
      }
      if (candidate != ScalarReplayPlan::kNoBlock &&
          plan.idom[b] != candidate) {
        plan.idom[b] = candidate;
        changed = true;
      }
    }
  }
}

void MarkLoopInvariantWrites(const Program& program, ScalarReplayPlan& plan) {
  for (ScalarReplayPlan::Write& write : plan.writes) {
    u32 begin = 0, end = 0;
    bool in_loop = false;
    for (const ScalarReplayPlan::BackEdge& edge : plan.back_edges)
      if (edge.target <= write.index && write.index <= edge.source) {
        begin = in_loop ? base::Min(begin, edge.target) : edge.target;
        end = in_loop ? base::Max(end, edge.source) : edge.source;
        in_loop = true;
      }
    if (!in_loop || write.index >= program.size())
      continue;
    u32 reads[6], n = 0;
    if (!ScalarSourceRegs(program[write.index], reads, n))
      continue;
    bool invariant = true;
    for (const ScalarReplayPlan::Write* other = plan.FirstWriteAt(begin);
         other != plan.writes.data() + plan.writes.size() &&
         other->index <= end;
         ++other) {
      for (u32 i = 0; i < n && invariant; i++)
        if (reads[i] >= other->first && reads[i] < other->first + other->count)
          invariant = false;
      if (!invariant)
        break;
    }
    write.loop_invariant = invariant;
  }
}

ScalarReplayPlan PlanScalarReplay(const Program& program, bool wave32) {
  ScalarReplayPlan plan;
  const BranchTargets branch_target(program);
  bool scc_trusted = true;
  u32 index = 0;
  for (const Inst& inst : program) {
    const int kind = BranchKind(inst);
    if (kind == 4)
      plan.indirect = true;
    if (kind == 1 || kind == 2) {
      const u32 target = branch_target(index);
      plan.targets.push_back(target);
      if (target <= index)
        plan.back_edges.push_back({target, index});
    }
    for (const ScalarWrites::Range& range :
         PossibleScalarWrites(inst, scc_trusted, wave32).range)
      if (range.count)
        plan.writes.push_back(
            {index, range.first, range.count, range.exact, false});
    if (WritesSccUnmodelled(inst))
      scc_trusted = false;
    else if (RestoresScc(inst))
      scc_trusted = true;
    index++;
  }
  plan.reg_writes.resize(ScalarReplayPlan::kRegs);
  for (u32 w = 0; w < plan.writes.size(); w++) {
    const ScalarReplayPlan::Write& write = plan.writes[w];
    for (u32 reg = write.first;
         reg < write.first + write.count && reg < ScalarReplayPlan::kRegs; reg++)
      plan.reg_writes[reg].push_back(w);
  }
  BuildBlockDominators(program, plan);
  MarkLoopInvariantWrites(program, plan);
  return plan;
}

MimgBindingPlan RdnaPlanMimg(const Program& program) {
  MimgBindingPlan plan;
  struct BindingKey {
    u32 srsrc;
    u32 ssamp;
    u32 flags;
    u32 versions[12];
  };
  base::Vector<BindingKey> keys;
  u32 versions[136] = {};
  u32 generation = 1;
  const bool read_only =
      base::NoneOf(program.begin(), program.end(), [](const Inst& i) {
        return (i.enc == Enc::kSmrd && i.opcode >= 0x10) ||
               (i.enc == Enc::kMubuf && i.opcode >= 4) ||
               (i.enc == Enc::kMtbuf && i.opcode >= 4) || i.enc == Enc::kFlat ||
               (i.enc == Enc::kMimg && i.opcode >= 8 && i.opcode < 0x20);
      });
  base::Map<base::Array<u32, 4>, u32> descriptor_loads;
  for (const Inst& inst : program) {
    if (inst.enc == Enc::kMimg) {
      const u32 w0 = inst.raw[0], w1 = inst.raw[1], op = inst.opcode;
      const u32 dim = (w0 >> 3) & 0x7;
      const bool r128 = (w0 >> 15) & 1;
      const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
      const bool sampling = op >= 0x20;
      const bool storage = op == 0x08 || op == 0x09;
      const u32 ssamp = sampling ? ((w1 >> 21) & 0x1F) * 4 : 0xFFu;
      BindingKey key{
          .srsrc = srsrc,
          .ssamp = ssamp,
          .flags = static_cast<u32>(MimgArrayed(dim)) |
                   ((op == 0x28 || op == 0x2f ? 1u : 0u) << 1) |
                   ((op == 0x47 ? 1u : 0u) << 2) |
                   (static_cast<u32>(storage) << 3) |
                   (static_cast<u32>(r128) << 4),
      };
      for (u32 i = 0; i < (r128 ? 4u : 8u); i++)
        key.versions[i] = versions[srsrc + i];
      if (sampling)
        for (u32 i = 0; i < 4; i++)
          key.versions[8 + i] = versions[ssamp + i];

      u32 binding = static_cast<u32>(keys.size());
      for (u32 i = 0; i < keys.size(); i++)
        if (std::memcmp(&keys[i], &key, sizeof(key)) == 0) {
          binding = i;
          break;
        }
      if (binding == keys.size()) {
        keys.push_back(key);
        plan.binding_srsrc.push_back(srsrc);
        plan.binding_storage.push_back(storage);
      }
      plan.binding_by_pc[inst.pc] = binding;
    }

    const ScalarWrite write = DecodeScalarWrite(inst);
    u32 value_version = generation;
    if (read_only && inst.enc == Enc::kSmrd && inst.opcode <= 4) {
      const Smem load = DecodeSmem(inst);
      if (load.soffset == 125) {
        const base::Array<u32, 4> key = {inst.raw[0], inst.raw[1],
                                         versions[load.sbase],
                                         versions[load.sbase + 1]};
        value_version = descriptor_loads.emplace(key, generation).first->second;
      }
    }
    for (u32 i = 0; i < write.count && write.first + i < 136; i++)
      versions[write.first + i] = value_version;
    generation++;
  }
  return plan;
}

void DecodeBufferFormat(u32 gfmt, u32& dfmt, u32& nfmt) {
  struct Run {
    u8 first, count, dfmt;
    bool has_float;
  };
  static constexpr Run kRuns[] = {
      {1, 6, 1, false},   {7, 7, 2, true},   {14, 6, 3, false},
      {20, 3, 4, true},   {23, 7, 5, true},  {30, 7, 7, true},
      {37, 7, 6, true},   {44, 6, 8, false}, {50, 6, 9, false},
      {56, 6, 10, false}, {62, 3, 11, true}, {65, 7, 12, true},
      {72, 3, 13, true},  {75, 3, 14, true},
  };
  static constexpr u8 kNfmt[6] = {0, 1, 2, 3, 4, 5};
  for (const Run& r : kRuns) {
    if (gfmt < r.first || gfmt >= r.first + r.count)
      continue;
    const u32 i = gfmt - r.first;
    dfmt = r.dfmt;
    if (r.count == 3)
      nfmt = i == 0 ? 4u : i == 1 ? 5u : 7u;
    else if (r.has_float && i == 6)
      nfmt = 7;
    else
      nfmt = kNfmt[i];
    return;
  }
  dfmt = 0;
  nfmt = 0;
}

VBuffer DecodeVBuffer(const u32* d) {
  VBuffer v;
  v.base = (static_cast<u64>(d[1] & 0xFFFF) << 32) | d[0];
  v.stride = (d[1] >> 16) & 0x3FFF;
  v.num_records = d[2];
  v.gfmt = (d[3] >> 12) & 0x7F;
  DecodeBufferFormat(v.gfmt, v.dfmt, v.nfmt);
  return v;
}

bool PlausibleVBuffer(const VBuffer& v) {
  return v.stride && v.stride <= 256 && v.num_records &&
         v.num_records <= 0x100000;
}

TImage DecodeTImage(const u32* d, bool r128, bool allow_block_view) {
  TImage t;
  const u32 descriptor_dwords = r128 ? 4 : 8;
  t.null_descriptor =
      base::AllOf(d, d + descriptor_dwords, [](u32 word) { return word == 0; });
  const u64 base_units = d[0] | (static_cast<u64>(d[1] & 0xFF) << 32);
  t.base = base_units << 8;
  t.min_lod = (d[1] >> 8) & 0xFFF;
  t.width = (((d[1] >> 30) & 0x3) | ((d[2] & 0xFFF) << 2)) + 1;
  t.height = ((d[2] >> 14) & 0x3FFF) + 1;
  t.base_mip = (d[3] >> 12) & 0xF;
  const u32 last_level = (d[3] >> 16) & 0xF;
  const u32 sw_mode = (d[3] >> 20) & 0x1F;
  t.type = (d[3] >> 28) & 0xF;
  for (int i = 0; i < 4; i++)
    t.dst_sel[i] = (d[3] >> (i * 3)) & 0x7;
  const u32 depth = r128 ? 0 : d[4] & 0x1fff;
  t.base_array = r128 ? 0 : (d[4] >> 16) & 0x1fff;
  const u32 max_mip = r128 ? last_level : (d[5] >> 4) & 0xf;

  t.pitch = t.width;
  t.arrayed = t.type == 11 || t.type == 12 || t.type == 13;
  const bool volumetric = t.type == 10;
  t.is_3d = volumetric;
  t.depth = volumetric ? depth + 1 : 1;
  t.layers = (t.arrayed || volumetric) ? depth + 1 : 1;
  if (t.type == 11)
    t.layers = base::Max<u32>(t.layers, 6);
  t.view_layers =
      t.arrayed
          ? base::Max<u32>(t.layers - base::Min(t.base_array, t.layers), 1)
          : 1;
  t.mip_levels = max_mip + 1;
  t.view_mips = base::Max<u32>(last_level + 1 - t.base_mip, 1);
  const bool valid_array = !t.arrayed || t.base_array <= depth;
  const u32 gfmt = (d[1] >> 20) & 0x1FF;
  Gfx10ImgFormat(gfmt, t.dfmt, t.nfmt);
  if (kGpuSwcensus) {
    static u32 seen[64] = {};
    if (sw_mode < 64 && seen[sw_mode]++ == 0)
      BASE_LOGI("swcensus", "sw_mode={} first seen ({}x{} gfmt={})", sw_mode,
                t.width, t.height, gfmt);
    static u32 seen_sel[4096] = {};
    const u32 packed = (t.dst_sel[0]) | (t.dst_sel[1] << 3) |
                       (t.dst_sel[2] << 6) | (t.dst_sel[3] << 9);
    if (packed < 4096 && seen_sel[packed]++ == 0)
      BASE_LOGI("swcensus",
                "dst_sel = {},{},{},{} (word3={:08x}) on {}x{} gfmt={}",
                t.dst_sel[0], t.dst_sel[1], t.dst_sel[2], t.dst_sel[3], d[3],
                t.width, t.height, gfmt);
  }
  t.tiling_idx = gcn::kGfx10TilingBase + sw_mode;
  if (kAgcTrace) {
    static u32 seen[32], n_seen = 0;
    const u32 key = (gfmt << 8) | sw_mode;
    bool is_new = true;
    for (u32 i = 0; i < n_seen; i++)
      if (seen[i] == key) {
        is_new = false;
        break;
      }
    if (is_new && n_seen < 32) {
      seen[n_seen++] = key;
      BASE_LOGI("agc",
                "T# base={:#x} {}x{} gfmt={} sw={} type={} mips={} -> "
                "dfmt={} nfmt={} tiling={} pitch={}",
                (unsigned long)t.base, t.width, t.height, gfmt, sw_mode, t.type,
                t.mip_levels, t.dfmt, t.nfmt, t.tiling_idx, t.pitch);
    }
  }
  u32 max_levels = 1;
  for (u32 extent = base::Max(t.width, t.height); extent > 1; extent >>= 1)
    max_levels++;
  // Raw BC copies address 4x4 blocks but keep the pixel mip chain.
  if (allow_block_view && (t.type == 9 || t.type == 13) && t.nfmt == 4 &&
      (t.dfmt == 11 || t.dfmt == 14) && t.mip_levels <= max_levels + 2)
    max_levels += 2;
  const bool valid_mips = t.base_mip <= last_level && last_level < max_levels &&
                          t.base_mip + t.view_mips <= t.mip_levels;
  const bool valid_word4 = r128 || !(d[4] & 0xe000c000u);
  const bool valid_compact_type =
      !r128 || t.type == 8 || t.type == 9 || t.type == 14;
  t.valid = InGuest(t.base) && t.dfmt && t.width <= 16384 &&
            t.height <= 16384 && t.layers <= 16384 && valid_array &&
            valid_mips && valid_word4 && valid_compact_type;
  return t;
}

namespace {
DELTA_OPTION(bool, kMovrelTrace, "DELTA_GPU_MOVRELTRACE", false);
constexpr size_t kMaxIndexValues = 64;
constexpr u32 kTrackedSgprs = 128;

struct ValueSet {
  bool any = true;
  base::Vector<u32> values;

  static ValueSet Of(u32 v) { return {false, {v}}; }
  bool operator==(const ValueSet& o) const {
    return any == o.any && (any || values == o.values);
  }
  void Add(u32 v) {
    auto it = base::LowerBound(values.begin(), values.end(), v);
    if (it == values.end() || *it != v)
      values.insert(it, v);
    if (values.size() > kMaxIndexValues) {
      any = true;
      values.clear();
    }
  }
  void Join(const ValueSet& o) {
    if (any)
      return;
    if (o.any) {
      any = true;
      values.clear();
      return;
    }
    for (u32 v : o.values) {
      Add(v);
      if (any)
        return;
    }
  }
};

using ScalarState = base::Vector<ValueSet>;

ValueSet Operand(const ScalarState& state, const Inst& inst, u32 src) {
  if (src < kTrackedSgprs)
    return state[src];
  if (src >= 128 && src <= 192)
    return ValueSet::Of(src - 128);
  if (src >= 193 && src <= 208)
    return ValueSet::Of(static_cast<u32>(192 - static_cast<i32>(src)));
  if (src == 255)
    return ValueSet::Of(inst.literal);
  return {};
}

ValueSet Apply(u32 op, const ValueSet& a, const ValueSet& b) {
  if (op == 0x27) {
    if (b.any || b.values.size() != 1)
      return {};
    const u32 offset = b.values[0] & 31, width = (b.values[0] >> 16) & 0x7F;
    if (width > 6 || offset + width > 32)
      return {};
    ValueSet out{false, {}};
    for (u32 v = 0; v < (1u << width); v++)
      out.Add(v);
    return out;
  }
  if (op == 0x0e && !b.any && b.values.size() == 1 &&
      b.values[0] < kMaxIndexValues) {
    ValueSet out{false, {}};
    for (u32 v = 0; v <= b.values[0]; v++)
      if (!(v & ~b.values[0]))
        out.Add(v);
    return out;
  }
  if (a.any || b.any)
    return {};
  ValueSet out{false, {}};
  for (u32 x : a.values)
    for (u32 y : b.values) {
      switch (op) {
        case 0x00:
        case 0x02:
          out.Add(x + y);
          break;
        case 0x0e:
          out.Add(x & y);
          break;
        case 0x1e:
          out.Add(x << (y & 31));
          break;
        case 0x20:
          out.Add(x >> (y & 31));
          break;
        case 0x26:
          out.Add(x * y);
          break;
        default:
          return {};
      }
      if (out.any)
        return out;
    }
  return out;
}

void Step(ScalarState& state, const Inst& inst) {
  const u32 w = inst.raw[0], sdst = (w >> 16) & 0x7F;
  ValueSet result;
  bool modelled = false;
  if (inst.enc == Enc::kSopk && inst.opcode == 0x00) {
    result = ValueSet::Of(
        static_cast<u32>(static_cast<i32>(static_cast<i16>(w & 0xFFFF))));
    modelled = true;
  } else if (inst.enc == Enc::kSop1 && inst.opcode == 0x03) {
    result = Operand(state, inst, w & 0xFF);
    modelled = true;
  } else if (inst.enc == Enc::kSop2) {
    switch (inst.opcode) {
      case 0x00:
      case 0x02:
      case 0x0e:
      case 0x1e:
      case 0x20:
      case 0x26:
      case 0x27:
        result = Apply(inst.opcode, Operand(state, inst, w & 0xFF),
                       Operand(state, inst, (w >> 8) & 0xFF));
        modelled = true;
        break;
    }
  }
  for (const ScalarWrites::Range& r : PossibleScalarWrites(inst).range)
    for (u32 k = r.first; k < r.first + r.count && k < kTrackedSgprs; k++)
      state[k] = modelled && k == sdst ? result : ValueSet{};
}
}  // namespace

base::HashMap<u32, base::Vector<u32>> PlanMovrelIndices(const Program& p) {
  base::HashMap<u32, base::Vector<u32>> out;
  if (base::NoneOf(p.begin(), p.end(), [](const Inst& inst) {
        return inst.enc == Enc::kVop1 && inst.opcode >= 0x42 &&
               inst.opcode <= 0x44;
      }))
    return out;
  base::Vector<u32> leaders{0};
  for (size_t i = 0; i < p.size(); i++) {
    const Inst& inst = p[i];
    if (inst.enc != Enc::kSopp)
      continue;
    const bool branch = inst.opcode >= 0x02 && inst.opcode <= 0x09;
    const bool end = inst.opcode == 0x01;
    if (!branch && !end)
      continue;
    if (i + 1 < p.size())
      leaders.push_back(static_cast<u32>(i + 1));
    if (branch) {
      const u32 pc = static_cast<u32>(static_cast<i32>(inst.pc + inst.size) +
                                      static_cast<i16>(inst.raw[0] & 0xFFFF));
      for (size_t k = 0; k < p.size(); k++)
        if (p[k].pc == pc) {
          leaders.push_back(static_cast<u32>(k));
          break;
        }
    }
  }
  base::Sort(leaders.begin(), leaders.end());
  leaders.erase(base::Unique(leaders.begin(), leaders.end()), leaders.end());
  const size_t n = leaders.size();
  const auto block_of = [&](size_t index) {
    return static_cast<size_t>(
        base::UpperBound(leaders.begin(), leaders.end(),
                         static_cast<u32>(index),
                         [](u32 a, u32 b) { return a < b; }) -
        leaders.begin() - 1);
  };
  base::Vector<base::Vector<size_t>> succ(n);
  for (size_t b = 0; b < n; b++) {
    const size_t last = (b + 1 < n ? leaders[b + 1] : p.size()) - 1;
    const Inst& inst = p[last];
    const bool sopp = inst.enc == Enc::kSopp;
    const bool branch = sopp && inst.opcode >= 0x02 && inst.opcode <= 0x09;
    if (branch) {
      const u32 pc = static_cast<u32>(static_cast<i32>(inst.pc + inst.size) +
                                      static_cast<i16>(inst.raw[0] & 0xFFFF));
      for (size_t k = 0; k < p.size(); k++)
        if (p[k].pc == pc)
          succ[b].push_back(block_of(k));
    }
    if (!(sopp && (inst.opcode == 0x02 || inst.opcode == 0x01)) && b + 1 < n)
      succ[b].push_back(b + 1);
  }
  base::Vector<ScalarState> in(n, ScalarState(kTrackedSgprs));
  base::Vector<u8> reached(n, 0), queued(n, 0);
  reached[0] = 1;
  base::Vector<size_t> work{0};
  queued[0] = 1;
  for (u32 steps = 0; !work.empty() && steps < 64 * n + 64; steps++) {
    const size_t b = work.back();
    work.pop_back();
    queued[b] = 0;
    ScalarState state = in[b];
    const size_t end = b + 1 < n ? leaders[b + 1] : p.size();
    for (size_t i = leaders[b]; i < end; i++)
      Step(state, p[i]);
    for (size_t s : succ[b]) {
      if (!reached[s]) {
        in[s] = state;
        reached[s] = 1;
      } else {
        bool changed = false;
        for (u32 r = 0; r < kTrackedSgprs; r++) {
          ValueSet joined = in[s][r];
          joined.Join(state[r]);
          if (!(joined == in[s][r])) {
            in[s][r] = base::move(joined);
            changed = true;
          }
        }
        if (!changed)
          continue;
      }
      if (!queued[s]) {
        queued[s] = 1;
        work.push_back(s);
      }
    }
  }
  if (!work.empty())
    return out;
  for (size_t b = 0; b < n; b++) {
    if (!reached[b])
      continue;
    ScalarState state = in[b];
    const size_t end = b + 1 < n ? leaders[b + 1] : p.size();
    for (size_t i = leaders[b]; i < end; i++) {
      const Inst& inst = p[i];
      if (inst.enc == Enc::kVop1 && inst.opcode >= 0x42 &&
          inst.opcode <= 0x44) {
        const ValueSet& m0 = state[124 - 0];
        if (kMovrelTrace) {
          static int traced = 0;
          if (traced++ < 40)
            BASE_LOGI("movrel", "pc={:#x} known={} values={}", inst.pc,
                      (int)!m0.any, m0.values.size());
        }
        if (!m0.any && !m0.values.empty())
          out[inst.pc] = m0.values;
      }
      Step(state, inst);
    }
  }
  return out;
}

struct ReplayInputs {
  const u32* code;
  const base::SharedPointer<const Program>& program;
  const u32* user_data;
  u32 user_sgprs, user_sgpr_base, max_dwords;
  u64 system_user_data_addr;
  u64 roots = 0;
  u32 UserCount() const { return base::Min(user_sgprs, 32u); }
  u64 Key() const {
    u64 key = reinterpret_cast<u64>(code) * 0x9E3779B97F4A7C15ull ^
              (u64{user_sgprs} << 40 | u64{user_sgpr_base} << 32 | max_dwords) ^
              system_user_data_addr ^ roots;
    for (u32 i = 0; i < UserCount(); i++)
      key = (key ^ user_data[i]) * 0x100000001B3ull;
    return key;
  }
};

template <typename Out>
class ReplayMemo {
 public:
  explicit ReplayMemo(const char* name) : name_(name) {}
  const Out* Find(const ReplayInputs& in) {
    if (!kResolveMemo)
      return nullptr;
    const Out* out = Lookup(in);
    if (kResolveMemoStats) {
      stats_[0] += out != nullptr;
      if (++stats_[4] >= 20000) {
        BASE_LOGI("memo", "{}: hit={} absent={} inputs={} loads={}", name_,
                  stats_[0], stats_[1], stats_[2], stats_[3]);
        base::Fill(stats_, stats_ + 5, 0u);
      }
    }
    return out;
  }
  void Store(const ReplayInputs& in,
             base::Vector<ReplayLoad> loads,
             const Out& out) {
    if (entries_.size() > 8192)
      entries_.clear();
    Entry& m = entries_[in.Key()];
    m.program = in.program;
    std::memcpy(m.user, in.user_data, in.UserCount() * 4);
    m.user_sgprs = in.user_sgprs;
    m.user_sgpr_base = in.user_sgpr_base;
    m.system_user_data_addr = in.system_user_data_addr;
    m.roots = in.roots;
    m.loads = base::move(loads);
    m.out = out;
  }

 private:
  struct Entry {
    base::SharedPointer<const Program> program;
    u32 user[32] = {};
    u32 user_sgprs = 0, user_sgpr_base = 0;
    u64 system_user_data_addr = 0;
    u64 roots = 0;
    base::Vector<ReplayLoad> loads;
    Out out;
  };
  const Out* Lookup(const ReplayInputs& in) {
    auto it = entries_.find(in.Key());
    if (it == entries_.end()) {
      stats_[1]++;
      return nullptr;
    }
    const Entry& m = it->second;
    if (m.program != in.program || m.user_sgprs != in.user_sgprs ||
        m.user_sgpr_base != in.user_sgpr_base ||
        m.system_user_data_addr != in.system_user_data_addr ||
        m.roots != in.roots || std::memcmp(m.user, in.user_data, in.UserCount() * 4)) {
      stats_[2]++;
      return nullptr;
    }
    for (const ReplayLoad& load : m.loads) {
      if (gpu::gcn::g_flush_guest_range)
        gpu::gcn::g_flush_guest_range(load.address, load.dwords * 4ull);
      if (std::memcmp(reinterpret_cast<const void*>(load.address), load.values,
                      load.dwords * 4)) {
        stats_[3]++;
        return nullptr;
      }
    }
    return &m.out;
  }

  const char* name_;
  u32 stats_[5] = {};
  base::HashMap<u64, Entry> entries_;
};

struct SliceInst {
  Inst inst;
  bool step = false;
  u32 index = 0;
  enum { kNormal, kSave, kRestore } action = kNormal;
  u32 spill = ~0u;
};

// A compiler can spill descriptors to individual VGPR lanes. Pair constant
// lane reads with their writes, discarding spills on overlapping vector writes.
base::Vector<u32> LaneSpills(const Program& program) {
  base::Vector<u32> source;
  base::HashMap<u32, u32> writer;
  u32 clobber[256] = {};
  for (u32 i = 0; i < program.size(); i++) {
    const Inst& in = program[i];
    const u32 w = in.raw[0], x = in.raw[1];
    if (in.enc == Enc::kVop3 && (in.opcode == 0x361 || in.opcode == 0x360)) {
      const bool write = in.opcode == 0x361;
      if (!write && !(x & 0x100))
        continue;
      const u32 reg = (write ? w : x) & 0xff;
      const u32 lane = (x >> 9) & 0x1ff;
      if (lane < 128 || lane >= 192) {
        if (write)
          clobber[reg] = i + 1;
        continue;
      }
      const u32 key = reg * 64 + lane - 128;
      if (write) {
        writer[key] = i;
      } else if (auto it = writer.find(key);
                 it != writer.end() && it->second >= clobber[reg]) {
        if (source.empty())
          source.resize(program.size(), ~0u);
        source[i] = source[it->second] = it->second;
      }
      continue;
    }
    if (writer.empty())
      continue;
    u32 dst, count = 2;
    switch (in.enc) {
      case Enc::kVop1:
      case Enc::kVop2:
        if (in.enc == Enc::kVop1 && in.opcode == 2)
          continue;
        dst = (w >> 17) & 0xff;
        break;
      case Enc::kVop3:
      case Enc::kVop3p:
        if (in.enc == Enc::kVop3 && (in.opcode < 0x100 || in.opcode == 0x182))
          continue;
        dst = w & 0xff;
        break;
      case Enc::kMimg:
      case Enc::kMtbuf:
      case Enc::kMubuf:
        dst = (x >> 8) & 0xff;
        count = 5;
        break;
      case Enc::kDs:
      case Enc::kFlat:
        dst = x >> 24;
        count = 4;
        break;
      default:
        continue;
    }
    for (u32 k = dst; k < base::Min(dst + count, 256u); k++)
      clobber[k] = i + 1;
  }
  return source;
}

u64 RootsHash(const base::Vector<u32>* roots) {
  if (!roots)
    return 0;
  u64 h = 0x84222325cbf29ce4ull;
  for (u32 pc : *roots)
    h = (h ^ pc) * 0x100000001B3ull;
  return h | 1;
}

// With `roots`, only the resource uses at those PCs and the scalar code they
// depend on are kept.
const base::Vector<SliceInst>& ScalarSlice(
    const base::SharedPointer<const Program>& program,
    bool full = false,
    const base::Vector<u32>* roots = nullptr) {
  struct Slice {
    base::SharedPointer<const Program> program;
    u64 roots = 0;
    base::Vector<SliceInst> insts;
  };
  static base::HashMap<const Program*, Slice> slice_cache[3];
  static const guest::SessionReset reset_slice_cache(
      [] { guest::ResetResource(slice_cache); });
  const u64 roots_hash = RootsHash(roots);
  auto& slices = slice_cache[full ? 1 : roots ? 2 : 0];
  auto slice = slices.find(program.get());
  if (slice != slices.end() && slice->second.program == program &&
      slice->second.roots == roots_hash)
    return slice->second.insts;
  const auto root = [&](u32 pc) {
    return !roots || base::Find(roots->begin(), roots->end(), pc) !=
                         roots->end();
  };
  if (slices.size() > 4096)
    slices.clear();
  constexpr u32 kScc = ScalarEval::kRegs;
  base::Array<bool, kScc + 1> live{};
  // An arm entered only by a forward branch inherits the registers at
  // that branch, even if its sibling reuses them for other descriptors.
  const BranchTargets target(*program);
  const u32 n = static_cast<u32>(program->size());
  base::Vector<u32> incoming(n, n);
  for (u32 i = 0; i < n; i++) {
    const int kind = BranchKind((*program)[i]);
    if (kind == 4) {
      incoming.clear();
      break;
    }
    if (kind != 1 && kind != 2)
      continue;
    const u32 to = target(i);
    if (to < n)
      incoming[to] = incoming[to] == n && to > i + 1 ? i : ~0u;
  }
  base::HashMap<u32, decltype(live)> arm_live;
  auto use = [&](u32 reg, u32 n) {
    for (u32 i = 0; i < n && reg + i < kScc; i++)
      live[reg + i] = true;
  };
  auto any = [&](u32 reg, u32 n) {
    for (u32 i = 0; i < n && reg + i < kScc; i++)
      if (live[reg + i])
        return true;
    return false;
  };
  auto use_src = [&](u32 field) {
    if (field <= 127)
      use(field, 2);
  };
  const auto spills = LaneSpills(*program);
  base::Vector<SliceInst> kept;
  for (u32 i = program->size(); i-- > 0;) {
    const Inst& inst = (*program)[i];
    if (i + 1 < incoming.size() && incoming[i + 1] < n &&
        (BranchKind(inst) == 1 || BranchKind(inst) == 3)) {
      const u32 from = incoming[i + 1];
      arm_live.emplace(from, live);
      kept.push_back({{}, false, from, SliceInst::kRestore});
    }
    if (const auto arm = arm_live.find(i); arm != arm_live.end()) {
      for (u32 k = 0; k <= kScc; k++)
        live[k] |= arm->second[k];
      kept.push_back({{}, false, i, SliceInst::kSave});
    }
    if (inst.enc == Enc::kVop3 && (inst.opcode == 0x360 || inst.opcode == 0x361)) {
      const u32 spill = spills.empty() ? ~0u : spills[i];
      if (inst.opcode == 0x361) {
        if (spill == ~0u)
          continue;
        use_src(inst.raw[1] & 0x1ff);
      } else if (!full && !any(inst.raw[0] & 0xff, 1)) {
        continue;
      }
      kept.push_back({inst, true, i, SliceInst::kNormal, spill});
      continue;
    }
    if (full) {
      kept.push_back({inst, true, i});
      continue;
    }
    const u32 w0 = inst.raw[0], w1 = inst.raw[1];
    if ((inst.enc == Enc::kMimg || inst.enc == Enc::kMubuf ||
         inst.enc == Enc::kMtbuf || inst.enc == Enc::kFlat) &&
        !root(inst.pc))
      continue;
    switch (inst.enc) {
      case Enc::kMimg:
        use(((w1 >> 16) & 0x1F) * 4, ((w0 >> 15) & 1) ? 4 : 8);
        use(((w1 >> 21) & 0x1F) * 4, 4);
        kept.push_back({inst, false, i});
        continue;
      case Enc::kMubuf:
      case Enc::kMtbuf:
        use(((w1 >> 16) & 0x1F) * 4, 4);
        use_src((w1 >> 24) & 0xFF);
        kept.push_back({inst, false, i});
        continue;
      case Enc::kFlat:
        use((w1 >> 16) & 0x7F, 2);
        kept.push_back({inst, false, i});
        continue;
      case Enc::kSmrd: {
        const Smem smem = DecodeSmem(inst);
        const u32 n = SmemLoadCount(smem.op);
        const bool step = n && smem.sdst != 125 && any(smem.sdst, n);
        if (!step && !root(inst.pc))
          continue;
        if (step)
          for (u32 k = 0; k < n && smem.sdst + k < kScc; k++)
            live[smem.sdst + k] = false;
        use(smem.sbase, smem.op >= 0x08 ? 4 : 2);
        use_src(smem.soffset);
        kept.push_back({inst, step, i});
        continue;
      }
      case Enc::kSop1:
      case Enc::kSop2:
      case Enc::kSopk:
      case Enc::kSopc: {
        const ScalarWrites::Range r = PossibleScalarWrites(inst).range[0];
        const bool scc_writer = inst.enc != Enc::kSop1;
        const bool needed =
            (inst.enc != Enc::kSopc && r.count && any(r.first, r.count)) ||
            (scc_writer && live[kScc]);
        if (!needed)
          continue;
        const u32 sdst = (w0 >> 16) & 0x7F;
        if ((inst.enc == Enc::kSop1 || inst.enc == Enc::kSop2) && r.count &&
            sdst < kScc)
          live[sdst] = false;
        if (inst.enc == Enc::kSopc)
          live[kScc] = false;
        if (inst.enc == Enc::kSop1) {
          if (Sop1Exact(inst.opcode))
            use_src(w0 & 0xFF);
          if (IsBitSet(inst.opcode))
            use(sdst, r.count);
        } else if (inst.enc == Enc::kSopk) {
          use(sdst, 1);
          live[kScc] = true;
        } else {
          use_src(w0 & 0xFF);
          use_src((w0 >> 8) & 0xFF);
          if (inst.enc == Enc::kSop2 &&
              (inst.opcode == 0x04 || inst.opcode == 0x05 ||
               inst.opcode == 0x0A || inst.opcode == 0x0B))
            live[kScc] = true;
        }
        kept.push_back({inst, true, i});
        continue;
      }
      default:
        continue;
    }
  }
  base::Vector<SliceInst> ordered;
  ordered.reserve(kept.size());
  for (u32 i = kept.size(); i-- > 0;)
    ordered.push_back(kept[i]);
  return slices
      .insert_or_assign(program.get(),
                        Slice{program, roots_hash, base::move(ordered)})
      .first->second.insts;
}

struct TexturePlan {
  MimgBindingPlan mimg;
  // Slice positions to replay before each binding's first sample, keyed by
  // the sample's slice position.
  base::HashMap<u32, base::Vector<u32>> steps;
};

// Only the slice steps on some path into a sample are replayed for it. An
// uber-shader reloads the same SGPRs in sibling branch arms; replaying those
// in program order hands a sample in one arm the descriptor another arm
// loaded.
TexturePlan PlanTextures(const Program& program,
                         const base::Vector<SliceInst>& slice) {
  TexturePlan plan{RdnaPlanMimg(program), {}};
  const u32 n = static_cast<u32>(program.size());
  const BranchTargets target_index(program);
  // Predecessor lists in CSR form: pred_first[i]..pred_first[i + 1].
  base::Vector<u32> pred_first(n + 1, 0);
  base::Vector<base::Pair<u32, u32>> edges;
  bool all = false;
  for (u32 i = 0; i < n && !all; i++) {
    const int kind = BranchKind(program[i]);
    all = kind == 4;
    if (kind == 1 || kind == 2) {
      const u32 target = target_index(i);
      if (target < n)
        edges.push_back({target, i});
    }
    if ((kind == 0 || kind == 2) && i + 1 < n)
      edges.push_back({i + 1, i});
  }
  base::Vector<u32> preds(edges.size());
  if (!all) {
    for (const auto& edge : edges)
      pred_first[edge.first + 1]++;
    for (u32 i = 0; i < n; i++)
      pred_first[i + 1] += pred_first[i];
    base::Vector<u32> fill(pred_first.begin(), pred_first.end() - 1);
    for (const auto& edge : edges)
      preds[fill[edge.first]++] = edge.second;
  }
  base::Vector<bool> seen(plan.mimg.binding_srsrc.size(), false);
  base::Vector<u32> work;
  base::Vector<u32> reach(all ? 0 : n, 0);
  u32 stamp = 0;
  for (u32 s = 0; s < slice.size(); s++) {
    if (slice[s].inst.enc != Enc::kMimg)
      continue;
    const auto it = plan.mimg.binding_by_pc.find(slice[s].inst.pc);
    if (it == plan.mimg.binding_by_pc.end() || seen[it->second])
      continue;
    seen[it->second] = true;
    base::Vector<u32>& steps = plan.steps[s];
    if (all) {
      for (u32 k = 0; k < s; k++)
        if (slice[k].step)
          steps.push_back(k);
      continue;
    }
    stamp++;
    work.push_back(slice[s].index);
    while (!work.empty()) {
      const u32 i = work.back();
      work.pop_back();
      for (u32 p = pred_first[i]; p < pred_first[i + 1]; p++)
        if (reach[preds[p]] != stamp) {
          reach[preds[p]] = stamp;
          work.push_back(preds[p]);
        }
    }
    for (u32 k = 0; k < s; k++)
      if (slice[k].step && reach[slice[k].index] == stamp)
        steps.push_back(k);
  }
  return plan;
}

base::Vector<TImage> TrackTextures(const u32* ps_code,
                                   const u32* pud,
                                   u32 user_sgprs,
                                   u32 ud_base,
                                   u64 system_user_data_addr,
                                   u32 max_dwords) {
  base::Vector<TImage> out;
  if (!ps_code || !pud || !InGuest(reinterpret_cast<u64>(ps_code)))
    return out;
  const auto prog_ref =
      CachedInlinedProgram(ps_code, max_dwords, pud, user_sgprs, ud_base);
  const Program& prog = *prog_ref;
  const u64 code_addr = reinterpret_cast<u64>(ps_code);
  static ReplayMemo<base::Vector<TImage>> memo("textures");
  const ReplayInputs inputs{ps_code,
                            prog_ref,
                            pud,
                            user_sgprs,
                            ud_base,
                            max_dwords,
                            system_user_data_addr};
  if (const auto* hit = kGpuTexresolve ? nullptr : memo.Find(inputs))
    return *hit;
  static base::HashMap<
      const Program*,
      base::Pair<base::SharedPointer<const Program>, TexturePlan>>
      plan_cache;
  static const guest::SessionReset reset_plan_cache(
      [] { guest::ResetResource(plan_cache); });
  auto plan_it = plan_cache.find(prog_ref.get());
  if (plan_it == plan_cache.end() || plan_it->second.first != prog_ref) {
    if (plan_cache.size() > 1024)
      plan_cache.clear();
    plan_it =
        plan_cache
            .insert_or_assign(
                prog_ref.get(),
                base::Pair<base::SharedPointer<const Program>, TexturePlan>{
                    prog_ref, PlanTextures(prog, ScalarSlice(prog_ref))})
            .first;
  }
  const TexturePlan& textures = plan_it->second.second;
  const MimgBindingPlan& plan = textures.mimg;
  out.resize(plan.binding_srsrc.size());
  base::Vector<bool> filled(out.size(), false);
  base::Vector<ReplayLoad> loads;

  const base::Vector<SliceInst>& slice = ScalarSlice(prog_ref);
  // Bindings usually replay a growing prefix of the same steps; carry the
  // state over instead of replaying from the start.
  ScalarEval eval(pud, user_sgprs, ud_base, system_user_data_addr);
  eval.code_addr = code_addr;
  eval.loads = &loads;
  const base::Vector<u32>* replayed = nullptr;
  for (u32 s = 0; s < slice.size(); s++) {
    const Inst& in = slice[s].inst;
    if (in.enc != Enc::kMimg)
      continue;
    auto it = plan.binding_by_pc.find(in.pc);
    if (it == plan.binding_by_pc.end() || filled[it->second])
      continue;
    const u32 b = it->second;
    const base::Vector<u32>& steps = textures.steps.find(s)->second;
    u32 first = 0;
    if (replayed && replayed->size() <= steps.size() &&
        !std::memcmp(replayed->data(), steps.data(),
                     replayed->size() * sizeof(u32))) {
      first = static_cast<u32>(replayed->size());
    } else if (replayed) {
      eval = ScalarEval(pud, user_sgprs, ud_base, system_user_data_addr);
      eval.code_addr = code_addr;
      eval.loads = &loads;
    }
    for (u32 i = first; i < steps.size(); i++)
      eval.Step(slice[steps[i]].inst, slice[steps[i]].spill);
    replayed = &steps;
    const u32 w0 = in.raw[0], w1 = in.raw[1], op = in.opcode;
    const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
    const bool r128 = (w0 >> 15) & 1;
    const u32 resource_dwords = r128 ? 4 : 8;
    if (kGpuTexresolve && !eval.AllKnown(srsrc, resource_dwords)) {
      BASE_LOGI("texres",
                "  mimg pc={:04x} w0={:08x} w1={:08x} op={:#x} nsa={} "
                "srsrc_field={} ssamp_field={} vaddr={} vdata={}",
                in.pc, w0, w1, op, (w0 >> 1) & 3, (w1 >> 16) & 0x1F,
                (w1 >> 21) & 0x1F, w1 & 0xFF, (w1 >> 8) & 0xFF);
      for (const Inst& w : prog) {
        u32 d0 = 0xFFFF, cnt = 1;
        if (w.enc == Enc::kSop1) {
          d0 = (w.raw[0] >> 16) & 0x7F;
          cnt = Sop1WriteDwords(w.opcode);
        } else if (w.enc == Enc::kSop2)
          d0 = (w.raw[0] >> 16) & 0x7F;
        else if (w.enc == Enc::kSmrd && w.opcode <= 0x0C) {
          d0 = (w.raw[0] >> 6) & 0x7F;
          cnt = 8;
        }
        if (d0 == 0xFFFF)
          continue;
        if (d0 + cnt <= srsrc || d0 >= srsrc + resource_dwords)
          continue;
        BASE_LOGI(
            "texres",
            "  writer pc={:04x} enc={} op={:#x} -> s{}..{} ({:08x} {:08x})",
            w.pc, (int)w.enc, w.opcode, d0, d0 + cnt - 1, w.raw[0], w.raw[1]);
      }
    }
    if (kGpuTexresolve)
      BASE_LOGI("texres", "binding={} srsrc=s{} known={:d}", b, srsrc,
                eval.AllKnown(srsrc, resource_dwords));
    if (eval.AllKnown(srsrc, resource_dwords)) {
      out[b] = DecodeTImage(&eval.sgpr[srsrc], r128);
      if (kGpuTexresolve && !out[b].base && out[b].width > 1 &&
          out[b].height > 1) {
        static u32 printed = 0;
        if (printed++ < 6) {
          base::String replayed, in_memory;
          const u64 from = eval.src_addr[srsrc];
          const bool mapped = from && GuestRange(from, resource_dwords * 4);
          const auto* mem = reinterpret_cast<const u32*>(from);
          char word[16];
          for (u32 i = 0; i < resource_dwords; i++) {
            std::snprintf(word, sizeof(word), "%08x ", eval.sgpr[srsrc + i]);
            replayed += word;
            std::snprintf(word, sizeof(word), "%08x ", mapped ? mem[i] : 0u);
            in_memory += word;
          }
          BASE_LOGI("texres",
                    "zero-base binding={} srsrc=s{} {}x{} replayed=[ {}] "
                    "from={:#x} mapped={:d} memory=[ {}]",
                    b, srsrc, out[b].width, out[b].height, replayed.c_str(),
                    static_cast<unsigned long>(from), mapped ? 1 : 0,
                    mapped ? in_memory.c_str() : "unreadable ");
        }
      }
      out[b].arrayed = MimgArrayed((w0 >> 3) & 0x7);
      out[b].depth_compare = op == 0x28 || op == 0x2f;
      out[b].force_lod_zero = op == 0x47;
      out[b].storage = gcn::MimgIsStorage(op);
      out[b].atomic64 =
          gcn::MimgIsAtomic(op) &&
          ((w0 >> 8) & 0xF) == (op == 0x10 || op == 0x1d ? 0xFu : 0x3u);
      const u32 ssamp = ((w1 >> 21) & 0x1F) * 4;
      if (op >= 0x20 && eval.AllKnown(ssamp, 4)) {
        std::memcpy(out[b].sampler, &eval.sgpr[ssamp], sizeof(out[b].sampler));
        out[b].sampler_valid = true;
      }
    }
    filled[b] = true;
  }
  memo.Store(inputs, base::move(loads), out);
  return out;
}

DELTA_OPTION(bool, kSliceCheck, "DELTA_GPU_SLICE_CHECK", false);

base::HashMap<u32, BufferResource> ResolveBuffersImpl(const u32* code,
                                                      const u32* user_data,
                                                      u32 user_sgprs,
                                                      u32 user_sgpr_base,
                                                      u32 max_dwords,
                                                      u64 system_user_data_addr,
                                                      bool full,
                                                      const base::Vector<u32>* roots) {
  base::HashMap<u32, BufferResource> out;
  if (!code || !user_data || !InGuest(reinterpret_cast<u64>(code)))
    return out;
  static ReplayMemo<base::HashMap<u32, BufferResource>> memo("buffers");
  const auto program = CachedInlinedProgram(code, max_dwords, user_data,
                                            user_sgprs, user_sgpr_base);
  const ReplayInputs in{code,
                        program,
                        user_data,
                        user_sgprs,
                        user_sgpr_base,
                        max_dwords,
                        system_user_data_addr,
                        RootsHash(roots)};
  if (const auto* hit = full ? nullptr : memo.Find(in))
    return *hit;
  base::Vector<ReplayLoad> loads;
  ScalarEval eval(user_data, user_sgprs, user_sgpr_base, system_user_data_addr);
  eval.code_addr = reinterpret_cast<u64>(code);
  eval.loads = &loads;
  base::HashMap<u32, ScalarEval> arms;
  for (const SliceInst& si : ScalarSlice(program, full, roots)) {
    if (si.action == SliceInst::kSave) {
      arms.emplace(si.index, eval);
      continue;
    }
    if (si.action == SliceInst::kRestore) {
      eval = arms.at(si.index);
      arms.erase(si.index);
      continue;
    }
    const Inst& inst = si.inst;
    if (inst.enc == Enc::kSmrd && SmemLoadCount(inst.opcode)) {
      const Smem smem = DecodeSmem(inst);
      const u32 dwords = smem.op >= 0x08 ? 4u : 2u;
      if (eval.AllKnown(smem.sbase, dwords)) {
        BufferResource resource;
        resource.base = eval.Ptr(smem.sbase);
        resource.descriptor_dwords = dwords;
        std::memcpy(resource.descriptor, &eval.sgpr[smem.sbase],
                    dwords * sizeof(u32));
        resource.descriptor_valid = true;
        out.emplace(inst.pc, resource);
      }
    } else if (inst.enc == Enc::kMimg) {
      const u32 srsrc = ((inst.raw[1] >> 16) & 0x1F) * 4;
      const u32 dwords = ((inst.raw[0] >> 15) & 1) ? 4u : 8u;
      if (eval.AllKnown(srsrc, dwords)) {
        BufferResource resource;
        resource.base = eval.Ptr(srsrc);
        resource.descriptor_dwords = dwords;
        std::memcpy(resource.descriptor, &eval.sgpr[srsrc],
                    dwords * sizeof(u32));
        resource.descriptor_valid = true;
        out.emplace(inst.pc, resource);
      }
    } else if (inst.enc == Enc::kFlat) {
      const u32 seg = (inst.raw[0] >> 14) & 0x3;
      const u32 saddr = (inst.raw[1] >> 16) & 0x7F;
      if (seg == 2 && saddr != 0x7D && saddr != 0x7F &&
          eval.AllKnown(saddr, 2)) {
        BufferResource resource;
        resource.base = eval.Ptr(saddr);
        resource.descriptor_dwords = 2;
        std::memcpy(resource.descriptor, &eval.sgpr[saddr], 2 * sizeof(u32));
        resource.descriptor_valid = true;
        out.emplace(inst.pc, resource);
      }
    } else if (inst.enc == Enc::kMubuf || inst.enc == Enc::kMtbuf) {
      const u32 srsrc = ((inst.raw[1] >> 16) & 0x1F) * 4;
      if (kDbg) {
        static int n = 0, unresolved = 0;
        const bool all_known = eval.AllKnown(srsrc, 4);
        if (all_known ? n++ < 16 : unresolved++ < 64)
          BASE_LOGI("restrace",
                    "fetch pc={:#x} srsrc=s{} known={}{}{}{} "
                    "clearedby={:#x}/{:#x}/{:#x}/{:#x}",
                    inst.pc, srsrc, (int)eval.known[srsrc],
                    (int)eval.known[srsrc + 1], (int)eval.known[srsrc + 2],
                    (int)eval.known[srsrc + 3], eval.clear_pc[srsrc],
                    eval.clear_pc[srsrc + 1], eval.clear_pc[srsrc + 2],
                    eval.clear_pc[srsrc + 3]);
      }
      if (eval.AllKnown(srsrc, 4)) {
        BufferResource resource;
        resource.base = eval.Ptr(srsrc);
        resource.descriptor_dwords = 4;
        std::memcpy(resource.descriptor, &eval.sgpr[srsrc], 4 * sizeof(u32));
        resource.descriptor_valid = true;
        const u32 soff = (inst.raw[1] >> 24) & 0xFF;
        if (soff == 128) {
          resource.soffset_valid = true;
        } else if (soff > 128 && soff <= 192) {
          resource.soffset = soff - 128;
          resource.soffset_valid = true;
        } else if (soff < ScalarEval::kRegs && eval.known[soff]) {
          resource.soffset = eval.sgpr[soff];
          resource.soffset_valid = true;
        }
        out.emplace(inst.pc, resource);
      }
    }
    if (si.step)
      eval.Step(inst, si.spill);
  }
  if (!full)
    memo.Store(in, base::move(loads), out);
  return out;
}

base::HashMap<u32, BufferResource> ResolveBuffers(const u32* code,
                                                  const u32* user_data,
                                                  u32 user_sgprs,
                                                  u32 user_sgpr_base,
                                                  u32 max_dwords,
                                                  u64 system_user_data_addr,
                                                  const base::Vector<u32>* roots) {
  auto out = ResolveBuffersImpl(code, user_data, user_sgprs, user_sgpr_base,
                                max_dwords, system_user_data_addr, false, roots);
  if (kSliceCheck && !roots) {
    static u64 checked, bad;
    const auto ref =
        ResolveBuffersImpl(code, user_data, user_sgprs, user_sgpr_base,
                           max_dwords, system_user_data_addr, true, nullptr);
    bool same = ref.size() == out.size();
    for (const auto& [pc, r] : ref) {
      auto it = out.find(pc);
      same = same && it != out.end() && it->second.base == r.base &&
             it->second.descriptor_dwords == r.descriptor_dwords &&
             !std::memcmp(it->second.descriptor, r.descriptor,
                          sizeof(r.descriptor)) &&
             it->second.soffset == r.soffset &&
             it->second.soffset_valid == r.soffset_valid;
    }
    checked++;
    if (!same && bad++ < 20)
      BASE_LOGI("slicecheck", "MISMATCH code={:#x} ref={} slice={}",
                reinterpret_cast<u64>(code), ref.size(), out.size());
    if ((checked & 0xfff) == 0)
      BASE_LOGI("slicecheck", "checked={} bad={}", checked, bad);
  }
  return out;
}

}  // namespace gpu::rdna
