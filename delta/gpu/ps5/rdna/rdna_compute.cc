/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "gpu/ps5/rdna/rdna_compute.h"
#include "base/arch.h"
#include "guest/session.h"

#include "gpu/guest_memory.h"
#include "gpu/ps5/rdna/rdna_decode.h"

namespace gpu::rdna {
static bool Truncated(const Inst& last, u32 dwords) {
  return last.pc + last.size >= dwords &&
         !(last.enc == Enc::kSopp && (last.opcode == 1 || last.opcode == 0x1f));
}

u32 ComputeCodeDwords(const u32* code) {
  if (!code)
    return 0;
  const u64 base = reinterpret_cast<u64>(code);
  u32 lo = 0, hi = 64 * 1024 / 4;
  if (gpu::IsReadableRange(base, u64(hi) * 4)) {
    // Large compute kernels can run past 64 KiB. Keep the usual window
    // for short shaders so metadata scans do not reach into other code.
    const auto program = CachedReachableProgram(code, hi);
    if (program->empty() || !Truncated(program->back(), hi))
      return hi;
    lo = hi;
    hi = 256 * 1024 / 4;
    if (gpu::IsReadableRange(base, u64(hi) * 4))
      return hi;
  }
  while (lo < hi) {
    const u32 mid = (lo + hi + 1) / 2;
    if (gpu::IsReadableRange(base, u64(mid) * 4))
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}
}  // namespace gpu::rdna


#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <unistd.h>

#include "base/algorithm.h"
#include "base/containers/array.h"
#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/set.h"
#include "base/containers/vector.h"
#include "base/logging.h"
#include "base/math/value_bounds.h"
#include "base/strings/format.h"
#include "base/strings/xstring.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/gcn/spirv/spv_post.h"
#include "gpu/gcn/spirv/translator.h"
#include "gpu/guest_memory.h"
#include "gpu/ps5/rdna/rdna_emit.h"
#include "gpu/ps5/rdna/rdna_inline.h"
#include "gpu/ps5/rdna/rdna_resource.h"
#include "gpu/gcn/translate_options.h"
#include "hash/fnv.h"
#include "options/options.h"

namespace {
DELTA_OPTION(bool, kDualLanes, "DELTA_GPU_DUAL_LANES", true);
// A stored-to image whose descriptor is set on only some paths binds the
// value straight-line replay finds (the last write before the store), rather
// than skipping the dispatch.
DELTA_OPTION(bool,
             kConditionalImageWrites,
             "DELTA_GPU_CS_CONDITIONAL_IMAGE_WRITES",
             false);
// Directory to write each compute shader's guest code to, as cs_<addr>.bin.
DELTA_OPTION(const char*, kCsCodeDump, "DELTA_GPU_CS_CODE_DUMP", nullptr);
DELTA_OPTION(bool, kCsDirect, "DELTA_GPU_CS_DIRECT", false);
DELTA_OPTION(bool, kCsScratch, "DELTA_GPU_CS_SCRATCH", true);
DELTA_OPTION(u32,
             kCsScratchBytes,
             "DELTA_GPU_CS_SCRATCH_BYTES",
             0,
             "Scratch per lane in bytes; 0 takes it from COMPUTE_TMPRING_SIZE");
DELTA_OPTION(const char*,
             kScratchDump,
             "DELTA_GPU_RDNA_SCRATCH_DUMP",
             nullptr,
             "Directory: write the code of the first 16 scratch kernels there "
             "as raw little-endian instruction words");
}  // namespace

namespace gpu::rdna {
namespace {

// Kernels reach past the size COMPUTE_TMPRING_SIZE reads as, so a lane gets
// four times that, at least kMinScratchDwords; without a stated size,
// kScratchDwords. The largest array of any pipeline sets the VRAM the driver
// reserves for all of them (~120k lanes x bytes), so the margin is not free.
constexpr u32 kScratchDwords = 4096;
constexpr u32 kMinScratchDwords = 1024;
constexpr u32 kMaxScratchDwords = 16384;

using gpu::gcn::CsResource;
using gpu::gcn::Enc;
using gpu::gcn::Id;
using gpu::gcn::Inst;
using gpu::gcn::kMaxCsResources;
using gpu::gcn::Program;
using gpu::gcn::RecompiledCs;
using gpu::gcn::StageContext;
using gpu::gcn::Translator;

void DumpCsProgram(const Program& program) {
  if (!kGpuShtrace && !kAgcTrace)
    return;
  BASE_LOGI("gcnspv", "=== cs decode: {} insts ===", program.size());
  for (const Inst& in : program) {
    base::String line;
    base::FormatTo(line, "  pc={:04x} len={} enc={} op={:#05x}  {:08x}", in.pc,
                   in.size, static_cast<u32>(in.enc), in.opcode, in.raw[0]);
    if (in.size >= 2)
      base::FormatTo(line, " {:08x}", in.raw[1]);
    if (in.has_literal)
      base::FormatTo(line, " lit={:08x}", in.literal);
    BASE_LOGI("gcnspv", "{}", line.c_str());
  }
}

const char* LossTag(ScalarReplayPlan::Loss loss) {
  switch (loss) {
    case ScalarReplayPlan::kUnmodelled:
      return "cs.descriptor-unmodelled-write.rdna";
    case ScalarReplayPlan::kConditional:
      return "cs.descriptor-conditional-write.rdna";
    case ScalarReplayPlan::kLoopBody:
      return "cs.descriptor-loop-body-write.rdna";
    default:
      return "cs.descriptor-loop-carried.rdna";
  }
}

bool CsMimgSupported(u32 op) {
  switch (op) {
    case 0x00:
    case 0x01:
    case 0x08:
    case 0x09:
    case 0x0f:
    case 0x10:
    case 0x11:
    case 0x12:
    case 0x14:
    case 0x15:
    case 0x16:
    case 0x17:
    case 0x18:
    case 0x19:
    case 0x1a:
    case 0x20:
    case 0x22:
    case 0x24:
    case 0x27:
    case 0x2c:
    case 0x2f:
    case 0x34:
    case 0x37:
    case 0x44:
    case 0x47:
    case 0x54:
    case 0x57:
    case 0x5f:
      return true;
    default:
      return false;
  }
}

bool PlanResources(const Program& program,
                   u32 lds_dwords,
                   u32 user_sgpr,
                   u64 runtime_mask,
                   bool wave32,
                   RecompiledCs& r,
                   StageContext& sc) {
  auto& bind = sc.cs_bind;
  const ScalarReplayPlan replay = PlanScalarReplay(program, wave32);
  bool uses_gds = false;
  base::HashSet<u32> image_candidates, staged_images;
  const u32 ud_dwords = base::Min(user_sgpr, 16u);
  bool scalar_written[136] = {};
  u32 version[136] = {};

  struct BindingKey {
    u32 base_sgpr;
    u32 kind;
    u32 replay_index;
    u32 versions[8];
  };
  base::Vector<BindingKey> keys;
  u32 index = 0;
  const auto resource = [&](u32 pc, u32 base_sgpr, u32 dwords, u8 kind,
                            bool written, u32 min_bytes, bool reads = true) {
    if (base_sgpr + dwords > 136) {
      gpu::gcn::WarnUnsupported("cs.descriptor-range.rdna", base_sgpr);
      return false;
    }
    bool untouched = true;
    for (u32 k = 0; k < dwords; k++)
      untouched = untouched && !scalar_written[base_sgpr + k];
    const bool inline_user_data = base_sgpr + dwords <= ud_dwords && untouched;
    bool runtime_address = false;
    u32 descriptor_index = index;
    if (!inline_user_data) {
      auto loss = replay.LossAt(base_sgpr, dwords, index);
      if (kind == 1 && written && loss == ScalarReplayPlan::kConditional) {
        descriptor_index = replay.ReachingImageUse(program, base_sgpr, index);
        if (descriptor_index != index)
          loss = ScalarReplayPlan::kCovered;
      }
      if (loss != ScalarReplayPlan::kCovered) {
        if (written && kind == 1 &&
            !(kConditionalImageWrites &&
              loss == ScalarReplayPlan::kConditional)) {
          gpu::gcn::WarnUnsupported(LossTag(loss), base_sgpr);
          return false;
        }
        if (written && kind == 1)
          gpu::gcn::NoteApproximated("cs.descriptor-conditional-write.rdna",
                                     base_sgpr);
        if (kind != 1)
          runtime_address = true;
        else
          gpu::gcn::NoteApproximated("cs.descriptor-unproven-read.rdna",
                                     base_sgpr);
      }
    }
    BindingKey key{.base_sgpr = base_sgpr, .kind = kind};
    if (descriptor_index != index)
      key.replay_index = descriptor_index + 1;
    else
      for (u32 k = 0; k < dwords && k < 8; k++)
        key.versions[k] = version[base_sgpr + k];
    for (u32 i = 0; i < keys.size(); i++) {
      if (std::memcmp(&keys[i], &key, sizeof(key)) != 0)
        continue;
      CsResource& res = r.resources[i];
      res.written = res.written || written;
      res.read = res.read || reads;
      res.runtime_address = res.runtime_address || runtime_address;
      res.min_bytes = base::Max(res.min_bytes, min_bytes);
      bind[pc] = i;
      return true;
    }
    const u32 idx = static_cast<u32>(r.resources.size());
    if (idx >= kMaxCsResources) {
      if (kGpuShtrace) {
        for (const CsResource& res : r.resources)
          BASE_LOGI("rdnacs", "resource {} kind={} sgpr={} pc={:#x}",
                    res.binding, res.kind, res.base_sgpr, res.use_pc);
        BASE_LOGI("rdnacs", "overflow kind={} sgpr={} pc={:#x}", kind,
                  base_sgpr, pc);
      }
      gpu::gcn::WarnUnsupported("cs.resource-count", idx + 1);
      return false;
    }
    keys.push_back(key);
    bind[pc] = idx;
    r.resources.push_back({.base_sgpr = base_sgpr,
                           .use_pc = program[descriptor_index].pc,
                           .binding = idx,
                           .kind = kind,
                           .written = written,
                           .read = reads,
                           .min_bytes = min_bytes,
                           .runtime_address = runtime_address});
    r.resources.back().inline_user_data = inline_user_data;
    return true;
  };

  for (const Inst& inst : program) {
    const u32 w = inst.raw[0], w1 = inst.raw[1];
    switch (inst.enc) {
      case Enc::kSmrd: {
        const Smem smem = DecodeSmem(inst);
        const u32 n = SmemLoadCount(smem.op);
        if (!n || smem.offset < 0) {
          gpu::gcn::WarnUnsupported("smem.cs.rdna", smem.op, w, w1);
          return false;
        }
        const bool buffer = smem.op >= 0x08;
        if (!resource(inst.pc, smem.sbase, buffer ? 4 : 2, buffer ? 0 : 2,
                      false, static_cast<u32>(smem.offset) + n * 4))
          return false;
        if (!buffer && smem.soffset != 125)
          r.resources[bind[inst.pc]].dynamic_offset = true;
        break;
      }
      case Enc::kMubuf: {
        const u32 op = inst.opcode;
        const bool load = op <= 0x03 || (op >= 0x08 && op <= 0x0f) ||
                          op == 0x26 || (op >= 0x80 && op <= 0x83);
        const bool store = (op >= 0x04 && op <= 0x07) || op == 0x18 ||
                           op == 0x1a || (op >= 0x1c && op <= 0x1f) ||
                           op == 0x27 || (op >= 0x84 && op <= 0x87);
        const bool atomic =
            (op >= 0x30 && op <= 0x40) || (op >= 0x50 && op <= 0x5f);
        if ((!load && !store && !atomic) || ((w >> 16) & 1) ||
            ((w1 >> 23) & 1)) {
          gpu::gcn::WarnUnsupported("mubuf.cs.rdna", op, w, w1);
          return false;
        }
        if (!resource(inst.pc, ((w1 >> 16) & 0x1F) * 4, 4, 0, store || atomic,
                      0, !store || atomic))
          return false;
        break;
      }
      case Enc::kMtbuf: {
        const u32 op = inst.opcode;
        if (op > 0x07 || ((w1 >> 23) & 1)) {
          gpu::gcn::WarnUnsupported("mtbuf.cs.rdna", op, w, w1);
          return false;
        }
        if (!resource(inst.pc, ((w1 >> 16) & 0x1F) * 4, 4, 0, op >= 4, 0,
                      op < 4))
          return false;
        break;
      }
      case Enc::kDs: {
        const bool gds = ((w >> 17) & 1) != 0;
        const bool counter = inst.opcode == 0x3d || inst.opcode == 0x3e;
        if (gds && counter) {
          uses_gds = true;
          break;
        }
        if (gds || (!lds_dwords && inst.opcode != 0x35 && inst.opcode != 0xb3)) {
          gpu::gcn::WarnUnsupported("ds.cs.rdna", inst.opcode, w, w1);
          return false;
        }
        break;
      }
      case Enc::kMimg: {
        const u32 op = inst.opcode;
        const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
        if (op == 0xe6 || op == 0xe7) {
          const u32 nsa = (w >> 1) & 3;
          const u32 addresses = ((w1 >> 30) & 1 ? 8u : 11u) + (op == 0xe7);
          if ((w & 0x39f38u) != 0x9f00u || (w1 & 0xbfe00000u) ||
              (nsa && 1 + nsa * 4 < addresses) ||
              (!nsa && (w1 & 255) + addresses > 256) ||
              ((w1 >> 8) & 255) > 252) {
            gpu::gcn::WarnUnsupported("bvh.control.rdna", op, w, w1);
            return false;
          }
          if (!resource(inst.pc, srsrc, 4, 3, false, 0))
            return false;
          break;
        }
        if (op == 0x0e)
          break;
        const bool store =
            op == 0x08 || op == 0x09 || (op >= 0x0f && op <= 0x1a);
        if (!CsMimgSupported(op) || ((w >> 15) & 1) || srsrc + 7 >= 136) {
          gpu::gcn::WarnUnsupported("mimg.cs.rdna", inst.opcode, w, w1);
          return false;
        }
        if (!resource(inst.pc, srsrc, 8, 1, store, 0, op != 0x08 && op != 0x09))
          return false;
        (op == 0 || op == 8 ? image_candidates : staged_images)
            .insert(bind[inst.pc]);
        auto& image = r.resources[bind[inst.pc]];
        if (!store && version[srsrc]) {
          const u32 writer = version[srsrc] - 1;
          const auto& load = program[writer];
          bool same_writer = true;
          for (u32 k = 1; k < 8; k++)
            same_writer &= version[srsrc + k] == version[srsrc];
          const Smem smem = DecodeSmem(load);
          image.table_read = same_writer && load.enc == Enc::kSmrd &&
                             load.opcode == 0x0b && smem.sdst == srsrc &&
                             smem.soffset < 125;
          if (image.table_read && !(smem.offset & 31) &&
              replay.block_of[writer] == replay.block_of[index] &&
              replay.Covers(smem.sbase, 4, writer)) {
            for (u32 previous = writer; previous-- > 0;) {
              const auto& shift = program[previous];
              bool writes_offset = false;
              for (const auto& range : PossibleScalarWrites(shift).range)
                writes_offset |= smem.soffset >= range.first &&
                                 smem.soffset < range.first + range.count;
              if (!writes_offset)
                continue;
              const u32 amount = (shift.raw[0] >> 8) & 255;
              if (shift.enc == Enc::kSop2 && shift.opcode == 0x1e &&
                  amount >= 128 && amount <= 192 &&
                  ((amount - 128) & 31) >= 5 &&
                  replay.block_of[previous] == replay.block_of[writer])
                image.image_table_pc = load.pc;
              break;
            }
          }
        }
        break;
      }
      case Enc::kFlat: {
        const u32 seg = (w >> 14) & 3;
        const u32 op = inst.opcode;
        const u32 saddr = (w1 >> 16) & 0x7f;
        const bool load = op >= 0x08 && op <= 0x0f;
        const bool store =
            op == 0x18 || op == 0x1a || (op >= 0x1c && op <= 0x1f);
        // Plain flat ops address memory like global ones without a scalar
        // base; vcc may hold a global op's 64-bit base.
        const bool no_base = saddr == 125 || saddr == 127;
        if (kCsScratch && seg == 1 && (load || store) &&
            (no_base || saddr < 104))
          break;
        if ((seg != 2 && !(seg == 0 && no_base)) ||
            (saddr >= 104 && saddr != 106 && !no_base) || (!load && !store)) {
          gpu::gcn::WarnUnsupported("flat.cs.rdna", op, w, w1);
          return false;
        }
        // A vector address has no scalar descriptor. Keep it separate
        // from genuine loads and stores based on s[0:1].
        if (!resource(inst.pc, no_base ? 125 : saddr, 2, 2, store, 0, !store))
          return false;
        r.resources[bind[inst.pc]].runtime_address = true;
        r.resources[bind[inst.pc]].dynamic_offset = true;
        break;
      }
      default:
        break;
    }
    for (const ScalarWrites::Range& range :
         PossibleScalarWrites(inst, false, wave32).range)
      for (u32 k = 0; k < range.count && range.first + k < 136; k++) {
        scalar_written[range.first + k] = true;
        version[range.first + k] = index + 1;
      }
    index++;
  }
  if (uses_gds)
    r.gds_binding = static_cast<int>(r.resources.size());
  // Buffers whose V# the dispatch could not work out on the CPU (one per
  // workgroup, say) read it from their SGPRs and reach memory by address.
  for (CsResource& res : r.resources)
    if (res.kind == 0 && res.binding < 64 && ((runtime_mask >> res.binding) & 1))
      res.runtime_address = true;
  // Read-only buffers go through the direct table when nothing else needs the
  // per-dispatch guest map, which the direct table cannot share a kernel with.
  if (kCsDirect && gpu::gcn::g_direct_table &&
      base::NoneOf(r.resources.begin(), r.resources.end(),
                   [](const CsResource& res) {
                     return res.runtime_address && (res.written || res.kind == 3);
                   }))
    for (CsResource& res : r.resources)
      if (res.kind != 1 && res.kind != 3 && !res.written) {
        res.runtime_address = res.direct = true;
        r.direct_reads = true;
      }
  const bool has_runtime =
      base::AnyOf(r.resources.begin(), r.resources.end(),
                  [](const CsResource& res) {
                    return res.runtime_address && !res.direct;
                  });
  for (u32 binding : image_candidates) {
    auto& image = r.resources[binding];
    image.base_mip_only = !staged_images.count(binding);
    // Only linear images can use guest addresses. A pinned format means
    // the dispatch has chosen the staged layout for this binding.
    image.runtime_image =
        has_runtime && image.base_mip_only && !sc.staged_formats.count(binding);
  }
  if (base::AnyOf(r.resources.begin(), r.resources.end(),
                  [](const CsResource& res) {
                    return (res.runtime_address && !res.direct) ||
                           res.runtime_image;
                  })) {
    const bool writes = base::AnyOf(r.resources.begin(), r.resources.end(),
                                    [](const CsResource& res) {
                                      return res.runtime_address && res.written;
                                    });
    for (CsResource& res : r.resources)
      if (res.kind != 1 && (!res.written || writes))
        res.runtime_address = true;
    for (const CsResource& res : r.resources)
      r.guest_memory_written |=
          (res.runtime_address || res.runtime_image) && res.written;
    r.guest_memory_binding = r.resources.size() + (uses_gds ? 1 : 0);
  }
  return true;
}

void EmitSmem(Translator& t, const Inst& inst, StageContext& sc) {
  const Smem smem = DecodeSmem(inst);
  const u32 n = SmemLoadCount(smem.op);
  const int b = gpu::gcn::CsBindingFor(sc, inst.pc);
  if (!n || b < 0) {
    sc.cs_unsupported = true;
    return;
  }
  const Id immediate = t.U32(static_cast<u32>(smem.offset));
  const Id byte_off = smem.soffset == 125
                          ? immediate
                          : t.Add(t.SrcRaw(smem.soffset, 0), immediate);
  const Id dword0 = t.Shr(byte_off, t.U32(2));
  const base::Vector<Id> values =
      gpu::gcn::CsSsboLoads(t, sc, static_cast<u32>(b), dword0, n);
  for (u32 k = 0; k < n; k++)
    t.SetSdst(smem.sdst, k, values[k]);
}

base::Array<Id, 8> MimgAddress(Translator& t, const Inst& inst) {
  const u32 nsa = (inst.raw[0] >> 1) & 0x3;
  const u32 vaddr = inst.raw[1] & 0xFF;
  base::Array<u32, 8> reg;
  for (u32 i = 0; i < reg.size(); i++)
    reg[i] = base::Min(vaddr + i, 255u);
  for (u32 d = 0; d < nsa; d++)
    for (u32 c = 0; c < 4 && 1 + d * 4 + c < reg.size(); c++)
      reg[1 + d * 4 + c] = (inst.raw[2 + d] >> (c * 8)) & 0xFF;
  base::Array<Id, 8> address;
  for (u32 i = 0; i < address.size(); i++)
    address[i] = t.Vg(reg[i]);
  return address;
}

struct LevelExtent {
  Id width;
  Id height;
};

LevelExtent MimgLevelExtent(Translator& t, u32 srsrc, Id lod) {
  const auto field = [&](u32 dword, u32 shift, u32 mask) {
    return t.And(t.Shr(t.Sg(srsrc + dword), t.U32(shift)), t.U32(mask));
  };
  const Id base_width = t.Add(
      t.Or(field(1, 30, 0x3), t.Shl(field(2, 0, 0xFFF), t.U32(2))), t.U32(1));
  const Id base_height = t.Add(field(2, 14, 0x3FFF), t.U32(1));
  const Id base_mip = field(3, 12, 0xF);
  const Id last_mip = t.UMax(base_mip, field(3, 16, 0xF));
  const Id mip = t.Add(base_mip, t.UMin(lod, t.Sub(last_mip, base_mip)));
  return {t.UMax(t.Shr(base_width, mip), t.U32(1)),
          t.UMax(t.Shr(base_height, mip), t.U32(1))};
}

Id ToFloat(Translator& t, Id u) {
  return t.m.Emit(spv::Op::OpConvertUToF, t.t_f, {u});
}

Id StepTexels(Translator& t, Id coord, Id texels, Id extent) {
  return t.m.Bitcast(t.t_u, t.FAdd(t.m.Bitcast(t.t_f, coord),
                                   t.FDiv(texels, ToFloat(t, extent))));
}

void EmitLoweredMimg(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1], op = inst.opcode;
  const bool explicit_lod =
      op == 0x2c || op == 0x34 || op == 0x44 || op == 0x54;
  const bool compare = op == 0x2c || op == 0x2f || op == 0x5f;
  const bool offset =
      op == 0x34 || op == 0x37 || op == 0x54 || op == 0x57 || op == 0x5f;
  const bool gather =
      op == 0x44 || op == 0x47 || op == 0x54 || op == 0x57 || op == 0x5f;
  // Compute has no derivatives to pick a level from; sample the base one.
  if (op == 0x20)
    gpu::gcn::NoteApproximated("mimg.cs.implicit-lod", op);
  const bool da = (w & 0x4000) != 0;
  const u32 dmask = (w >> 8) & 0xF;
  const u32 vdata = (w1 >> 8) & 0xFF;
  const u32 srsrc = ((w1 >> 16) & 0x1F) * 4;
  const u32 ssamp = ((w1 >> 21) & 0x1F) * 4;

  base::Array<Id, 8> address = MimgAddress(t, inst);
  const Id packed_offset = address[0];
  const Id reference = t.m.Bitcast(t.t_f, address[offset ? 1 : 0]);
  const u32 prefix = u32(compare) + u32(offset);
  for (u32 i = 0; i + prefix < address.size(); i++)
    address[i] = address[i + prefix];
  const Id lod = explicit_lod
                     ? t.m.Emit(spv::Op::OpConvertFToU, t.t_u,
                                {t.Ext2(GLSLstd450FMax,
                                        t.m.Bitcast(t.t_f, address[da ? 3 : 2]),
                                        t.F32(0.f))})
                     : t.U32(0);

  Inst plain = inst;
  plain.opcode = explicit_lod ? 0x24u : 0x27u;
  plain.raw[0] = (w & ~((0x7Fu << 18) | 1u)) | (plain.opcode << 18);

  if (offset) {
    const LevelExtent extent = MimgLevelExtent(t, srsrc, lod);
    const auto texels = [&](u32 shift) {
      const Id raw = t.And(t.Shr(packed_offset, t.U32(shift)), t.U32(0x3F));
      const Id value = ToFloat(t, raw);
      return t.SelectF(t.Uge(raw, t.U32(0x20)), t.FSub(value, t.F32(64.f)),
                       value);
    };
    address[0] = StepTexels(t, address[0], texels(0), extent.width);
    address[1] = StepTexels(t, address[1], texels(8), extent.height);
  }

  if (gather && !explicit_lod) {
    plain.opcode = 0x47;
    plain.raw[0] = (plain.raw[0] & ~(0x7fu << 18)) | (plain.opcode << 18);
    gpu::gcn::EmitCsMimg(t, plain, sc, address.data());
  } else if (gather) {
    const LevelExtent extent = MimgLevelExtent(t, srsrc, lod);
    const u32 component = dmask & (~dmask + 1u);
    static const float kStep[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
    for (u32 tap = 0; tap < 4; tap++) {
      base::Array<Id, 8> tapped = address;
      tapped[0] = StepTexels(t, tapped[0], t.F32(kStep[tap][0]), extent.width);
      tapped[1] = StepTexels(t, tapped[1], t.F32(kStep[tap][1]), extent.height);
      Inst one = plain;
      one.raw[0] = (plain.raw[0] & ~(0xFu << 8)) | (component << 8);
      one.raw[1] = (w1 & ~0xFF00u) | (((vdata + tap) & 0xFF) << 8);
      gpu::gcn::EmitCsMimg(t, one, sc, tapped.data());
    }
    return;
  }

  if (!gather)
    gpu::gcn::EmitCsMimg(t, plain, sc, address.data());
  if (!compare)
    return;
  const Id func = t.And(t.Shr(t.Sg(ssamp), t.U32(13)), t.U32(0x7));
  static const spv::Op kCompare[8] = {
      spv::Op::OpFOrdEqual,
      spv::Op::OpFOrdLessThan,
      spv::Op::OpFOrdEqual,
      spv::Op::OpFOrdLessThanEqual,
      spv::Op::OpFOrdGreaterThan,
      spv::Op::OpFOrdNotEqual,
      spv::Op::OpFOrdGreaterThanEqual,
      spv::Op::OpFOrdEqual,
  };
  for (u32 tap = 0; tap < (gather ? 4u : 1u); tap++) {
    const Id depth = t.m.Bitcast(t.t_f, t.Vg(vdata + tap));
    Id pass = t.m.ConstBool(false);
    for (u32 f = 1; f < 8; f++) {
      const Id value =
          f == 7 ? t.m.ConstBool(true)
                 : t.m.Emit(kCompare[f], t.t_bool, {reference, depth});
      pass = t.m.Emit(spv::Op::OpSelect, t.t_bool,
                      {t.Eq(func, t.U32(f)), value, pass});
    }
    t.SetVgF(vdata + tap, t.SelectF(pass, t.F32(1.f), t.F32(0.f)));
  }
}

void ReportDecline(const u32* cs_code, size_t insts) {
  static base::HashSet<u64> reported;
  static const guest::SessionReset reset_reported(
      [] { guest::ResetResource(reported); });
  const u64 address = reinterpret_cast<uintptr_t>(cs_code);
  if (!reported.insert(address).second)
    return;
  BASE_LOGI("rdnacs", "declined CS @{:#x} ({} insts) on [{}]; dispatch skipped",
            static_cast<unsigned long>(address), insts,
            gpu::gcn::UnsupportedOps().c_str());
}

bool NeedsWaveLockstep(const Program& program, bool& entry_readfirstlane) {
  u32 lds = 0;
  u32 entry_end = ~0u, last_read_end = 0;
  for (const Inst& inst : program) {
    lds |= LdsAccess(inst);
    if (inst.enc == Enc::kVop1 && inst.opcode == 0x02)  // v_readfirstlane_b32
      last_read_end = inst.pc + inst.size;
    if ((inst.enc == Enc::kSopp &&
         (inst.opcode == 2 || (inst.opcode >= 4 && inst.opcode <= 9))) ||
        (inst.enc == Enc::kSopk && inst.opcode == 0x16)) {
      const u32 target = inst.pc + inst.size + static_cast<i16>(inst.raw[0]);
      entry_end = base::Min(entry_end, base::Min(inst.pc, target));
    }
    if (inst.extension == gpu::gcn::InstExtension::kDpp ||
        inst.extension == gpu::gcn::InstExtension::kDpp8 ||
        inst.extension == gpu::gcn::InstExtension::kDpp8Fi ||
        (inst.enc == Enc::kVop3 &&
         (inst.opcode == 0x360 || inst.opcode == 0x377 ||
          inst.opcode == 0x378)))
      return true;
    if (inst.enc == Enc::kVop3 &&
        (inst.opcode == 0x365 || inst.opcode == 0x366))
      return true;
    if (inst.enc == Enc::kSop1 && inst.opcode >= 0x0d && inst.opcode <= 0x16)
      return true;
    if (inst.enc == Enc::kDs && inst.opcode == 0xb3)
      return true;
  }
  if (lds == 3 || last_read_end > entry_end)
    return true;
  // Both halves still reach the entry block together. Exchange there without
  // running the whole shader as two guest lanes per invocation.
  entry_readfirstlane = last_read_end != 0;
  return false;
}

bool NativeMimgForm(u32 op) {
  switch (op) {
    case 0x00:
    case 0x01:
    case 0x22:
    case 0x24:
    case 0x27:
    case 0x2c:
    case 0x2f:
    case 0x34:
    case 0x37:
    case 0x47:
    case 0x57:
    case 0x5f:
      return true;
    default:
      return false;
  }
}

u64 NativeImageCandidates(const Program& program,
                          const RecompiledCs& r,
                          const base::HashMap<u32, u32>& bind) {
  u64 ok = 0, bad = 0;
  for (const Inst& inst : program) {
    if (inst.enc != Enc::kMimg)
      continue;
    const auto it = bind.find(inst.pc);
    if (it == bind.end() || it->second >= 64)
      continue;
    const u32 w = inst.raw[0], w1 = inst.raw[1];
    const u32 dim = (w >> 3) & 0x7;
    const bool plain =
        !((w >> 12) & 1) && !((w >> 15) & 0x7) && !((w1 >> 30) & 0x3);
    (NativeMimgForm(inst.opcode) && plain && dim <= 5 && dim != 3 ? ok : bad) |=
        1ull << it->second;
  }
  return gpu::gcn::DropUnsampledResources(r, ok & ~bad);
}

bool TranslateCs(const Program& program,
                 u32 num_thread_x,
                 u32 num_thread_y,
                 u32 num_thread_z,
                 u32 user_sgpr,
                 u32 tgid_enable,
                 u32 lds_dwords,
                 bool wave32,
                 u64 native_mask,
                 u64 uint_mask,
                 u64 runtime_mask,
                 bool plan_only,
                 const base::Vector<u32>& formats,
                 u32 scratch_lane_bytes,
                 RecompiledCs& r,
                 Translator& t) {
  if (program.empty())
    return false;
  DumpCsProgram(program);
  StageContext sc;
  for (u32 f : formats) {
    if ((f & 0xFFFF) == gpu::gcn::kCsBindlessImage)
      sc.cs_bindless.insert(f >> 16);
    else
      sc.staged_formats[f >> 16] = f & 0xFFFF;
  }
  sc.is_cs = true;
  sc.lds_dwords = lds_dwords * 128;
  if (!PlanResources(program, sc.lds_dwords, user_sgpr, runtime_mask, wave32, r,
                     sc) ||
      r.resources.empty())
    return false;
  r.native_candidates = NativeImageCandidates(program, r, sc.cs_bind);
  gpu::gcn::MimgBindingPlan image_plan;
  if (r.native_candidates && (plan_only || native_mask)) {
    image_plan = RdnaPlanMimg(program);
    // Too many images to bind natively: every image goes through staging.
    if (image_plan.binding_srsrc.size() > StageContext::kMaxPsSamplers) {
      gpu::gcn::NoteApproximated("cs.sampler-count-staged",
                                 image_plan.binding_srsrc.size());
      r.native_candidates = 0;
    }
  }
  if (plan_only)
    return true;
  for (auto& res : r.resources) {
    if (!sc.cs_bindless.count(res.binding))
      continue;
    if (res.kind != 1 || res.written)
      return false;
    res.runtime_image = false;
    res.bindless = r.bindless = true;
  }
  const u64 native = native_mask & r.native_candidates;
  if (native) {
    sc.mimg_plan = &image_plan;
    sc.tex_binding_base = gpu::gcn::kCsTexBindingBase;
    sc.tex_3d_mask = RdnaTexDimMask(program, image_plan, 1u << 2);
    sc.tex_1d_mask = RdnaTexDimMask(program, image_plan, (1u << 0) | (1u << 4));
    sc.tex_uint_mask = uint_mask;
    r.textures_3d = sc.tex_3d_mask;
    r.textures.assign(image_plan.binding_srsrc.size(), -1);
    for (const Inst& inst : program) {
      const auto it = sc.cs_bind.find(inst.pc);
      if (inst.enc != Enc::kMimg || it == sc.cs_bind.end() ||
          it->second >= 64 || !((native >> it->second) & 1))
        continue;
      sc.cs_native.insert(it->second);
      const u32 b = image_plan.binding_by_pc[inst.pc];
      r.textures[b] = static_cast<int>(gpu::gcn::kCsTexBindingBase + b);
    }
  }

  bool uses_lane_id = false;
  for (const Inst& inst : program)
    if ((inst.enc == Enc::kDs &&
         (inst.opcode == 0x35 || inst.opcode == 0xb3)) ||
        (inst.enc == Enc::kVop3 &&
         (inst.opcode == 0x377 || inst.opcode == 0x378)) ||
        inst.extension == gpu::gcn::InstExtension::kDpp ||
        inst.extension == gpu::gcn::InstExtension::kDpp8 ||
        inst.extension == gpu::gcn::InstExtension::kDpp8Fi) {
      uses_lane_id = true;
      break;
    }

  t.rdna_sources = true;
  const u32 threads = base::Max(num_thread_x, 1u) *
                      base::Max(num_thread_y, 1u) *
                      base::Max(num_thread_z, 1u);
  if (!wave32 && gpu::gcn::WaveSplitsAcrossSubgroups()) {
    sc.wave_lockstep = NeedsWaveLockstep(program, t.entry_readfirstlane);
    if (t.entry_readfirstlane &&
        (threads % 64 || gpu::gcn::HostSubgroupSize() != 32 ||
         !gpu::gcn::HostSubgroupFixed())) {
      t.entry_readfirstlane = false;
      sc.wave_lockstep = true;
    }
    sc.lds_sync = sc.wave_lockstep;
  }
  // Two lanes per invocation instead of lock-stepping every wave of the
  // workgroup; GDS counters still want the lock-step exchange.
  t.dual = kDualLanes && sc.wave_lockstep &&
           r.gds_binding < 0;
  if (t.dual) {
    sc.wave_lockstep = false;
    uses_lane_id = true;
  }
  t.wave_size = wave32 ? 32 : 64;
  t.full_wave_masks = sc.wave_lockstep;
  t.movrel_m0 = PlanMovrelIndices(program);
  t.InitTypes(&program);
  gpu::gcn::DeclareCsBuffers(t, sc, r);
  for (const CsResource& res : r.resources) {
    if (res.runtime_address)
      sc.cs_runtime_resources[res.binding] = {res.kind, res.base_sgpr};
    if (res.runtime_image)
      sc.cs_runtime_images.insert(res.binding);
  }
  if (r.gds_binding >= 0 || sc.wave_lockstep || t.entry_readfirstlane) {
    t.xchg_lanes = threads;
    const Id exchange = t.m.TypeArrayUndecorated(t.t_u, t.xchg_lanes * 2 + 1);
    t.xchg_var =
        t.m.Variable(t.m.TypePointer(spv::StorageClass::Workgroup, exchange),
                     spv::StorageClass::Workgroup);
    t.m.Name(t.xchg_var, "wave_exchange");
  }

  gpu::gcn::DeclareCsLds(t, sc);
  const Id pc_var = gpu::gcn::DeclareCsPushBlock(t, sc);
  const gpu::gcn::CsBuiltins builtins = gpu::gcn::DeclareCsBuiltins(t);
  base::Vector<Id> iface{builtins.local_id, builtins.group_id};
  Id subgroup_id = 0;
  if (t.dual) {
    subgroup_id = t.m.Variable(t.m.TypePointer(spv::StorageClass::Input, t.t_u),
                               spv::StorageClass::Input);
    t.m.Decorate(subgroup_id, spv::Decoration::BuiltIn,
                 {static_cast<u32>(spv::BuiltIn::SubgroupId)});
    iface.push_back(subgroup_id);
  }
  if (uses_lane_id) {
    t.m.Capability(spv::Capability::GroupNonUniform);
    t.m.Capability(spv::Capability::GroupNonUniformShuffle);
    sc.subgroup_local_id =
        t.m.Variable(t.m.TypePointer(spv::StorageClass::Input, t.t_u),
                     spv::StorageClass::Input);
    t.m.Decorate(sc.subgroup_local_id, spv::Decoration::BuiltIn,
                 {static_cast<u32>(spv::BuiltIn::SubgroupLocalInvocationId)});
    iface.push_back(sc.subgroup_local_id);
  }

  if (base::AnyOf(program.begin(), program.end(), [](const Inst& inst) {
        return inst.enc == Enc::kFlat && ((inst.raw[0] >> 14) & 3) == 1;
      })) {
    if (kCsScratchBytes)
      scratch_lane_bytes = kCsScratchBytes;
    sc.scratch_dwords =
        scratch_lane_bytes
            ? base::Max((scratch_lane_bytes + 3) / 4 * 4, kMinScratchDwords)
            : kScratchDwords;
    static int logged = 0;
    if (logged++ < 16) {
      BASE_LOGI("rdnacs", "scratch {} bytes per lane stated, {} given",
                scratch_lane_bytes, sc.scratch_dwords * 4);
      if (kScratchDump) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/scratch_%02d.bin",
                      kScratchDump.get(), logged);
        if (std::FILE* f = std::fopen(path, "wb")) {
          for (const Inst& in : program)
            std::fwrite(in.raw, 4, in.size, f);
          std::fclose(f);
        }
      }
    }
    if (sc.scratch_dwords > kMaxScratchDwords) {
      gpu::gcn::WarnUnsupported("cs.scratch-size", sc.scratch_dwords);
      return false;
    }
    // One extra dword takes out-of-range stores.
    const Id array =
        t.m.TypePointer(spv::StorageClass::Private,
                        t.m.TypeArray(t.t_u, sc.scratch_dwords + 1));
    for (u32 h = 0; h < (t.dual ? 2u : 1u); h++) {
      sc.scratch_vars[h] = t.m.Variable(array, spv::StorageClass::Private);
      t.m.Name(sc.scratch_vars[h], "scratch");
    }
  }
  if (r.guest_memory_binding >= 0)
    gpu::gcn::DeclareGuestMemory(t, sc, r.guest_memory_binding);
  else if (r.direct_reads)
    gpu::gcn::DeclareDirectMemory(t, sc);
  sc.cs_direct = r.direct_reads && r.guest_memory_binding < 0;
  if (r.bindless) {
    gpu::gcn::BindlessLookup(t, sc, 0);
    gpu::gcn::BindlessLookup(t, sc, 1);
  }
  const Id main_fn = t.m.BeginFunction(t.t_void, t.t_fn);
  sc.main_fn = main_fn;
  gpu::gcn::SeedCsUserData(t, pc_var, builtins.group_id, user_sgpr,
                           tgid_enable);
  if (gpu::gcn::g_lane_probe)
    t.lane_probe_group =
        t.m.Load(t.m.TypeVec(t.t_u, 3), builtins.group_id);
  if (t.dual) {
    const u32 nx = base::Max(num_thread_x, 1u), ny = base::Max(num_thread_y, 1u);
    const Id arr_vg = t.VgprArrayType();
    t.other_vgpr =
        t.m.Variable(t.m.TypePointer(spv::StorageClass::Private, arr_vg),
                     spv::StorageClass::Private, t.m.ConstNull(arr_vg));
    t.lane_masks = t.wave_masks = true;
    const Id sid = t.m.Load(t.t_u, sc.subgroup_local_id);
    const Id wave_first = t.Mul(t.m.Load(t.t_u, subgroup_id), t.U32(64));
    Id live[2];
    for (u32 h = 0; h < 2; h++) {
      t.half_lane[h] = t.Add(sid, t.U32(h * 32));
      t.SetHalf(h);
      const Id thread = t.Add(wave_first, t.half_lane[h]);
      const auto div = [&](Id a, u32 b) {
        return t.m.Emit(spv::Op::OpUDiv, t.t_u, {a, t.U32(b)});
      };
      const auto mod = [&](Id a, u32 b) {
        return t.m.Emit(spv::Op::OpUMod, t.t_u, {a, t.U32(b)});
      };
      t.SetVg(0, mod(thread, nx));
      t.SetVg(1, mod(div(thread, nx), ny));
      t.SetVg(2, div(thread, nx * ny));
      live[h] = t.Ult(thread, t.U32(threads));
    }
    t.SetHalf(0);
    t.lane_id = t.mask_lane_id = t.half_lane[0];
    t.SetSg(126, t.BallotLow(live[0]));
    t.SetSg(127, t.BallotLow(live[1]));
    t.predicate_vector = true;
    EmitCfg(t, program, sc);
    if (sc.cs_unsupported)
      return false;
    t.m.ReturnVoid();
    t.m.EndFunction();
    t.m.EntryPoint(spv::ExecutionModel::GLCompute, main_fn, "main", iface);
    const u32 invocations = (threads + 63) / 64 * 32;
    t.m.ExecMode(main_fn, spv::ExecutionMode::LocalSize, {invocations, 1, 1});
    r.local_size[0] = invocations;
    return true;
  }
  const Id p_in_u = t.m.TypePointer(spv::StorageClass::Input, t.t_u);
  for (u32 c = 0; c < 3; c++)
    t.SetVg(c, t.m.Load(t.t_u, t.m.AccessChain(p_in_u, builtins.local_id,
                                               {t.U32(c)})));
  t.lane_masks = true;
  const Id local_index = t.Add(
      t.Vg(0), t.Mul(t.U32(base::Max(num_thread_x, 1u)),
                     t.Add(t.Vg(1), t.Mul(t.U32(base::Max(num_thread_y, 1u)),
                                          t.Vg(2)))));
  t.mask_lane_id = t.And(local_index, t.U32(t.wave_size - 1));
  t.xchg_index = local_index;
  t.wave_base = t.And(local_index, t.U32(~(t.wave_size - 1)));
  t.lane_id = t.mask_lane_id;
  t.SeedExec();
  t.predicate_vector = true;
  EmitCfg(t, program, sc);
  if (sc.cs_unsupported)
    return false;
  gpu::gcn::FinishCs(t, main_fn, iface, num_thread_x, num_thread_y,
                     num_thread_z, r);
  return true;
}

}  // namespace

// Scratch is lane-private memory: an array per lane (per lane half in dual
// mode), addressed by VADDR or SADDR plus the offset.
static void EmitScratch(Translator& t, const Inst& inst, StageContext& sc) {
  const u32 w = inst.raw[0], w1 = inst.raw[1], op = inst.opcode;
  const u32 vaddr = w1 & 0xff, data = (w1 >> 8) & 0xff;
  const u32 saddr = (w1 >> 16) & 0x7f, vdst = (w1 >> 24) & 0xff;
  const i32 offset = static_cast<i32>(w << 20) >> 20;
  const Id base = saddr == 125 || saddr == 127 ? t.Vg(vaddr) : t.Sg(saddr);
  const Id address = t.Add(base, t.U32(static_cast<u32>(offset)));
  const Id first = t.Shr(address, t.U32(2));
  const Id array = sc.scratch_vars[t.dual ? t.half : 0];
  const Id size = t.U32(sc.scratch_dwords);
  const auto index = [&](u32 k) { return t.Add(first, t.U32(k)); };
  const auto ptr = [&](u32 k) {
    return t.m.AccessChain(t.p_priv_u, array, {t.UMin(index(k), size)});
  };
  // Out-of-range scratch reads return zero, as on hardware.
  const auto load = [&](u32 k) {
    return t.SelectB(t.Ult(index(k), size), t.m.Load(t.t_u, ptr(k)), t.U32(0));
  };
  const Id shift = t.Shl(t.And(address, t.U32(3)), t.U32(3));
  switch (op) {
    case 0x08:
    case 0x09:
    case 0x0a:
    case 0x0b: {
      const u32 bits = op <= 0x09 ? 8 : 16;
      Id v = t.And(t.Shr(load(0), shift),
                   t.U32((1u << bits) - 1));
      if (op & 1)
        v = t.Sar(t.Shl(v, t.U32(32 - bits)), t.U32(32 - bits));
      t.SetVg(vdst, v);
      return;
    }
    case 0x0c:
    case 0x0d:
    case 0x0e:
    case 0x0f: {
      const u32 n = op == 0x0c ? 1 : op == 0x0d ? 2 : op == 0x0e ? 4 : 3;
      base::Vector<Id> values;
      for (u32 k = 0; k < n; k++)
        values.push_back(load(k));
      for (u32 k = 0; k < n; k++)
        t.SetVg(vdst + k, values[k]);
      return;
    }
    case 0x18:
    case 0x1a: {
      const Id mask = t.Shl(t.U32(op == 0x18 ? 0xffu : 0xffffu), shift);
      const Id old = t.m.Load(t.t_u, ptr(0));
      t.m.Store(ptr(0), t.Or(t.And(old, t.Not(mask)),
                             t.And(t.Shl(t.Vg(data), shift), mask)));
      return;
    }
    default: {
      const u32 n = op == 0x1c ? 1 : op == 0x1d ? 2 : op == 0x1e ? 4 : 3;
      for (u32 k = 0; k < n; k++)
        t.m.Store(ptr(k), t.Vg(data + k));
      return;
    }
  }
}

static bool EmitCsMemoryUnpredicated(Translator& t,
                                     const Inst& inst,
                                     StageContext& sc) {
  sc.cs_cur_pc = inst.pc;
  switch (inst.enc) {
    case Enc::kSmrd:
      EmitSmem(t, inst, sc);
      return true;
    case Enc::kFlat:
      if (((inst.raw[0] >> 14) & 3) == 1)
        EmitScratch(t, inst, sc);
      else
        gpu::gcn::EmitCsGlobal(t, inst, sc);
      return true;
    case Enc::kMubuf:
      gpu::gcn::EmitCsMubuf(t, inst, sc);
      return true;
    case Enc::kMtbuf: {
      u32 dfmt = 0, nfmt = 0;
      DecodeBufferFormat((inst.raw[0] >> 19) & 0x7f, dfmt, nfmt);
      Inst lowered = inst;
      lowered.raw[0] =
          (inst.raw[0] & ~(0x7fu << 19)) | (dfmt << 19) | (nfmt << 23);
      gpu::gcn::EmitCsMtbuf(t, lowered, sc);
      return true;
    }
    case Enc::kDs:
      if (((inst.raw[0] >> 17) & 1) && sc.gds_var)
        gpu::gcn::EmitGdsCounter(t, inst, sc);
      else
        gpu::gcn::EmitDs(t, inst, sc);
      return true;
    case Enc::kMimg: {
      if (inst.opcode == 0xe6 || inst.opcode == 0xe7) {
        EmitBvh(t, inst, sc);
        return true;
      }
      const u32 w = inst.raw[0];
      const u32 dim = (w >> 3) & 0x7;
      const bool arrayed_dim = dim == 3 || dim == 4 || dim == 5;
      Inst lowered = inst;
      lowered.raw[0] = (w & ~0x4000u) | (arrayed_dim ? 0x4000u : 0u);
      switch (inst.opcode) {
        case 0x20:
        case 0x2c:
        case 0x2f:
        case 0x34:
        case 0x37:
        case 0x44:
        case 0x47:
        case 0x54:
        case 0x57:
        case 0x5f:
          EmitLoweredMimg(t, lowered, sc);
          return true;
        default:
          break;
      }
      const u32 nsa = (w >> 1) & 0x3;
      if (nsa) {
        base::Array<gpu::gcn::Id, 13> address{};
        address[0] = t.Vg(inst.raw[1] & 0xFF);
        for (u32 d = 0; d < nsa; d++)
          for (u32 c = 0; c < 4; c++)
            address[1 + d * 4 + c] = t.Vg((inst.raw[2 + d] >> (c * 8)) & 0xFF);
        gpu::gcn::EmitCsMimg(t, lowered, sc, address.data());
        return true;
      }
      gpu::gcn::EmitCsMimg(t, lowered, sc);
      return true;
    }
    default:
      return false;
  }
}

bool EmitCsMemory(Translator& t, const Inst& inst, StageContext& sc) {
  if (inst.enc == Enc::kDs && ((inst.raw[0] >> 17) & 1) &&
      (inst.opcode == 0x3d || inst.opcode == 0x3e) && t.CanExchange()) {
    return EmitCsMemoryUnpredicated(t, inst, sc);
  }
  const u32 op = inst.opcode;
  const bool writes =
      (inst.enc == Enc::kMubuf &&
       ((op >= 0x04 && op <= 0x07) || (op >= 0x18 && op <= 0x1f) ||
        op == 0x27 || (op >= 0x30 && op <= 0x5f) ||
        (op >= 0x84 && op <= 0x87))) ||
      (inst.enc == Enc::kMtbuf &&
       ((op >= 0x04 && op <= 0x07) || (op >= 0x0c && op <= 0x0f))) ||
      (inst.enc == Enc::kFlat && ((inst.raw[0] >> 14) & 3) == 1 &&
       op >= 0x18 && op <= 0x1f) ||
      (inst.enc == Enc::kMimg &&
       (op == 0x08 || op == 0x09 || (op >= 0x0f && op <= 0x1b))) ||
      (inst.enc == Enc::kDs && op != 0x35 && !(op >= 0x36 && op <= 0x38) &&
       !(op >= 0x76 && op <= 0x78) && op != 0xfe && op != 0xff);
  if (!writes || !t.predicate_vector)
    return EmitCsMemoryUnpredicated(t, inst, sc);
  const Id body = t.m.NewBlock(), merge = t.m.NewBlock();
  const Id active = t.LaneActive(t.Exec());
  t.m.SelectionMerge(merge);
  t.m.BranchConditional(active, body, merge);
  t.m.OpenBlock(body);
  const bool handled = EmitCsMemoryUnpredicated(t, inst, sc);
  t.m.Branch(merge);
  t.m.OpenBlock(merge);
  return handled;
}

gpu::gcn::RecompiledCs RecompileCompute(const CsShaderInputs& in) {
  const auto& [cs_code, num_thread_x, num_thread_y, num_thread_z, user_sgpr,
               tgid_enable, lds_dwords, trap_present, wave32, native_mask,
               uint_mask, runtime_mask, plan_only, formats, user_data,
               scratch_lane_bytes, vgprs] =
      in;
  RecompiledCs r;
  const u32 code_dwords = ComputeCodeDwords(cs_code);
  if (!code_dwords)
    return r;
  Program program = ReachableProgram(DecodeShader(cs_code, code_dwords));
  if (program.empty())
    return r;
  const auto& last = program.back();
  if (Truncated(last, code_dwords)) {
    gpu::gcn::WarnUnsupported("cs.truncated.rdna", last.pc);
    return r;
  }
  if (user_data && HasIndirectCalls(program))
    program = *CachedInlinedProgram(cs_code, code_dwords, user_data,
                                    base::Min(user_sgpr, 16u));
  if (!trap_present)
    for (Inst& inst : program)
      if (inst.enc == Enc::kSopp && inst.opcode == 0x12) {
        inst.opcode = 0;
        inst.raw[0] = 0xbf800000;
      }

  if (const char* dir = kCsCodeDump) {
    const base::String path = base::Format("{}/cs_{:x}.bin", dir,
                                           reinterpret_cast<u64>(cs_code));
    if (::access(path.c_str(), F_OK) != 0)
      if (FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(cs_code, 4, code_dwords, f);
        std::fclose(f);
      }
  }
  gpu::gcn::ResetUnsupported();
  if (program.size() == 1 && program.front().enc == Enc::kSopp &&
      program.front().opcode == 0x01) {  // s_endpgm
    r.ok = true;
    r.no_op = true;
    return r;
  }
  Translator t;
  t.vgpr_alloc = vgprs;
  SetComputeAddress(reinterpret_cast<u64>(cs_code));
  RecompiledCs tmp;
  if (!TranslateCs(program, num_thread_x, num_thread_y, num_thread_z, user_sgpr,
                   tgid_enable, lds_dwords, wave32, native_mask, uint_mask,
                   runtime_mask,
                   plan_only, formats, scratch_lane_bytes, tmp, t) ||
      gpu::gcn::HadUnsupported()) {
    ReportDecline(cs_code, program.size());
    return r;
  }
  if (plan_only) {
    tmp.ok = true;
    return tmp;
  }

  const base::Vector<u32> spv_bin = t.m.Assemble();
  base::String err;
  if (!gpu::gcn::spirv::FinalizeOrValidate(spv_bin, &tmp.spirv, &err)) {
    BASE_LOGI("rdnacs", "CS invalid @{:p}: {}",
              static_cast<const void*>(cs_code), err.c_str());
    return r;
  }
  if (tmp.spirv.empty())
    return r;
  if (gpu::kPipelineStats || gpu::kVramTrace)
    BASE_LOGI("pipestats", "cs {:p} -> {:016x} {} words",
              static_cast<const void*>(cs_code),
              (unsigned long long)hash::Fnv1a64(tmp.spirv.data(),
                                                tmp.spirv.size() * 4),
              tmp.spirv.size());
  if (const char* dir = kSpvDump) {
    char path[512];
    // Variants of one shader (prefetch, native images, formats) differ in
    // content; the hash keeps each and matches DELTA_GPU_PIPELINE_STATS.
    std::snprintf(path, sizeof(path), "%s/cs_%lx%s_%016llx.spv", dir,
                  (unsigned long)reinterpret_cast<uintptr_t>(cs_code),
                  t.dual ? "_dual" : "",
                  (unsigned long long)hash::Fnv1a64(tmp.spirv.data(),
                                                    tmp.spirv.size() * 4));
    if (FILE* f = std::fopen(path, "wb")) {
      std::fwrite(tmp.spirv.data(), 4, tmp.spirv.size(), f);
      std::fclose(f);
    }
  }
  tmp.ok = true;
  return tmp;
}

}  // namespace gpu::rdna

