/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "gpu/ps5/compute_dispatch.h"
#include "gpu/render/memory/guest_direct.h"
#include "base/arch.h"
#include "guest/session.h"

#include <chrono>
#include <cstring>

#include "base/logging.h"
#include "options/options.h"

#include "base/algorithm.h"
#include "base/containers/array.h"
#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/set.h"
#include "base/containers/vector.h"
#include "base/math/value_bounds.h"
#include "base/strings/format.h"
#include "base/strings/xstring.h"
#include "gpu/gcn/gcn_detile.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/guest_memory.h"
#include "gpu/ps5/cmd_trace.h"
#include "gpu/ps5/draw_state.h"
#include "gpu/ps5/guest_address.h"
#include "gpu/ps5/guest_memory_ranges.h"
#include "gpu/ps5/rdna/rdna_compute.h"
#include "gpu/ps5/rdna/rdna_resource.h"
#include "gpu/ps5/shader_cache.h"
#include "gpu/render/draw/draw_recomp.h"
#include "gpu/render/image/bindless.h"
#include "gpu/render/image/render_target.h"
#include "gpu/render/image/texture_cache.h"
#include "gpu/render/renderer.h"
#include "profile/profile.h"

namespace {
DELTA_OPTION(bool, kNoCs, "DELTA_GPU_NOCS", false);
DELTA_OPTION(const char*, kCsProbe, "DELTA_GPU_CSPROBE", nullptr);
DELTA_OPTION(const char*,
             kCsSkip,
             "DELTA_GPU_CS_SKIP",
             nullptr,
             "<hex addr prefix>,...: never dispatch compute shaders whose "
             "address starts with one of these");
DELTA_OPTION(bool, kCsAnyMem, "DELTA_PS5_CSANYMEM", false);
// DELTA_GPU_CS_WATCH=<guest address>: after every dispatch, settle the
// watched bytes into guest memory and log the dispatch that changed them.
// Slow (one GPU round trip per dispatch); arms after _AFTER seconds.
DELTA_OPTION(u64, kCsWatch, "DELTA_GPU_CS_WATCH", 0);
DELTA_OPTION(u32, kCsWatchBytes, "DELTA_GPU_CS_WATCH_BYTES", 16);
DELTA_OPTION(float, kCsWatchAfter, "DELTA_GPU_CS_WATCH_AFTER", 0.f);
}  // namespace

namespace gpu::ps5 {
namespace {

constexpr u64 kMaxShaderBytes = 4096 * sizeof(u32);
constexpr u64 kMaxResource = 256ull * 1024 * 1024;
constexpr u64 kMaxImageStaging = 1024ull * 1024 * 1024;

u64 MaxResourceBytes() {
  return kCsAnyMem ? 2 * kMaxResource : kMaxResource;
}

struct ResourceRange {
  u64 base = 0;
  u64 size = 0;
  u64 guest_size = 0;
  gcn::TImage image;
  bool image_staging = false;
  bool zero_fill = false;
  u32 elem_bytes = 4;
  u32 stage_elem_bytes = 4;
  bool ok = true;
};

ResourceRange ResolveImageResource(u64 cs_addr,
                                   const gcn::CsResource& res,
                                   const u32* descriptor) {
  ResourceRange out;
  base::Array<u32, 8> view;
  if (res.base_mip_only) {
    base::CopyN(descriptor, view.size(), view.begin());
    const u32 base_mip = (view[3] >> 12) & 15;
    if (base_mip <= ((view[3] >> 16) & 15))
      view[3] = (view[3] & ~0xf0000u) | (base_mip << 16);
    descriptor = view.data();
  }
  const gcn::TImage t =
      rdna::DecodeTImage(descriptor, false, /*allow_block_view=*/true);
  const bool r8 = t.dfmt == 1 && (t.nfmt == 0 || t.nfmt == 4);
  const bool rgba8 =
      t.dfmt == 10 && (t.nfmt == 0 || t.nfmt == 4 || t.nfmt == 5 ||
                       (t.nfmt == 9 && !res.written));
  const bool r32 = t.dfmt == 4 && (t.nfmt == 4 || t.nfmt == 5 || t.nfmt == 7);
  const bool rg16f = t.dfmt == 5 && t.nfmt == 7;
  const bool rg16i = t.dfmt == 5 && (t.nfmt == 4 || t.nfmt == 5);
  const bool r16 = t.dfmt == 2 && (t.nfmt == 0 || t.nfmt == 4 ||
                                   t.nfmt == 5 || t.nfmt == 7);
  const bool rg16 = t.dfmt == 5 && t.nfmt == 0;
  const bool rgb10a2 = t.dfmt == 9 && t.nfmt == 0;
  const bool rgb9e5 = t.dfmt == 34 && t.nfmt == 7 && !res.written;
  const bool rgb5a1 = t.dfmt == 17 && t.nfmt == 0;
  const bool rg8 = t.dfmt == 3 && (t.nfmt == 0 || t.nfmt == 4);
  const bool rgba16 = t.dfmt == 12 && (t.nfmt == 0 || t.nfmt == 4 ||
                                       t.nfmt == 5 || t.nfmt == 7);
  const bool r11g11b10f = t.dfmt == 6 && t.nfmt == 7;
  const bool rg32 = t.dfmt == 11 && (t.nfmt == 4 || t.nfmt == 5 || t.nfmt == 7);
  const bool block128 =
      t.dfmt == 14 && (t.nfmt == 4 || t.nfmt == 5 || t.nfmt == 7);
  // BC1..BC5 and BC7, decoded to RGBA8 at staging.
  const bool bc_rgba8 = t.dfmt >= 35 && t.dfmt <= 41 && t.dfmt != 40 &&
                        (t.nfmt == 0 || t.nfmt == 9) && !res.written &&
                        t.type != 10 &&
                        (t.mip_levels == 1 || (!(t.width & (t.width - 1)) &&
                                               !(t.height & (t.height - 1))));
  const bool bc_half_block = t.dfmt == 35 || t.dfmt == 38;
  const bool bc6 = t.dfmt == 40 && (t.nfmt == 0 || t.nfmt == 1) &&
                   !res.written && t.type != 10 &&
                   (t.mip_levels == 1 || (!(t.width & (t.width - 1)) &&
                                          !(t.height & (t.height - 1))));
  const bool compressed = bc_rgba8 || bc6;
  out.elem_bytes = (block128 || bc6 || (bc_rgba8 && !bc_half_block)) ? 16u
                   : (rgba16 || rg32 || bc_rgba8)                    ? 8u
                   : (r16 || rg8 || rgb5a1)                          ? 2u
                   : r8                                              ? 1u
                                                                     : 4u;
  out.stage_elem_bytes = (r11g11b10f || bc6) ? 16u
                         : bc_rgba8          ? 4u
                                             : base::Max(out.elem_bytes, 4u);

  const bool supported_type = t.type >= 8 && t.type <= 13;
  const bool supported_format = r8 || rgba8 || r32 || rg16f || rg16i || r16 ||
                                rg16 || rgb10a2 || rgb9e5 || rgb5a1 || rg8 ||
                                rgba16 || r11g11b10f || rg32 || block128 ||
                                compressed;
  gcn::TextureLayout32 layout;
  if (!supported_type || !supported_format ||
      !gcn::TilingSupported(t.tiling_idx) || !t.valid ||
      !gcn::BuildTextureLayout32(
          layout, compressed ? (t.width + 3) / 4 : t.width,
          compressed ? (t.height + 3) / 4 : t.height,
          compressed ? (t.pitch + 3) / 4 : t.pitch, t.layers, t.mip_levels,
          t.tiling_idx, t.pow2_pad, out.elem_bytes)) {
    TraceCsUnsupportedImage(cs_addr, res.binding, t, descriptor);
    out.zero_fill = true;
    out.size = base::Max<u64>(res.min_bytes, 16);
    return out;
  }
  out.base = t.base;
  out.guest_size = layout.size;
  out.image_staging = true;
  gcn::TextureLayout32 linear;
  if (!gcn::BuildTextureLayout32(linear, t.width, t.height, t.pitch, t.layers,
                                 t.mip_levels, 8, t.pow2_pad,
                                 out.stage_elem_bytes)) {
    TraceCsNoLinearStaging(cs_addr, res.binding, t);
    out.ok = false;
    return out;
  }
  out.size = linear.size;
  out.image = t;
  return out;
}

ResourceRange ResolveBufferResource(const gcn::CsResource& res,
                                    const u32* descriptor) {
  ResourceRange out;
  if (res.kind == 3) {
    out.base = ((static_cast<u64>(descriptor[1] & 0xff) << 32) | descriptor[0])
               << 8;
    const u64 last_node =
        (static_cast<u64>(descriptor[3] & 0x3ff) << 32) | descriptor[2];
    out.size = (last_node + 1) * 64;
    out.ok = (descriptor[3] >> 28) == 8;
    return out;
  }
  if (res.kind == 2) {
    out.base = (static_cast<u64>(descriptor[1] & 0xFFFF) << 32) | descriptor[0];
    out.size = res.min_bytes;
    // A fixed-offset scalar load has a known end even in a shader that
    // uses the guest map for other accesses.
    if (!res.dynamic_offset)
      return out;
    constexpr u64 kMaxWindow = 64ull << 20;
    u64 region_base = 0, region_end = 0;
    if ((res.min_bytes >= 0x10000 || res.runtime_address) && out.base &&
        GpuPoolRange(out.base, region_base, region_end)) {
      out.size = base::Min<u64>(region_end - out.base, kMaxWindow);
    } else if (res.runtime_address && out.base) {
      const base::Vector<HostMapping>& mappings = HostMappings();
      const u32 at = FindHostMapping(mappings, out.base);
      if (at < mappings.size()) {
        region_base = mappings[at].begin;
        region_end = mappings[at].end;
        out.size = base::Max<u64>(
            out.size, base::Min<u64>(region_end - out.base, kMaxWindow));
      }
    }
    // A runtime-address shader reaches memory by absolute address, so where
    // its window starts does not matter to it. Pointers a few KB apart would
    // each get their own window and their own copy of the same memory;
    // aligned, they share one.
    constexpr u64 kWindowAlign = 1ull << 20;
    if (res.runtime_address && region_end && out.size >= kWindowAlign) {
      const u64 lo = base::Max(region_base, out.base & ~(kWindowAlign - 1));
      const u64 hi = base::Min(region_end, lo + kMaxWindow + kWindowAlign);
      if (hi >= out.base + out.size) {
        out.base = lo;
        out.size = hi - lo;
      }
    }
    return out;
  }
  const rdna::VBuffer v = rdna::DecodeVBuffer(descriptor);
  out.base = v.base;
  out.size =
      v.stride ? static_cast<u64>(v.stride) * v.num_records : v.num_records;
  out.size = base::Max<u64>(out.size, res.min_bytes);
  return out;
}

// COMPUTE_TMPRING_SIZE.WAVESIZE, read as 1 KiB units of scratch per wave.
u32 ScratchLaneBytes(u32 tmpring, bool wave32) {
  return ((tmpring >> 12) & 0x1FFF) * 1024 / (wave32 ? 32 : 64);
}

// COMPUTE_PGM_RSRC1.VGPRS, in granules of 8 (wave32) or 4 (wave64).
u32 AllocatedVgprs(u32 rsrc1, bool wave32) {
  return base::Min(((rsrc1 & 0x3F) + 1) * (wave32 ? 8u : 4u), 256u);
}

bool ResolveUniformImageTable(
    const gcn::CsResource& resource,
    const base::HashMap<u32, rdna::BufferResource>& resolved,
    rdna::BufferResource& image) {
  const auto table = resolved.find(resource.image_table_pc);
  if (table == resolved.end() || !table->second.descriptor_valid)
    return false;
  const auto buffer = rdna::DecodeVBuffer(table->second.descriptor);
  if (buffer.stride != sizeof(image.descriptor) || !buffer.num_records ||
      buffer.num_records > 2048)
    return false;
  const u64 size = static_cast<u64>(buffer.stride) * buffer.num_records;
  if (!gpu::IsReadableRangeCached(buffer.base, size))
    return false;
  if (gcn::g_flush_guest_range)
    gcn::g_flush_guest_range(buffer.base, size);
  const auto* first = reinterpret_cast<const u32*>(buffer.base);
  for (u32 record = 1; record < buffer.num_records; record++)
    if (std::memcmp(first, first + record * 8, sizeof(image.descriptor)))
      return false;
  std::memcpy(image.descriptor, first, sizeof(image.descriptor));
  image.descriptor_valid = true;
  image.descriptor_dwords = 8;
  image.base = rdna::DecodeTImage(image.descriptor).base;
  return true;
}

}  // namespace

constexpr u32 kFillKernel[] = {0xd7460004, 0x04010c08, 0x7e000204,
                               0x7e020205, 0x7e040206, 0x7e060207,
                               0xe01c2000, 0x80000004, 0xbf810000};

bool ApplyFillKernel(render::Renderer& renderer,
                     u64 cs_addr,
                     const u32 groups[3],
                     const u32 threads[3],
                     u32 user_sgpr,
                     u32 tgid_enable,
                     const u32* ud) {
  if (threads[0] != 64 || threads[1] != 1 || threads[2] != 1 ||
      groups[1] != 1 || groups[2] != 1 || user_sgpr != 8 ||
      !(tgid_enable & 1) ||
      !gpu::IsReadableRangeCached(cs_addr, sizeof(kFillKernel)) ||
      std::memcmp(reinterpret_cast<const void*>(cs_addr), kFillKernel,
                  sizeof(kFillKernel)))
    return false;
  const rdna::VBuffer dst = rdna::DecodeVBuffer(ud);
  const u32 channels = dst.dfmt == 4    ? 1
                       : dst.dfmt == 11 ? 2
                       : dst.dfmt == 14 ? 4
                                        : 0;
  if (!channels || dst.stride != channels * 4 || (ud[1] >> 30) ||
      (ud[3] & (1u << 23)) || (dst.nfmt != 4 && dst.nfmt != 5 && dst.nfmt != 7))
    return false;
  for (u32 c = 1; c < channels; c++)
    if (ud[4 + c] != ud[4])
      return false;
  const u64 bytes =
      base::Min<u64>(u64(groups[0]) * 64, dst.num_records) * dst.stride;
  if (!bytes || !gpu::IsReadableRangeCached(dst.base, bytes))
    return false;
  render::ApplyMemoryFill(renderer, dst.base, bytes, ud[4]);
  return true;
}

void WatchAfterDispatch(render::Renderer& renderer,
                        u64 cs_addr,
                        const u32 groups[3]) {
  static const auto start = std::chrono::steady_clock::now();
  const float elapsed = std::chrono::duration<float>(
                            std::chrono::steady_clock::now() - start)
                            .count();
  const u64 base = kCsWatch;
  const u32 bytes = base::Min(kCsWatchBytes.get(), 64u) & ~3u;
  if (elapsed < kCsWatchAfter || !bytes ||
      !gpu::IsReadableRangeCached(base, bytes) ||
      !render::FlushCsWritesRange(renderer, base, bytes, "cs-watch"))
    return;
  static u32 last[16];
  static bool seeded = false;
  const auto* now = reinterpret_cast<const volatile u32*>(base);
  bool changed = !seeded;
  for (u32 i = 0; i < bytes / 4; i++)
    changed |= now[i] != last[i];
  if (!changed)
    return;
  base::String line;
  for (u32 i = 0; i < bytes / 4; i++) {
    base::FormatTo(line, " {:08x}->{:08x}", last[i], now[i]);
    last[i] = now[i];
  }
  seeded = true;
  BASE_LOGI("cswatch", "t={:.1f} cs={:#x} groups=[{} {} {}]:{}", elapsed,
            cs_addr, groups[0], groups[1], groups[2], line.c_str());
}

namespace {

struct CsVariant {
  base::HashMap<u32, rdna::BufferResource> resolved;
  base::Vector<gcn::TImage> images;
  base::Vector<u32> formats;
  u64 native = 0, uint_mask = 0, runtime_mask = 0;
};

rhi::TextureView* ResolveTableTexture(u32 kind,
                                      const u32* words,
                                      rhi::TextureState* state) {
  const auto image = rdna::DecodeTImage(words);
  if (!image.valid || image.is_3d != bool(kind & 2) ||
      (image.nfmt == 4 || image.nfmt == 5) != bool(kind & 4))
    return nullptr;
  render::DrawInfo::DrawTex tex;
  TexFromImage(image, tex);
  tex.arrayed = kind & 1;
  return render::BindlessTextureView(tex, state);
}

rhi::Sampler* ResolveTableSampler(u32 kind, const u32* words) {
  render::DrawInfo::DrawTex tex{};
  std::memcpy(tex.sampler, words, sizeof(tex.sampler));
  tex.sampler_valid = true;
  tex.depth_compare = kind & 1;
  return render::SamplerForTex(tex, rhi::Format::kRGBA8Unorm);
}

// Which module variant a dispatch of `shader` needs, from its descriptors.
CsVariant ChooseVariant(const ComputeShaderState& shader,
                        const gcn::RecompiledCs& plan) {
  CsVariant v;
  const auto* code = reinterpret_cast<const u32*>(shader.cs_addr);
  const u32* ud = shader.user_data;
  const u32 ud_dwords = base::Min(shader.user_sgpr, 16u);
  base::Vector<u32> roots;
  if (plan.ok && plan.direct_reads)
    for (const gcn::CsResource& r : plan.resources) {
      if (!r.direct)
        roots.push_back(r.use_pc);
      if (r.image_table_pc != ~0u)
        roots.push_back(r.image_table_pc);
    }
  v.resolved = rdna::ResolveBuffers(
      code, ud, ud_dwords, 0, shader.code_dwords, 0,
      plan.ok && plan.direct_reads ? &roots : nullptr);
  if (plan.ok && plan.native_candidates && render::CsBindsImages()) {
    v.images =
        rdna::TrackTextures(code, ud, ud_dwords, 0, 0, shader.code_dwords);
    v.native = plan.native_candidates;
    for (u32 i = 0; i < v.images.size() && i < 64; i++)
      if (v.images[i].nfmt == 4 || v.images[i].nfmt == 5)
        v.uint_mask |= 1ull << i;
  }
  if (!plan.ok)
    return v;
  for (const gcn::CsResource& r : plan.resources) {
    if (r.kind != 1 || r.binding >= 0x10000)
      continue;
    auto it = v.resolved.find(r.use_pc);
    if (it == v.resolved.end() || !it->second.descriptor_valid ||
        it->second.descriptor_dwords < 8) {
      rdna::BufferResource image;
      if (r.image_table_pc != ~0u &&
          ResolveUniformImageTable(r, v.resolved, image)) {
        v.resolved[r.use_pc] = image;
        it = v.resolved.find(r.use_pc);
      } else {
        if (!r.written && r.table_read && render::CsBindsImages() &&
            render::bindless::RequestCompute(ResolveTableTexture,
                                             ResolveTableSampler)) {
          if (r.binding < 64)
            v.native &= ~(1ull << r.binding);
          v.formats.push_back(r.binding << 16 | gcn::kCsBindlessImage);
        }
        continue;
      }
    }
    if (r.binding < 64 && ((v.native >> r.binding) & 1))
      continue;
    const u32* desc = it->second.descriptor;
    if (r.runtime_image &&
        (!rdna::DecodeTImage(desc).valid || gcn::CsLinearImageEligible(desc)))
      continue;
    v.formats.push_back(r.binding << 16 | ((desc[1] >> 20) & 0x3FF));
  }
  // A buffer V# the CPU replay could not resolve (one per workgroup, loaded
  // through a table) is read on the GPU instead of skipping the dispatch.
  for (const gcn::CsResource& r : plan.resources) {
    if (r.kind != 0 || r.runtime_address || r.binding >= 64)
      continue;
    const u32* desc = nullptr;
    if (r.inline_user_data) {
      if (r.base_sgpr + 4 <= ud_dwords)
        desc = &ud[r.base_sgpr];
    } else if (const auto it = v.resolved.find(r.use_pc);
               it != v.resolved.end() && it->second.descriptor_valid &&
               it->second.descriptor_dwords >= 4) {
      desc = it->second.descriptor;
    }
    // A V# may span a mapping boundary or exceed the host binding limit.
    // Validate individual accesses through the guest map in either case.
    if (desc) {
      const auto range = ResolveBufferResource(r, desc);
      if (!desc[2] || !range.base ||
          (range.size <= MaxResourceBytes() &&
           gpu::IsReadableRangeCached(range.base, range.size)))
        continue;
    }
    v.runtime_mask |= 1ull << r.binding;
  }
  return v;
}

}  // namespace

void PrefetchComputeDispatch(const Regs& regs, u32 initiator) {
  const u64 cs_addr = (static_cast<u64>(regs[mmCOMPUTE_PGM_HI] & 0xFF) << 32 |
                       regs[mmCOMPUTE_PGM_LO])
                      << 8;
  const u32 rsrc2 = regs[mmCOMPUTE_PGM_RSRC2];
  const bool wave32 = (initiator & (1u << 15)) != 0;
  const u32 threads[3] = {regs[mmCOMPUTE_NUM_THREAD_X] & 0xFFFF,
                          regs[mmCOMPUTE_NUM_THREAD_Y] & 0xFFFF,
                          regs[mmCOMPUTE_NUM_THREAD_Z] & 0xFFFF};
  if (kNoCs || !IsGuestAddress(cs_addr) || !threads[0] || !threads[1] ||
      !gpu::IsReadableRangeCached(cs_addr, kMaxShaderBytes))
    return;
  const ComputeShaderState shader{
      .cs_addr = cs_addr,
      .code_dwords =
          rdna::ComputeCodeDwords(reinterpret_cast<const u32*>(cs_addr)),
      .thread_x = threads[0],
      .thread_y = threads[1],
      .thread_z = threads[2],
      .user_sgpr = (rsrc2 >> 1) & 0x1F,
      .tgid_enable = (rsrc2 >> 7) & 0x7,
      .lds_dwords = (rsrc2 >> 15) & 0x1FF,
      .trap_present = (rsrc2 & 0x40) != 0,
      .wave32 = wave32,
      .user_data = regs.At(mmCOMPUTE_USER_DATA_0),
      .scratch_lane_bytes =
          ScratchLaneBytes(regs[mmCOMPUTE_TMPRING_SIZE], wave32),
      .vgprs = AllocatedVgprs(regs[mmCOMPUTE_PGM_RSRC1], wave32)};
  // Descriptors are read as the CPU left them: a GPU-written one may pick a
  // variant the dispatch does not use, which only wastes a build.
  const auto flush = gcn::g_flush_guest_range;
  gcn::g_flush_guest_range = nullptr;
  const gcn::RecompiledCs& plan = GetComputeShader(shader, 0, 0, true);
  if (plan.ok && !plan.no_op) {
    const CsVariant v = ChooseVariant(shader, plan);
    PrefetchComputeShader(shader, v.native, v.uint_mask, v.formats,
                          v.runtime_mask);
  }
  gcn::g_flush_guest_range = flush;
}

void DispatchCompute(render::Renderer& renderer,
                     const Regs& regs,
                     const u32* body,
                     u32 count,
                     u64 indirect_args) {
  DELTA_ZONE("ps5.dispatch");
  u32 groups[3] = {count >= 1 ? body[0] : 0, count >= 2 ? body[1] : 0,
                   count >= 3 ? body[2] : 0};
  const u32 initiator = count >= 4 ? body[3] : 5;
  const u32 threads[3] = {regs[mmCOMPUTE_NUM_THREAD_X] & 0xFFFF,
                          regs[mmCOMPUTE_NUM_THREAD_Y] & 0xFFFF,
                          regs[mmCOMPUTE_NUM_THREAD_Z] & 0xFFFF};
  // USE_THREAD_DIMENSIONS: the sizes and start are in threads, not groups.
  const bool in_threads = (initiator & 0x20) != 0 && !indirect_args;
  u32 group_base[3] = {};
  for (u32 axis = 0; axis < 3; ++axis) {
    const u32 start = initiator & 4 ? 0 : regs[mmCOMPUTE_START_X + axis];
    if (groups[axis] <= start)
      return;
    groups[axis] -= start;
    group_base[axis] = start;
    if (in_threads && threads[axis]) {
      groups[axis] = (groups[axis] + threads[axis] - 1) / threads[axis];
      group_base[axis] = start / threads[axis];
    }
  }
  const u64 cs_addr = (static_cast<u64>(regs[mmCOMPUTE_PGM_HI] & 0xFF) << 32 |
                       regs[mmCOMPUTE_PGM_LO])
                      << 8;
  const u32 rsrc2 = regs[mmCOMPUTE_PGM_RSRC2];
  const u32 user_sgpr = (rsrc2 >> 1) & 0x1F;

  char probe_buf[32] = {};
  if (kCsProbe || kCsSkip)
    std::snprintf(probe_buf, sizeof(probe_buf), "%llx",
                  (unsigned long long)cs_addr);
  if (kCsProbe && std::strstr(probe_buf, kCsProbe)) {
    base::String line;
    base::FormatTo(
        line,
        "cs={:#x} groups=[{} {} {}] base=[{} {} {}] init={:#x} tg=[{} {} {}] "
        "user_sgpr={} rsrc2={:#x} indirect={:#x} ud:",
        cs_addr, groups[0], groups[1], groups[2], group_base[0], group_base[1],
        group_base[2], initiator, threads[0], threads[1], threads[2], user_sgpr,
        rsrc2, indirect_args);
    const u32* ud = regs.At(mmCOMPUTE_USER_DATA_0);
    for (int k = 0; k < 16; k++)
      base::FormatTo(line, " {:08x}", ud[k]);
    if (indirect_args && gpu::IsReadableRange(indirect_args, 12)) {
      const auto* a = reinterpret_cast<const u32*>(indirect_args);
      base::FormatTo(line, " args=[{} {} {}]", a[0], a[1], a[2]);
    }
    BASE_LOGI("csprobe", "{}", line.c_str());
  }

  NoteDispatch(cs_addr, threads, rsrc2);
  TraceShaderListing(cs_addr);
  TraceComputeShader(regs, cs_addr, groups, threads, rsrc2);

  if (!IsGuestAddress(cs_addr) || !threads[0] || !threads[1] || !groups[0] ||
      !groups[1])
    return;
  if (kCsSkip) {
    for (const char* q = kCsSkip; *q;) {
      const char* end = std::strchr(q, ',');
      const size_t n = end ? static_cast<size_t>(end - q) : std::strlen(q);
      if (n && std::strncmp(probe_buf, q, n) == 0)
        return;
      q += n + (end ? 1 : 0);
    }
  }
  if (kNoCs || !renderer.available() ||
      !gpu::IsReadableRangeCached(cs_addr, kMaxShaderBytes))
    return;
  if (!group_base[0] && !indirect_args &&
      ApplyFillKernel(renderer, cs_addr, groups, threads, user_sgpr,
                      (rsrc2 >> 7) & 0x7, regs.At(mmCOMPUTE_USER_DATA_0)))
    return;

  const u32 code_dwords =
      rdna::ComputeCodeDwords(reinterpret_cast<const u32*>(cs_addr));
  const ComputeShaderState shader{.cs_addr = cs_addr,
                                  .code_dwords = code_dwords,
                                  .thread_x = threads[0],
                                  .thread_y = threads[1],
                                  .thread_z = threads[2],
                                  .user_sgpr = user_sgpr,
                                  .tgid_enable = (rsrc2 >> 7) & 0x7,
                                  .lds_dwords = (rsrc2 >> 15) & 0x1FF,
                                  .trap_present = (rsrc2 & 0x40) != 0,
                                  .wave32 = (initiator & (1u << 15)) != 0,
                                  .user_data = regs.At(mmCOMPUTE_USER_DATA_0),
                                  .scratch_lane_bytes = ScratchLaneBytes(
                                      regs[mmCOMPUTE_TMPRING_SIZE],
                                      (initiator & (1u << 15)) != 0),
                                  .vgprs = AllocatedVgprs(
                                      regs[mmCOMPUTE_PGM_RSRC1],
                                      (initiator & (1u << 15)) != 0)};
  const u32* ud = shader.user_data;
  const u32 ud_dwords = base::Min(user_sgpr, 16u);
  struct ReplayReader {
    ReplayReader() { gcn::g_replay_reader = "srt-cs"; }
    ~ReplayReader() { gcn::g_replay_reader = "srt"; }
  } replay_reader;
  const gcn::RecompiledCs& plan = GetComputeShader(shader, 0, 0, true);
  if (plan.no_op)
    return;
  if (plan.ok && plan.direct_reads)
    render::PrefillGuestDirect(ud, ud_dwords);
  const CsVariant variant = ChooseVariant(shader, plan);
  const auto& resolved = variant.resolved;
  const base::Vector<gcn::TImage>& images = variant.images;
  u64 native = variant.native;
  const u64 uint_mask = variant.uint_mask;
  const base::Vector<u32>& formats = variant.formats;
  const u64 runtime_mask = variant.runtime_mask;
  const gcn::RecompiledCs* module = &GetComputeShader(
      shader, native, uint_mask, false, formats, runtime_mask);
  if (!module->ok && native) {
    native = 0;
    module = &GetComputeShader(shader, 0, 0, false, formats, runtime_mask);
  }
  const gcn::RecompiledCs& rc = *module;
  if (!rc.ok) {
    TraceCsUnsupported(cs_addr, groups, threads, user_sgpr);
    return;
  }
  render::ComputeInfo ci;
  for (u32 i = 0; i < rc.textures.size(); i++) {
    if (rc.textures[i] < 0 || i >= images.size() ||
        ci.num_tex >= render::ComputeInfo::kMaxTextures)
      continue;
    render::ComputeInfo::Tex& tex = ci.tex[ci.num_tex++];
    tex.binding = static_cast<u32>(rc.textures[i]);
    TexFromImage(images[i], tex.tex);
    tex.tex.is_3d = i < 64 && ((rc.textures_3d >> i) & 1);
  }

  ci.cs_addr = cs_addr;
  ci.indirect_args = indirect_args;
  ci.groups[0] = groups[0];
  ci.groups[1] = groups[1];
  ci.groups[2] = groups[2];
  base::Copy(group_base, group_base + base::ArraySize(group_base),
             ci.group_base);
  ci.recomp = &rc;
  for (int k = 0; k < 16; k++)
    ci.user_data[k] = ud[k];

  if (kCsProbe && std::strstr(probe_buf, kCsProbe)) {
    static base::HashSet<u64> reported;
    static const guest::SessionReset reset_reported(
        [] { guest::ResetResource(reported); });
    if (reported.insert(cs_addr).second) {
      for (const auto& r : rc.resources) {
        const auto it = resolved.find(r.use_pc);
        base::String line;
        base::FormatTo(
            line, "binding={} kind={} s{} pc={:#x} dynamic={} desc:", r.binding,
            r.kind, r.base_sgpr, r.use_pc, r.runtime_address);
        if (it != resolved.end() && it->second.descriptor_valid)
          for (u32 i = 0; i < it->second.descriptor_dwords; i++)
            base::FormatTo(line, " {:08x}", it->second.descriptor[i]);
        BASE_LOGI("csprobe", "{}", line.c_str());
      }
      const auto& pools = GpuPools();
      for (u32 i = 0; i < pools.count.load(base::memory_order_acquire); i++)
        BASE_LOGI("csprobe", "pool {:#x}-{:#x}", pools.ranges[i].base,
                  pools.ranges[i].end);
    }
  }

  if (rc.guest_memory_binding >= 0) {
    base::Vector<u64> bases;
    const auto seed = [&](u64 address) {
      u64 pool_base = 0, pool_end = 0;
      if (GpuPoolRange(address, pool_base, pool_end))
        ci.guest_memory_seeds.push_back(address);
    };
    for (const auto& r : rc.resources) {
      if (!r.runtime_address && !r.runtime_image)
        continue;
      const auto it = resolved.find(r.use_pc);
      if (it != resolved.end() && it->second.descriptor_valid) {
        const u64 base =
            r.runtime_image
                ? rdna::DecodeTImage(it->second.descriptor).base
                : ResolveBufferResource(r, it->second.descriptor).base;
        if (base)
          bases.push_back(base);
        // A table-loaded V# may have no corresponding user-data pointer.
        if (r.kind == 0 && r.binding < 64 && ((runtime_mask >> r.binding) & 1))
          seed(base);
      }
    }
    ci.guest_memory = GuestMemoryRanges(bases);
    if (ci.guest_memory.empty())
      return;
    for (u32 i = 0; i + 1 < ud_dwords; ++i)
      seed(u64(ud[i]) | (u64(ud[i + 1]) << 32));
  }

  for (const gcn::CsResource& r : rc.resources) {
    const u32 dwords = r.kind == 1 ? 8u : r.kind == 2 ? 2u : 4u;
    const bool sampled = r.binding < 64 && ((native >> r.binding) & 1);
    // Bound to nothing: the shader reaches it some other way.
    bool unbound =
        sampled || r.direct || r.bindless ||
        (r.binding < 64 && ((runtime_mask >> r.binding) & 1));
    const u32* desc = nullptr;
    if (unbound) {
    } else if (const auto it = resolved.find(r.use_pc);
               it != resolved.end() && it->second.descriptor_valid &&
               it->second.descriptor_dwords >= dwords) {
      desc = it->second.descriptor;
    } else if (r.inline_user_data && r.base_sgpr + dwords <= ud_dwords) {
      desc = &ud[r.base_sgpr];
    } else if (r.runtime_address && rc.guest_memory_binding >= 0) {
      // The guest map resolves shader-computed addresses and tracks stores
      // even when scalar replay cannot seed a buffer window.
      unbound = true;
    } else {
      TraceCsUnresolved(cs_addr, r, ud_dwords);
      return;
    }

    ResourceRange range;
    if (unbound) {
      range.zero_fill = true;
      range.size = 16;
    } else if ((r.kind == 0 && !r.runtime_address &&
                (!desc[2] || (!desc[0] && !(desc[1] & 0xffff)))) ||
               base::AllOf(desc, desc + dwords, [](u32 w) { return w == 0; })) {
      range.zero_fill = true;
      range.size = base::Max<u64>(r.min_bytes, 16);
    } else if (r.kind == 1) {
      range = ResolveImageResource(cs_addr, r, desc);
      if (r.runtime_image && range.ok && !range.zero_fill) {
        range.image_staging = false;
        range.size = range.guest_size ? range.guest_size : range.size;
      }
    } else {
      range = ResolveBufferResource(r, desc);
    }
    if (r.runtime_address && (r.kind != 2 || r.dynamic_offset) && range.base &&
        !range.zero_fill) {
      u64 pool_base = 0, pool_end = 0;
      if (GpuPoolRange(range.base, pool_base, pool_end))
        range.size = base::Max<u64>(
            range.size, base::Min<u64>(pool_end - range.base, 64ull << 10));
    }
    if ((r.runtime_address || (r.kind == 2 && rc.guest_memory_binding >= 0)) &&
        !range.zero_fill &&
        (!range.ok || !range.base || !range.size ||
         !gpu::IsReadableRangeCached(range.base, range.size))) {
      range = {};
      range.ok = true;
      range.zero_fill = true;
      range.size = 16;
    }
    if (!range.ok)
      return;
    if (!range.guest_size && !range.zero_fill)
      range.guest_size = range.size;
    TraceCsResource(cs_addr, r, range.base, range.size, range.guest_size,
                    range.zero_fill);
    if (kCsAnyMem && r.kind == 1 && !range.zero_fill &&
        range.guest_size <= kMaxResource &&
        !gpu::IsReadableRangeCached(range.base, range.guest_size)) {
      constexpr u64 kGrain = 64 * 1024;
      u64 lo = 0, hi = range.guest_size / kGrain;
      while (lo < hi) {
        const u64 mid = (lo + hi + 1) / 2;
        if (gpu::IsReadableRangeCached(range.base, mid * kGrain))
          lo = mid;
        else
          hi = mid - 1;
      }
      if (lo)
        range.guest_size = lo * kGrain;
    }
    const u64 max_resource = MaxResourceBytes();
    if (!range.zero_fill &&
        (range.size < r.min_bytes ||
         range.size > (range.image_staging ? kMaxImageStaging : max_resource) ||
         range.guest_size >
             (range.image_staging ? kMaxImageStaging : max_resource) ||
         (r.written && !r.runtime_address && !IsGpuAddress(range.base) &&
          !IsGuestWritable(range.base, range.guest_size)) ||
         !gpu::IsReadableRangeCached(range.base, range.guest_size))) {
      TraceCsInvalidRange(cs_addr, r, range.base, range.guest_size);
      return;
    }
    if (ci.num_res >= render::ComputeInfo::kMaxResources) {
      TraceCsTooManyResources(cs_addr, render::ComputeInfo::kMaxResources);
      return;
    }
    render::ComputeInfo::Res& out = ci.res[ci.num_res++];
    out.base = range.base;
    out.size = range.size;
    out.guest_size = range.guest_size;
    out.binding = r.binding;
    out.read = r.read;
    out.shader_writes = r.written;
    out.written =
        r.written && !range.zero_fill &&
        !(r.runtime_address && !IsGuestWritable(range.base, range.guest_size));
    out.zero_fill = range.zero_fill;
    out.image_staging = range.image_staging;
    if (!range.image_staging)
      continue;
    out.width = range.image.width;
    out.height = range.image.height;
    out.pitch = range.image.pitch;
    out.layers = range.image.layers;
    out.mip_levels = range.image.mip_levels;
    out.tiling_idx = range.image.tiling_idx;
    out.elem_bytes = range.elem_bytes;
    out.stage_elem_bytes = range.stage_elem_bytes;
    out.dfmt = range.image.dfmt;
    out.nfmt = range.image.nfmt;
    out.pow2_pad = range.image.pow2_pad;
  }
  for (u32 i = 0; i < ci.num_res; i++)
    for (u32 j = 0; j < ci.num_res; j++) {
      auto& a = ci.res[i];
      const auto& b = ci.res[j];
      if (i != j && a.base == b.base && !a.zero_fill && !b.zero_fill &&
          a.image_staging && b.image_staging && a.mip_levels == 1 &&
          b.mip_levels == 1 && a.layers < b.layers && a.width == b.width &&
          a.height == b.height && a.pitch == b.pitch &&
          a.tiling_idx == b.tiling_idx && a.elem_bytes == b.elem_bytes &&
          a.stage_elem_bytes == b.stage_elem_bytes && a.dfmt == b.dfmt &&
          a.nfmt == b.nfmt && a.pow2_pad == b.pow2_pad) {
        a.layers = b.layers;
        a.size = b.size;
        a.guest_size = b.guest_size;
      }
    }
  ci.gds_binding = rc.gds_binding;
  if (indirect_args && (initiator & 0x20))
    for (u32 axis = 0; axis < 3; axis++)
      ci.indirect_divisor[axis] = base::Max(threads[axis], 1u);
  if (!ci.num_res)
    return;
  const bool dispatched = render::Dispatch(renderer, ci);
  if (kCsWatch)
    WatchAfterDispatch(renderer, cs_addr, groups);
  if (kCsProbe && std::strstr(probe_buf, kCsProbe))
    BASE_LOGI("csprobe", "cs={:#x} dispatch {} ({} resources)", cs_addr,
              dispatched ? "executed" : "failed", ci.num_res);
  if (!dispatched)
    TraceCsDispatchFailed(cs_addr, ci.num_res);
  TraceCsDispatch(cs_addr, dispatched, ci.num_res);
}

}  // namespace gpu::ps5
