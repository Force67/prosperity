/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "gpu/render/compute/internal.h"

#include <cstdio>
#include <cstring>

#include "base/logging.h"
#include "base/math/value_bounds.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/utility_shaders.h"
#include "gpu/guest_memory.h"
#include "gpu/render/frame.h"
#include "gpu/render/renderer_state.h"
#include "gpu/render/image/tiling.h"
#include "guest/session.h"
#include "hash/fnv.h"

namespace gpu::render::cs {

TilingState g_tiling;

namespace {
// The pipeline belongs to the session's device, which ResetSession deletes.
bool g_tiling_attempted = false;
const guest::SessionReset g_reset_tiling([] {
  g_tiling = {};
  g_tiling_attempted = false;
});
}  // namespace

bool InitTiling() {
  auto& s = g_tiling;
  if (s.pipe)
    return true;
  if (g_tiling_attempted)
    return false;
  g_tiling_attempted = true;
  const auto code = gcn::BuildImageTilingShader();
  if (code.empty())
    return false;
  rhi::BindGroupLayoutDesc set;
  for (u32 i = 0; i < 3; i++)
    set.bindings.push_back(
        {i, rhi::BindingType::kStorageBuffer, rhi::kStageCompute});
  set.push = true;
  s.set_layout = Device().CreateBindGroupLayout(set);
  if (!s.set_layout)
    return false;
  rhi::PipelineLayoutDesc layout;
  layout.groups = {s.set_layout};
  layout.push_constant_bytes = sizeof(gcn::ImageTilingParams);
  layout.push_constant_stages = rhi::kStageCompute;
  s.layout = Device().CreatePipelineLayout(layout);
  if (!s.layout)
    return false;
  rhi::ComputePipelineDesc pipe;
  pipe.layout = s.layout;
  pipe.code = rhi::Code(code);
  s.pipe = Device().CreateComputePipeline(pipe);
  return s.pipe != nullptr;
}

u64 TileTableKey(const gcn::TextureLayout32& t,
                 const gcn::TextureLayout32& l,
                 bool packed,
                 bool pack11,
                 bool repack111110) {
  u64 h = 1469598103934665603ull;
  const u64 words[] = {
      t.tiling_idx,     t.mips[0].width,
      t.mips[0].height, t.mips[0].pitch,
      t.layers,         t.mip_levels,
      t.elem_bytes,     t.size,
      l.elem_bytes,     l.size,
      l.mips[0].pitch,
      (packed ? 1u : 0u) | (pack11 ? 2u : 0u) | (repack111110 ? 4u : 0u)};
  for (u64 w : words)
    h = hash::Fnv1a64Mix(h, w);
  return h;
}

const TileTable* GetTileTable(const gcn::TextureLayout32& tiled,
                              const gcn::TextureLayout32& linear,
                              bool packed,
                              bool pack11,
                              bool repack111110) {
  const bool expanded = !packed &&
                        (tiled.elem_bytes == 1 || tiled.elem_bytes == 2) &&
                        linear.elem_bytes == 4;
  pack11 =
      pack11 || (!packed && tiled.elem_bytes == 4 && linear.elem_bytes == 16);
  if (pack11 && (packed || tiled.elem_bytes != 4 || linear.elem_bytes != 16))
    return nullptr;
  if (repack111110 && !pack11 &&
      (packed || tiled.elem_bytes != 4 || linear.elem_bytes != 4))
    return nullptr;
  if (packed &&
      (tiled.elem_bytes >= 4 || tiled.elem_bytes != linear.elem_bytes))
    return nullptr;
  const u64 max_range = Device().caps().max_storage_buffer_range;
  if (!InitTiling() ||
      (!expanded && !packed && !pack11 &&
       (tiled.elem_bytes < 4 || tiled.elem_bytes != linear.elem_bytes)) ||
      linear.tiling_idx != 8 || tiled.layers != linear.layers ||
      tiled.mip_levels != linear.mip_levels || tiled.size > max_range ||
      linear.size > max_range || tiled.size > UINT32_MAX ||
      linear.size > UINT32_MAX)
    return nullptr;
  const u64 key = TileTableKey(tiled, linear, packed, pack11, repack111110);
  auto it = g_cs.tile_tables.find(key);
  if (it != g_cs.tile_tables.end())
    return it->second.buf ? &it->second : nullptr;
  if (g_cs.tile_tables.size() >= 1024)
    return nullptr;
  TileTable& t = g_cs.tile_tables[key];
  base::Vector<u32> table, terms;
  for (u32 mip = 0; mip < tiled.mip_levels; mip++) {
    const auto& tm = tiled.mips[mip];
    const auto& lm = linear.mips[mip];
    u32 mask;
    u64 stride;
    if (tm.width != lm.width || tm.height != lm.height ||
        !gcn::BuildSeparableAddressTable(tiled, mip, terms, mask, stride))
      return nullptr;
    const u32 words = packed || pack11 ? 1u : linear.elem_bytes / 4;
    t.params.push_back(
        {tm.width, tm.height, words, static_cast<u32>(table.size()), mask,
         static_cast<u32>(tm.offset), static_cast<u32>(stride),
         static_cast<u32>(packed ? lm.offset : lm.offset / 4), lm.pitch,
         packed ? lm.pitch * lm.stored_height * linear.elem_bytes
                : lm.pitch * lm.stored_height * (linear.elem_bytes / 4),
         1u, tiled.elem_bytes, packed ? 1u : 0u, 0u,
         pack11 ? (repack111110 ? 3u : 1u) : repack111110 ? 2u : 0u});
    table.insert(table.end(), terms.begin(), terms.end());
  }
  if (table.empty())
    return nullptr;
  t.layers = tiled.layers;
  t.expanded = expanded;
  t.bytes = table.size() * 4;
  t.buf = CreateCsBuffer(t.bytes, rhi::kBufferStorage | rhi::kBufferCopySrc,
                         rhi::MemoryKind::kUploadDevice, Pool::kComputeScratch);
  if (t.buf && !t.buf->mapped()) {
    Device().Destroy(t.buf);
    t.buf = nullptr;
  }
  if (!t.buf) {
    t.buf = CreateCsBuffer(t.bytes, rhi::kBufferStorage | rhi::kBufferCopySrc,
                           rhi::MemoryKind::kUpload, Pool::kComputeScratch);
    if (t.buf && t.buf->mapped())
      BASE_LOGI("csgpu", "tiling table {} bytes uses host memory", t.bytes);
  }
  if (t.buf && !t.buf->mapped()) {
    Device().Destroy(t.buf);
    t.buf = nullptr;
  }
  if (!t.buf)
    return nullptr;
  std::memcpy(t.buf->mapped(), table.data(), t.bytes);
  return &t;
}

void RecordImageTiling(rhi::CommandList* c,
                       const TileTable& t,
                       rhi::Buffer* tiled,
                       u64 tiled_off,
                       u64 tiled_bytes,
                       rhi::Buffer* linear,
                       u64 linear_bytes,
                       bool detile,
                       u32 mips,
                       u32 layers,
                       bool depth16) {
  struct Span {
    rhi::CommandList* c;
    ~Span() { c->ProfileEnd(); }
  } span{c};
  c->ProfileBegin(4);
  auto& s = g_tiling;
  const u32 mip_count =
      mips ? base::Min<u32>(mips, t.params.size()) : t.params.size();
  const u32 layer_count = layers ? base::Min(layers, t.layers) : t.layers;
  c->Barrier(kAccessComputeRW | kAccessCopyRW | rhi::kAccessHostWrite,
             kAccessComputeRW | rhi::kAccessCopyWrite);
  if (!t.device) {
    t.device = CreateCsBuffer(t.bytes,
                              rhi::kBufferStorage | rhi::kBufferCopyDst,
                              rhi::MemoryKind::kDevice, Pool::kComputeScratch);
    if (t.device) {
      c->CopyBuffer(t.device, 0, t.buf, 0, t.bytes);
      c->Barrier(rhi::kAccessCopyWrite, kAccessComputeRW);
    }
  }
  c->SetPipeline(s.pipe);
  rhi::BindingWrite writes[3];
  writes[0].binding = 0;
  writes[0].buffer = tiled;
  writes[0].offset = tiled_off;
  writes[0].range = tiled_bytes;
  writes[1].binding = 1;
  writes[1].buffer = linear;
  writes[1].range = linear_bytes;
  writes[2].binding = 2;
  writes[2].buffer = t.device ? t.device : t.buf;
  writes[2].range = t.bytes;
  c->PushBindGroup(0, s.set_layout, writes, 3);
  for (u32 m = 0; m < mip_count; m++) {
    gcn::ImageTilingParams p = t.params[m];
    p.detile = detile ? 1u : 0u;
    p.depth16 = depth16 ? 1u : 0u;
    c->SetPushConstants(0, sizeof(p), &p);
    c->Dispatch((p.width * p.words + 63) / 64, p.height, layer_count);
  }
  c->Barrier(rhi::kAccessComputeWrite,
             kAccessComputeRW | kAccessCopyRW | rhi::kAccessHostRead);
}


rhi::Buffer* AcquireView(u64 bytes,
                         u64 base,
                         u64 off,
                         const TileTable* table,
                         u64 seq,
                         bool* fresh) {
  CsScratch* stale = nullptr;
  for (auto& s : g_cs.scratch) {
    if (s.view_base != base || s.view_off != off || s.view_table != table ||
        s.cap < bytes)
      continue;
    if (s.view_seq == seq) {
      s.owner = g_cs.scratch_owner;
      s.last_frame = g_frame.num;
      g_cs_stats.truth_view_hits++;
      *fresh = false;
      return s.buf;
    }
    if (!stale && s.owner != g_cs.scratch_owner)
      stale = &s;
  }
  *fresh = true;
  if (stale) {
    g_cs_stats.truth_view_stale++;
  } else {
    g_cs_stats.truth_view_new++;
    static u32 logged = 0;
    if (CsSyncReporting() && logged < 400) {
      logged++;
      base::String others;
      for (const auto& s : g_cs.scratch)
        if (s.view_base == base)
          base::FormatTo(others, " [off={:#x} table={} cap={:#x} seq={}]",
                         s.view_off, static_cast<const void*>(s.view_table),
                         s.cap, s.view_seq);
      BASE_LOGI("csview",
                "f{} new view base={:#x} off={:#x} table={} bytes={:#x} seq={} "
                "scratch={} same-base:{}",
                (int)g_frame.num, base, off, static_cast<const void*>(table),
                bytes, seq, g_cs.scratch.size(), others.c_str());
    }
  }
  // The same view of older bytes is dead: its buffer takes the new view.
  // Otherwise a title rewriting an image every frame would leave one dead
  // view a frame holding scratch until the pool's cap.
  if (stale) {
    stale->view_base = 0;
    stale->view_table = nullptr;
    if (stale->buf->in_vram() || !SplitsMemory()) {
      stale->owner = g_cs.scratch_owner;
      stale->last_frame = g_frame.num;
      return stale->buf;
    }
  }
  return AcquireScratch(bytes);
}

void StampView(rhi::Buffer* view,
               u64 base,
               u64 off,
               const TileTable* table,
               u64 seq) {
  for (auto& s : g_cs.scratch)
    if (s.buf == view) {
      s.view_base = base;
      s.view_off = off;
      s.view_table = table;
      s.view_seq = seq;
      return;
    }
}

rhi::Buffer* AcquireScratch(u64 bytes) {
  // Unified memory affords a pool that keeps the frame's image views alive;
  // VRAM on a discrete GPU is scarcer.
  const bool roomy = !SplitsMemory();
  const u64 budget = DefaultPoolBytes(Pool::kComputeScratch);
  const size_t max_count = roomy ? 96 : 24;
  const auto pick = [&](bool views) {
    int best = -1;
    for (size_t i = 0; i < g_cs.scratch.size(); i++) {
      const auto& s = g_cs.scratch[i];
      if (s.owner == g_cs.scratch_owner || s.cap < bytes ||
          (s.view_table != nullptr) != views)
        continue;
      if (best < 0 || s.cap < g_cs.scratch[best].cap ||
          (s.cap == g_cs.scratch[best].cap &&
           s.last_frame < g_cs.scratch[best].last_frame))
        best = static_cast<int>(i);
    }
    return best;
  };
  const u64 cap = (bytes + 0x3FFFFF) & ~u64(0x3FFFFF);
  int best = pick(false);
  // A cached image view is only given up when no new buffer fits.
  if (best < 0 && (g_cs.scratch.size() >= max_count ||
                   g_cs.scratch_bytes + cap > budget))
    best = pick(true);
  // Scratch the budget left in system RAM goes on its first use in a frame
  // once VRAM has room, and a new buffer takes its place there.
  if (best >= 0 && g_cs.scratch[best].buf &&
      !g_cs.scratch[best].buf->in_vram() &&
      g_cs.scratch[best].last_frame != g_frame.num &&
      TakePromotion(g_cs.scratch[best].cap)) {
    g_cs.frame_retired.push_back(g_cs.scratch[best].buf);
    g_cs.scratch_bytes -= g_cs.scratch[best].cap;
    g_cs.scratch.erase(g_cs.scratch.begin() + best);
    best = -1;
  }
  if (best >= 0) {
    auto& s = g_cs.scratch[best];
    s.owner = g_cs.scratch_owner;
    s.last_frame = g_frame.num;
    s.view_base = 0;
    s.view_table = nullptr;
    return s.buf;
  }
  CsScratch s;
  s.cap = cap;
  while (!g_cs.scratch.empty() &&
         (g_cs.scratch.size() >= max_count ||
          g_cs.scratch_bytes + s.cap > budget)) {
    size_t coldest = SIZE_MAX;
    for (size_t i = 0; i < g_cs.scratch.size(); i++)
      if (g_cs.scratch[i].owner != g_cs.scratch_owner &&
          (coldest == SIZE_MAX ||
           g_cs.scratch[i].last_frame < g_cs.scratch[coldest].last_frame))
        coldest = i;
    if (coldest == SIZE_MAX)
      break;
    g_cs.frame_retired.push_back(g_cs.scratch[coldest].buf);
    g_cs.scratch_bytes -= g_cs.scratch[coldest].cap;
    g_cs.scratch.erase(g_cs.scratch.begin() + coldest);
  }
  s.buf = CreateCsBuffer(
      s.cap, rhi::kBufferStorage | rhi::kBufferCopySrc | rhi::kBufferCopyDst,
      Place(Traffic::kGpuWorkingSet), Pool::kComputeScratch);
  if (!s.buf)
    return nullptr;
  s.owner = g_cs.scratch_owner;
  s.last_frame = g_frame.num;
  if (Device().caps().debug_labels) {
    char name[48];
    std::snprintf(name, sizeof(name), "cs scratch %llu KB",
                  (unsigned long long)(s.cap / 1024));
    Device().SetName(s.buf, name);
  }
  if (s.cap >= (64u << 20)) {
    static int n = 0;
    if (n++ < 32)
      BASE_LOGI("csgpu", "scratch {} MB for a {} MB view (ring {} x {} MB)",
                (unsigned long long)(s.cap >> 20),
                (unsigned long long)(bytes >> 20), g_cs.scratch.size(),
                (unsigned long long)(g_cs.scratch_bytes >> 20));
  }
  g_cs.scratch_bytes += s.cap;
  g_cs.scratch.push_back(s);
  return s.buf;
}

bool TruthAvailable() {
  return InitTiling();
}

bool WidensLinear(const ComputeInfo::Res& r) {
  return gcn::TilingIsLinear(r.tiling_idx) &&
         (r.elem_bytes == 1 || r.elem_bytes == 2) && r.stage_elem_bytes == 4;
}

bool GpuTileable(const ComputeInfo::Res& r) {
  if (r.tiling_idx >= gcn::kGfx10TilingBase)
    return true;
  const bool expanded =
      (r.elem_bytes == 1 || r.elem_bytes == 2) && r.stage_elem_bytes == 4;
  if (!expanded && (r.elem_bytes < 4 || r.elem_bytes != r.stage_elem_bytes) &&
      !WidensLinear(r))
    return false;
  static base::HashMap<u64, bool> known;
  static const guest::SessionReset reset_known(
      [] { guest::ResetResource(known); });
  u64 key = 1469598103934665603ull;
  for (u64 v : {u64(r.tiling_idx), u64(r.width), u64(r.height), u64(r.pitch),
                u64(r.layers), u64(r.mip_levels), u64(r.elem_bytes),
                u64(r.dfmt), u64(r.pow2_pad), r.guest_size, r.size})
    key = hash::Fnv1a64Mix(key, v);
  auto [it, inserted] = known.try_emplace(key, false);
  if (!inserted)
    return it->second;
  gcn::TextureLayout32 tiled, linear;
  if (!BuildCsImageLayouts(r, tiled, linear))
    return false;
  base::Vector<u32> terms;
  u32 mask;
  u64 stride;
  for (u32 mip = 0; mip < tiled.mip_levels; mip++)
    if (!gcn::BuildSeparableAddressTable(tiled, mip, terms, mask, stride))
      return false;
  it->second = true;
  return true;
}

bool TruthEligible(const ComputeInfo::Res& r) {
  return kCsTruth && kCsVram && r.image_staging && !r.zero_fill && r.size &&
         r.guest_size &&
         ((r.elem_bytes >= 4 && r.elem_bytes == r.stage_elem_bytes) ||
          ((r.elem_bytes == 1 || r.elem_bytes == 2) &&
           r.stage_elem_bytes == 4) ||
          ((r.dfmt == 6 || r.dfmt == 7) && r.elem_bytes == 4 &&
           r.stage_elem_bytes == 16)) &&
         !CsBcFormat(r.dfmt) && !gcn::TilingIsLinear(r.tiling_idx) &&
         r.guest_size <= Device().caps().max_storage_buffer_range &&
         r.size <= Device().caps().max_storage_buffer_range &&
         r.guest_size <= (768ull << 20) && r.size <= (768ull << 20) &&
         TruthAvailable() && GpuTileable(r);
}

bool StageBcImageOnGpu(const ComputeInfo::Res& res,
                       CsRange& e,
                       const gcn::TextureLayout32& tiled,
                       const gcn::TextureLayout32& linear) {
  const bool bc6 = res.dfmt == 40;
  static constexpr rhi::Format kUnorm[] = {
      rhi::Format::kBC1Unorm, rhi::Format::kBC2Unorm, rhi::Format::kBC3Unorm,
      rhi::Format::kBC4Unorm, rhi::Format::kBC5Unorm, rhi::Format::kBC6HUfloat,
      rhi::Format::kBC7Unorm};
  const rhi::Format block_format =
      bc6 ? (res.nfmt == 1 ? rhi::Format::kBC6HSfloat
                           : rhi::Format::kBC6HUfloat)
          : kUnorm[res.dfmt - 35];
  const rhi::Format plain_format =
      bc6 ? rhi::Format::kRGBA32Float : rhi::Format::kRGBA8Unorm;
  gcn::TextureLayout32 blocks;
  if (!Device().SupportsBlit(block_format, plain_format) ||
      !gcn::BuildTextureLayout32(blocks, tiled.mips[0].width,
                                 tiled.mips[0].height, tiled.mips[0].pitch,
                                 tiled.layers, tiled.mip_levels, 8, false,
                                 tiled.elem_bytes))
    return false;
  const TileTable* table = GetTileTable(tiled, blocks);
  if (!table)
    return false;
  struct Images {
    rhi::Texture* block = nullptr;
    rhi::Texture* plain = nullptr;
  };
  static base::HashMap<u64, Images> images;
  static const guest::SessionReset reset_images(
      [] { guest::ResetResource(images); });
  u64 key = 1469598103934665603ull;
  for (u64 v : {u64(block_format), u64(res.width), u64(res.height),
                u64(res.layers), u64(res.mip_levels)})
    key = hash::Fnv1a64Mix(key, v);
  Images& im = images[key];
  if (!im.block || !im.plain) {
    rhi::TextureDesc desc;
    desc.width = res.width;
    desc.height = res.height;
    desc.layers = res.layers;
    desc.mips = res.mip_levels;
    desc.usage = rhi::kTextureCopySrc | rhi::kTextureCopyDst;
    desc.format = block_format;
    desc.name = "cs bc blocks";
    im.block = CreateTexture(Pool::kComputeScratch, desc);
    desc.format = plain_format;
    desc.name = "cs bc decoded";
    im.plain = CreateTexture(Pool::kComputeScratch, desc);
    if (!im.block || !im.plain)
      return false;
  }
  const u64 raw_bytes = (tiled.size + 3) & ~u64(3);
  const u64 block_bytes = (blocks.size + 3) & ~u64(3);
  rhi::Buffer* raw = AcquireScratch(raw_bytes);
  rhi::Buffer* linear_blocks = raw ? AcquireScratch(block_bytes) : nullptr;
  if (!linear_blocks || !RecordGuestRead(g_cs.list, res.base, tiled.size, raw))
    return false;
  rhi::CommandList* const c = g_cs.list;
  RecordImageTiling(c, *table, raw, 0, raw_bytes, linear_blocks, block_bytes,
                    true);
  rhi::BufferTextureCopy in[16]{}, out[16]{};
  rhi::TextureRegion regions[16];
  for (u32 mip = 0; mip < res.mip_levels; mip++) {
    const u32 w = base::Max(res.width >> mip, 1u);
    const u32 h = base::Max(res.height >> mip, 1u);
    rhi::TextureRegion& r = regions[mip];
    r.mip = mip;
    r.layers = res.layers;
    r.width = w;
    r.height = h;
    in[mip].buffer_offset = blocks.mips[mip].offset;
    in[mip].row_length = blocks.mips[mip].pitch * 4;
    in[mip].image_height = blocks.mips[mip].stored_height * 4;
    in[mip].region = r;
    out[mip].buffer_offset = linear.mips[mip].offset;
    out[mip].row_length = linear.mips[mip].pitch;
    out[mip].image_height = linear.mips[mip].stored_height;
    out[mip].region = r;
  }
  rhi::TextureRange all;
  all.mips = res.mip_levels;
  all.layers = res.layers;
  rhi::TextureBarrier b[2] = {{im.block, rhi::TextureState::kUndefined,
                               rhi::TextureState::kCopyDst, all},
                              {im.plain, rhi::TextureState::kUndefined,
                               rhi::TextureState::kCopyDst, all}};
  c->Barrier(kAccessComputeRW, rhi::kAccessCopyRead, b, 2);
  c->CopyBufferToTexture(im.block, linear_blocks, in, res.mip_levels);
  b[0].before = rhi::TextureState::kCopyDst;
  b[0].after = rhi::TextureState::kCopySrc;
  c->Barrier(0, 0, b, 1);
  for (u32 mip = 0; mip < res.mip_levels; mip++)
    c->BlitTexture(im.plain, regions[mip], im.block, regions[mip],
                   rhi::Filter::kNearest);
  b[1].before = rhi::TextureState::kCopyDst;
  b[1].after = rhi::TextureState::kCopySrc;
  c->Barrier(0, 0, &b[1], 1);
  c->FillBuffer(e.buf, 0, (res.size + 3) & ~u64(3), 0);
  c->Barrier(rhi::kAccessCopyWrite, rhi::kAccessCopyWrite);
  c->CopyTextureToBuffer(e.buf, im.plain, out, res.mip_levels);
  return true;
}

bool RecordGuestImageStage(rhi::CommandList* c,
                           const ComputeInfo::Res& res,
                           CsRange& e) {
  if (e.truth)
    return RecordGuestRead(c, res.base, e.guest_bytes, e.buf);
  gcn::TextureLayout32 tiled, linear;
  if (!BuildCsImageLayouts(res, tiled, linear) || CsBcFormat(res.dfmt))
    return false;
  const TileTable* table = GetTileTable(
      tiled, linear,
      tiled.elem_bytes < 4 && linear.elem_bytes == tiled.elem_bytes, false,
      res.dfmt == 7);
  rhi::Buffer* raw =
      table ? AcquireScratch((tiled.size + 3) & ~u64(3)) : nullptr;
  if (!raw || !RecordGuestRead(c, res.base, tiled.size, raw))
    return false;
  RecordImageTiling(c, *table, raw, 0, (tiled.size + 3) & ~u64(3), e.buf,
                    (linear.size + 3) & ~u64(3), true);
  return true;
}

bool StageImageOnGpu(const ComputeInfo::Res& res, CsRange& e) {
  if (CsBcFormat(res.dfmt)) {
    gcn::TextureLayout32 tiled, linear;
    return BuildCsImageLayouts(res, tiled, linear) &&
           StageBcImageOnGpu(res, e, tiled, linear);
  }
  return RecordGuestImageStage(g_cs.list, res, e);
}

namespace {

// Scratch no dispatch of this frame owns, coldest first. A cached image view
// is rebuilt from guest memory on its next use.
u64 TrimScratch(const TrimRequest& request) {
  const int idle_frames =
      static_cast<int>(base::Max<u32>(request.min_idle_frames, 1));
  u64 released = 0;
  while (released < request.bytes) {
    size_t coldest = SIZE_MAX;
    for (size_t i = 0; i < g_cs.scratch.size(); i++) {
      const CsScratch& s = g_cs.scratch[i];
      if (s.owner != g_cs.scratch_owner &&
          s.last_frame + idle_frames <= g_frame.num &&
          s.buf && s.buf->in_vram() != request.spilled &&
          (coldest == SIZE_MAX ||
           s.last_frame < g_cs.scratch[coldest].last_frame))
        coldest = i;
    }
    if (coldest == SIZE_MAX)
      break;
    g_cs.frame_retired.push_back(g_cs.scratch[coldest].buf);
    g_cs.scratch_bytes -= g_cs.scratch[coldest].cap;
    released += g_cs.scratch[coldest].cap;
    g_cs.scratch.erase(g_cs.scratch.begin() + coldest);
  }
  return released;
}

const VramTrimmer g_trim_scratch(Pool::kComputeScratch, 20, TrimScratch);

}  // namespace

}  // namespace gpu::render::cs

namespace gpu::render {

bool ConvertGfx10Image(const gcn::TextureLayout32& tiled,
                       const gcn::TextureLayout32& linear,
                       const void* src,
                       void* dst,
                       bool detile,
                       bool pack11) {
  if (!g_backend.device || g_cs.failed)
    return false;
  const TileTable* table = GetTileTable(tiled, linear, false, pack11);
  if (!table)
    return false;
  const u64 tiled_bytes = (tiled.size + 3) & ~u64(3);
  const u64 linear_bytes = (linear.size + 3) & ~u64(3);
  const u64 in_bytes = detile ? tiled.size : linear.size;
  const u64 out_bytes = detile ? linear_bytes : tiled_bytes;
  const auto make = [](u64 size, rhi::MemoryKind memory, u32 usage) {
    rhi::BufferDesc desc;
    desc.size = size;
    desc.usage = usage;
    desc.memory = memory;
    return CreateBuffer(Pool::kComputeScratch, desc);
  };
  constexpr u32 kStorage =
      rhi::kBufferStorage | rhi::kBufferCopySrc | rhi::kBufferCopyDst;
  rhi::Buffer* tiled_buf =
      make(tiled_bytes, rhi::MemoryKind::kDevice, kStorage);
  rhi::Buffer* linear_buf =
      make(linear_bytes, rhi::MemoryKind::kDevice, kStorage);
  rhi::Buffer* upload =
      make(in_bytes, rhi::MemoryKind::kUpload, rhi::kBufferCopySrc);
  rhi::Buffer* readback =
      make(out_bytes, rhi::MemoryKind::kReadback, rhi::kBufferCopyDst);
  rhi::CommandList* c = tiled_buf && linear_buf && upload && readback &&
                                upload->mapped() && readback->mapped()
                            ? BeginImmediate()
                            : nullptr;
  bool ok = c != nullptr;
  if (ok) {
    std::memcpy(upload->mapped(), src, in_bytes);
    rhi::Buffer* in = detile ? tiled_buf : linear_buf;
    rhi::Buffer* out = detile ? linear_buf : tiled_buf;
    c->FillBuffer(out, 0, out_bytes, 0);
    c->CopyBuffer(in, 0, upload, 0, in_bytes);
    RecordImageTiling(c, *table, tiled_buf, 0, tiled_bytes, linear_buf,
                      linear_bytes, detile);
    c->CopyBuffer(readback, 0, out, 0, out_bytes);
    c->Barrier(rhi::kAccessCopyWrite, rhi::kAccessHostRead);
    ok = EndImmediate(c, "imm.image_tiling");
  }
  if (ok && detile)
    std::memcpy(dst, readback->mapped(), linear.size);
  else if (ok)
    gcn::CopyImageContents(tiled, readback->mapped(), dst);
  for (rhi::Buffer* b : {tiled_buf, linear_buf, upload, readback})
    Device().Destroy(b);
  return ok;
}

}  // namespace gpu::render
