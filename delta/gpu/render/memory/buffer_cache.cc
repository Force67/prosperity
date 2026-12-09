/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#include "gpu/render/memory/buffer_cache.h"
#include "gpu/render/memory/placement.h"
#include "guest/session.h"
#include "memory_debug/memory_debug.h"

#include <cstring>

#include "options/options.h"

#include "base/algorithm.h"
#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/vector.h"
#include "base/memory/move.h"
#include "gpu/render/device.h"
#include "gpu/render/frame.h"
#include "gpu/render/renderer.h"

namespace gpu::render {
namespace {

DELTA_OPTION(u32, kBufferCacheMb, "DELTA_GPU_BUFFER_CACHE_MB", 512);

constexpr u64 kBlockBytes = 64ull << 20;
constexpr u64 kAlign = 256;
constexpr int kRetireFrames = 3;
constexpr int kIdleFrames = 120;
constexpr u32 kIndexShift = 16;

struct Block {
  rhi::Buffer* buffer = nullptr;
  u8* map = nullptr;
  base::Map<u64, u64> free;
  // Trimmed: takes no new entries and is freed once all its space is back.
  bool releasing = false;
};

struct Entry {
  u64 base = 0;
  u32 block = 0;
  u64 offset = 0;
  u64 bytes = 0;
  int last_used = 0;
};

struct Retired {
  u32 block;
  u64 offset;
  u64 bytes;
  int frame;
};

// Buffer cache state of one guest session; the session reset clears all of it.
struct BufferCacheState {
  base::Vector<Block> blocks;
  base::Vector<Entry> pool;
  base::Vector<u32> free_handles;
  base::HashMap<u64, u32> by_base;
  base::HashMap<u64, base::Vector<u32>> index;
  base::Vector<Retired> retired;
  u64 live_bytes = 0;
  // Frame from which blocks in system RAM may move to VRAM again.
  int promote_after = 0;
};
BufferCacheState g_buffers;

void Free(Block& block, u64 offset, u64 bytes) {
  auto next = block.free.lower_bound(offset);
  if (next != block.free.begin()) {
    auto prev = base::Prev(next);
    if (prev->first + prev->second == offset) {
      offset = prev->first;
      bytes += prev->second;
      block.free.erase(prev);
    }
  }
  if (next != block.free.end() && offset + bytes == next->first) {
    bytes += next->second;
    block.free.erase(next);
  }
  block.free.emplace(offset, bytes);
}

bool Allocate(u64 bytes, u32& block_index, u64& offset) {
  bytes = (bytes + kAlign - 1) & ~(kAlign - 1);
  if (bytes > kBlockBytes)
    return false;
  u32 live_blocks = 0, empty_slot = ~0u;
  for (u32 i = 0; i < g_buffers.blocks.size(); i++) {
    if (!g_buffers.blocks[i].buffer)
      empty_slot = base::Min(empty_slot, i);
    else
      live_blocks++;
  }
  const u64 cap = u64(kBufferCacheMb) << 20;
  const bool room = (live_blocks + 1) * kBlockBytes <= cap;
  // Blocks live in CPU-writable VRAM; without it they are all in system RAM.
  const bool promote = room && Device().caps().rebar &&
                       g_frame.num >= g_buffers.promote_after;
  bool replacing = false;
  for (u32 i = 0; i < g_buffers.blocks.size(); i++) {
    Block& block = g_buffers.blocks[i];
    if (!block.buffer || block.releasing)
      continue;
    // A block the budget left in system RAM takes no new entries once VRAM
    // has room: a new block there does, and this one goes once its entries
    // expire.
    if (promote && !block.buffer->in_vram() && TakePromotion(kBlockBytes)) {
      block.releasing = true;
      replacing = true;
      continue;
    }
    for (auto it = g_buffers.blocks[i].free.begin();
         it != g_buffers.blocks[i].free.end(); ++it) {
      if (it->second < bytes)
        continue;
      const u64 at = it->first, left = it->second - bytes;
      g_buffers.blocks[i].free.erase(it);
      if (left)
        g_buffers.blocks[i].free.emplace(at + bytes, left);
      block_index = i;
      offset = at;
      return true;
    }
  }
  if (!room)
    return false;
  rhi::BufferDesc desc;
  desc.size = kBlockBytes;
  desc.usage = rhi::kBufferVertex;
  // Written once, then read by draws for many frames: keep it in VRAM.
  desc.memory = rhi::MemoryKind::kUploadDevice;
  desc.name = "guest buffer cache";
  Block block;
  block.buffer = CreateBuffer(Pool::kBufferCache, desc);
  block.map = block.buffer ? static_cast<u8*>(block.buffer->mapped()) : nullptr;
  if (!block.map) {
    if (block.buffer)
      Device().Destroy(block.buffer);
    return false;
  }
  // A replacement still outside VRAM (its CPU-writable part is spent): stop
  // moving blocks for a while rather than trade one system block for another.
  if (replacing && !block.buffer->in_vram())
    g_buffers.promote_after = g_frame.num + 600;
  block.free.emplace(bytes, kBlockBytes - bytes);
  if (empty_slot < g_buffers.blocks.size()) {
    g_buffers.blocks[empty_slot] = base::move(block);
    block_index = empty_slot;
  } else {
    g_buffers.blocks.push_back(base::move(block));
    block_index = static_cast<u32>(g_buffers.blocks.size() - 1);
  }
  offset = 0;
  return true;
}

void Drop(u32 handle) {
  Entry& e = g_buffers.pool[handle];
  g_buffers.retired.push_back(
      {e.block, e.offset, (e.bytes + kAlign - 1) & ~(kAlign - 1), g_frame.num});
  g_buffers.live_bytes -= e.bytes;
  g_buffers.by_base.erase(e.base);
  e.bytes = 0;
  g_buffers.free_handles.push_back(handle);
}

void Index(u32 handle) {
  const Entry& e = g_buffers.pool[handle];
  for (u64 b = e.base >> kIndexShift;
       b <= (e.base + e.bytes - 1) >> kIndexShift; b++)
    g_buffers.index[b].push_back(handle);
}

}  // namespace

bool FindCachedBuffer(u64 base, u64 bytes, CachedBuffer& out) {
  auto it = g_buffers.by_base.find(base);
  if (it == g_buffers.by_base.end())
    return false;
  Entry& e = g_buffers.pool[it->second];
  if (e.bytes < bytes || CsRangeDirtyOverlapping(base, bytes))
    return false;
  e.last_used = g_frame.num;
  out = {g_buffers.blocks[e.block].buffer, e.offset};
  return true;
}

bool CacheGuestBuffer(u64 base, u64 bytes, CachedBuffer& out) {
  const memory_debug::Scope memory_scope(memory_debug::Bucket::kMetadata);
  if (!bytes)
    return false;
  u32 block;
  u64 offset;
  if (!Allocate(bytes, block, offset))
    return false;
  if (auto old = g_buffers.by_base.find(base); old != g_buffers.by_base.end())
    Drop(old->second);
  std::memcpy(g_buffers.blocks[block].map + offset,
              reinterpret_cast<const void*>(base), bytes);
  u32 handle;
  if (!g_buffers.free_handles.empty()) {
    handle = g_buffers.free_handles.back();
    g_buffers.free_handles.pop_back();
  } else {
    handle = static_cast<u32>(g_buffers.pool.size());
    g_buffers.pool.emplace_back();
  }
  g_buffers.pool[handle] = {base, block, offset, bytes, g_frame.num};
  g_buffers.by_base[base] = handle;
  g_buffers.live_bytes += bytes;
  Index(handle);
  out = {g_buffers.blocks[block].buffer, offset};
  return true;
}

void InvalidateCachedBuffers(u64 first, u64 end) {
  if (g_buffers.by_base.empty() || end <= first)
    return;
  const auto drop = [&](const base::Vector<u32>& handles) {
    for (u32 handle : handles) {
      const Entry& e = g_buffers.pool[handle];
      if (e.bytes && e.base < end && first < e.base + e.bytes)
        Drop(handle);
    }
  };
  const u64 first_block = first >> kIndexShift;
  const u64 last_block = (end - 1) >> kIndexShift;
  if (last_block - first_block + 1 > g_buffers.index.size()) {
    for (const auto& [block, bases] : g_buffers.index)
      if (block >= first_block && block <= last_block)
        drop(bases);
    return;
  }
  for (u64 b = first_block; b <= last_block; b++)
    if (auto found = g_buffers.index.find(b); found != g_buffers.index.end())
      drop(found->second);
}

void BufferCacheEndFrame() {
  constexpr int kSweepFrames = 16;
  if (g_frame.num % kSweepFrames == 0)
    for (u32 handle = 0; handle < g_buffers.pool.size(); handle++)
      if (g_buffers.pool[handle].bytes &&
          g_buffers.pool[handle].last_used + kIdleFrames < g_frame.num)
        Drop(handle);
  base::EraseIf(g_buffers.retired, [](const Retired& r) {
    if (r.frame + kRetireFrames > g_frame.num)
      return false;
    Free(g_buffers.blocks[r.block], r.offset, r.bytes);
    return true;
  });
  for (Block& block : g_buffers.blocks)
    if (block.releasing && block.free.size() == 1 &&
        block.free.begin()->first == 0 &&
        block.free.begin()->second == kBlockBytes) {
      Device().Destroy(block.buffer);
      block = Block{};
    }
  if (g_frame.num % 64 == 0) {
    g_buffers.index.clear();
    for (u32 handle = 0; handle < g_buffers.pool.size(); handle++)
      if (g_buffers.pool[handle].bytes)
        Index(handle);
  }
}

u64 CachedBufferBytes() {
  return g_buffers.live_bytes;
}

namespace {

// Releases whole VRAM blocks, coldest first: a block goes only when no entry
// in it was used for the requested frames (two at least).
u64 TrimBufferCache(const TrimRequest& request) {
  const int idle_frames =
      static_cast<int>(base::Max<u32>(request.min_idle_frames, 2));
  u64 released = 0;
  while (released < request.bytes) {
    base::Vector<int> newest(g_buffers.blocks.size(), -1);
    for (const Entry& e : g_buffers.pool)
      if (e.bytes)
        newest[e.block] = base::Max(newest[e.block], e.last_used);
    int coldest = -1;
    for (u32 i = 0; i < g_buffers.blocks.size(); i++)
      if (g_buffers.blocks[i].buffer &&
          g_buffers.blocks[i].buffer->in_vram() != request.spilled &&
          !g_buffers.blocks[i].releasing &&
          newest[i] + idle_frames <= g_frame.num &&
          (coldest < 0 || newest[i] < newest[coldest]))
        coldest = static_cast<int>(i);
    if (coldest < 0)
      break;
    for (u32 handle = 0; handle < g_buffers.pool.size(); handle++)
      if (g_buffers.pool[handle].bytes &&
          g_buffers.pool[handle].block == u32(coldest))
        Drop(handle);
    g_buffers.blocks[coldest].releasing = true;
    released += kBlockBytes;
  }
  return released;
}

const VramTrimmer g_trim_buffer_cache(Pool::kBufferCache, 10, TrimBufferCache);

}  // namespace

namespace {
const guest::SessionReset g_session_reset([] {
  guest::ResetResource(g_buffers);
});
}  // namespace

}  // namespace gpu::render
