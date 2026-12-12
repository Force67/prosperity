/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

#include "base/arch.h"
#include "base/containers/span.h"
#include "base/containers/vector.h"
#include "gpu/gcn/gcn_detile.h"
#include "gpu/rhi/device.h"

namespace gpu::render {

struct DrawInfo;

bool MirrorUsesImport(rhi::Buffer* buffer);
// Nonzero while no CPU store can have reached [first, end) unseen: every block
// is owned by the mirror and write-protected. It changes once a store faults a
// block open. Owned memory cannot be write-tracked, so this stands in for it.
u64 MirrorOwnedStamp(u64 first, u64 end);

bool CsSupplyTexture(u64 base,
                     const gcn::TextureLayout32& layout,
                     u32 w,
                     u32 h,
                     rhi::Texture* img,
                     rhi::TextureState state,
                     u64* seq,
                     bool compressed = false,
                     u32* supplied_mips = nullptr);

bool CsSupplyTextureFromBuffer(u64 base,
                               const gcn::TextureLayout32& tiled,
                               const gcn::TextureLayout32& linear,
                               u32 w,
                               u32 h,
                               rhi::Texture* img,
                               rhi::TextureState state,
                               u64* seq);

bool DetileTextureOnGpu(u64 base,
                        const gcn::TextureLayout32& tiled,
                        u32 texel_w,
                        u32 texel_h,
                        rhi::Texture* img,
                        rhi::TextureState state,
                        bool is_3d = false,
                        u32 first_mip = 0,
                        bool repack111110 = false);

bool WriteTextureToGuest(rhi::Texture* texture,
                         rhi::TextureState& state,
                         u64 base,
                         const gcn::TextureLayout32& tiled,
                         const gcn::TextureLayout32& linear,
                         u8 aspect = rhi::kAspectColor,
                         bool repack111110 = false);

bool CsClearPredicate(u64 address,
                      u64 expand,
                      bool htile,
                      rhi::Buffer** predicate,
                      u64* offset);

u64 CsBufferRevision(u64 base, u64 bytes);
bool CsSupplyBuffer(u64 base, u64 bytes, rhi::Buffer* dst, u64 dst_off);
bool CsGeometryBuffer(u64 base, u64 bytes, rhi::Buffer** buffer, u64* offset);
bool CsResidentGeometryBuffer(u64 base,
                              u64 bytes,
                              rhi::Buffer** buffer,
                              u64* offset);
bool CsStorageBuffer(u64 base,
                     u64 bytes,
                     rhi::Buffer** buffer,
                     u64* offset,
                     u64 alignment,
                     u64 padded_bytes = 0);
bool CsHoldsGeometry(u64 base, u64 bytes);

void PrepareDirectGuestRead();

// A draw's writable view of guest bytes [base, base + bytes) for shader
// buffer stores and atomics: the buffer of `slot` (one per binding) staged
// from guest memory with `tail` zeroed bytes after the guest bytes, and a
// copy of what was staged. Finishing publishes the words the draw changed to
// guest memory. Both record on the frame list, outside a render pass.
struct GuestBufferWrite {
  rhi::Buffer* buffer = nullptr;
  rhi::Buffer* shadow = nullptr;
  u64 base = 0, bytes = 0;
};
bool StageGuestBufferWrite(u32 slot,
                           u64 base,
                           u64 bytes,
                           u64 tail,
                           GuestBufferWrite* out);
bool FinishGuestBufferWrite(GuestBufferWrite& write);

// A draw's view of guest memory for FLAT: windows of guest bytes staged into
// one device-addressable buffer, and the guest address map over them the
// shaders search (PrepareGuestMemory's records; the first carries the
// address of lock words for 64-bit atomics). Finishing publishes the words
// the draw changed. Both record on the frame list, outside a render pass.
struct GuestFlatWindow {
  u64 base = 0, bytes = 0;
};
struct GuestFlatView {
  rhi::Buffer* table = nullptr;
  u64 table_bytes = 0;
  rhi::Buffer* arena = nullptr;
  rhi::Buffer* shadow = nullptr;
  base::Vector<GuestFlatWindow> windows;
  base::Vector<u64> offsets;  // of each window in the arena
};
// A guest range the map points at another buffer of the draw: a written
// buffer view (StageGuestBufferWrite), so a buffer store and a FLAT access
// to the same bytes meet in one copy. Its own finishing publishes it.
struct GuestFlatAlias {
  u64 base = 0, bytes = 0;
  rhi::Buffer* buffer = nullptr;
};
// Windows sorted by base, disjoint from each other and the aliases,
// dword-aligned.
bool StageGuestFlatView(base::Span<const GuestFlatWindow> windows,
                        base::Span<const GuestFlatAlias> aliases,
                        GuestFlatView* out);
bool FinishGuestFlatView(GuestFlatView& view, bool written);
// Guest addresses draws' FLAT accesses found outside their windows, from
// frames the GPU has finished.
base::Vector<u64> TakeGuestFlatMisses();

rhi::CommandList* FrameOrBatchList();

void ReleaseRetiredCsBuffers();

bool CsRefreshRtFromTruth(u64 base);
bool CsRefreshDepthFromCs(u64 base);
void CsFrameListChanged();
// Bracket every submit of a list that may run mirror-owning dispatches.
void CsProtectBeforeSubmit(rhi::CommandList* list);
void CsProtectSubmitted(u64 submission);
// The guest remapped [base, base+bytes); any thread.
void CsGuestRemapped(u64 base, u64 bytes);
void CsSubmitBatchBeforeFrame();

void CsForgetGuestRange(u64 base, u64 bytes);

void CollectGuestWrites();
void CollectGuestWritesForSubmission();

void CsNoteGuestWrites(u64 first, u64 end, bool remapped = false);

bool QueueCheck(const char* where);
void NoteHostWait(const char* why, u64 ns);
bool QueueCheckArmed();

rhi::Buffer* IndirectArgsBuffer(u64 args, u64* offset);
rhi::Buffer* GuestPredicate(u64* offset);

rhi::Buffer* StageIndirectArgs(rhi::CommandList* list,
                               u64 args,
                               u64 bytes,
                               u64* offset);
rhi::Buffer* ZeroIndirectBases(rhi::CommandList* list,
                               rhi::Buffer* args,
                               u64 args_offset,
                               bool indexed,
                               const DrawInfo& draw,
                               u64* offset);

}  // namespace gpu::render
