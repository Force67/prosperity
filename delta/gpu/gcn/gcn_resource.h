#pragma once

#include "base/arch.h"

#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/pair.h"
#include "base/containers/vector.h"
#include "base/memory/shared_pointer.h"
#include "gpu/gcn/gcn_decode.h"

namespace gpu::gcn {

struct RecompiledCs;
struct ShaderAttr;
struct ShaderBuffer;

struct VBuffer {
  u64 base = 0;
  u32 stride = 0;
  u32 num_records = 0;
  u32 dfmt = 0;
  u32 nfmt = 0;
};

struct TImage {
  u64 base = 0;
  u32 width = 0;
  u32 height = 0;
  u32 pitch = 0;
  u32 depth = 1;
  u32 layers = 1;
  u32 base_array = 0;
  u32 view_layers = 1;
  u32 mip_levels = 1;
  u32 base_mip = 0;
  u32 view_mips = 1;
  u32 min_lod = 0;
  u32 dfmt = 0;
  u32 nfmt = 0;
  u32 type = 0;
  u32 tiling_idx = 0;
  u32 dst_sel[4] = {4, 5, 6, 7};
  u32 sampler[4] = {};
  bool pow2_pad = false;
  bool sampler_valid = false;
  bool is_3d = false;
  bool is_1d = false;
  bool arrayed = false;
  bool force_lod_zero = false;
  bool depth_compare = false;
  bool storage = false;
  // A 64-bit atomic target, bound as one R64 word per texel.
  bool atomic64 = false;
  bool null_descriptor = false;
  bool valid = false;
  u64 src = 0;
};

inline u32 PackDstSel(const u32 dst_sel[4]) {
  return (dst_sel[0] & 7) | ((dst_sel[1] & 7) << 3) | ((dst_sel[2] & 7) << 6) |
         ((dst_sel[3] & 7) << 9);
}

VBuffer DecodeVBuffer(const u32* dwords);

TImage DecodeTImage(const u32* dwords);

// What a GCN MIMG opcode does with its address VGPRs. The address is laid out
// [offset] [bias] [z-compare] [derivatives] coordinates [lod | clamp].
struct MimgForm {
  bool sample = false;   // image_sample*
  bool gather = false;   // image_gather4*
  bool get_lod = false;  // image_get_lod
  bool compare = false;  // _c: a depth reference precedes the coordinates
  bool offset = false;   // _o: x/y/z texel offsets packed 6 bits apart
  bool bias = false;     // _b
  bool lod = false;      // _l: an explicit LOD follows the coordinates
  bool lz = false;       // _lz: level 0
  bool clamp = false;    // _cl: a minimum LOD follows the coordinates
  bool derivs = false;   // _d / _cd: user derivatives
  // The LOD comes from the quad's implicit derivatives.
  bool Implicit() const {
    return (sample || gather || get_lod) && !lod && !lz && !derivs;
  }
};

inline MimgForm DecodeMimgForm(u32 op) {
  MimgForm f;
  if (op >= 0x20 && op <= 0x5f) {
    const u32 mode = op & 7;
    f.sample = op < 0x40;
    f.gather = !f.sample;
    f.compare = (op & 0x08) != 0;
    f.offset = (op & 0x10) != 0;
    f.clamp = mode == 1 || mode == 3 || mode == 6;
    f.derivs = mode == 2 || mode == 3;
    f.lod = mode == 4;
    f.bias = mode == 5 || mode == 6;
    f.lz = mode == 7;
  } else if (op >= 0x68 && op <= 0x6f) {
    f.sample = f.derivs = true;
    f.clamp = (op & 1) != 0;
    f.compare = (op & 2) != 0;
    f.offset = (op & 4) != 0;
  } else if (op == 0x60) {
    f.get_lod = true;
  }
  return f;
}

// image_store, _mip, _pck, _mip_pck.
inline bool MimgIsStore(u32 op) {
  return op >= 0x08 && op <= 0x0b;
}
// image_atomic_swap .. image_atomic_fmax (0x13 is not an opcode on GFX7).
inline bool MimgIsAtomic(u32 op) {
  return op >= 0x0f && op <= 0x1f && op != 0x13;
}
// Bound as a storage image rather than a sampled one.
inline bool MimgIsStorage(u32 op) {
  return MimgIsStore(op) || MimgIsAtomic(op);
}

struct MimgBindingPlan {
  base::HashMap<u32, u32> binding_by_pc;
  base::Vector<u32> binding_srsrc;
  base::Vector<bool> binding_storage;
};
MimgBindingPlan PlanMimgBindings(const Program& program,
                                 const u8* reachable = nullptr);

class ScalarReplayScope {
 public:
  ScalarReplayScope();
  ~ScalarReplayScope();
  ScalarReplayScope(const ScalarReplayScope&) = delete;
  ScalarReplayScope& operator=(const ScalarReplayScope&) = delete;
};

void TrackTextures(base::Vector<TImage>& out,
                   const base::SharedPointer<const Program>& ps_program,
                   const u32* ps_user_data,
                   bool trace = false,
                   u64 code_base = 0);

inline u64 CbufKey(u32 base_sgpr, bool pointer, u32 version) {
  return (static_cast<u64>(version) << 32) | base_sgpr |
         (pointer ? 0x100u : 0u);
}

using CbufList = base::Vector<base::Pair<u64, VBuffer>>;
inline const VBuffer* FindCbuf(const CbufList& list, u64 key) {
  for (const auto& [k, v] : list)
    if (k == key)
      return &v;
  return nullptr;
}
void ResolveCbuffers(CbufList& out,
                     const base::SharedPointer<const Program>& program,
                     const u32* user_data,
                     u64 code_base = 0);

void ResolveDirectVertexBuffers(
    base::Vector<VBuffer>& out,
    const base::SharedPointer<const Program>& program,
    const base::Vector<ShaderAttr>& attrs,
    const u32* user_data,
    u64 code_base = 0);

void ResolveShaderBuffers(base::Vector<VBuffer>& out,
                          const base::SharedPointer<const Program>& program,
                          const base::Vector<ShaderBuffer>& buffers,
                          const u32* user_data,
                          u64 code_base = 0);

struct ResolvedCsResource {
  bool valid = false;
  u32 descriptor[8] = {};
};
void ResolveCsResources(base::Vector<ResolvedCsResource>& out,
                        const Program& program,
                        const RecompiledCs& plan,
                        const u32* user_data,
                        u64 code_base);

void TrackVertexBuffers(base::Vector<VBuffer>& out,
                        const Program& fetch_program,
                        const u32* vs_user_data);

extern void (*g_flush_guest_range)(u64 address, u64 bytes);
// Who a descriptor replay's g_flush_guest_range calls are for, as the sync
// reports name them: "srt" for draws, "srt-cs" for compute dispatches.
extern const char* g_replay_reader;
extern void (*g_overlay_guest_range)(u64 address, u32 dwords, u32* values);

extern u64 g_direct_table, g_direct_misses;
// Lane probe ring (DELTA_GPU_LANE_PROBE): a u32 count, then 8-dword records.
extern u64 g_lane_probe;
constexpr u32 kLaneProbeSlots = 4096;

// A 2_10_10_10 vertex attribute in anything but UNORM: no portable host vertex
// format decodes it, so it is fetched as a raw R32_UINT and unpacked by the
// vertex shader. In the recompiler's int_attr_mask such an attribute sets bit
// 32 + location; the scaled number formats also set bit 48 + location, and the
// signed ones and the integer ones the usual sint (16 + location) and uint
// (location) bits.
inline bool PackedAttrFormat(u32 dfmt, u32 nfmt) {
  return dfmt == 9 && nfmt >= 1 && nfmt <= 6;
}
inline u64 PackedAttrBits(u32 location, u32 nfmt) {
  u64 bits = 1ull << (32 + location);
  if (nfmt == 2 || nfmt == 3)
    bits |= 1ull << (48 + location);
  if (nfmt == 3 || nfmt == 5)
    bits |= 1ull << (16 + location);
  if (nfmt == 4)
    bits |= 1ull << location;
  return bits;
}

// Vertex-shader register probe (DELTA_GPU_GCN_VSVGPR*): device address of a
// readback buffer of kVsProbeSlots slots, one per (instance, vertex). The
// low VsProbeVertexBits() of a slot index are the vertex.
// Slot words: draw tag 0, draw tag 1, kVsProbeMark | instance, the four probed
// registers, checksum (see ProbeVsCapture). The slot index gives the vertex.
extern u64 g_vs_probe;
constexpr u32 kVsProbeSlotWords = 8;
constexpr u32 kVsProbeSlots = 1u << 19;
constexpr u32 kVsProbeMark = 0xA5000000u;

// PS5 NGG mesh-shader probe (DELTA_GPU_RDNA_MESHPROBE*): device address of a
// readback buffer. Word 0 counts allocated slots; slot s occupies the
// kMeshProbeSlotWords words from kMeshProbeSlotWords * (s + 1), the last one a
// checksum over the others seeded with s. Layout: rdna::TranslateMesh.
extern u64 g_mesh_probe;
constexpr u32 kMeshProbeSlotWords = 32;
constexpr u32 kMeshProbeSlots = 1u << 17;
constexpr u32 kMeshProbeMark = 0x5A000000u;
extern bool g_bindless;

// GCN's vertex and instance ids never include an indirect draw's base vertex
// or start instance; the CP writes those into the user SGPRs the packet names.
// With g_draw_parameters a vertex shader takes v0/v3 as VertexIndex -
// BaseVertex and InstanceIndex - BaseInstance, and a user-data word holding
// one of these sentinels reads as BaseVertex or BaseInstance instead, the
// value the CP would have written.
extern bool g_draw_parameters;
constexpr u32 kBaseVertexSentinel = 0xB5E7E47Eu;
constexpr u32 kStartInstanceSentinel = 0xB5E715E7u;

constexpr u32 kBindlessSlots[2] = {16384, 4096};
constexpr u32 kBindlessKeyWords[2] = {8, 4};
constexpr u32 kBindlessStride[2] = {kBindlessKeyWords[0] + 3,
                                    kBindlessKeyWords[1] + 3};
constexpr u32 kBindlessPending = 1u << 31;
constexpr u32 kBindlessProbes = 16;
constexpr u32 kBindlessKinds = 8;
constexpr u32 kBindlessSamplerBinding = kBindlessKinds;
constexpr u32 kBindlessTableBinding = kBindlessKinds + 1;

constexpr u64 kDirectBase = 0;
constexpr u64 kDirectSize = 0x1000000000000ull;
constexpr u64 kDirectFlatSize = 0x10000000000ull;
constexpr u32 kDirectBlockShift = 16;
constexpr u32 kDirectPageShift = 12;
constexpr u64 kDirectLeaf = 1;
constexpr u64 kDirectUnmapped = 2;
constexpr u64 kDirectDirectory = 4;
constexpr u32 kDirectDirectoryShift = 32;
constexpr u32 kDirectMissSlots = 63;
constexpr u64 kDirectBlocks = kDirectSize >> kDirectBlockShift;
constexpr u64 kDirectFlatBlocks = kDirectFlatSize >> kDirectBlockShift;
constexpr u64 kDirectDirectoryEntries = kDirectSize >> kDirectDirectoryShift;
constexpr u64 kDirectDirectoryBlocks =
    1ull << (kDirectDirectoryShift - kDirectBlockShift);
constexpr u64 kDirectTableEntries = kDirectFlatBlocks + kDirectDirectoryEntries;

constexpr u64 GuestDirectIndex(u64 address) {
  if (address - kDirectBase < kDirectSize)
    return (address - kDirectBase) >> kDirectBlockShift;
  return ~0ull;
}

}  // namespace gpu::gcn
