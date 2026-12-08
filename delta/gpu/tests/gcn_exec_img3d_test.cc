// GPU execution tests for MIMG stores and atomics on 3D images in pixel
// shaders, which take the graphics path: the storage image is a volume
// target seeded from the guest texels. One point draws one pixel; the
// shader writes the volume, the test reads the whole volume back and checks
// it against a CPU reference, and a later draw samples the writes.

#include <gtest/gtest.h>
#include <signal.h>

#include <cstring>

#include "base/containers/vector.h"
#include "base/memory/bit_cast.h"
#include "gpu/gcn/gcn_detile.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/render/compute/compute.h"
#include "gpu/render/device.h"
#include "gpu/render/draw/draw_recomp.h"
#include "gpu/render/frame.h"
#include "gpu/render/image/render_target.h"
#include "gpu/render/renderer.h"
#include "gpu/write_tracker.h"
#include "host_memory/host_memory.h"
#include "options/options.h"

// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" void prosperity_gpu_end_of_pipe() {}
// NOLINTNEXTLINE(readability-identifier-naming): C-linkage bridge
extern "C" bool prosperity_ps5_is_display_buffer(u64) {
  return false;
}

namespace {

constexpr u32 kSlotBytes = 1u << 20;
constexpr u32 kSlots = 16;
constexpr u32 kVolumeOffset = 65536;
constexpr u32 kTargetOffset = 512 * 1024;

u32 F(float f) {
  return base::BitCast<u32>(f);
}

u8* Memory() {
  static u8* memory = [] {
    gpu::GuestWriteTracker().Enable();
    static u8 fault_stack[65536];
    stack_t stack{};
    stack.ss_sp = fault_stack;
    stack.ss_size = sizeof(fault_stack);
    sigaltstack(&stack, nullptr);
    struct sigaction fault {};
    fault.sa_flags = SA_SIGINFO | SA_ONSTACK;
    fault.sa_sigaction = [](int, siginfo_t* si, void*) {
      if (!host_memory::HandleWriteFault(
              reinterpret_cast<uintptr_t>(si->si_addr)))
        std::abort();
    };
    sigaction(SIGSEGV, &fault, nullptr);
    return static_cast<u8*>(host_memory::AllocMem(
        reinterpret_cast<void*>(0x1360000000ull), kSlotBytes * kSlots,
        host_memory::PageProtection::kW,
        host_memory::AllocationType::kReservecommit));
  }();
  return memory;
}

u32 g_next_slot = 0;

bool DeviceReady() {
  options::Init();
  return gpu::render::Init(gpu::render::DefaultRenderer());
}

#define REQUIRE_DEVICE() \
  if (!DeviceReady())    \
  GTEST_SKIP() << "A Vulkan device is required"

// A linear (tiling 8) single-level 3D image of 32-bit texels.
struct Volume {
  u32 w = 0, h = 0, d = 0;
  u32 nfmt = 7;  // dfmt 4 (R32): 7 float, 4 uint
  gpu::gcn::TextureLayout32 layout;
  u64 base = 0;

  // GFX7 stores a level's slices back to back.
  u32 TexelOffset(u32 x, u32 y, u32 z) const {
    const auto& level = layout.mips[0];
    return static_cast<u32>(
        level.offset +
        ((u64(z) * level.stored_height + y) * level.pitch + x) * 4);
  }
};

// A fresh slot holding `volume`'s texels, the shaders and the colour target.
struct Slot {
  u8* bytes = nullptr;
  Volume volume;
  u32 draws = 0;
};

template <typename Texel>
Slot MakeSlot(u32 w, u32 h, u32 d, u32 nfmt, Texel texel) {
  Slot s;
  s.bytes = Memory() + kSlotBytes * g_next_slot++;
  std::memset(s.bytes, 0, kSlotBytes);
  Volume& v = s.volume;
  v.w = w, v.h = h, v.d = d, v.nfmt = nfmt;
  EXPECT_TRUE(
      gpu::gcn::BuildTextureLayout32(v.layout, w, h, w, d, 1, 8, false, 4));
  EXPECT_LE(v.layout.size, kTargetOffset - kVolumeOffset);
  v.base = reinterpret_cast<u64>(s.bytes + kVolumeOffset);
  for (u32 z = 0; z < d; z++)
    for (u32 y = 0; y < h; y++)
      for (u32 x = 0; x < w; x++) {
        const u32 word = texel(x, y, z);
        std::memcpy(s.bytes + kVolumeOffset + v.TexelOffset(x, y, z), &word, 4);
      }
  return s;
}

struct PixelResult {
  bool drawn = false;
  u8 rgba[4] = {};
};

// Draws one point with pixel shader `body` (then an export of v[4:7]); the
// T# at s[4:11] is the slot's volume.
PixelResult DrawPixel(Slot& s, const base::Vector<u32>& body) {
  auto& renderer = gpu::render::DefaultRenderer();
  // Each draw's pixel shader at its own address: pipelines cache by it.
  if (s.draws >= 4) {
    ADD_FAILURE() << "out of shader space";
    return {};
  }
  auto* ps = reinterpret_cast<u32*>(s.bytes + 4096 * s.draws++);
  auto* vs = reinterpret_cast<u32*>(s.bytes + 16384);
  std::memset(ps, 0, 4096);
  std::memset(vs, 0, 4096);
  const u32 vs_code[] = {0x7e000280, 0x7e0202f2, 0xf80008cf, 0x01000000,
                         0xbf810000};
  std::memcpy(vs, vs_code, sizeof(vs_code));
  std::memcpy(ps, body.data(), body.size() * 4);
  const u32 tail[] = {0xbf8c0f70, 0xf800180f, 0x07060504, 0xbf810000};
  std::memcpy(ps + body.size(), tail, sizeof(tail));

  const Volume& v = s.volume;
  const u32 pitch = v.layout.mips[0].pitch;
  u32 user_data[32] = {};
  user_data[4] = static_cast<u32>(v.base >> 8);
  user_data[5] =
      static_cast<u32>((v.base >> 40) & 0x3f) | (4u << 20) | (v.nfmt << 26);
  user_data[6] = (v.w - 1) | ((v.h - 1) << 14);
  user_data[7] = 0xfac | (8u << 20) | (10u << 28);  // 3D
  user_data[8] = (v.d - 1) | ((pitch - 1) << 13);
  user_data[12] = 2 | (2 << 3) | (2 << 6);  // clamp; point filters
  user_data[13] = 15u << 20;                // MAX_LOD 15
  PixelResult out;
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  static gpu::gcn::Recompiled program;
  program = gpu::gcn::Recompile({.vs_code = vs,
                                 .ps_code = ps,
                                 .vs_user_data = user_data,
                                 .ps_user_data = user_data,
                                 .ps_input_ena = 0,
                                 .ps_in_cntl = nullptr,
                                 .ps_num_interp = 0,
                                 .tex_3d_mask = 1});
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  EXPECT_TRUE(program.ok);
  if (!program.ok || program.ps_texs.size() != 1)
    return out;
  gpu::render::DrawInfo draw;
  draw.recomp = &program;
  draw.vs_addr = reinterpret_cast<u64>(vs);
  draw.ps_addr = reinterpret_cast<u64>(ps);
  std::memcpy(draw.ps_user_data, user_data, sizeof(user_data));
  draw.prim_type = draw.vertex_count = 1;
  draw.num_texs = 1;
  auto& tex = draw.texs[0];
  tex.base = v.base;
  tex.w = v.w;
  tex.h = v.h;
  tex.depth = v.d;
  tex.pitch = pitch;
  tex.dfmt = 4;
  tex.nfmt = v.nfmt;
  tex.tiling = 8;
  tex.is_3d = true;
  tex.storage = program.ps_texs[0].storage;
  tex.sampler_valid = true;
  std::memcpy(tex.sampler, user_data + 12, sizeof(tex.sampler));
  // The single-texture binding path reads these.
  draw.tex_base = tex.base;
  draw.tex_w = tex.w;
  draw.tex_h = tex.h;
  draw.tex_depth = tex.depth;
  draw.tex_pitch = tex.pitch;
  draw.tex_dfmt = tex.dfmt;
  draw.tex_nfmt = tex.nfmt;
  draw.tex_tiling = tex.tiling;
  draw.tex_is_3d = true;
  draw.tex_sampler_valid = true;
  std::memcpy(draw.tex_sampler, tex.sampler, sizeof(tex.sampler));
  const u64 target = reinterpret_cast<u64>(s.bytes + kTargetOffset);
  draw.rt_base = draw.mrt_base[0] = target;
  draw.rt_w = draw.rt_h = 16;
  draw.mrt_count = draw.mrt_bound_mask = 1;
  draw.mrt_info[0] = 10u << 2;
  gpu::render::BeginFrame(renderer);
  if (!gpu::render::DrawRecomp(renderer, draw)) {
    ADD_FAILURE() << "draw declined";
    return out;
  }
  const u32 slot_index = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, draw.rt_base);
  const auto& frame_slot = gpu::render::g_frame.slots[slot_index];
  if (!gpu::render::Device().Wait(frame_slot.submission) ||
      !frame_slot.presentable)
    return out;
  const auto* pixels = frame_slot.readback->mapped();
  for (u32 i = 0; i < 256; i++) {
    if (!pixels[i * 4 + 3])
      continue;
    out.drawn = true;
    std::memcpy(out.rgba, pixels + i * 4, 4);
  }
  return out;
}

// The volume target the storage draw wrote, read back texel by texel
// (x fastest, then y, then z).
base::Vector<u32> ReadVolumeTarget(const Volume& v) {
  base::Vector<u32> texels;
  auto& renderer = gpu::render::DefaultRenderer();
  const auto it = gpu::render::g_rts.find(v.base);
  if (it == gpu::render::g_rts.end() || !it->second.texture ||
      it->second.depth != v.d || it->second.w != v.w || it->second.h != v.h) {
    ADD_FAILURE() << "no " << v.w << "x" << v.h << "x" << v.d
                  << " volume target";
    return texels;
  }
  gpu::render::RTarget& rt = it->second;
  gpu::rhi::BufferDesc bd;
  bd.size = u64(v.w) * v.h * v.d * 4;
  bd.usage = gpu::rhi::kBufferCopyDst;
  bd.memory = gpu::rhi::MemoryKind::kReadback;
  auto* result = gpu::render::Device().CreateBuffer(bd);
  if (!result) {
    ADD_FAILURE() << "readback buffer";
    return texels;
  }
  gpu::render::BeginFrame(renderer);
  gpu::render::TransitionImage(gpu::render::g_frame.list, rt.texture, rt.layout,
                               gpu::rhi::TextureState::kCopySrc);
  gpu::rhi::BufferTextureCopy copy;
  copy.region.width = v.w;
  copy.region.height = v.h;
  copy.region.depth = v.d;
  gpu::render::g_frame.list->CopyTextureToBuffer(result, rt.texture, &copy, 1);
  gpu::render::g_frame.list->Barrier(gpu::rhi::kAccessCopyWrite,
                                     gpu::rhi::kAccessHostRead);
  const u32 slot = gpu::render::g_frame.slot_idx;
  gpu::render::EndFrame(renderer, 0);
  if (gpu::render::Device().Wait(gpu::render::g_frame.slots[slot].submission)) {
    texels.resize(bd.size / 4);
    std::memcpy(texels.data(), result->mapped(), bd.size);
  } else {
    ADD_FAILURE() << "readback wait";
  }
  gpu::render::Device().Destroy(result);
  return texels;
}

// Shader building blocks.
void Mov(base::Vector<u32>& code, u32 vgpr, u32 value) {
  code.push_back(0x7e0002ff | (vgpr << 17));
  code.push_back(value);
}
void MovV(base::Vector<u32>& code, u32 dst, u32 src) {
  code.push_back(0x7e000200 | (dst << 17) | (0x100 + src));
}
void WaitVm(base::Vector<u32>& code) {
  code.push_back(0xbf8c0f70);  // s_waitcnt vmcnt(0)
}
// MIMG `op`, vaddr v2, vdata v10, T# s[4:11], S# s[12:15], unorm.
void Mimg(base::Vector<u32>& code, u32 op, u32 dmask, bool glc = false) {
  code.push_back(0xf0000000 | (op << 18) | (glc ? 1u << 13 : 0u) | (1u << 12) |
                 (dmask << 8));
  code.push_back(0x00610a02);
}
void Coord(base::Vector<u32>& code, u32 x, u32 y, u32 z) {
  Mov(code, 2, x);
  Mov(code, 3, y);
  Mov(code, 4, z);
}
// v[4:7] = v[first:first+3] / 255 for the RGBA8 export.
void ExportBytes(base::Vector<u32>& code, u32 first) {
  for (u32 c = 0; c < 4; c++) {
    code.push_back(0x7e000c00 | ((4 + c) << 17) | (0x100 + first + c));
    code.push_back(0x100000ff | ((4 + c) << 17) | ((4 + c) << 9));
    code.push_back(0x3b808081);
  }
}

constexpr u32 kStore = 0x08, kStoreMip = 0x09, kLoad = 0x00;
constexpr u32 kAtomicCmpswap = 0x10, kAtomicAdd = 0x11, kAtomicUmax = 0x17,
              kAtomicXor = 0x1a;

float InitialFloat(u32 x, u32 y, u32 z) {
  return static_cast<float>(x + 16 * y + 64 * z) + 0.5f;
}

TEST(GcnExecImg3dPixel, StoresWriteTheirZSliceAndLaterDrawsSeeThem) {
  REQUIRE_DEVICE();
  constexpr u32 kW = 16, kH = 4, kD = 8;
  Slot s = MakeSlot(kW, kH, kD, 7, [](u32 x, u32 y, u32 z) {
    return F(InitialFloat(x, y, z));
  });
  struct Write {
    u32 x, y, z;
    float value;
  };
  const Write writes[] = {{3, 1, 0, 0.5f},
                          {15, 3, 7, -2.25f},
                          {0, 0, 5, 1e30f},
                          {7, 2, 7, 51.f / 255.f},
                          {5, 0, 3, 3.f}};  // the image_store_mip, LOD 0
  base::Vector<u32> code;
  for (const Write& w : writes) {
    Coord(code, w.x, w.y, w.z);
    Mov(code, 10, F(w.value));
    if (&w == &writes[4]) {
      Mov(code, 5, 0);
      Mimg(code, kStoreMip, 0x1);
    } else {
      Mimg(code, kStore, 0x1);
    }
  }
  Mov(code, 4, F(1.f));
  Mov(code, 5, F(1.f));
  Mov(code, 6, F(1.f));
  Mov(code, 7, F(1.f));
  ASSERT_TRUE(DrawPixel(s, code).drawn);

  base::Vector<u32> want(kW * kH * kD);
  for (u32 z = 0; z < kD; z++)
    for (u32 y = 0; y < kH; y++)
      for (u32 x = 0; x < kW; x++)
        want[(z * kH + y) * kW + x] = F(InitialFloat(x, y, z));
  for (const Write& w : writes)
    want[(w.z * kH + w.y) * kW + w.x] = F(w.value);
  const base::Vector<u32> got = ReadVolumeTarget(s.volume);
  ASSERT_EQ(got.size(), want.size());
  for (u32 i = 0; i < want.size(); i++)
    EXPECT_EQ(got[i], want[i]) << "texel x=" << i % kW << " y=" << i / kW % kH
                               << " z=" << i / (kW * kH);

  // A later draw loading the volume sees the stored texel, not the guest's.
  base::Vector<u32> load;
  Coord(load, 7, 2, 7);
  Mimg(load, kLoad, 0x1);
  WaitVm(load);
  MovV(load, 4, 10);
  MovV(load, 5, 10);
  MovV(load, 6, 10);
  MovV(load, 7, 10);
  const PixelResult seen = DrawPixel(s, load);
  ASSERT_TRUE(seen.drawn);
  for (u32 c = 0; c < 4; c++)
    EXPECT_EQ(seen.rgba[c], 51) << "channel " << c;
}

u32 InitialUint(u32 x, u32 y, u32 z) {
  return x + 3 * y + 7 * z + 1;
}

TEST(GcnExecImg3dPixel, AtomicsActOnTheGuestTexelsOfTheirZSlice) {
  REQUIRE_DEVICE();
  constexpr u32 kW = 8, kH = 4, kD = 4;
  Slot s = MakeSlot(kW, kH, kD, 4, InitialUint);
  struct Atomic {
    u32 op, x, y, z, data, cmp;
    bool glc;
  };
  // Returned (GLC) old values land in v[20:23] and are exported as bytes.
  const Atomic atomics[] = {
      {kAtomicAdd, 1, 2, 3, 5, 0, true},
      {kAtomicAdd, 1, 2, 3, 7, 0, true},
      {kAtomicCmpswap, 2, 3, 2, 77, InitialUint(2, 3, 2), true},
      {kAtomicUmax, 7, 3, 3, 200, 0, true},
      {kAtomicXor, 0, 0, 0, 0x5a, 0, false},
      {kAtomicCmpswap, 3, 1, 0, 99, 0, false},  // compare fails
  };
  base::Vector<u32> code;
  u32 returned = 20;
  for (const Atomic& a : atomics) {
    Coord(code, a.x, a.y, a.z);
    Mov(code, 10, a.data);
    if (a.op == kAtomicCmpswap)
      Mov(code, 11, a.cmp);
    Mimg(code, a.op, a.op == kAtomicCmpswap ? 0x3 : 0x1, a.glc);
    if (a.glc) {
      WaitVm(code);
      MovV(code, returned++, 10);
    }
  }
  ExportBytes(code, 20);
  const PixelResult old = DrawPixel(s, code);

  // The CPU reference, in program order.
  base::Vector<u32> want(kW * kH * kD);
  for (u32 z = 0; z < kD; z++)
    for (u32 y = 0; y < kH; y++)
      for (u32 x = 0; x < kW; x++)
        want[(z * kH + y) * kW + x] = InitialUint(x, y, z);
  base::Vector<u32> want_old;
  for (const Atomic& a : atomics) {
    u32& texel = want[(a.z * kH + a.y) * kW + a.x];
    if (a.glc)
      want_old.push_back(texel);
    switch (a.op) {
      case kAtomicAdd:
        texel += a.data;
        break;
      case kAtomicCmpswap:
        if (texel == a.cmp)
          texel = a.data;
        break;
      case kAtomicUmax:
        texel = texel > a.data ? texel : a.data;
        break;
      case kAtomicXor:
        texel ^= a.data;
        break;
    }
  }
  ASSERT_TRUE(old.drawn);
  ASSERT_EQ(want_old.size(), 4u);
  for (u32 c = 0; c < 4; c++)
    EXPECT_EQ(old.rgba[c], want_old[c]) << "old value " << c;
  const base::Vector<u32> got = ReadVolumeTarget(s.volume);
  ASSERT_EQ(got.size(), want.size());
  for (u32 i = 0; i < want.size(); i++)
    EXPECT_EQ(got[i], want[i]) << "texel x=" << i % kW << " y=" << i / kW % kH
                               << " z=" << i / (kW * kH);
}

}  // namespace
