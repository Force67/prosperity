#include <gtest/gtest.h>
#include <cstring>

#include "base/option.h"
#ifdef OS_LINUX
#include <sys/mman.h>
#endif
#include "base/algorithm.h"
#include "base/containers/array.h"
#include "base/containers/pair.h"
#include "base/containers/vector.h"
#include "base/math/value_bounds.h"
#include "gpu/gcn/gcn_detile.h"
#include "gpu/guest_memory.h"
#include "gpu/ps5/compute_dispatch.h"
#include "gpu/ps5/guest_address.h"
#include "gpu/ps5/guest_memory_ranges.h"
#include "gpu/ps5/rdna/rdna_compute.h"
#include "gpu/ps5/rdna/rdna_decode.h"
#include "gpu/ps5/shader_cache.h"
#include "gpu/render/compute/compute.h"
#include "gpu/render/device.h"
#include "host_memory/host_memory.h"
#include "options/options.h"

namespace {
bool FlushCsWritesLanded(gpu::render::Renderer& renderer) {
  return gpu::render::FlushCsWrites(renderer) &&
         gpu::render::SettleGuestWrites(0, ~0ull >> 1, "test");
}

class RdnaGlobal : public testing::Test {
 protected:
  void SetUp() override {
    static const bool options_ready = (options::Init(), true);
    (void)options_ready;
    if (!gpu::render::Init(gpu::render::DefaultRenderer()))
      GTEST_SKIP() << "Vulkan is required";
  }
  using Page = base::Array<u32, 16384>;
  Page& PageForDispatch() {
    alignas(65536) static base::Array<Page, 64> pages{};
    static u32 next = 0;
    gpu::ps5::NoteGpuPool(reinterpret_cast<u64>(pages.data()), sizeof(pages));
    auto& page = pages.at(next++);
    page.fill(0xa5a5a5a5);
    const u64 at = reinterpret_cast<u64>(page.data());
    gpu::render::CsNoteGuestWrites(at, at + sizeof(page));
    return page;
  }
  base::Vector<u32> program_;
  base::Array<u32, 3> group_start_{}, group_end_{1, 1, 1};
  base::Array<u32, 16> user_data_{};
  u32 tgid_enable_ = 0, initiator_ = 1, lds_size_ = 0, user_sgprs_ = 4;
  void Mov(u32 vgpr, u32 value) {
    program_.push_back(0x7e0002ff | vgpr << 17);
    program_.push_back(value);
  }
  void Global(u32 op, u32 addr, u32 data, u32 scalar, i32 offset = 0) {
    program_.push_back(0xdc008000 | op << 18 | (u32(offset) & 0xfff));
    program_.push_back(addr | scalar << 16 | data << (op >= 0x18 ? 8 : 24));
  }
  void Run(u64 src, u64 dst, u32 threads = 1) {
    for (u64 at : {src, dst})
      if (at)
        gpu::render::CsNoteGuestWrites(at, at + sizeof(Page));
    alignas(256) static base::Array<u32, 16384> code{};
    code.fill(0);
    base::Copy(program_.begin(), program_.end(), code.begin());
    code[program_.size()] = 0xbf810000;
    gpu::rdna::NextProgramGeneration();
    user_data_[0] = src;
    user_data_[1] = src >> 32;
    user_data_[2] = dst;
    user_data_[3] = dst >> 32;
    const auto cs =
        gpu::rdna::RecompileCompute({.cs_code = code.data(),
                                     .num_thread_x = threads,
                                     .num_thread_y = 1,
                                     .num_thread_z = 1,
                                     .user_sgpr = user_sgprs_,
                                     .tgid_enable = tgid_enable_,
                                     .lds_dwords = lds_size_,
                                     .trap_present = false,
                                     .wave32 = (initiator_ & (1u << 15)) != 0,
                                     .native_mask = 0,
                                     .uint_mask = 0,
                                     .plan_only = false,
                                     .formats = {},
                                     .user_data = user_data_.data()});
    ASSERT_TRUE(cs.ok);
    gpu::ps5::Regs regs;
    const u64 address = reinterpret_cast<u64>(code.data());
    regs[gpu::ps5::mmCOMPUTE_PGM_LO] = address >> 8;
    regs[gpu::ps5::mmCOMPUTE_PGM_HI] = address >> 40;
    regs[gpu::ps5::mmCOMPUTE_NUM_THREAD_X] = threads;
    regs[gpu::ps5::mmCOMPUTE_NUM_THREAD_Y] = 1;
    regs[gpu::ps5::mmCOMPUTE_NUM_THREAD_Z] = 1;
    regs[gpu::ps5::mmCOMPUTE_PGM_RSRC1] = 0x3f;
    regs[gpu::ps5::mmCOMPUTE_PGM_RSRC2] =
        (user_sgprs_ << 1) | (tgid_enable_ << 7) | (lds_size_ << 15);
    for (u32 axis = 0; axis < 3; ++axis)
      regs[gpu::ps5::mmCOMPUTE_START_X + axis] = group_start_[axis];
    for (u32 i = 0; i < user_data_.size(); ++i)
      regs[gpu::ps5::mmCOMPUTE_USER_DATA_0 + i] = user_data_[i];
    const u32 launch[] = {group_end_[0], group_end_[1], group_end_[2],
                          initiator_};
    gpu::ps5::DispatchCompute(gpu::render::DefaultRenderer(), regs, launch, 4);
    ASSERT_TRUE(FlushCsWritesLanded(gpu::render::DefaultRenderer()));
  }
};

TEST_F(RdnaGlobal, TiledImageLoadWithGlobalStore) {
  auto& dest = PageForDispatch();
  auto& src = PageForDispatch();
  gpu::gcn::TextureLayout32 layout;
  ASSERT_TRUE(gpu::gcn::BuildTextureLayout32(layout, 64, 64, 64, 1, 1, 0x11b,
                                             false, 4));
  ASSERT_LE(layout.size, sizeof(src));
  Page linear{};
  constexpr u32 pixel = 7 * 64 + 13;
  linear[pixel] = 0x3f123456;
  ASSERT_TRUE(
      gpu::gcn::RetileTextureMip32(linear.data(), src.data(), layout, 0, 0));
  ASSERT_NE(src[pixel], linear[pixel]);

  const u64 address = reinterpret_cast<u64>(src.data());
  user_sgprs_ = 12;
  user_data_[4] = address >> 8;
  user_data_[5] = ((address >> 40) & 255) | (22 << 20) | (3u << 30);
  user_data_[6] = (63 << 14) | 15;
  user_data_[7] = 0x91b00204;
  Mov(0, 13);
  Mov(1, 7);
  program_.insert(program_.end(), {0xf0000108, 0x00010300});  // image_load
  // The same tiled data through a second binding with an explicit mip.
  Mov(2, 0);
  program_.insert(program_.end(), {0xbe840304, 0xf0040108, 0x00010400});
  Mov(0, 0);
  Global(0x1d, 0, 3, 2);
  Run(address, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], linear[pixel]);
  EXPECT_EQ(dest[1], linear[pixel]);
}

TEST_F(RdnaGlobal, InactiveLaneCannotOverwriteSharedMemory) {
  auto& dest = PageForDispatch();
  lds_size_ = 1;
  Mov(0, 0);
  Mov(2, 17);
  program_.insert(program_.end(), {0xd8340000, 0x00000200});
  Mov(2, 0x3f800000);
  program_.push_back(0xbefe0480);
  program_.insert(program_.end(), {0xd8340000, 0x00000200});
  program_.push_back(0xbefe04c1);
  program_.insert(program_.end(), {0xd8d80000, 0x02000000});
  Global(0x1c, 0, 2, 2);
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 17u);
}

TEST_F(RdnaGlobal, ScalarLoadFromFirstLaneAddressUsesGuestMap) {
  auto& src = PageForDispatch();
  auto& dest = PageForDispatch();
  src[0] = 0x12345678;
  program_ = {
      0x7e020200, 0x7e040201,  // v_mov_b32 v1, s0; v_mov_b32 v2, s1
      0x7e080501, 0x7e0a0502,  // v_readfirstlane_b32 s4, v1 and s5, v2
      0xf4000182, 0xfa000000,  // s_load_dword s6, s[4:5], 0
      0x7e060206,
  };
  Global(0x1c, 0, 3, 2);
  Run(reinterpret_cast<u64>(src.data()), reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], src[0]);
}

TEST_F(RdnaGlobal, GuestStoreAfterCachedReadsMarksWindowDirty) {
  auto& page = PageForDispatch();
  page[0] = 0x12345678;
  page[1] = 0x87654321;
  Global(0x0c, 0, 3, 0);
  Global(0x0c, 0, 4, 0, 4);
  Global(0x1c, 0, 4, 0, 8);
  Global(0x1c, 0, 3, 0, 12);
  Run(reinterpret_cast<u64>(page.data()), 0);
  EXPECT_EQ(page[2], page[1]);
  EXPECT_EQ(page[3], page[0]);
}

TEST_F(RdnaGlobal, RepeatedStoresFollowWindowChanges) {
  auto& a = PageForDispatch();
  auto& b = PageForDispatch();
  b.fill(0x23456789);
  program_ = {
      0x34000082,  // v_lshlrev_b32 v0, 2, v0
      0xbe8403c0,  // s_mov_b32 s4, 64
      0x7e060204,  // v_mov_b32 v3, s4
  };
  Global(0x1c, 0, 3, 0);
  program_.push_back(0x80848104);  // s_sub_u32 s4, s4, 1
  program_.push_back(0xbf078004);  // s_cmp_lg_u32 s4, 0
  program_.push_back(0xbf85fffa);  // s_cbranch_scc1 -6
  Global(0x0c, 0, 4, 2);
  Global(0x1c, 0, 3, 2);
  Global(0x1c, 0, 4, 0, 256);
  Run(reinterpret_cast<u64>(a.data()), reinterpret_cast<u64>(b.data()), 64);
  for (u32 lane = 0; lane < 64; ++lane) {
    EXPECT_EQ(a[lane], 1u);
    EXPECT_EQ(a[lane + 64], 0x23456789u);
    EXPECT_EQ(b[lane], 1u);
  }
}

TEST_F(RdnaGlobal, FlatStoreUsesVectorAddressAfterScalarClobber) {
  auto& dest = PageForDispatch();
  program_ = {
      0x7e080202, 0x7e0a0203,  // v_mov_b32 v4, s2 and v5, s3
      0xbe800480,              // s_mov_b64 s[0:1], 0
      0x7e0602ff, 0x12345678,
      0xdc700000, 0x007d0304,  // flat_store_dword v[4:5], v3
  };
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 0x12345678u);
}

TEST_F(RdnaGlobal, GlobalStoreThroughFirstLaneAddressUsesGuestMap) {
  auto& dest = PageForDispatch();
  program_ = {
      0x7e020202, 0x7e040203,  // v_mov_b32 v1, s2 and v2, s3
      0x7e080501, 0x7e0a0502,  // v_readfirstlane_b32 s4, v1 and s5, v2
      0x7e0602ff, 0x12345678,
  };
  Global(0x1c, 0, 3, 4);
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 0x12345678u);
}

TEST_F(RdnaGlobal, GuestMapAfterMoreThan160BufferBindings) {
  auto& src = PageForDispatch();
  auto& dest = PageForDispatch();
  src[0] = 0x11223344;
  for (u32 i = 0; i < 170; ++i)
    program_.insert(program_.end(), {0xbe880400, 0xf4000104, 0xfa000000});
  program_.push_back(0x7e060204);
  Global(0x1c, 0, 3, 2);
  Run(reinterpret_cast<u64>(src.data()), reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], src[0]);
}

TEST_F(RdnaGlobal, IndirectCallsFromUserDataAreInlined) {
  auto& dest = PageForDispatch();
  // Adds 5 to v4, returning through a copy of the return address.
  alignas(256) static const u32 add5[] = {0xbe9e040e, 0x4a080885, 0xbe80201e};
  // Saves its return address, calls add5, adds 1.
  alignas(256) static const u32 add6[] = {0xbea8040e, 0xbe8e0304, 0xbe8f0305,
                                          0xbe8e210e, 0x4a080881, 0xbe802028};
  const u64 add5_at = reinterpret_cast<u64>(add5);
  const u64 add6_at = reinterpret_cast<u64>(add6);
  user_sgprs_ = 8;
  user_data_[4] = add5_at;
  user_data_[5] = add5_at >> 32;
  user_data_[6] = add6_at;
  user_data_[7] = add6_at >> 32;
  Mov(4, 0);
  // Three trips through a loop around one call site, then a nested call.
  program_.insert(program_.end(),
                  {0xbe940383, 0xbe8e0304, 0xbe8f0305, 0xbe8e210e, 0x80948114,
                   0xbf078014, 0xbf85fffa, 0xbe8e0306, 0xbe8f0307, 0xbe8e210e});
  Mov(0, 0);
  Global(0x1c, 0, 4, 2);
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 21u);
}

TEST_F(RdnaGlobal, MadAndMacScaleOutputBeforeClamping) {
  auto& dest = PageForDispatch();
  for (u32 op : {0x141u, 0x11fu}) {
    for (u32 omod = 0; omod < 4; ++omod) {
      const u32 result = 4 + (op == 0x141 ? 0 : 4) + omod;
      Mov(result, 0x3f000000);
      Mov(1, 0x40000000);
      Mov(2, 0x3f000000);
      Mov(3, 0x3f000000);
      program_.push_back(0xd4008000 | (op << 16) | result);
      program_.push_back(257 | (258 << 9) | (259 << 18) | (omod << 27));
    }
  }
  Mov(0, 0);
  for (u32 i = 0; i < 8; ++i)
    Global(0x1c, 0, i + 4, 2, i * 4);
  Run(0, reinterpret_cast<u64>(dest.data()));
  for (u32 i = 0; i < 8; ++i)
    EXPECT_EQ(dest[i], i % 4 == 3 ? 0x3f400000u : 0x3f800000u) << i;
}

TEST_F(RdnaGlobal, MovrelsAndMovreldSeeRegistersWrittenDirectly) {
  auto& dest = PageForDispatch();
  user_sgprs_ = 5;
  user_data_[4] = 2;
  for (u32 r = 10; r < 13; ++r)
    Mov(r, 100 + r);
  for (u32 r = 20; r < 23; ++r)
    Mov(r, 7);
  program_.push_back(0xbefc0304);  // s_mov_b32 m0, s4
  program_.push_back(0x7e08870a);  // v_movrels_b32 v4, v[10 + m0]
  program_.push_back(0x7e28850b);  // v_movreld_b32 v[20 + m0], v11
  Mov(0, 0);
  Global(0x1c, 0, 4, 2);
  Global(0x1c, 0, 20, 2, 4);
  Global(0x1c, 0, 22, 2, 8);
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 112u);
  EXPECT_EQ(dest[1], 7u);
  EXPECT_EQ(dest[2], 111u);
}

// Enough unknown-M0 sites that they index the VGPR array instead of selects.
TEST_F(RdnaGlobal, ManyMovrelsIndexTheVgprArray) {
  auto& dest = PageForDispatch();
  user_sgprs_ = 5;
  user_data_[4] = 2;
  for (u32 r = 0; r < 4; ++r)
    Mov(r + 10, 100 + r);
  Mov(22, 7);
  program_.push_back(0xbefc0304);  // s_mov_b32 m0, s4
  for (u32 i = 0; i < 80; ++i)
    program_.push_back(0x7e08870a);  // v_movrels_b32 v4, v[10 + m0]
  program_.push_back(0x7e28850b);    // v_movreld_b32 v[20 + m0], v11
  Mov(0, 0);
  Global(0x1c, 0, 4, 2);
  Global(0x1c, 0, 22, 2, 4);
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 102u);
  EXPECT_EQ(dest[1], 101u);
}

TEST_F(RdnaGlobal, SharedAndPrivateAperturesAreOutsideGlobalMemory) {
  auto& dest = PageForDispatch();
  Mov(0, 0);
  for (u32 i = 0; i < 4; ++i) {
    program_.push_back(0xbe840400 | (235 + i));
    program_.insert(program_.end(), {0x7e020204, 0x7e040205});
    Global(0x1d, 0, 1, 2, i * 8);
  }
  Run(0, reinterpret_cast<u64>(dest.data()));
  for (u32 i = 0; i < 4; ++i) {
    EXPECT_EQ(dest[2 * i], (i & 1) ? ~0u : 0);
    EXPECT_EQ(dest[2 * i + 1], i < 2 ? 0x10000u : 0x20000u);
  }
}

TEST_F(RdnaGlobal, RuntimeD16LoadsAndStoresPreserveOtherHalf) {
  auto& page = PageForDispatch();
  const u64 address = reinterpret_cast<u64>(page.data());
  page[16] = 0x12345678;
  page[17] = 0xaaaa9abc;
  user_sgprs_ = 12;
  for (u32 s : {4u, 8u}) {
    const u64 base = address + (s == 4 ? 64 : 128);
    user_data_[s] = base;
    user_data_[s + 1] = (base >> 32) | (2u << 16);
    user_data_[s + 2] = 3;
    user_data_[s + 3] = 11 << 12 | 0x204;
  }
  Mov(0, 0);
  Mov(1, 1);
  Mov(2, 2);
  Mov(4, 3);
  program_.insert(program_.end(),
                  {
                      0xe0982000,
                      0x80010302,  // buffer_load_format_d16_hi_x v3, v2
                      0xe2002000,
                      0x80010301,  // buffer_load_format_d16_x v3, v1
                      0xe2102000,
                      0x80020300,  // buffer_store_format_d16_x v3, v0
                      0xe09c2000,
                      0x80020302,  // buffer_store_format_d16_hi_x v3, v2
                      0xe2102000,
                      0x80020304,  // out of bounds
                  });
  Global(0x1c, 0, 3, 2);
  Run(address, address);
  EXPECT_EQ(page[0], 0x9abc1234);
  EXPECT_EQ(page[32], 0xa5a51234);
  EXPECT_EQ(page[33], 0xa5a59abc);
}

TEST_F(RdnaGlobal, EmptyInputBufferDoesNotDiscardOtherWrites) {
  auto& source = PageForDispatch();
  auto& dest = PageForDispatch();
  program_ = {
      0xbe840400, 0xbe860380, 0xbe8703ff, 0x14004,  // zero records
      0xbe880402, 0xbe8a0384, 0xbe8b03ff, 0x14004,
      0xe0302000, 0x80010400,  // buffer_load_dword v4, v0, s[4:7]
      0xe0702000, 0x80020400};
  Run(reinterpret_cast<u64>(source.data()), reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 0u);
  EXPECT_EQ(source[0], 0xa5a5a5a5u);
}

TEST_F(RdnaGlobal, NullBufferWithStrideDoesNotDiscardOtherWrites) {
  auto& dest = PageForDispatch();
  program_ = {0xbe840380, 0xbe8503ff, 0x4000000,  0xbe8603a7, 0xbe8703ff,
              0x16204,    0xbe880402, 0xbe8a0384, 0xbe8b03ff, 0x14004,
              0xe0302000, 0x80010400,  // buffer_load_dword v4, v0, s[4:7]
              0xe0702000, 0x80020400};
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 0u);
}

TEST_F(RdnaGlobal, UnmappedInputDoesNotDiscardOtherWrites) {
  auto& table = PageForDispatch();
  auto& dest = PageForDispatch();
  table[0] = 0xffffd400;
  table[1] = 0x3f;
  table[2] = 0x2f00;
  table[3] = 0x14004;
  program_ = {
      0xf4080100, 0xfa000000,  // s_load_dwordx4 s[4:7], s[0:1], 0
      0xbe880402, 0xbe8a0384, 0xbe8b03ff, 0x14004,
      0xe0302000, 0x80010400,  // buffer_load_dword v4, v0, s[4:7]
      0xe0702000, 0x80020400};
  Run(reinterpret_cast<u64>(table.data()), reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 0u);
}

TEST_F(RdnaGlobal, LargeBufferDescriptorWritesMappedPrefix) {
  auto& table = PageForDispatch();
  auto& dest = PageForDispatch();
  const u64 address = reinterpret_cast<u64>(dest.data());
  table[0] = address;
  table[1] = (address >> 32) | 0x80000;
  table[2] = 0x80003b38;
  table[3] = 0x16204;
  Mov(4, 0x12345678);
  program_.insert(program_.end(),
                  {0xf4080200, 0xfa000000,  // s_load_dwordx4 s[8:11], s[0:1], 0
                   0xe0702000, 0x80020400});
  Run(reinterpret_cast<u64>(table.data()), 0);
  EXPECT_EQ(dest[0], 0x12345678u);
  EXPECT_EQ(dest[1], 0xa5a5a5a5u);
}

TEST_F(RdnaGlobal, TypedComputeLoadDecodesRdnaFormat) {
  auto& source = PageForDispatch();
  auto& dest = PageForDispatch();
  source[0] = 0x3e800000;
  source[1] = 0xbf400000;
  source[2] = 0x3f000000;
  source[3] = 0x3f800000;
  program_ = {0xbe840300, 0xbe850301, 0xbe8603a0,
              0xbe870380, 0x34020083, 0xe8001000 | (64u << 19) | (1u << 16),
              0x80010401};
  Global(0x1d, 1, 4, 2);
  for (u32 format : {64u, 77u}) {
    program_[5] = 0xe8001000 | (format << 19) | (1u << 16);
    Run(reinterpret_cast<u64>(source.data()),
        reinterpret_cast<u64>(dest.data()), 2);
    for (u32 i = 0; i < 4; ++i)
      EXPECT_EQ(dest[i], source[i]) << format << ':' << i;
  }
}

TEST_F(RdnaGlobal, GdsCounterUsesM0BaseAndReturnsPreOperationValue) {
  auto& renderer = gpu::render::DefaultRenderer();
  auto& dest = PageForDispatch();
  const u32 initial = 17;
  ASSERT_TRUE(gpu::render::WriteGds(renderer, 0xc70, &initial, 4));
  ASSERT_TRUE(gpu::render::FillGds(renderer, 0x10, 4, 99));
  program_ = {0xbefc03ff, 0x0c600020, 0xd8fa0010,
              0x02000000, 0xd8f60010, 0x03000000};
  Mov(0, 0);
  Global(0x1c, 0, 2, 2);
  Global(0x1c, 0, 3, 2, 4);
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 17u);
  EXPECT_EQ(dest[1], 18u);
  u32 value = 0;
  ASSERT_TRUE(gpu::render::ReadGds(renderer, 0xc70, &value, 4));
  EXPECT_EQ(value, initial);
  ASSERT_TRUE(gpu::render::ReadGds(renderer, 0x10, &value, 4));
  EXPECT_EQ(value, 99u);
  EXPECT_FALSE(gpu::render::FillGds(renderer, 65535, 4, 0));
}

TEST_F(RdnaGlobal, MaskBitCountsUseGuestWaveLaneAcrossHostSubgroups) {
  auto& dest = PageForDispatch();
  program_ = {0xd7650003, 0x000100c1, 0xd7660003, 0x000206c1, 0x34000082};
  Global(0x1c, 0, 3, 2);
  for (u32 width : {64u, 32u, 64u}) {
    initiator_ = 1 | (width == 32 ? 1u << 15 : 0);
    Run(0, reinterpret_cast<u64>(dest.data()), 128);
    for (u32 lane = 0; lane < 128; ++lane)
      EXPECT_EQ(dest[lane], lane % width)
          << "width=" << width << " lane=" << lane;
  }
}

TEST_F(RdnaGlobal, GdsCountersBroadcastAcrossBothHalvesOfEachWave) {
  auto& renderer = gpu::render::DefaultRenderer();
  auto& dest = PageForDispatch();
  const u64 mask = (8ull << 32) | 5u;
  program_ = {0xbefc03ff, 0x0c600020, 0x34000082};
  Mov(2, 99);
  Mov(3, 99);
  program_.insert(program_.end(), {0xbefe0400, 0xd8fa0010, 0x02000000,
                                   0xd8f60010, 0x03000000, 0xbefe04c1});
  Global(0x1c, 0, 2, 2);
  Global(0x1c, 0, 3, 2, 512);
  for (const auto [width, threads] :
       {base::Pair{64u, 128u}, base::Pair{64u, 70u}, base::Pair{32u, 80u}}) {
    SCOPED_TRACE(testing::Message()
                 << "width=" << width << " threads=" << threads);
    ASSERT_TRUE(gpu::render::FillGds(renderer, 0xc70, 4, 17));
    initiator_ = 1 | (width == 32 ? 1u << 15 : 0);
    Run(mask, reinterpret_cast<u64>(dest.data()), threads);
    base::Vector<base::Pair<u32, u32>> allocations, consumptions;
    u32 total = 0;
    for (u32 base = 0; base < threads; base += width) {
      u32 count = 0;
      for (u32 lane = base; lane < base::Min(base + width, threads); ++lane) {
        const bool active = (mask >> (lane - base)) & 1;
        count += active;
        EXPECT_EQ(dest[lane], active ? dest[base] : 99u) << lane;
        EXPECT_EQ(dest[128 + lane], active ? dest[128 + base] : 99u) << lane;
      }
      allocations.emplace_back(dest[base], count);
      consumptions.emplace_back(dest[128 + base], count);
      total += count;
    }
    base::Sort(allocations.begin(), allocations.end());
    base::Sort(consumptions.begin(), consumptions.end(),
               [](const auto& a, const auto& b) { return b < a; });
    u32 next = 17;
    for (const auto [base, count] : allocations) {
      EXPECT_EQ(base, next);
      next += count;
    }
    next = 17 + total;
    for (const auto [base, count] : consumptions) {
      EXPECT_EQ(base, next);
      next -= count;
    }
    u32 value = 0;
    ASSERT_TRUE(gpu::render::ReadGds(renderer, 0xc70, &value, 4));
    EXPECT_EQ(value, 17u);
  }
}

TEST_F(RdnaGlobal, LiteralExecMasksSelectBothHalvesOfWave64) {
  auto& dest = PageForDispatch();
  const u64 mask = (8ull << 32) | 5u;
  for (bool save : {false, true}) {
    dest.fill(0xa5a5a5a5);
    program_.clear();
    program_.push_back(0x34000082);
    Mov(2, 17);
    program_.push_back(save ? 0xbe862400 : 0xbefe0400);
    Global(0x1c, 0, 2, 2);
    Run(mask, reinterpret_cast<u64>(dest.data()), 64);
    for (u32 lane = 0; lane < 64; ++lane)
      EXPECT_EQ(dest[lane], ((mask >> lane) & 1) ? 17u : 0xa5a5a5a5)
          << "save=" << save << " lane=" << lane;
  }
}

TEST_F(RdnaGlobal, CompareMaskControlsUpperWaveLanesAndConditionalMoves) {
  Mov(2, 1);
  Mov(3, 17);
  program_.push_back(0x7d8400a3);
  program_.push_back(0x02040702);
  program_.push_back(0x34000082);
  Global(0x1c, 0, 2, 2);
  program_.push_back(0xbefe046a);
  Global(0x1c, 0, 3, 2, 512);
  for (u32 threads : {64u, 128u}) {
    auto& dest = PageForDispatch();
    Run(0, reinterpret_cast<u64>(dest.data()), threads);
    for (u32 lane = 0; lane < threads; ++lane) {
      EXPECT_EQ(dest[lane], lane == 35 ? 17u : 1u) << lane;
      EXPECT_EQ(dest[128 + lane], lane == 35 ? 17u : 0xa5a5a5a5) << lane;
    }
  }
}

TEST_F(RdnaGlobal, CompareToExecKeepsEveryPassingLaneOfBothWaves) {
  // v1 = wave lane, v4 = thread * 4, v2 = 7, s20 = 40; lanes below 40 store.
  program_ = {0xd7650001, 0x000100c1, 0xd7660001, 0x000202c1, 0x34080082};
  Mov(2, 7);
  program_.push_back(0xb0140028);
  for (bool sdwa : {false, true}) {
    program_.resize(8);
    if (sdwa)
      // v_cmp_gt_u32_sdwa s12, s20, v1; s_and_saveexec_b64 s[12:13], s[12:13]
      program_.insert(program_.end(),
                      {0x7d8802f9, 0x06868c14, 0xbe8c240c});
    else
      program_.push_back(0x7da80214);
    Global(0x1c, 4, 2, 2);
    auto& dest = PageForDispatch();
    Run(0, reinterpret_cast<u64>(dest.data()), 128);
    for (u32 lane = 0; lane < 128; ++lane)
      EXPECT_EQ(dest[lane], lane % 64 < 40 ? 7u : 0xa5a5a5a5)
          << "sdwa=" << sdwa << " lane=" << lane;
  }
}

// Two waves, so each wave64 runs as two halves of one host subgroup.
TEST_F(RdnaGlobal, ReadLaneReachesTheUpperHalfOfEachWave) {
  auto& dest = PageForDispatch();
  program_ = {0xd7600004, 0x00015100, 0x7e060204, 0x34000082};
  Global(0x1c, 0, 3, 2);
  Run(0, reinterpret_cast<u64>(dest.data()), 128);
  for (u32 lane = 0; lane < 128; ++lane)
    EXPECT_EQ(dest[lane], lane / 64 * 64 + 40) << lane;
}

TEST_F(RdnaGlobal, ReadFirstLaneFindsTheFirstUpperLane) {
  const u64 mask = (1ull << 40) | (1ull << 50);
  for (bool branch : {false, true}) {
    auto& dest = PageForDispatch();
    program_ = {0xbefe0400};  // s_mov_b64 exec, s[0:1]
    if (branch)
      program_.push_back(0xbf880001);  // s_cbranch_execz past readfirstlane
    program_.insert(program_.end(),
                    {0x7e080500, 0xbefe04c1, 0x7e060204, 0x34000082});
    Global(0x1c, 0, 3, 2);
    Run(mask, reinterpret_cast<u64>(dest.data()), 128);
    for (u32 lane = 0; lane < 128; ++lane)
      EXPECT_EQ(dest[lane], lane / 64 * 64 + 40) << branch << " " << lane;
  }
}

TEST_F(RdnaGlobal, ReadFirstLaneUsesTheActiveMaskOfEachWave32) {
  auto& dest = PageForDispatch();
  initiator_ |= 1u << 15;
  program_ = {0xbefe0400, 0x7e080500, 0xbefe04c1, 0x7e060204, 0x34000082};
  Global(0x1c, 0, 3, 2);
  Run((1u << 7) | (1u << 15), reinterpret_cast<u64>(dest.data()), 64);
  for (u32 lane = 0; lane < 64; ++lane)
    EXPECT_EQ(dest[lane], lane / 32 * 32 + 7) << lane;
}

TEST_F(RdnaGlobal, RowShiftStaysInsideEachRowOfBothHalves) {
  auto& dest = PageForDispatch();
  Mov(3, 999);
  program_.insert(program_.end(), {0x7e0602fa, 0xff011100, 0x34000082});
  Global(0x1c, 0, 3, 2);
  Run(0, reinterpret_cast<u64>(dest.data()), 128);
  for (u32 lane = 0; lane < 128; ++lane)
    EXPECT_EQ(dest[lane], lane % 16 ? lane - 1 : 999u) << lane;
}

TEST_F(RdnaGlobal, SharedMemoryIsOrderedAcrossLanesOfAWave) {
  auto& dest = PageForDispatch();
  lds_size_ = 1;
  program_ = {0x34020082, 0xd8340000, 0x00000001, 0x3a0400a1,
              0x34040482, 0xd8d80000, 0x03000002, 0x34000082};
  Global(0x1c, 0, 3, 2);
  Run(0, reinterpret_cast<u64>(dest.data()), 128);
  for (u32 lane = 0; lane < 128; ++lane)
    EXPECT_EQ(dest[lane], lane ^ 33) << lane;
}

TEST_F(RdnaGlobal, DispatchStartsUseExclusiveEndsAndPreserveWorkgroupIds) {
  auto& dest = PageForDispatch();
  program_.push_back(0x7e000204);
  program_.push_back(0x34000082);
  program_.push_back(0x7e040204);
  Global(0x1c, 0, 2, 2);
  for (u32 axis = 0; axis < 3; ++axis) {
    tgid_enable_ = 1u << axis;
    group_start_ = {0, 0, 0};
    group_end_ = {1, 1, 1};
    group_start_[axis] = 3;
    group_end_[axis] = 6;
    initiator_ = 1;
    dest.fill(0xa5a5a5a5);
    Run(0, reinterpret_cast<u64>(dest.data()));
    for (u32 i = 0; i < 8; ++i)
      ASSERT_EQ(dest[i], i >= 3 && i < 6 ? i : 0xa5a5a5a5) << axis << ':' << i;

    initiator_ = 5;
    Run(0, reinterpret_cast<u64>(dest.data()));
    for (u32 i = 0; i < 8; ++i)
      ASSERT_EQ(dest[i], i < 6 ? i : 0xa5a5a5a5) << axis << ':' << i;

    initiator_ = 1;
    dest.fill(0xa5a5a5a5);
    for (u32 end : {2u, 3u}) {
      group_end_[axis] = end;
      Run(0, reinterpret_cast<u64>(dest.data()));
      for (u32 i = 0; i < 8; ++i)
        ASSERT_EQ(dest[i], 0xa5a5a5a5) << axis << ':' << i;
    }
  }
}

TEST_F(RdnaGlobal, SignedOffsetsAndOverlappingVectorDestinations) {
  auto& source = PageForDispatch();
  auto& dest = PageForDispatch();
  for (u32 i = 0; i < 4; ++i)
    source[i] = 100 + i;
  Mov(3, 0);
  Global(0x0e, 3, 2, 0, -4);
  Global(0x1e, 0, 2, 2);
  Run(reinterpret_cast<u64>(source.data()) + 4,
      reinterpret_cast<u64>(dest.data()));
  for (u32 i = 0; i < 4; ++i)
    EXPECT_EQ(dest[i], source[i]);
  EXPECT_EQ(dest[4], 0xa5a5a5a5);
}

TEST_F(RdnaGlobal, UnsignedVectorOffsetCarriesIntoHighAddress) {
  auto& source = PageForDispatch();
  auto& dest = PageForDispatch();
  source[0] = 0x12345678;
  Mov(3, 0xfffffff0);
  Global(0x0c, 3, 2, 0);
  Global(0x1c, 0, 2, 2);
  Run(reinterpret_cast<u64>(source.data()) - 0xfffffff0ull,
      reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], source[0]);
}

TEST_F(RdnaGlobal, FullVectorAddressAndStoreThenLoadAlias) {
  auto& dest = PageForDispatch();
  const u64 address = reinterpret_cast<u64>(dest.data());
  Mov(0, address);
  Mov(1, address >> 32);
  Mov(2, 0x12345678);
  Global(0x1c, 0, 2, 125);
  Global(0x0c, 0, 0, 125);
  Mov(3, 4);
  Global(0x1c, 3, 0, 2);
  Run(0, address);
  EXPECT_EQ(dest[0], 0x12345678);
  EXPECT_EQ(dest[1], 0x12345678);
  EXPECT_EQ(dest[2], 0xa5a5a5a5);
}

TEST_F(RdnaGlobal, ConcurrentByteStoresPreserveOtherBytes) {
  auto& dest = PageForDispatch();
  Mov(1, 0x44);
  Global(0x18, 0, 1, 2);
  Run(0, reinterpret_cast<u64>(dest.data()), 63);
  for (u32 i = 0; i < 15; ++i)
    EXPECT_EQ(dest[i], 0x44444444);
  EXPECT_EQ(dest[15], 0xa5444444);
  EXPECT_EQ(dest[16], 0xa5a5a5a5);
}

TEST_F(RdnaGlobal, InvalidAddressDoesNotClampToAnotherWord) {
  auto& dest = PageForDispatch();
  Mov(1, 0x12345678);
  Mov(3, 0);
  Global(0x1c, 3, 1, 0);
  Global(0x0c, 3, 2, 0);
  Global(0x1c, 3, 2, 2);
  Run(4, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 0);
  EXPECT_EQ(dest[1], 0xa5a5a5a5);
}

TEST_F(RdnaGlobal, SignedSubwordLoadsAndConcurrentHalfwordStores) {
  auto& source = PageForDispatch();
  auto& dest = PageForDispatch();
  source[0] = 0x8001ff80;
  for (u32 i = 0; i < 4; ++i) {
    Mov(3, i >= 2 ? 2 : 0);
    Global(0x08 + i, 3, 2, 0);
    Mov(3, i * 4);
    Global(0x1c, 3, 2, 2);
  }
  Run(reinterpret_cast<u64>(source.data()), reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 0x80);
  EXPECT_EQ(dest[1], 0xffffff80);
  EXPECT_EQ(dest[2], 0x8001);
  EXPECT_EQ(dest[3], 0xffff8001);
  program_.clear();
  auto& half = PageForDispatch();
  program_.push_back(0x34000081);
  Mov(1, 0x1234);
  Global(0x1a, 0, 1, 2);
  Run(0, reinterpret_cast<u64>(half.data()), 31);
  for (u32 i = 0; i < 15; ++i)
    EXPECT_EQ(half[i], 0x12341234);
  EXPECT_EQ(half[15], 0xa5a51234);
  EXPECT_EQ(half[16], 0xa5a5a5a5);
}

TEST_F(RdnaGlobal, InactiveLanesCannotStore) {
  auto& dest = PageForDispatch();
  program_.push_back(0xd4d2007e);
  program_.push_back(0x00010100);
  Mov(1, 0x44);
  Global(0x18, 0, 1, 2);
  Run(0, reinterpret_cast<u64>(dest.data()), 4);
  EXPECT_EQ(dest[0], 0xa5a5a544);
  EXPECT_EQ(dest[1], 0xa5a5a5a5);
}

TEST_F(RdnaGlobal, FlushRetiresPredictionsBeforeOverlappingWindowIsReused) {
  alignas(65536) static base::Array<Page, 3> pages{};
  const u64 base = reinterpret_cast<u64>(pages.data());
  gpu::ps5::NoteGpuPool(base, sizeof(pages));
  Mov(1, 0x44);
  Global(0x18, 0, 1, 2);
  // Train the writer on the first window, then move its destination twice.
  for (u32 i = 0; i < 16; ++i)
    Run(0, base);
  pages[2][0] = 0;
  Run(0, base + sizeof(Page));
  pages[2][0] = 0xa5a5a5a5;
  Run(0, base + 2 * sizeof(Page));
  EXPECT_EQ(pages[2][0], 0xa5a5a544);
}

TEST_F(RdnaGlobal, AddressesBeyondTheOldSixtyFourMiBWindow) {
  alignas(65536) static base::Array<u32, (65 * 1024 * 1024) / 4> data{};
  constexpr u32 kOffset = 64 * 1024 * 1024 + 32;
  data[kOffset / 4] = 0xa5a5a5a5;
  gpu::ps5::NoteGpuPool(reinterpret_cast<u64>(data.data()), sizeof(data));
  Mov(3, kOffset);
  Mov(1, 0x76543210);
  Global(0x1c, 3, 1, 2);
  Global(0x0c, 3, 2, 2);
  Mov(3, 0);
  Global(0x1c, 3, 2, 2);
  Run(0, reinterpret_cast<u64>(data.data()));
  data[kOffset / 4] = 0xa5a5a5a5;
  Run(0, reinterpret_cast<u64>(data.data()));
  EXPECT_EQ(data[kOffset / 4], 0x76543210);
  EXPECT_EQ(data[0], 0x76543210);
  EXPECT_EQ(data[kOffset / 4 + 1], 0);
}

#ifdef OS_LINUX
TEST_F(RdnaGlobal, ReadOnlyMappingRejectsStoresButAllowsLoads) {
  static void* memory = mmap(nullptr, 65536, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(memory, MAP_FAILED);
  auto* source = static_cast<u32*>(memory);
  source[0] = 0x12345678;
  ASSERT_EQ(mprotect(memory, 65536, PROT_READ), 0);
  gpu::ps5::MarkHostMappingsStale();
  gpu::NextMemoryGeneration();
  gpu::ps5::NoteGpuPool(reinterpret_cast<u64>(memory), 65536);
  auto& dest = PageForDispatch();
  Mov(1, 0xffffffff);
  Global(0x1c, 0, 1, 0);
  Global(0x0c, 0, 2, 0);
  Global(0x1c, 0, 2, 2);
  Run(reinterpret_cast<u64>(source), reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(source[0], 0x12345678);
  EXPECT_EQ(dest[0], 0x12345678);
  ASSERT_EQ(mprotect(memory, 65536, PROT_READ | PROT_WRITE), 0);
  gpu::ps5::MarkHostMappingsStale();
  gpu::NextMemoryGeneration();
}
#endif

TEST_F(RdnaGlobal, DecoderXor3PreservesIntegerBitsAndAliasedOperands) {
  auto& dest = PageForDispatch();
  Mov(1, 0xffff8001);
  Mov(2, 0xf0f00f0f);
  Mov(3, 0x80808080);
  program_.push_back(0xd5780001);
  program_.push_back(257 | (258 << 9) | (259 << 18));
  Global(0x1c, 0, 1, 2);
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 0xffff8001u ^ 0xf0f00f0fu ^ 0x80808080u);
}

TEST_F(RdnaGlobal, DecoderCodeAndHashExtendBeyondSixteenKiB) {
  auto& dest = PageForDispatch();
  program_.assign(5001, 0xbf800000);
  program_[0] = 0xbf820000 | 5000;
  Mov(1, 123);
  Global(0x1c, 0, 1, 2);
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 123);
  program_[5002] = 456;
  Run(0, reinterpret_cast<u64>(dest.data()));
  EXPECT_EQ(dest[0], 456);
}
}  // namespace

namespace gpu::render {
u32 g_submit_queue = 0, g_dcb_n = 0;
}  // namespace gpu::render
// NOLINTBEGIN(readability-identifier-naming): C-linkage bridge
extern "C" bool prosperity_ps5_is_display_buffer(u64) {
  return false;
}
// NOLINTEND(readability-identifier-naming)
