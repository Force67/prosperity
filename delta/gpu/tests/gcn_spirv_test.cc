#include "base/arch.h"

#include <gtest/gtest.h>
#include <cstring>

#include "base/containers/array.h"
#include "base/containers/vector.h"
#include "base/memory/move.h"
#include "gpu/gcn/gcn_decode.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/gcn/spirv/gcn_spirv.h"
#include "gpu/ps5/rdna/rdna_compute.h"
#include "gpu/ps5/rdna/rdna_decode.h"
#include "gpu/ps5/rdna/rdna_resource.h"
#include "gpu/ps5/rdna/rdna_translate.h"
#include "host_memory/host_memory.h"

namespace {

constexpr u32 kEndPgm = 0xbf810000;

class IsaScope {
 public:
  explicit IsaScope(gpu::gcn::IsaMode mode)
      : old_mode_(gpu::gcn::DefaultIsaMode()) {
    gpu::gcn::SetDefaultIsaMode(mode);
  }
  ~IsaScope() { gpu::gcn::SetDefaultIsaMode(old_mode_); }

 private:
  gpu::gcn::IsaMode old_mode_;
};

u32 Vop1(u32 op, u32 source = 256) {
  return (0x3fu << 25) | (op << 9) | source;
}

u32 Vop2(u32 op) {
  return (op << 25) | 256u;
}

u32 Vopc(u32 op) {
  return (0x3eu << 25) | (op << 17) | 256u;
}

void AppendVop3(base::Vector<u32>& code, u32 op) {
  code.push_back((0x34u << 26) | ((op & 0x1ff) << 17) | ((op >> 9) << 16));
  code.push_back(256u | (256u << 9) | (256u << 18));
}

void AppendVop3Literal(base::Vector<u32>& code, u32 op) {
  code.push_back((0x34u << 26) | ((op & 0x1ff) << 17) | ((op >> 9) << 16));
  code.push_back(255u | (256u << 9) | (256u << 18));
  code.push_back(0x00010001);
}

void AppendVop3p(base::Vector<u32>& code, u32 op) {
  code.push_back((0x33u << 26) | (op << 16));
  code.push_back(256u | (256u << 9) | (256u << 18));
}

bool HasBuiltin(const base::Vector<u32>& spirv, u32 builtin) {
  for (size_t i = 5; i < spirv.size();) {
    const u32 word_count = spirv[i] >> 16;
    const u32 opcode = spirv[i] & 0xFFFF;
    if (!word_count || i + word_count > spirv.size())
      return false;
    if (opcode == 71 && word_count >= 4 && spirv[i + 2] == 11 &&
        spirv[i + 3] == builtin)
      return true;
    i += word_count;
  }
  return false;
}

bool HasOp(const base::Vector<u32>& spirv, u32 op) {
  for (size_t i = 5; i < spirv.size();) {
    const u32 word_count = spirv[i] >> 16;
    if (!word_count || i + word_count > spirv.size())
      return false;
    if ((spirv[i] & 0xFFFF) == op)
      return true;
    i += word_count;
  }
  return false;
}

bool Recompile(base::Vector<u32> code) {
  code.push_back(kEndPgm);
  code.resize(4096);
  const u32 user_data[16] = {};
  return gpu::gcn::Recompile({.vs_code = code.data(),
                              .ps_code = nullptr,
                              .vs_user_data = user_data,
                              .ps_user_data = user_data})
      .ok;
}

size_t CountOp(const base::Vector<u32>& spirv, u32 op) {
  size_t n = 0;
  for (size_t i = 5; i < spirv.size();) {
    const u32 word_count = spirv[i] >> 16;
    if (!word_count)
      break;
    n += (spirv[i] & 0xFFFF) == op;
    i += word_count;
  }
  return n;
}

base::Vector<u32> RecompileVs(base::Vector<u32> code) {
  code.push_back(kEndPgm);
  code.resize(4096);
  const u32 user_data[16] = {};
  const gpu::gcn::Recompiled r =
      gpu::gcn::Recompile({.vs_code = code.data(),
                           .ps_code = nullptr,
                           .vs_user_data = user_data,
                           .ps_user_data = user_data});
  EXPECT_TRUE(r.ok);
  return r.vs_spirv;
}

// A fetch shader is a few dwords, but the parser decodes up to 256. One that
// ends a mapping must still parse, and must not read past the mapping.
TEST(GcnSpirv, FetchShaderAtTheEndOfAMappingStillParses) {
  constexpr u64 kBytes = 65536;
  auto* memory = static_cast<u32*>(
      host_memory::AllocMem(reinterpret_cast<void*>(0x1260000000ull), kBytes,
                            host_memory::PageProtection::kW,
                            host_memory::AllocationType::kReservecommit));
  ASSERT_NE(memory, nullptr);
  u32* fetch = memory + kBytes / 4 - 16;
  const u32 fetch_code[] = {
      0xC0840300,  // s_load_dwordx4 s[8:11], s[2:3], 0
      0xE00C2000,  // buffer_load_format_xyzw v[4:7], v0, s[8:11], 0 idxen
      0x80020400,
      0xBE802000,  // s_setpc_b64 s[0:1]
  };
  for (u32 i = 0; i < 4; i++)
    fetch[i] = fetch_code[i];
  base::Vector<u32> vs = {
      0xBE802100,  // s_swappc_b64 s[0:1], s[0:1]
      0xF80008CF,
      0x07060504,  // exp pos0 v4, v5, v6, v7 done
      kEndPgm,
  };
  vs.resize(4096);
  const u64 address = reinterpret_cast<u64>(fetch);
  const u32 user_data[16] = {u32(address), u32(address >> 32)};
  const gpu::gcn::Recompiled r =
      gpu::gcn::Recompile({.vs_code = vs.data(),
                           .ps_code = nullptr,
                           .vs_user_data = user_data,
                           .ps_user_data = user_data});
  ASSERT_EQ(r.attrs.size(), 1u);
  EXPECT_EQ(r.attrs[0].num_comps, 4u);
  EXPECT_EQ(r.attrs[0].table_sgpr, 2u);
  host_memory::FreeMem(memory, kBytes);
}

constexpr u32 kOpLoopMerge = 246, kOpSelectionMerge = 247, kOpSwitch = 251;

TEST(GcnSpirv, ForwardBranchBecomesASelection) {
  const base::Vector<u32> spirv = RecompileVs({
      0xBF060100,  // s_cmp_eq_u32 s0, s1
      0xBF840001,  // s_cbranch_scc0 over the next instruction
      Vop1(0x01, 257),
  });
  EXPECT_EQ(CountOp(spirv, kOpSwitch), 0u);
  EXPECT_EQ(CountOp(spirv, kOpLoopMerge), 0u);
  EXPECT_GE(CountOp(spirv, kOpSelectionMerge), 1u);
}

TEST(GcnSpirv, BackwardBranchBecomesALoop) {
  const base::Vector<u32> spirv = RecompileVs({
      0x80028102,  // s_add_u32 s2, s2, 1
      0xBF0A0302,  // s_cmp_lt_u32 s2, s3
      0xBF85FFFD,  // s_cbranch_scc1 back to the add
  });
  EXPECT_EQ(CountOp(spirv, kOpSwitch), 0u);
  EXPECT_EQ(CountOp(spirv, kOpLoopMerge), 1u);
}

TEST(RdnaScalarReplay, CompareWritesOnlyItsSelectedMaskRegister) {
  const u32 code[] = {0x7c041ef9, 0x86860080, kEndPgm};
  auto program = gpu::rdna::DecodeShader(code, base::ArraySize(code));
  auto writes = gpu::rdna::PossibleScalarWrites(program[0]);
  EXPECT_EQ(writes.range[0].first, 106u);
  EXPECT_EQ(writes.range[0].count, 2u);
  EXPECT_EQ(writes.range[1].count, 0u);
  auto replay = gpu::rdna::PlanScalarReplay(program);
  EXPECT_EQ(replay.LossAt(0, 4, 1), gpu::rdna::ScalarReplayPlan::kCovered);

  program[0].raw[1] = 0x0686946a;
  writes = gpu::rdna::PossibleScalarWrites(program[0]);
  EXPECT_EQ(writes.range[0].first, 20u);
  EXPECT_EQ(writes.range[1].count, 0u);
  replay = gpu::rdna::PlanScalarReplay(program);
  EXPECT_EQ(replay.LossAt(106, 2, 1), gpu::rdna::ScalarReplayPlan::kCovered);
  EXPECT_EQ(replay.LossAt(20, 2, 1), gpu::rdna::ScalarReplayPlan::kUnmodelled);

  program[0].opcode |= 0x10;
  writes = gpu::rdna::PossibleScalarWrites(program[0]);
  EXPECT_EQ(writes.range[0].first, 126u);
  program[0].enc = gpu::gcn::Enc::kVop3;
  program[0].raw[0] = 0xd5120000;
  writes = gpu::rdna::PossibleScalarWrites(program[0]);
  EXPECT_EQ(writes.range[0].first, 126u);
  EXPECT_EQ(writes.range[1].count, 0u);
}

TEST(RdnaScalarReplay, Wave32ComparePreservesAdjacentDescriptor) {
  const u32 code[] = {0x7c0404f9, 0x0686af80,
                      kEndPgm};  // v_cmp_eq_f32_sdwa s47
  const auto program = gpu::rdna::DecodeShader(code, base::ArraySize(code));
  const auto wave32 = gpu::rdna::PlanScalarReplay(program, true);
  EXPECT_FALSE(wave32.Covers(47, 1, 1));
  EXPECT_TRUE(wave32.Covers(48, 8, 1));
  EXPECT_FALSE(gpu::rdna::PlanScalarReplay(program).Covers(48, 8, 1));
}

TEST(RdnaScalarReplay, ImageStoreUsesDescriptorFromItsOwnBranch) {
  alignas(256) static u32 code[16384] = {
      0xf40c0501, 0xfa000110,  // s_load_dwordx8 s[20:27], s[2:3], 0x110
      0xf0380710, 0x00050303,  // image_get_resinfo s[20:27]
      0xbf860005,              // s_cbranch_vccz to the second store
      0xf4100501, 0xfa000030,  // s_load_dwordx16 s[20:35], s[2:3], 0x30
      0xf0200110, 0x00050600,  // image_store s[20:27]
      0xbf820002,              // s_branch to end
      0xf0200710, 0x00050f00,  // image_store s[20:27]
      kEndPgm};
  gpu::rdna::NextProgramGeneration();
  const auto plan = gpu::rdna::RecompileCompute(
      {.cs_code = code, .user_sgpr = 4, .plan_only = true});
  ASSERT_TRUE(plan.ok);
  ASSERT_EQ(plan.resources.size(), 3u);
  EXPECT_EQ(plan.resources[1].use_pc, 7u);
  EXPECT_EQ(plan.resources[2].use_pc, 2u);

  auto program = gpu::rdna::DecodeShader(code, 13);
  program[5].raw[0] = 0xbf820000;  // Both paths now reach the second store.
  const auto replay = gpu::rdna::PlanScalarReplay(program);
  EXPECT_EQ(replay.ReachingImageUse(program, 20, 6), 6u);
}

TEST(RdnaScalarReplay, BufferAddressSpilledToVectorLanes) {
  alignas(256) static const u32 code[] = {
      0xd7610013, 0x00011a00,  // v_writelane_b32 v19, s0, 13
      0xd7610013, 0x00011c01,  // v_writelane_b32 v19, s1, 14
      0xbe800480,              // s_mov_b64 s[0:1], 0
      0xd7600001, 0x00011d13,  // v_readlane_b32 s1, v19, 14
      0xd7600000, 0x00011b13,  // v_readlane_b32 s0, v19, 13
      0xe0742000, 0x80000204,
      0x7e260280,              // v_mov_b32 v19, 0
      0xd7600000, 0x00011b13,
      0xe0742000, 0x80000204, kEndPgm};
  const u32 user[] = {0x12340000, 0x10, 4, 0x10016204};
  gpu::rdna::NextProgramGeneration();
  const auto resolved = gpu::rdna::ResolveBuffers(
      code, user, 4, 0, base::ArraySize(code));
  ASSERT_TRUE(resolved.contains(9));
  EXPECT_EQ(resolved.at(9).base, 0x1012340000ull);
  EXPECT_FALSE(resolved.contains(14));
}

TEST(RdnaScalarReplay, BitReverseBuildsBufferAddress) {
  alignas(256) static const u32 code[] = {
      0xbe800b81,              // s_brev_b32 s0, 1
      0xe0742000, 0x80000204,
      0xbe800c04,              // s_brev_b64 s[0:1], s[4:5]
      0xe0742000, 0x80000204, kEndPgm};
  const u32 user[] = {0, 0x10, 4, 0x10016204, 0x08000000, 2};
  gpu::rdna::NextProgramGeneration();
  const auto resolved = gpu::rdna::ResolveBuffers(
      code, user, 6, 0, base::ArraySize(code));
  ASSERT_TRUE(resolved.contains(1));
  ASSERT_TRUE(resolved.contains(4));
  EXPECT_EQ(resolved.at(1).base, 0x1080000000ull);
  EXPECT_EQ(resolved.at(4).base, 0x1040000000ull);
}

TEST(RdnaScalarReplay, BitSetUpdatesBufferStrideWithoutLosingAddress) {
  alignas(256) static const u32 code[] = {
      0xbe880400,              // s_mov_b64 s[8:9], s[0:1]
      0xbe891d96,              // s_bitset1_b32 s9, 22
      0xbe8a0302, 0xbe8b0303,
      0xe0302008, 0x8002010e,
      0xbe881cb6,              // s_bitset0_b64 s[8:9], 54
      0xe0302008, 0x8002010e, kEndPgm};
  const u32 user[] = {0x12340000, 0x10, 4, 0x10016204};
  gpu::rdna::NextProgramGeneration();
  const auto resolved = gpu::rdna::ResolveBuffers(
      code, user, 4, 0, base::ArraySize(code));
  ASSERT_TRUE(resolved.contains(4));
  ASSERT_TRUE(resolved.contains(7));
  EXPECT_EQ(resolved.at(4).base, 0x1012340000ull);
  EXPECT_EQ(resolved.at(4).descriptor[1], 0x400010u);
  EXPECT_EQ(resolved.at(7).descriptor[1], 0x10u);
}

TEST(RdnaScalarReplay, SiblingStoresLoadThroughTheOriginalTablePointer) {
  alignas(256) static const u32 code[] = {
      0xbf860005,
      0xf40c0001, 0xfa000040,  // s_load_dwordx8 s[0:7], s[2:3], 0x40
      0xf0200108, 0x00000200,
      0xbf820004,
      0xf40c0001, 0xfa000060,  // s_load_dwordx8 s[0:7], s[2:3], 0x60
      0xf0200f08, 0x00000004,
      kEndPgm};
  u32 table[32] = {};
  table[16] = 0x1234;
  table[24] = 0x5678;
  const u64 address = reinterpret_cast<u64>(table);
  const u32 user[] = {0, 0, u32(address), u32(address >> 32)};
  gpu::rdna::NextProgramGeneration();
  const auto resolved = gpu::rdna::ResolveBuffers(
      code, user, 4, 0, base::ArraySize(code));
  ASSERT_TRUE(resolved.contains(3));
  ASSERT_TRUE(resolved.contains(8));
  EXPECT_EQ(resolved.at(3).descriptor[0], table[16]);
  EXPECT_EQ(resolved.at(8).descriptor[0], table[24]);
  EXPECT_EQ(resolved.at(6).base, address);
}

TEST(RdnaSpirv, EndPgmOnlyIsANoOp) {
  alignas(256) static const u32 code[] = {
      kEndPgm, 0xdc708000, 0x00020100, kEndPgm};
  gpu::rdna::NextProgramGeneration();
  for (bool plan_only : {true, false}) {
    const auto cs = gpu::rdna::RecompileCompute(
        {.cs_code = code, .user_sgpr = 8, .plan_only = plan_only});
    EXPECT_TRUE(cs.ok);
    EXPECT_TRUE(cs.no_op);
    EXPECT_TRUE(cs.resources.empty());
    EXPECT_TRUE(cs.spirv.empty());
  }
}

TEST(RdnaSpirv, GuestMapAndWideAtomicShareOneBufferLayout) {
  alignas(256) static const u32 code[] = {
      0xdc308000, 0x02040000,  // global_load_dword v2, v0, s[4:5]
      0xe1480000, 0x80000200,  // buffer_atomic_add_x2 v[2:3], off, s[0:3], 0
      kEndPgm};
  gpu::rdna::NextProgramGeneration();
  const auto cs = gpu::rdna::RecompileCompute({.cs_code = code, .user_sgpr = 6});
  ASSERT_TRUE(cs.ok);
  ASSERT_GE(cs.guest_memory_binding, 0);
  size_t strides = 0;
  for (size_t i = 5; i < cs.spirv.size();) {
    const u32 count = cs.spirv[i] >> 16;
    ASSERT_GT(count, 0u);
    ASSERT_LE(i + count, cs.spirv.size());
    // OpDecorate <array> ArrayStride 8
    if ((cs.spirv[i] & 0xFFFF) == 71 && count == 4 &&
        cs.spirv[i + 2] == 6 && cs.spirv[i + 3] == 8)
      ++strides;
    i += count;
  }
  EXPECT_EQ(strides, 1u);
}

TEST(RdnaSpirv, GuestMapFallbackIsIndependentOfDeviceAddresses) {
  alignas(256) static const u32 code[] = {
      0xdc308000, 0x01000000,  // global_load_dword v1, v0, s[0:1]
      0xdc708000, 0x00020100,  // global_store_dword v0, v1, s[2:3]
      kEndPgm};
  const u64 table = gpu::gcn::g_direct_table;
  const u64 misses = gpu::gcn::g_direct_misses;
  const auto compile = [](u64 base) {
    gpu::gcn::g_direct_table = base;
    gpu::gcn::g_direct_misses = base + 0x8000000;
    gpu::rdna::NextProgramGeneration();
    return gpu::rdna::RecompileCompute({.cs_code = code, .user_sgpr = 4});
  };
  const auto first = compile(0x1005460000);
  const auto second = compile(0x2041800000);
  gpu::gcn::g_direct_table = table;
  gpu::gcn::g_direct_misses = misses;
  ASSERT_TRUE(first.ok && second.ok);
  ASSERT_GE(first.guest_memory_binding, 0);
  EXPECT_EQ(first.spirv, second.spirv);
}

TEST(RdnaSpirv, MeshShaderSurvivesCodeAndDeviceRelocation) {
  alignas(16384) static const u32 code[4096] = {
      0xbe821f00,  // s_getpc_b64 s[2:3]
      0x7e040202,  // v_mov_b32 v2, s2
      0xf80008cf, 0x03020100,  // exp pos0
      0xf8000941, 0x00000004,  // exp prim
      0xbefc03ff, 0x00001003, 0xbf900009, kEndPgm};
  alignas(16384) static u32 relocated[4096];
  std::memcpy(relocated, code, sizeof(code));
  const u64 table = gpu::gcn::g_direct_table;
  const u64 misses = gpu::gcn::g_direct_misses;
  const auto compile = [](const u32* gs, u64 base) {
    gpu::gcn::g_direct_table = base;
    gpu::gcn::g_direct_misses = base + 0x8000000;
    gpu::rdna::NextProgramGeneration();
    const u32 data[32]{};
    const gpu::rdna::NggConfig cfg{gs, 64, 3, 3, 1, 128, 0, false};
    return gpu::rdna::Recompile({.vs_code = gs,
                                 .vs_user_data = data,
                                 .ps_user_data = data,
                                 .ngg = &cfg});
  };
  const auto first = compile(code, 0x1005460000);
  const auto second = compile(relocated, 0x2041800000);
  gpu::gcn::g_direct_table = table;
  gpu::gcn::g_direct_misses = misses;
  ASSERT_TRUE(first.ok && second.ok);
  ASSERT_TRUE(first.direct_vs);
  ASSERT_FALSE(first.mesh_spirv.empty());
  EXPECT_EQ(first.mesh_spirv, second.mesh_spirv);
}

TEST(RdnaSpirv, MeshFormatTableHasNoPushConstantStride) {
  alignas(16384) static const u32 code[4096] = {
      0xe00c2000, 0x80020000,  // buffer_load_format_xyzw from s[8:11]
      0xf80008cf, 0x03020100,  // exp pos0
      0xf8000941, 0x00000004,  // exp prim
      0xbefc03ff, 0x00001003, 0xbf900009, kEndPgm};
  const u64 table = gpu::gcn::g_direct_table;
  gpu::gcn::g_direct_table = 0x1005460000;
  gpu::rdna::NextProgramGeneration();
  const u32 data[32]{};
  const gpu::rdna::NggConfig cfg{code, 64, 3, 3, 1, 128, 0, false};
  const auto shader = gpu::rdna::Recompile({.vs_code = code,
                                            .vs_user_data = data,
                                            .ps_user_data = data,
                                            .ngg = &cfg});
  gpu::gcn::g_direct_table = table;
  ASSERT_TRUE(shader.ok);
  const auto& spv = shader.mesh_spirv;
  base::Vector<u32> arrays, strided;
  bool private_array = false;
  for (size_t i = 5; i < spv.size();) {
    const u32 count = spv[i] >> 16;
    ASSERT_GT(count, 0u);
    ASSERT_LE(i + count, spv.size());
    const u32 op = spv[i] & 0xffff;
    if (op == 28 && count == 4)  // OpTypeArray
      arrays.push_back(spv[i + 1]);
    if (op == 71 && count == 4 && spv[i + 2] == 6)  // OpDecorate ArrayStride
      strided.push_back(spv[i + 1]);
    if (op == 32 && count == 4 && spv[i + 2] == 6) {  // OpTypePointer Private
      for (u32 type : strided)
        EXPECT_NE(spv[i + 3], type);
      for (u32 type : arrays)
        private_array |= spv[i + 3] == type;
    }
    i += count;
  }
  EXPECT_TRUE(private_array);
}

TEST(RdnaSpirv, ReuseBindlessIndicesUntilTheDescriptorChanges) {
  alignas(256) static const u32 code[] = {
      0xf09c0118, 0x00400408,  // sample with texture s[0:7], sampler s[8:11]
      0xf09c0118, 0x00400508,
      0xbe880381,              // s_mov_b32 s8, 1
      0xf09c0118, 0x00400608,
      kEndPgm};
  gpu::rdna::NextProgramGeneration();
  const auto cs = gpu::rdna::RecompileCompute(
      {.cs_code = code,
       .user_sgpr = 12,
       .formats = {gpu::gcn::kCsBindlessImage}});
  ASSERT_TRUE(cs.ok && cs.bindless);
  constexpr u32 kOpFunctionCall = 57;
  EXPECT_EQ(CountOp(cs.spirv, kOpFunctionCall), 3u);
}

TEST(RdnaSpirv, FixedScalarRangesStaySmallUnlessAnAccessIsDynamic) {
  alignas(256) static const u32 code[] = {
      0xf4000280, 0xfa00007c,  // s_load_dword s10, s[0:1], 0x7c
      0xf4000301, 0xfa000008,  // s_load_dword s12, s[2:3], 8
      0xf4000341, 0x08000000,  // s_load_dword s13, s[2:3], s4
      0xdc708000, 0x00060a00,  // global_store_dword using s[6:7]
      kEndPgm};
  gpu::rdna::NextProgramGeneration();
  const auto plan = gpu::rdna::RecompileCompute(
      {.cs_code = code, .user_sgpr = 8, .plan_only = true});
  ASSERT_TRUE(plan.ok);
  ASSERT_EQ(plan.resources.size(), 3u);
  EXPECT_TRUE(plan.resources[0].runtime_address);
  EXPECT_EQ(plan.resources[0].min_bytes, 128u);
  EXPECT_FALSE(plan.resources[0].dynamic_offset);
  EXPECT_TRUE(plan.resources[1].dynamic_offset);
  EXPECT_TRUE(plan.resources[2].dynamic_offset);
}

TEST(RdnaSpirv, ComputeKernelCanReachPast64KiB) {
  alignas(256) static u32 code[65536];
  constexpr u32 tail = 20000;
  for (u32 i = 0; i < tail; ++i)
    code[i] = 0xbf800000;  // s_nop
  code[0] = 0x7e0002ff;    // v_mov_b32 v0, literal
  code[1] = kEndPgm;
  code[tail] = 0xf0000108;
  code[tail + 1] = 0x00000300;
  code[tail + 2] = kEndPgm;
  gpu::rdna::NextProgramGeneration();
  const auto plan = gpu::rdna::RecompileCompute(
      {.cs_code = code, .user_sgpr = 8, .plan_only = true});
  ASSERT_TRUE(plan.ok);
  EXPECT_FALSE(plan.no_op);
  ASSERT_EQ(plan.resources.size(), 1u);
  EXPECT_EQ(plan.resources[0].use_pc, tail);
}

TEST(RdnaSpirv, TooManyNativeImagesSelectsStagingDuringPlanning) {
  alignas(256) static u32 code[16384];
  u32 pc = 0;
  for (u32 count : {1u, 129u}) {
    while (pc < count * 4) {
      code[pc++] = 0xf40c0501;  // s_load_dwordx8 s[20:27], s[2:3], offset
      code[pc] = 0xfa000000 | (pc / 4) * 32;
      ++pc;
      code[pc++] = 0xf0000108;  // image_load v3, v[0:1], s[20:27]
      code[pc++] = 0x00050300;
    }
    code[pc] = kEndPgm;
    gpu::rdna::NextProgramGeneration();
    const auto plan = gpu::rdna::RecompileCompute(
        {.cs_code = code, .user_sgpr = 4, .plan_only = true});
    ASSERT_TRUE(plan.ok);
    EXPECT_EQ(plan.native_candidates != 0, count == 1);
  }
}

TEST(RdnaSpirv, NoColorExportDoesNotSynthesizeWhiteOutput) {
  const u32 user_data[32] = {};
  const u32 vs[4096] = {kEndPgm};
  const u32 no_export[4096] = {kEndPgm};
  const u32 null_export[4096] = {0xf8000890, 0, kEndPgm};
  const u32 color_export[4096] = {0x7e0002f2, 0xf800080f, 0, kEndPgm};
  for (const u32* ps : {no_export, null_export, color_export}) {
    gpu::rdna::NextProgramGeneration();
    const auto result = gpu::rdna::Recompile({.vs_code = vs,
                                              .ps_code = ps,
                                              .vs_user_data = user_data,
                                              .ps_user_data = user_data});
    ASSERT_TRUE(result.ok);
    EXPECT_EQ(result.ps_mrt_mask, ps == color_export ? 1 : 0);
  }
}

TEST(RdnaSpirv, ReloadedDescriptorUsesItsOwnGraphicsBuffer) {
  const u32 vs[4096] = {0xf4080404, 0xfa000000, 0xe0300000, 0x80040000,
                        0xe0300004, 0x80040100, 0xf4080404, 0xfa000010,
                        0xe0300000, 0x80040200, kEndPgm};
  const u32 values[4] = {1, 2, 3, 4};
  const u64 a = reinterpret_cast<u64>(values);
  const u64 b = reinterpret_cast<u64>(values + 2);
  const u32 descriptors[8] = {u32(a), u32(a >> 32), 8, 0x21014fac,
                              u32(b), u32(b >> 32), 8, 0x21014fac};
  const u64 table = reinterpret_cast<u64>(descriptors);
  const u32 user_data[32] = {u32(table), u32(table >> 32)};
  gpu::rdna::NextProgramGeneration();
  const auto result = gpu::rdna::Recompile({.vs_code = vs,
                                            .ps_code = nullptr,
                                            .vs_user_data = user_data,
                                            .ps_user_data = user_data});
  ASSERT_TRUE(result.ok);
  ASSERT_EQ(result.vs_bufs.size(), 2u);
  EXPECT_EQ(result.vs_bufs[0].use_pc, 2u);
  EXPECT_EQ(result.vs_bufs[1].use_pc, 8u);
}

TEST(GcnSpirv, AcceptsImplementedNeoVectorFamilies) {
  const IsaScope neo(gpu::gcn::IsaMode::kNeo);
  EXPECT_TRUE(Recompile({}));

  base::Vector<u32> code;
  code.push_back(Vop1(0x0a));
  code.push_back(Vop1(0x0b));
  for (u32 op = 0x50; op <= 0x65; op++)
    code.push_back(Vop1(op));
  EXPECT_TRUE(Recompile(base::move(code))) << "VOP1";

  code.clear();
  for (u32 op : {0x32, 0x33, 0x34, 0x35, 0x36, 0x39, 0x3a, 0x3b})
    code.push_back(Vop2(op));
  for (u32 op : {0x37, 0x38}) {
    code.push_back(Vop2(op));
    code.push_back(0x00003c00);
  }
  EXPECT_TRUE(Recompile(base::move(code))) << "VOP2";

  code.clear();
  for (u32 op : {0x89, 0x8f, 0xa9, 0xc9, 0xe9})
    code.push_back(Vopc(op));
  EXPECT_TRUE(Recompile(base::move(code))) << "VOPC";

  code.clear();
  AppendVop3(code, 0x18a);
  AppendVop3(code, 0x18b);
  for (u32 op = 0x1d0; op <= 0x1e5; op++) {
    if (op != 0x1e2)
      AppendVop3(code, op);
  }
  EXPECT_TRUE(Recompile(base::move(code))) << "VOP3 reflected VOP1";

  code.clear();
  for (u32 op :
       {0x132, 0x133, 0x134, 0x135, 0x136, 0x139, 0x13a, 0x13b, 0x303, 0x304,
        0x305, 0x307, 0x308, 0x309, 0x30a, 0x30b, 0x30c, 0x30d, 0x30e, 0x311,
        0x312, 0x313, 0x314, 0x340, 0x341, 0x344, 0x345, 0x346, 0x347, 0x34b,
        0x351, 0x352, 0x353, 0x354, 0x355, 0x356, 0x357, 0x358, 0x359, 0x35e,
        0x36d, 0x36f, 0x371, 0x372, 0x373, 0x375}) {
    AppendVop3(code, op);
  }
  AppendVop3Literal(code, 0x303);
  AppendVop3(code, 0x341);
  code.back() |= 1u << 27;
  AppendVop3(code, 0x373);
  code[code.size() - 2] |= 1u << 11;
  AppendVop3(code, 0x375);
  code[code.size() - 2] |= 1u << 11;
  EXPECT_TRUE(Recompile(base::move(code))) << "VOP3";

  code.clear();
  for (u32 op = 0; op <= 0x12; op++)
    AppendVop3p(code, op);
  for (u32 op = 0x20; op <= 0x22; op++)
    AppendVop3p(code, op);
  EXPECT_TRUE(Recompile(base::move(code))) << "VOP3P";
}

TEST(GcnSpirv, NeoOperandFormsAndStageLimits) {
  const IsaScope neo(gpu::gcn::IsaMode::kNeo);

  // SDWA (src0 = 249) and LDS_DIRECT (254) translate; their semantics are
  // checked on the GPU in gcn_exec_sdwa_dpp_test.
  EXPECT_TRUE(Recompile({Vop1(0x50, 249), 0}));

  // The f16 interpolation reads the PS attribute setup; this is a VS.
  base::Vector<u32> interp;
  AppendVop3(interp, 0x342);
  EXPECT_FALSE(Recompile(base::move(interp)));

  base::Vector<u32> div_fixup;
  AppendVop3(div_fixup, 0x35f);
  EXPECT_TRUE(Recompile(base::move(div_fixup)));

  EXPECT_TRUE(Recompile({Vop1(0x50, 254)}));
}

class WaveScope {
 public:
  explicit WaveScope(u32 lanes) : old_(gpu::gcn::HostSubgroupSize()) {
    gpu::gcn::SetHostSubgroupSize(lanes);
  }
  ~WaveScope() { gpu::gcn::SetHostSubgroupSize(old_); }

 private:
  u32 old_;
};

constexpr u32 kDsWrite0 = 0xd8340000, kDsWrite1 = 0x00000000;
constexpr u32 kDsRead0 = 0xd8d80000, kDsRead1 = 0x01000000;

gpu::gcn::LdsBarrierPlan PlanBarriers(base::Vector<u32> code, u32 threads) {
  const gpu::gcn::Program p =
      gpu::gcn::Decode(code.data(), (u32)code.size(), false);
  const base::Vector<u8> reach = gpu::gcn::ComputeReachability(p);
  return gpu::gcn::PlanLdsBarriers(p, reach.data(), threads);
}

bool NoBarriers(const gpu::gcn::LdsBarrierPlan& p) {
  return p.at.empty() && !p.lockstep;
}

TEST(GcnSpirv, Wave64LdsBarriersAreReinsertedOnlyWhereNeeded) {
  const WaveScope split(32);

  const base::Vector<u32> raw{kDsWrite0, kDsWrite1, kDsRead0, kDsRead1,
                              kEndPgm};
  const gpu::gcn::LdsBarrierPlan plan = PlanBarriers(raw, 64);
  ASSERT_EQ(plan.at.size(), 1u);
  EXPECT_EQ(plan.at[0], 1u);
  EXPECT_FALSE(plan.lockstep);

  EXPECT_TRUE(NoBarriers(PlanBarriers(raw, 128)));
  EXPECT_TRUE(NoBarriers(PlanBarriers(raw, 256)));

  EXPECT_TRUE(NoBarriers(PlanBarriers({kDsRead0, kDsRead1, kEndPgm}, 64)));
  EXPECT_TRUE(NoBarriers(PlanBarriers({kDsWrite0, kDsWrite1, kEndPgm}, 64)));

  const WaveScope whole(64);
  EXPECT_TRUE(NoBarriers(PlanBarriers(raw, 64)));
}

TEST(GcnSpirv, PartialWaveGroupsGetLdsBarriers) {
  const WaveScope split(32);
  const base::Vector<u32> raw{kDsWrite0, kDsWrite1, kDsRead0, kDsRead1,
                              kEndPgm};
  for (u32 threads : {33u, 60u, 63u}) {
    const gpu::gcn::LdsBarrierPlan plan = PlanBarriers(raw, threads);
    ASSERT_EQ(plan.at.size(), 1u) << threads;
    EXPECT_EQ(plan.at[0], 1u);
  }
  EXPECT_TRUE(NoBarriers(PlanBarriers(raw, 32)));
}

TEST(GcnSpirv, AliasedImageAccessesAreOrderedOnlyWhenShared) {
  const WaveScope split(32);
  constexpr u32 kImageLoad0 = 0xf0000f00, kImageLoad1 = 0x00020000;
  constexpr u32 kImageStore0 = 0xf0200f00, kImageStore1 = 0x00080004;
  const base::Vector<u32> code{kImageLoad0, kImageLoad1, kImageStore0,
                               kImageStore1, kImageLoad0, kImageLoad1,
                               kEndPgm};
  const gpu::gcn::Program p =
      gpu::gcn::Decode(code.data(), (u32)code.size(), false);
  const base::Vector<u8> reach = gpu::gcn::ComputeReachability(p);
  base::HashMap<u32, u32> bindings;
  bindings[0] = 0;
  bindings[2] = 0;
  bindings[4] = 0;

  const gpu::gcn::LdsBarrierPlan shared =
      gpu::gcn::PlanLdsBarriers(p, reach.data(), 64, &bindings, 1);
  ASSERT_EQ(shared.at.size(), 2u);
  EXPECT_EQ(shared.at[0], 1u);
  EXPECT_EQ(shared.at[1], 2u);
  EXPECT_TRUE(shared.orders_memory);

  const gpu::gcn::LdsBarrierPlan apart =
      gpu::gcn::PlanLdsBarriers(p, reach.data(), 64, &bindings, 0);
  EXPECT_TRUE(NoBarriers(apart));
  EXPECT_FALSE(apart.orders_memory);
}

TEST(GcnSpirv, DescriptorRebuiltInPlaceIsANewResource) {
  constexpr u32 kLoadVsharp = 0xc08c0310;   // s_load_dwordx4 s[24:27], s[2:3]
  constexpr u32 kBufferLoad0 = 0xe0301000;  // buffer_load_dword v1, v0,
  constexpr u32 kBufferLoad1 = 0x80060100;  //   s[24:27], 0 offen
  constexpr u32 kMovS24 = 0xbe980300;       // s_mov_b32 s24, s0
  const base::Vector<u32> code{kLoadVsharp,  kBufferLoad0, kBufferLoad1,
                               kMovS24,      kBufferLoad0, kBufferLoad1,
                               kEndPgm};
  const gpu::gcn::RecompiledCs cs =
      gpu::gcn::RecompileCompute({.cs_code = code.data(),
                                  .num_thread_x = 64,
                                  .num_thread_y = 1,
                                  .num_thread_z = 1,
                                  .user_sgpr = 4,
                                  .tgid_enable = 0,
                                  .lds_dwords = 0});
  ASSERT_TRUE(cs.ok);
  u32 buffers = 0;
  for (const gpu::gcn::CsResource& res : cs.resources)
    buffers += res.kind == 0;
  EXPECT_EQ(buffers, 2u);
}

TEST(GcnSpirv, BranchyWave64LdsSyncsPerDispatchIteration) {
  const WaveScope split(32);
  const base::Vector<u32> code{
      kDsWrite0, kDsWrite1, 0xbf880002, kDsWrite0,
      kDsWrite1, kDsRead0,  kDsRead1,   kEndPgm,
  };
  const gpu::gcn::LdsBarrierPlan plan = PlanBarriers(code, 64);
  EXPECT_TRUE(plan.lockstep);
  ASSERT_EQ(plan.at.size(), 1u);
  EXPECT_EQ(plan.at[0], 3u);
}

TEST(GcnSpirv, OnlyTheEntryBlockIsAUniformPointInABranchyShader) {
  base::Vector<u32> code{
      kDsWrite0, kDsWrite1, 0xbf880002, kDsWrite0,
      kDsWrite1, kDsRead0,  kDsRead1,   kEndPgm,
  };
  const gpu::gcn::Program p =
      gpu::gcn::Decode(code.data(), (u32)code.size(), false);
  const base::Vector<u8> at = gpu::gcn::UniformPoints(p);
  ASSERT_GE(at.size(), 4u);
  EXPECT_TRUE(at[0]);
  EXPECT_TRUE(at[1]);
  EXPECT_FALSE(at[2]);
  EXPECT_FALSE(at[3]);

  const base::Vector<u32> flat{kDsWrite0, kDsWrite1, kDsRead0, kDsRead1,
                               kEndPgm};
  const gpu::gcn::Program fp =
      gpu::gcn::Decode(flat.data(), (u32)flat.size(), false);
  for (u8 u : gpu::gcn::UniformPoints(fp))
    EXPECT_TRUE(u);
}

TEST(GcnSpirv, RejectsNeoOnlyEncodingsInBaseMode) {
  const IsaScope base(gpu::gcn::IsaMode::kBase);
  const u32 sop2_pack = (2u << 30) | (0x32u << 23) | (128u << 8) | 128u;

  EXPECT_FALSE(Recompile({sop2_pack}));
  EXPECT_FALSE(Recompile({(0x17du << 23) | (3u << 8) | 248u}));
  EXPECT_FALSE(Recompile({Vop1(0x01, 248)}));

  base::Vector<u32> literal;
  AppendVop3(literal, 0x103);
  literal.back() = (literal.back() & ~0x1ffu) | 255u;
  EXPECT_FALSE(Recompile(base::move(literal)));
}

TEST(GcnSpirv, BaseVop3OutputModifiersAreNotIgnored) {
  const IsaScope base(gpu::gcn::IsaMode::kBase);
  base::Vector<u32> floating;
  AppendVop3(floating, 0x103);
  floating.back() |= 1u << 27;
  EXPECT_TRUE(Recompile(base::move(floating)));

  base::Vector<u32> cvt_f16;
  AppendVop3(cvt_f16, 0x18a);
  cvt_f16.back() |= 1u << 27;
  AppendVop3(cvt_f16, 0x18b);
  cvt_f16.back() |= 1u << 27;
  EXPECT_TRUE(Recompile(base::move(cvt_f16)));

  base::Vector<u32> integer;
  AppendVop3(integer, 0x169);
  integer.back() |= 1u << 27;
  EXPECT_TRUE(Recompile(base::move(integer)));
}

TEST(GcnSpirv, ComputedJumpsDeclineOnlyOutsideTheProgram) {
  const auto sop1 = [](u32 op, u32 sdst, u32 s0) {
    return (0x17du << 23) | (sdst << 16) | (op << 8) | s0;
  };
  const auto sop2 = [](u32 op, u32 sdst, u32 s0, u32 s1) {
    return (2u << 30) | (op << 23) | (sdst << 16) | (s1 << 8) | s0;
  };
  // s_setpc_b64 / s_rfe_b64 through a pair the program never derives from
  // its own address (user data): code we never saw.
  EXPECT_FALSE(Recompile({sop1(0x20, 0, 2), 0xbf810000}));
  EXPECT_FALSE(Recompile({sop1(0x22, 0, 2), 0xbf810000}));
  // A target computed from s_getpc in another pair is dispatched at run time.
  EXPECT_TRUE(Recompile({sop1(0x1f, 0, 0), sop2(0x00, 2, 0, 8),
                         sop2(0x04, 3, 1, 128), sop1(0x20, 0, 2),
                         0xbf810000}));
}

TEST(GcnSpirv, BaseSeaIslandsCorrectionsAreAcceptedOrRejectedExplicitly) {
  const IsaScope base(gpu::gcn::IsaMode::kBase);

  EXPECT_TRUE(Recompile({Vopc(0x88)}));
  EXPECT_TRUE(Recompile({(0xbu << 28) | (0x10u << 23)}));
  // s_ttracedata (SIMM16 unused) and the s_cbranch_cdbg* debugger branches,
  // which are never taken without a debugger, whatever their offset.
  EXPECT_TRUE(Recompile({0xbf960000}));
  EXPECT_TRUE(Recompile({0xbf960001}));
  EXPECT_TRUE(Recompile({0xbf970001, 0xbe800380}));
  EXPECT_TRUE(Recompile({0xbf9a0001, 0xbe800380}));

  base::Vector<u32> shift64;
  AppendVop3(shift64, 0x161);
  EXPECT_TRUE(Recompile(base::move(shift64)));

  base::Vector<u32> mad64;
  AppendVop3(mad64, 0x176);
  EXPECT_TRUE(Recompile(base::move(mad64)));

  EXPECT_TRUE(Recompile({Vop2(0x07)}));

  base::Vector<u32> div_scale;
  AppendVop3(div_scale, 0x16d);
  EXPECT_TRUE(Recompile(base::move(div_scale)));

  // FLAT runs in a vertex shader too, through the draw's guest address map.
  EXPECT_TRUE(Recompile({
      (0x37u << 26) | (0x0cu << 18),
      2u << 24,
  }));
}

TEST(GcnSpirv, PlansScalarLoadedCbufferDescriptor) {
  const IsaScope base(gpu::gcn::IsaMode::kBase);
  const u32 code[] = {
      0xbeeb03ff, 0x00000002, 0xc08e0104, 0xc28c1d08,
      0xc2d41d00, kEndPgm,    0x5362724f, 0x00726468,
  };
  const u32 user_data[16] = {};
  const auto recompiled = gpu::gcn::Recompile({.vs_code = code,
                                               .ps_code = nullptr,
                                               .vs_user_data = user_data,
                                               .ps_user_data = user_data});

  ASSERT_TRUE(recompiled.ok);
  ASSERT_EQ(recompiled.vs_cbufs.size(), 2u);
  EXPECT_EQ(recompiled.vs_cbufs[1].ud_sgpr, 28u);
  EXPECT_FALSE(recompiled.vs_cbufs[1].pointer);
  EXPECT_EQ(recompiled.vs_cbufs[1].num_dwords, 12u);
}

TEST(GcnSpirv, SeedsPixelPositionFromFragCoord) {
  const IsaScope base(gpu::gcn::IsaMode::kBase);
  const u32 vs[4096] = {kEndPgm};
  const u32 ps[4096] = {
      0x7e080f02, 0x7e0a0f03, 0xf800000f, 0x07060504, kEndPgm,
  };
  const u32 user_data[16] = {};
  const u32 ps_input_ena = (1u << 1) | (1u << 8) | (1u << 9);

  const auto recompiled = gpu::gcn::Recompile({.vs_code = vs,
                                               .ps_code = ps,
                                               .vs_user_data = user_data,
                                               .ps_user_data = user_data,
                                               .ps_input_ena = ps_input_ena});

  ASSERT_TRUE(recompiled.ok);
  EXPECT_TRUE(HasBuiltin(recompiled.fs_spirv, 15));
}

// A depth-only alpha test: lanes the compare drops from EXEC are not valid at
// "exp null done vm", so the pixel is discarded although nothing is exported.
TEST(GcnSpirv, NullExportWithValidMaskDiscardsInactiveLanes) {
  constexpr u32 kOpKill = 252;
  const IsaScope base(gpu::gcn::IsaMode::kBase);
  const u32 vs[4096] = {kEndPgm};
  const u32 user_data[16] = {};
  const u32 ps_input_ena = 1u << 1;
  // v_cmpx_gt_f32 vcc, 0.5, v0; exp null [off x4] done vm
  const u32 with_vm[4096] = {0x7c2800f0, 0xf8001890, 0, kEndPgm};
  const auto killed = gpu::gcn::Recompile({.vs_code = vs,
                                           .ps_code = with_vm,
                                           .vs_user_data = user_data,
                                           .ps_user_data = user_data,
                                           .ps_input_ena = ps_input_ena});
  ASSERT_TRUE(killed.ok);
  EXPECT_TRUE(HasOp(killed.fs_spirv, kOpKill));
  // Without vm the exec mask is not the valid mask: nothing is discarded.
  const u32 no_vm[4096] = {0x7c2800f0, 0xf8000890, 0, kEndPgm};
  const auto kept = gpu::gcn::Recompile({.vs_code = vs,
                                         .ps_code = no_vm,
                                         .vs_user_data = user_data,
                                         .ps_user_data = user_data,
                                         .ps_input_ena = ps_input_ena});
  ASSERT_TRUE(kept.ok);
  EXPECT_FALSE(HasOp(kept.fs_spirv, kOpKill));
}

bool HasDecoration(const base::Vector<u32>& spirv, u32 decoration) {
  for (size_t i = 5; i < spirv.size();) {
    const u32 word_count = spirv[i] >> 16;
    if (!word_count || i + word_count > spirv.size())
      return false;
    if ((spirv[i] & 0xFFFF) == 71 && word_count >= 3 &&
        spirv[i + 2] == decoration)
      return true;
    i += word_count;
  }
  return false;
}

// A parameter the PS reads both flat (P0) and per vertex (P10, passthrough
// mode) must not leave the VS as a Flat output: the per-vertex input would
// then see the provoking vertex's value at all three vertices.
TEST(GcnSpirv, PerVertexReadParameterIsNotAFlatOutput) {
  constexpr u32 kFlat = 14;
  const IsaScope base(gpu::gcn::IsaMode::kBase);
  // exp param0 v0, v0, v0, v0 done
  const u32 vs[4096] = {0xf800020f, 0, kEndPgm};
  const u32 user_data[16] = {};
  u32 cntl[32] = {};
  cntl[0] = 0x420;  // FLAT_SHADE | OFFSET[5]: passthrough
  // v_interp_mov_f32 v1, p0, attr0.x; [v_interp_mov_f32 v0, p10, attr0.x;]
  // exp mrt0 v0, v1, v0, v0 done vm
  const u32 per_vertex[4096] = {0xc8060002, 0xc8020000, 0xf800180f,
                                0x00000100, kEndPgm};
  const auto pv = gpu::gcn::Recompile({.vs_code = vs,
                                       .ps_code = per_vertex,
                                       .vs_user_data = user_data,
                                       .ps_user_data = user_data,
                                       .ps_input_ena = 0x2,
                                       .ps_in_cntl = cntl,
                                       .ps_num_interp = 1});
  ASSERT_TRUE(pv.ok);
  EXPECT_FALSE(HasDecoration(pv.vs_spirv, kFlat));
  const u32 flat_only[4096] = {0xc8060002, 0xf800180f, 0x00000101, kEndPgm};
  const auto flat = gpu::gcn::Recompile({.vs_code = vs,
                                         .ps_code = flat_only,
                                         .vs_user_data = user_data,
                                         .ps_user_data = user_data,
                                         .ps_input_ena = 0x2,
                                         .ps_in_cntl = cntl,
                                         .ps_num_interp = 1});
  ASSERT_TRUE(flat.ok);
  EXPECT_TRUE(HasDecoration(flat.vs_spirv, kFlat));
}

}  // namespace

