// GPU execution tests for FLAT in PS4 compute shaders, driven through the PS4
// dispatch (gpu::ps4::DispatchCompute from register state), which has to find
// the guest memory FLAT reaches on its own: nothing here fills the
// ComputeInfo's guest memory ranges.
//
// Guest memory is one mapping in the PS4 GPU address range. Each test uses a
// slot of it: code at the start, a data chunk whose address the user data
// passes, and a far chunk only reachable through a pointer loaded from memory.

#include <gtest/gtest.h>
#include <signal.h>
#include <sys/mman.h>

#include <algorithm>
#include <cstring>

#include "base/containers/vector.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/ps4/compute_dispatch.h"
#include "gpu/ps4/liverpool.h"
#include "gpu/render/compute/compute.h"
#include "gpu/render/frame.h"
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

constexpr u32 kLanes = 64;
constexpr u64 kChunk = 64 * 1024;
constexpr u64 kSlotBytes = 8 * kChunk;
constexpr u32 kSlots = 16;
constexpr u64 kDataOffset = kChunk;    // seeded through user data
constexpr u64 kFarOffset = 4 * kChunk;  // reached through a loaded pointer

// Byte offsets inside a data area.
constexpr u32 kInputs = 0;
constexpr u32 kStores = 1024;
constexpr u32 kCounter = 2048;
constexpr u32 kReturns = 3072;
constexpr u32 kLoaded = 4096;

// The GFX7 encodings these kernels need.
struct Asm {
  base::Vector<u32> w;
  void Vop1(u32 op, u32 vdst, u32 src0) {
    w.push_back((0x3fu << 25) | (vdst << 17) | (op << 9) | src0);
  }
  void Vop2(u32 op, u32 vdst, u32 src0, u32 vsrc1) {
    w.push_back((op << 25) | (vdst << 17) | (vsrc1 << 9) | src0);
  }
  void MovV(u32 vdst, u32 src) { Vop1(0x01, vdst, src); }
  // v[vdst:vdst+1] = v[vsrc:vsrc+1] + imm (v_add_i32, v_addc_u32).
  void Add64Imm(u32 vdst, u32 vsrc, u32 imm) {
    Vop2(0x25, vdst, 255, vsrc);
    w.push_back(imm);
    Vop2(0x28, vdst + 1, 128, vsrc + 1);
  }
  // v[vdst:vdst+1] = v[vsrc:vsrc+1] + v1 (the lane's byte offset).
  void Add64Lane(u32 vdst, u32 vsrc) {
    Vop2(0x25, vdst, 256 + vsrc, 1);
    Vop2(0x28, vdst + 1, 128, vsrc + 1);
  }
  void Flat(u32 op, u32 addr, u32 data, u32 vdst, bool glc = false) {
    w.push_back((0x37u << 26) | (op << 18) | (u32(glc) << 16));
    w.push_back(addr | (data << 8) | (vdst << 24));
  }
  void LoadDword(u32 vdst, u32 addr) { Flat(0x0c, addr, 0, vdst); }
  void LoadDwordx2(u32 vdst, u32 addr) { Flat(0x0d, addr, 0, vdst); }
  void StoreDword(u32 addr, u32 data) { Flat(0x1c, addr, data, 0); }
  void AtomicAddReturn(u32 vdst, u32 addr, u32 data) {
    Flat(0x32, addr, data, vdst, true);
  }
  void Wait() { w.push_back(0xbf8c0070); }  // vmcnt(0) lgkmcnt(0)
  // v1 = lane * 4; v[2:3] = s[0:1]; v25 = 1.
  void Prologue() {
    Vop2(0x1a, 1, 0x82, 0);  // v_lshlrev_b32 v1, 2, v0
    MovV(2, 0);
    MovV(3, 1);
    MovV(25, 0x81);
  }
  // With v[base:base+1] a data area: loads its input of the lane into v10,
  // stores v10 + 1 to its stores, adds 1 to its counter and stores what the
  // add returned to its returns. Uses v[10:24].
  void Exercise(u32 base) {
    Add64Lane(12, base);
    LoadDword(10, 12);
    Wait();
    Vop2(0x25, 11, 0x81, 10);  // v_add_i32 v11, vcc, 1, v10
    Add64Imm(14, 12, kStores);
    StoreDword(14, 11);
    Add64Imm(16, base, kCounter);
    AtomicAddReturn(24, 16, 25);
    Wait();
    Add64Imm(18, 12, kReturns);
    StoreDword(18, 24);
  }
  void End() { w.push_back(0xbf810000); }
};

void HandleFault(int, siginfo_t* si, void*) {
  if (!host_memory::HandleWriteFault(reinterpret_cast<uintptr_t>(si->si_addr)))
    std::abort();
}

// Guest memory in the PS4 GPU address range, as titles map it.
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
    fault.sa_sigaction = HandleFault;
    sigaction(SIGSEGV, &fault, nullptr);
    return static_cast<u8*>(host_memory::AllocMem(
        reinterpret_cast<void*>(0x1360000000ull), kSlotBytes * kSlots,
        host_memory::PageProtection::kW,
        host_memory::AllocationType::kReservecommit));
  }();
  return memory;
}

u32 g_next_slot = 0;

struct Slot {
  u8* base = nullptr;
  u32* code = nullptr;
  u8* data = nullptr;
  u8* far = nullptr;
};

Slot NextSlot() {
  u8* memory = Memory();
  if (!memory || g_next_slot >= kSlots)
    return {};
  Slot s;
  s.base = memory + kSlotBytes * g_next_slot++;
  s.code = reinterpret_cast<u32*>(s.base);
  s.data = s.base + kDataOffset;
  s.far = s.base + kFarOffset;
  return s;
}

u32* Words(u8* area, u32 offset) {
  return reinterpret_cast<u32*>(area + offset);
}

u32 Input(u32 lane) {
  return lane * 0x01010101u ^ 0x5a5a0000u;
}

void FillArea(u8* area) {
  for (u32 lane = 0; lane < kLanes; lane++) {
    Words(area, kInputs)[lane] = Input(lane);
    Words(area, kStores)[lane] = 0xcdcdcdcd;
    Words(area, kReturns)[lane] = 0xcdcdcdcd;
    Words(area, kLoaded)[lane] = 0xcdcdcdcd;
  }
  Words(area, kCounter)[0] = 1000;
}

// Runs `program` at the slot's code through the PS4 dispatch, one 64-lane
// group, with `user_data` in its user SGPRs.
bool Dispatch(const Slot& slot,
              const Asm& program,
              const base::Vector<u32>& user_data) {
  std::memset(slot.code, 0, 4096);
  std::memcpy(slot.code, program.w.data(), program.w.size() * 4);
  const u32 user_sgpr = static_cast<u32>(user_data.size());
  const auto previous_isa = gpu::gcn::DefaultIsaMode();
  gpu::gcn::SetDefaultIsaMode(gpu::gcn::IsaMode::kBase);
  const gpu::gcn::RecompiledCs probe =
      gpu::gcn::RecompileCompute({.cs_code = slot.code,
                                  .num_thread_x = kLanes,
                                  .num_thread_y = 1,
                                  .num_thread_z = 1,
                                  .user_sgpr = user_sgpr,
                                  .tgid_enable = 0,
                                  .lds_dwords = 0});
  EXPECT_TRUE(probe.ok);
  EXPECT_GE(probe.guest_memory_binding, 0);
  if (probe.ok) {
    auto& renderer = gpu::render::DefaultRenderer();
    gpu::Regs regs;
    const u64 pc = reinterpret_cast<u64>(slot.code);
    regs[gpu::mmCOMPUTE_PGM_LO] = static_cast<u32>(pc >> 8);
    regs[gpu::mmCOMPUTE_PGM_HI] = static_cast<u32>(pc >> 40);
    regs[gpu::mmCOMPUTE_NUM_THREAD_X] = kLanes;
    regs[gpu::mmCOMPUTE_NUM_THREAD_Y] = 1;
    regs[gpu::mmCOMPUTE_NUM_THREAD_Z] = 1;
    regs[gpu::mmCOMPUTE_PGM_RSRC2] = user_sgpr << 1;
    for (u32 i = 0; i < user_sgpr; i++)
      regs[gpu::mmCOMPUTE_USER_DATA_0 + i] = user_data[i];
    gpu::render::BeginFrame(renderer);
    const u32 groups[] = {1, 1, 1, 1};
    gpu::ps4::DispatchCompute(renderer, regs, groups, 4);
  }
  gpu::gcn::SetDefaultIsaMode(previous_isa);
  auto& renderer = gpu::render::DefaultRenderer();
  return probe.ok && gpu::render::FlushCsWrites(renderer) &&
         gpu::render::SettleGuestWrites(0, ~0ull >> 1, "test");
}

base::Vector<u32> Pointer(const void* p) {
  const u64 address = reinterpret_cast<u64>(p);
  return {static_cast<u32>(address), static_cast<u32>(address >> 32)};
}

// The area's loads, stores and atomic all took effect for every lane.
void ExpectExercised(u8* area, u32 counter_before, const char* what) {
  for (u32 lane = 0; lane < kLanes; lane++)
    EXPECT_EQ(Words(area, kStores)[lane], Input(lane) + 1)
        << what << " lane " << lane;
  EXPECT_EQ(Words(area, kCounter)[0], counter_before + kLanes) << what;
  base::Vector<u32> returns(Words(area, kReturns),
                            Words(area, kReturns) + kLanes);
  std::sort(returns.begin(), returns.end());
  for (u32 lane = 0; lane < kLanes; lane++)
    EXPECT_EQ(returns[lane], counter_before + lane) << what;
}

bool DeviceReady() {
  options::Init();
  return gpu::render::Init(gpu::render::DefaultRenderer());
}

#define REQUIRE_DEVICE()  \
  if (!DeviceReady())     \
  GTEST_SKIP() << "A Vulkan device is required"

// A shader with no buffer resource at all, FLAT through the pointer its user
// data passes: the dispatch must still run, with that memory in reach.
TEST(GcnExecFlatCs, ReachesMemoryAtUserDataPointers) {
  REQUIRE_DEVICE();
  const Slot slot = NextSlot();
  ASSERT_TRUE(slot.base);
  FillArea(slot.data);
  Asm a;
  a.Prologue();
  a.Exercise(2);
  a.End();
  ASSERT_TRUE(Dispatch(slot, a, Pointer(slot.data)));
  ExpectExercised(slot.data, 1000, "user data pointer");
}

// A pointer that isn't the first user data pair, past other user data.
TEST(GcnExecFlatCs, FindsPointersAnywhereInUserData) {
  REQUIRE_DEVICE();
  const Slot slot = NextSlot();
  ASSERT_TRUE(slot.base);
  FillArea(slot.data);
  Asm a;
  a.Vop2(0x1a, 1, 0x82, 0);
  a.MovV(2, 3);  // v[2:3] = s[3:4]
  a.MovV(3, 4);
  a.MovV(25, 0x81);
  a.Exercise(2);
  a.End();
  base::Vector<u32> user_data = {7, 0xffffffff, 0x12345678};
  for (u32 word : Pointer(slot.data))
    user_data.push_back(word);
  user_data.push_back(0);
  ASSERT_TRUE(Dispatch(slot, a, user_data));
  ExpectExercised(slot.data, 1000, "later user data pointer");
}

// FLAT through a pointer FLAT loaded from memory: its chunk was never named
// to the dispatch, so the first dispatch misses it (loads read 0, stores and
// atomics drop) and reports the miss; the next dispatch reaches it.
TEST(GcnExecFlatCs, PointerLoadedFromMemoryMissesThenHits) {
  REQUIRE_DEVICE();
  const Slot slot = NextSlot();
  ASSERT_TRUE(slot.base);
  FillArea(slot.data);
  FillArea(slot.far);
  std::memcpy(slot.data, Pointer(slot.far).data(), 8);
  Asm a;
  a.Prologue();
  a.LoadDwordx2(30, 2);  // v[30:31] = the far pointer
  a.Wait();
  a.Exercise(30);
  // What the lane loaded through it, kept where the dispatch can reach.
  a.Add64Lane(32, 2);
  a.Add64Imm(34, 32, kLoaded);
  a.StoreDword(34, 10);
  a.End();

  ASSERT_TRUE(Dispatch(slot, a, Pointer(slot.data)));
  for (u32 lane = 0; lane < kLanes; lane++) {
    EXPECT_EQ(Words(slot.data, kLoaded)[lane], 0u) << "lane " << lane;
    EXPECT_EQ(Words(slot.far, kStores)[lane], 0xcdcdcdcdu) << "lane " << lane;
  }
  EXPECT_EQ(Words(slot.far, kCounter)[0], 1000u);

  ASSERT_TRUE(Dispatch(slot, a, Pointer(slot.data)));
  for (u32 lane = 0; lane < kLanes; lane++)
    EXPECT_EQ(Words(slot.data, kLoaded)[lane], Input(lane))
        << "lane " << lane;
  ExpectExercised(slot.far, 1000, "loaded pointer, second dispatch");
}

// The pointer comes from a scalar load (s_load_dwordx2) of a table the user
// data points at, the usual shape of a compiler's pointer tables; the table
// is a buffer resource of the dispatch and FLAT reaches memory beside it.
TEST(GcnExecFlatCs, PointerFromScalarLoadedTable) {
  REQUIRE_DEVICE();
  const Slot slot = NextSlot();
  ASSERT_TRUE(slot.base);
  FillArea(slot.far);
  u32* table = Words(slot.data, 0);
  std::memcpy(table, Pointer(slot.far).data(), 8);
  Asm a;
  a.w.push_back(0xc0420100);  // s_load_dwordx2 s[4:5], s[0:1], 0
  a.Wait();
  a.Vop2(0x1a, 1, 0x82, 0);
  a.MovV(2, 4);
  a.MovV(3, 5);
  a.MovV(25, 0x81);
  a.Exercise(2);
  a.End();
  ASSERT_TRUE(Dispatch(slot, a, Pointer(table)));
  if (Words(slot.far, kCounter)[0] == 1000)  // missed once: learned now
    ASSERT_TRUE(Dispatch(slot, a, Pointer(table)));
  else
    ExpectExercised(slot.far, 1000, "scalar-loaded pointer");
  for (u32 lane = 0; lane < kLanes; lane++)
    EXPECT_EQ(Words(slot.far, kStores)[lane], Input(lane) + 1)
        << "lane " << lane;
}

// FLAT keeps each mapping's protection: a read-only guest mapping serves
// loads, and stores into it are not published to guest memory.
TEST(GcnExecFlatCs, ReadOnlyMappingServesLoadsAndKeepsItsBytes) {
  REQUIRE_DEVICE();
  const Slot slot = NextSlot();
  ASSERT_TRUE(slot.base);
  FillArea(slot.data);
  void* mapped = mmap(reinterpret_cast<void*>(0x1380000000ull), kChunk,
                      PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  ASSERT_EQ(mapped, reinterpret_cast<void*>(0x1380000000ull));
  auto* readonly = static_cast<u8*>(mapped);
  FillArea(readonly);
  ASSERT_EQ(mprotect(readonly, kChunk, PROT_READ), 0);
  Asm a;
  a.Prologue();
  a.MovV(4, 2);  // v[4:5] = s[2:3]
  a.MovV(5, 3);
  a.Add64Lane(12, 4);
  a.LoadDword(10, 12);
  a.Wait();
  a.Add64Lane(14, 2);
  a.Add64Imm(16, 14, kStores);
  a.StoreDword(16, 10);
  a.Add64Imm(18, 12, kStores);
  a.StoreDword(18, 10);
  a.End();
  base::Vector<u32> user_data = Pointer(slot.data);
  for (u32 word : Pointer(readonly))
    user_data.push_back(word);
  ASSERT_TRUE(Dispatch(slot, a, user_data));
  for (u32 lane = 0; lane < kLanes; lane++) {
    EXPECT_EQ(Words(slot.data, kStores)[lane], Input(lane)) << "lane " << lane;
    EXPECT_EQ(Words(readonly, kStores)[lane], 0xcdcdcdcdu) << "lane " << lane;
  }
}

}  // namespace
