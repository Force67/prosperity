#pragma once

/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "base/arch.h"

#include "gpu/gcn/gcn_translate.h"

namespace gpu::rdna {

u32 ComputeCodeDwords(const u32* code);

// What an RDNA compute shader is translated from.
struct CsShaderInputs {
  const u32* cs_code = nullptr;
  u32 num_thread_x = 1;
  u32 num_thread_y = 1;
  u32 num_thread_z = 1;
  u32 user_sgpr = 0;
  u32 tgid_enable = 0;
  u32 lds_dwords = 0;
  bool trap_present = false;
  bool wave32 = false;
  u64 native_mask = 0;
  u64 uint_mask = 0;
  // Buffer bindings to address at run time (see PlanResources).
  u64 runtime_mask = 0;
  bool plan_only = false;
  base::Vector<u32> formats;
  const u32* user_data = nullptr;
  u32 scratch_lane_bytes = 0;
  u32 vgprs = 256;
};

gpu::gcn::RecompiledCs RecompileCompute(const CsShaderInputs& in);

}  // namespace gpu::rdna
