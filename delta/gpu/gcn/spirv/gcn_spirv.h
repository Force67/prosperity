#pragma once

#include "base/arch.h"
#include "base/containers/hash_map.h"

#include "gpu/gcn/gcn_translate.h"

namespace gpu::gcn {

struct LdsBarrierPlan {
  base::Vector<u32> at;
  bool lockstep = false;
  bool orders_memory = false;
};
LdsBarrierPlan PlanLdsBarriers(const Program& program,
                               const u8* reachable,
                               u32 threads_per_group,
                               const base::HashMap<u32, u32>* bindings =
                                   nullptr,
                               u64 shared_mask = 0);

base::Vector<u8> UniformPoints(const Program& program);

bool RecompileSpirv(const GfxShaderInputs& in, Recompiled& r);

bool RecompileComputeSpirv(const CsShaderInputs& in, RecompiledCs& r);

}  // namespace gpu::gcn
