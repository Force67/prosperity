#pragma once

// Translator knobs the GCN and RDNA front ends both read. One definition each,
// so the two front ends cannot drift apart in type or default.

#include "base/arch.h"
#include "options/options.h"

namespace gpu {

DELTA_OPTION_INLINE(u32, kCfgMaxIter, "DELTA_GPU_CFG_MAXITER", 16384);
DELTA_OPTION_INLINE(bool, kStructuredCfg, "DELTA_GPU_STRUCTURED_CFG", true);
DELTA_OPTION_INLINE(bool, kGpuSpirvNoopt, "DELTA_GPU_SPIRV_NOOPT", false);
DELTA_OPTION_INLINE(bool, kGpuShtrace, "DELTA_GPU_SHTRACE", false);
DELTA_OPTION_INLINE(bool, kGpuSpirvCfg, "DELTA_GPU_SPIRV_CFG", false);
DELTA_OPTION_INLINE(int, kGpuPstex, "DELTA_GPU_PSTEX", 0);
DELTA_OPTION_INLINE(bool, kGpuNokill, "DELTA_GPU_NOKILL", false);
DELTA_OPTION_INLINE(const char*, kSpvDump, "DELTA_GPU_SPVDUMP", nullptr);
DELTA_OPTION_INLINE(u32, kGpuPsVgpr, "DELTA_GPU_PSVGPR", 0);
DELTA_OPTION_INLINE(bool, kAgcTrace, "DELTA_AGC_TRACE", false);
// Compute stores also mark their dword in the range's staged shadow, so a
// write-back publishes exactly the dwords the dispatches wrote.
DELTA_OPTION_INLINE(bool, kCsWriteMask, "DELTA_GPU_CS_WRITE_MASK", false);

}  // namespace gpu
