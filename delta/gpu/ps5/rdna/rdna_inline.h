#pragma once

/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "base/arch.h"

#include "base/containers/vector.h"
#include "base/memory/shared_pointer.h"
#include "gpu/gcn/gcn_decode.h"

namespace gpu::rdna {

// s_swappc_b64 calls whose target pair is copied from user data, with each
// callee spliced in at its call site and its s_setpc_b64 returns turned into
// branches back to the caller.
struct InlinedCalls {
  struct Callee {
    const u32* code = nullptr;
    u32 dwords = 0;
    u64 hash = 0;
  };
  bool ok = false;
  gpu::gcn::Program program;
  u64 hash = 0;
  // User-data dwords read as call targets.
  base::Vector<u32> sources;
  base::Vector<Callee> callees;
};

bool HasIndirectCalls(const gpu::gcn::Program& program);

InlinedCalls InlineCalls(const gpu::gcn::Program& program,
                         const u32* user_data,
                         u32 user_sgprs,
                         u32 user_sgpr_base = 0);

// CachedReachableProgram with its calls inlined for this user data, or the
// plain program when it makes none or one can't be resolved. `calls_hash`
// covers the call targets and callee code, 0 when nothing was inlined.
base::SharedPointer<const gpu::gcn::Program> CachedInlinedProgram(
    const u32* code,
    u32 max_dwords,
    const u32* user_data,
    u32 user_sgprs,
    u32 user_sgpr_base = 0,
    u64* calls_hash = nullptr);

}  // namespace gpu::rdna
