#pragma once

// SPIR-V for the renderer's own compute passes (detiling, mesh and dispatch
// argument setup, index conversion, predicates, word merges). Built with the
// translator's emitter, but they run no guest code.

#include "base/arch.h"
#include "base/containers/vector.h"

namespace gpu::gcn {

struct ImageTilingParams {
  u32 width, height, words, table, mask;
  u32 tiled_offset, tiled_stride, linear_offset, pitch, linear_stride;
  u32 detile, elem_bytes;
  u32 packed;
  u32 depth16;
  u32 pack11;
};

base::Vector<u32> BuildImageTilingShader();

base::Vector<u32> BuildMeshIndirectShader();
base::Vector<u32> BuildDispatchArgsShader();
// Zeroes the instance count of an indirect draw whose vertex/index count,
// instance count or their product exceeds the push-constant limits.
base::Vector<u32> BuildDrawArgsGuardShader();

enum class IndexConversionMode { kDirect, kIndirect, kIndirectStrided };
constexpr u32 kIndexConversionGroups = 2048;
base::Vector<u32> BuildIndexConversionShader(
    u32 index_type,
    bool quads,
    IndexConversionMode mode = IndexConversionMode::kDirect);

base::Vector<u32> BuildClearPredicateShader();

// Publishes a dispatch's result word by word: where result != shadow (the
// staged bytes before the dispatch) the word goes to guest, elsewhere the
// result adopts the guest's word; the shadow then holds what guest holds.
// Push constants: the word offsets of result, shadow and guest, then the
// word count.
constexpr u32 kWordMergeGroup = 64;
base::Vector<u32> BuildWordMergeShader();

}  // namespace gpu::gcn
