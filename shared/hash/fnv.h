// FNV-1a 64-bit hashing for cache keys and fingerprints. Not for security.
#pragma once

#include "base/arch.h"

#include <cstddef>

namespace hash {

inline constexpr u64 kFnvOffset = 0xcbf29ce484222325ull;
inline constexpr u64 kFnvPrime = 0x100000001b3ull;

inline u64 Fnv1a64(const void* data, size_t size, u64 seed = kFnvOffset) {
  const auto* bytes = static_cast<const u8*>(data);
  u64 h = seed;
  for (size_t i = 0; i < size; ++i) {
    h ^= bytes[i];
    h *= kFnvPrime;
  }
  return h;
}

inline u64 Fnv1a64Mix(u64 h, u64 value) {
  h ^= value;
  h *= kFnvPrime;
  return h;
}

}  // namespace hash
