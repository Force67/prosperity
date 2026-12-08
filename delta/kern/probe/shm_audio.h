/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

// Shared-memory audio diagnostics, all off by default:
//   DELTA_SHM_AUDIO_TRACE=1        log shm_open/ftruncate/mmap for matching
//   names DELTA_SHM_AUDIO_FILTER=<sub>   name substring to match (default
//   "shm_") DELTA_SHM_AUDIO_DUMP=<dir>     periodically snapshot every matching
//   region DELTA_SHM_AUDIO_DUMP_MS/N/MAX  period (10 ms), count (400), byte cap
//   (1 MiB) DELTA_SHM_AUDIO_POISON=<byte>  fill matching regions on first map
//   DELTA_SHM_AUDIO_PROBE=<us>     act as the AudioOut consumer and log peaks
// Snapshots append to <dir>/<name>.bin, indexed in <dir>/index.txt.

#include "base/arch.h"
#include "base/strings/xstring.h"

namespace kern::probe {

void ShmAudioTrace(const char* op,
                   const base::String& name,
                   const void* base,
                   size_t size,
                   size_t off);
void ShmAudioPoison(const base::String& name, u8* base, size_t size);
// Starts the dumper and the consumer probe once, if either is enabled.
void ShmAudioStart();

}  // namespace kern::probe
