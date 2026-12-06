/*
 * PS4Delta : PS4/PS5 emulation and research project
 */
#pragma once

// DELTA_READ_WATCH=<hex addr>[:<hex size>] logs every file read whose
// destination overlaps that guest range, from whichever path filled it (read,
// pread, AIO, APR), with the file, offset and result. "all" logs every read.
// Answers "where did the bytes in this buffer come from" when loaded data turns
// out wrong.

#include "base/arch.h"

namespace kern::probe {

// Whether any watch is set: callers skip gathering details when not.
bool ReadWatching();

void NoteFileRead(const char* how,
                  const char* path,
                  i64 offset,
                  const void* dst,
                  u64 size,
                  i64 result);

}  // namespace kern::probe
