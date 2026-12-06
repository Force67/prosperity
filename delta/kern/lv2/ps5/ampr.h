#pragma once

/*
 * PS4Delta : PS4/PS5 emulation and research project
 *
 * The AMPR coprocessor queues shared by APR (sys_apr.cc) and AMM
 * (/dev/a53mm): one worker per queue runs command buffers in order, and a
 * tracked submission completes into an id the guest waits on.
 */

#include "base/arch.h"

namespace kern {

// Runs one command buffer; returns 0 or an SCE_AMPR_ERROR code, and on failure
// sets `*err_dw` to the dword index of the failing command.
using AmprExecute = int (*)(const u32* cmd, u32 ndw, u32* err_dw);

// Queues 1..6 are APR's priorities; AMM uses kAmmQueueBase + 0..2.
constexpr u32 kAmmQueueBase = 7;

// Runs a command both buffer kinds share (waits, writes, events, nop); returns
// SCE_AMPR_ERROR_INVALID_OPCODE for any other.
int AmprCommonCommand(const u32* cmd, u32 ndw);

// Queues `cmd` on `queue`. With `track`, writes the completion id to `*id`;
// `result` (may be null) receives {result, errorOffset} at the wait.
int AmprEnqueue(AmprExecute exec,
                const u32* cmd,
                u32 ndw,
                u32 queue,
                bool track,
                u32* result,
                u32* id);

// Blocks until the tracked submission `id` completes, then frees the id.
int AmprWait(u32 id);

}  // namespace kern
