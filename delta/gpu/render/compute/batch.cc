/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "gpu/render/compute/internal.h"

#include <cstdio>

#include "base/algorithm.h"
#include "base/containers/array.h"
#include "base/logging.h"
#include "base/math/value_bounds.h"
#include "base/memory/move.h"
#include "base/strings/format.h"
#include "base/threading/lock_guard.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/guest_memory.h"
#include "gpu/guest_page_table.h"
#include "gpu/render/frame.h"
#include "gpu/render/debug/gpu_timeline.h"
#include "gpu/render/image/render_target.h"
#include "gpu/render/renderer_state.h"
#include "guest/session.h"
#include "profile/profile.h"

// Batch span timestamps; dispatch spans use the slots below, two each.
constexpr u32 kBatchStampFirst = 256;

namespace gpu::render::cs {


void NotePendingGuestWrite(u64 base, u64 end) {
  g_cs.pending_guest_writes.push_back({base, end, g_cs.batch_id});
  GuestPages().AddPendingWrite(base, end, 1);
}
DELTA_OPTION(u32, kCsHeavyUs, "DELTA_GPU_CS_ISOLATE_HEAVY", 4000);


void MarkPending(CsRange& e) {
  if (!e.pending_batch)
    g_cs.pending.push_back(&e);
  e.pending_batch = true;
  e.batch_id = g_cs.batch_open ? g_cs.batch_id : g_cs.batch_next_id;
}

bool CsBatchInit() {
  if (g_cs.batches[0].list)
    return true;
  for (auto& b : g_cs.batches) {
    b.list = Device().CreateCommandList();
    if (b.list && kCsListProf)
      b.list->SetProfileTag(2);
    if (!b.list)
      return false;
#if defined(DELTA_TRACY)
    constexpr bool kTimeline = true;
#else
    constexpr bool kTimeline = false;
#endif
    if ((kCsSyncReport || kTimeline) && Device().caps().timestamps)
      b.timestamps = Device().CreateTimestampPool(kBatchStampFirst + 2);
  }
  g_cs.list = g_cs.batches[0].list;
  return true;
}

void CsBatchLogDispatches(const CsBatch& b) {
  for (const auto& d : b.log) {
    base::String res;
    for (u32 i = 0; i < d.num_res && i < BatchedDispatch::kLoggedRes; i++)
      base::FormatTo(res, " [{}]{:#x}+{:#x}{}{}", i,
                     (unsigned long)d.res_base[i], (unsigned long)d.res_size[i],
                     (d.res_img >> i) & 1 ? " img" : " buf",
                     (d.res_write >> i) & 1 ? " w" : "");
    BASE_LOGI("gpuvk", "  batched cs={:#x} groups=[{} {} {}] res={}{}",
              (unsigned long)d.cs_addr, d.groups[0], d.groups[1], d.groups[2],
              d.num_res, res.c_str());
  }
}

void CsBatchLogFault(const CsBatch& b, const char* what) {
  BASE_LOGI("gpuvk", "cs batch DEVICE FAULT: {} failed id={} n={}", what,
            (unsigned long long)b.id, b.count);
  CsBatchLogDispatches(b);
  Device().ReportDeviceLoss();
  g_cs.failed = true;
}

// Log the pending work before a driver watchdog can reset the device.
bool CsBatchWaitSubmission(const CsBatch& b) {
  constexpr u64 kSecond = 1'000'000'000ull;
  if (Device().Wait(b.submission, kSecond))
    return true;
  BASE_LOGW("gpuvk", "cs batch id={} n={} still pending after 1 s",
            (unsigned long long)b.id, b.count);
  CsBatchLogDispatches(b);
  if (Device().Wait(b.submission, 9 * kSecond))
    return true;
  BASE_LOGW("gpuvk", "cs batch id={} n={} not done after 10 s",
            (unsigned long long)b.id, b.count);
  // The driver may never report the hang as a lost device: name the last
  // checkpoints the queue passed now.
  Device().ReportDeviceLoss();
  return Device().Wait(b.submission);
}

void CsBatchFinalize(CsBatch& b) {
  if (b.timestamps && !b.log.empty()) {
    base::Array<u64, 256> stamps{};
    base::Array<bool, 128> valid{};
    const u32 count = base::Min<u32>(static_cast<u32>(b.log.size()), 128);
    for (u32 i = 0; i < count; ++i)
      valid[i] =
          b.log[i].stamped &&
          Device().ReadTimestamps(b.timestamps, i * 2, 2, &stamps[i * 2]);
    const rhi::Caps& caps = Device().caps();
    const u64 mask = UINT64_MAX >> (64 - caps.timestamp_bits);
    const auto elapsed_ns = [&](u32 i) {
      return ((stamps[i * 2 + 1] - stamps[i * 2]) & mask) *
             caps.timestamp_period_ns;
    };
    for (u32 i = 0; i < count; ++i) {
      if (b.log[i].traced) {
        timeline::Time(b.log[i].query, valid[i] ? stamps[i * 2] : 0);
        timeline::Time(b.log[i].query + 1, valid[i] ? stamps[i * 2 + 1] : 0);
      }
      if (!valid[i])
        continue;
      if (kCsHeavyUs) {
        if (elapsed_ns(i) > kCsHeavyUs * 1000.0)
          g_cs.heavy.insert(b.log[i].cs_addr);
        else
          g_cs.heavy.erase(b.log[i].cs_addr);
      }
      if (CsSyncReporting()) {
        if (kCsHeavyUs && elapsed_ns(i) > kCsHeavyUs * 1000.0)
          BASE_LOGI("gpuvk", "slow cs={:#x} groups=[{} {} {}] {} us",
                    b.log[i].cs_addr, b.log[i].groups[0], b.log[i].groups[1],
                    b.log[i].groups[2], u64(elapsed_ns(i) / 1000));
        auto& time = g_cs_stats.gpu_times[b.log[i].cs_addr];
        time.ns += elapsed_ns(i);
        ++time.count;
        for (u32 k = 0; k < 3; k++)
          time.groups[k] = b.log[i].groups[k];
        if (!b.in_frame)
          g_cs_stats.dispatch_gpu_ns += elapsed_ns(i);
      }
    }
  }
  if (b.timestamps && !b.in_frame && CsSyncReporting()) {
    u64 span[2] = {};
    if (Device().ReadTimestamps(b.timestamps, kBatchStampFirst, 2, span)) {
      const rhi::Caps& caps = Device().caps();
      const u64 mask = UINT64_MAX >> (64 - caps.timestamp_bits);
      g_cs_stats.batch_gpu_ns +=
          u64(((span[1] - span[0]) & mask) * caps.timestamp_period_ns);
      g_cs_stats.batch_gpu_n++;
    }
  }
  g_cs.batch_done = base::Max(g_cs.batch_done, b.id);
  base::EraseIf(g_cs.pending_guest_writes, [](const PendingGuestWrite& w) {
    if (w.batch > g_cs.batch_done)
      return false;
    GuestPages().AddPendingWrite(w.base, w.end, -1);
    return true;
  });
  CheckSpeculatedReads();
  base::EraseIf(g_cs.pending, [](CsRange* range) {
    CsRange& e = *range;
    if (!e.pending_batch)
      return true;
    if (e.batch_id > g_cs.batch_done)
      return false;
    e.pending_batch = false;
    return true;
  });
  b.submitted = false;
  b.log.clear();
  b.count = 0;
  g_cs.writeback_gen++;
}

void CsBatchReap() {
  for (;;) {
    CsBatch* oldest = nullptr;
    for (auto& b : g_cs.batches)
      if (b.submitted && (!oldest || b.id < oldest->id))
        oldest = &b;
    if (!oldest || !Device().IsComplete(oldest->submission))
      return;
    CsBatchFinalize(*oldest);
  }
}

const char* g_cs_wait_reader = "other";

void CsBatchBeginImpl() {
  if (g_cs.batch_open) {
    if (g_cs.batches[g_cs.batch_cur].in_frame)
      EndRegion();
    return;
  }
  if (!CsBatchInit())
    return;
  CsBatchReap();
  CsBatch& b = g_cs.batches[g_cs.batch_cur];
  if (b.submitted) {
    const u64 t0 = NowNs();
    DELTA_ZONE("gpu.cs_ring_full");
    if (!Device().Wait(b.submission))
      CsBatchLogFault(b, "wait");
    CsBatchFinalize(b);
    g_stats.ns_cs_gpu += NowNs() - t0;
    g_cs_stats.sync_n[kSyncRingFull]++;
    g_cs_stats.sync_ns[kSyncRingFull] += NowNs() - t0;
  }
  g_cs.timestamps = b.timestamps;
  b.id = g_cs.batch_next_id++;
  g_cs.batch_id = b.id;
  b.in_frame = g_cs_in_frame && g_frame.recording;
  if (b.in_frame) {
    EndRegion();
    g_cs.list = g_frame.list;
    if (g_cs.timestamps)
      g_cs.list->ResetTimestamps(g_cs.timestamps, 0, kBatchStampFirst);
    g_cs.list->Barrier(kAccessAll, kAccessAll);
    g_cs.batch_open = true;
    return;
  }
  g_cs.list = b.list;
  g_cs.list->Begin();
  if (g_cs.timestamps) {
    g_cs.list->ResetTimestamps(g_cs.timestamps, 0, kBatchStampFirst + 2);
    if (CsSyncReporting())
      g_cs.list->WriteTimestamp(g_cs.timestamps, kBatchStampFirst, true);
  }
  if (Device().caps().debug_labels) {
    char label[48];
    std::snprintf(label, sizeof(label), "cs batch (frame %llu)",
                  (unsigned long long)g_frame.num);
    g_cs.list->PushLabel(label);
  }
  if (kCsTexBridge) {
    g_cs.list->Barrier(kAccessAll, kAccessAll);
  }
  g_cs.batch_open = true;
}

base::Mutex g_batch_ids_lock;
base::ConditionVariable g_batch_ids_wake;

void NoteBatchSubmitted(u64 id, u64 submission) {
  {
    base::LockGuard<base::Mutex> lock(g_batch_ids_lock);
    g_cs.submitted[id % 64] = {id, submission};
    g_cs.last_submitted_id = base::Max(g_cs.last_submitted_id, id);
  }
  g_batch_ids_wake.NotifyAll();
}

bool CsBatchSubmit() {
  DELTA_ZONE("gpu.cs_batch_submit");
  if (!g_cs.batch_open)
    return !g_cs.failed;
  CsBatch& b = g_cs.batches[g_cs.batch_cur];
  if (QueueCheckArmed()) {
    base::String where;
    base::FormatTo(where, "batch n={} last-cs={:#x}", g_cs.batch_count,
                   g_cs.batch_log.empty() ? 0 : g_cs.batch_log.back().cs_addr);
    if (!QueueCheck(where.c_str())) {
      g_cs.failed = true;
      return false;
    }
  }
  if (Device().caps().debug_labels && !b.in_frame)
    g_cs.list->PopLabel();
  b.count = g_cs.batch_count;
  b.log = base::move(g_cs.batch_log);
  g_cs.batch_log.clear();
  const u64 before = Device().LastSubmission();
  if (b.in_frame) {
    g_cs.batch_open = false;
    if (!SubmitFrameChunk()) {
      g_cs.failed = true;
      return false;
    }
    b.submission = g_frame.slots[g_frame.slot_idx].submission;
  } else {
    if (b.timestamps && CsSyncReporting())
      g_cs.list->WriteTimestamp(b.timestamps, kBatchStampFirst + 1, false);
    g_cs.list->End();
    MirrorProtectBegin(g_cs.list);
    b.submission = Device().Submit(g_cs.list);
  }
  g_cs.batch_open = false;
  g_cs.chunk_needs_batch = false;
  g_cs.batch_count = 0;
  g_cs.batch_access.clear();
  g_cs_stats.submit_n++;
  if (b.submission <= before) {
    MirrorProtectSubmitted(before);
    CsBatchLogFault(b, "submit");
    return false;
  }
  b.submitted = true;
  MirrorProtectSubmitted(b.submission);
  NoteBatchSubmitted(b.id, b.submission);
  g_cs.batch_cur = (g_cs.batch_cur + 1) % kCsBatchRing;
  return true;
}

bool CsBatchWaitId(u64 id, CsSyncWhy why) {
  DELTA_ZONE("gpu.cs_wait");
  if (g_cs.failed)
    return false;
  if (!id || id <= g_cs.batch_done)
    return true;
  if (g_cs.batch_open && id >= g_cs.batch_id &&
      (++g_cs_stats.submit_why[0], !CsBatchSubmit()))
    return false;
  const u64 t0 = NowNs();
  for (;;) {
    CsBatch* oldest = nullptr;
    for (auto& b : g_cs.batches)
      if (b.submitted && b.id <= id && (!oldest || b.id < oldest->id))
        oldest = &b;
    if (!oldest)
      break;
    if (!CsBatchWaitSubmission(*oldest)) {
      CsBatchLogFault(*oldest, "wait");
      return false;
    }
    CsBatchFinalize(*oldest);
  }
  g_stats.ns_cs_gpu += NowNs() - t0;
  g_cs_stats.sync_n[why]++;
  g_cs_stats.sync_ns[why] += NowNs() - t0;
  if (CsSyncReporting()) {
    auto& waits = g_cs_stats.reader_waits[g_cs_wait_reader];
    waits.first++;
    waits.second += NowNs() - t0;
  }
  return !g_cs.failed;
}

bool CsBatchWaitRange(const CsRange& e, CsSyncWhy why) {
  return !e.pending_batch || CsBatchWaitId(e.batch_id, why);
}

bool CsBatchFlush(CsSyncWhy why) {
  const u64 last = g_cs.batch_open ? g_cs.batch_id : g_cs.batch_next_id - 1;
  return CsBatchWaitId(last, why);
}

bool CsLazyKept(u64 base, const CsRange& e) {
  const bool linear_image =
      e.image_staging && gcn::TilingIsLinear(e.res.tiling_idx);
  return kCsImageLazyWb && (e.truth || linear_image) && e.gpu_dirty &&
         !e.imported && !CsAliasedBase(base);
}

base::Vector<u64> DirtyBases(bool ordered) {
  base::Vector<u64> bases;
  bases.reserve(g_cs.dirty_bases.size());
  for (const auto& [base, end] : g_cs.dirty_bases)
    bases.push_back(base);
  if (ordered)
    SortByDirtyOrder(bases);
  return bases;
}

bool CsSplitFrameChunk() {
  if (g_cs_in_frame && g_frame.recording)
    return true;
  if (g_cs.chunk_needs_batch && (++g_cs_stats.submit_why[1], !CsBatchSubmit()))
    return false;
  if (!SubmitFrameChunk())
    return false;
  g_cs_stats.chunk_splits++;
  return true;
}

}  // namespace gpu::render::cs

namespace gpu::render {

bool WaitBatch(u64 batch) {
  u64 submission = 0;
  {
    base::UniqueLock<base::Mutex> lock(g_batch_ids_lock);
    if (!guest::Wait(g_batch_ids_wake, lock,
                     [&] { return g_cs.last_submitted_id >= batch; }))
      return false;
    if (g_cs.submitted[batch % 64].id == batch)
      submission = g_cs.submitted[batch % 64].submission;
  }
  return Device().Wait(submission ? submission : Device().LastSubmission());
}

bool GpuIdle() {
  return Device().IsComplete(Device().LastSubmission());
}

bool WaitSubmission(u64 submission) {
  return !submission || Device().Wait(submission);
}

void DeferLabelsToGpu() {
  g_cs.labels_deferrable = true;
}

bool WaitPendingGuestWrites(u64 base, u64 bytes) {
  if (GuestPages().PendingWriteClear(base, base + bytes))
    return true;
  u64 wait = 0;
  for (const PendingGuestWrite& w : g_cs.pending_guest_writes)
    if (w.base < base + bytes && base < w.end)
      wait = base::Max(wait, w.batch);
  if (!wait)
    return true;
  const WaitReaderScope reader(kMirror ? g_cs_wait_reader : "gpu-guest-write");
  return CsBatchWaitId(wait, kSyncWriteback);
}

u64 GuestWritePublishBatch() {
  u64 batch = 0;
  for (const PendingGuestWrite& w : g_cs.pending_guest_writes)
    batch = base::Max(batch, w.batch);
  g_cs.publish_batch = base::Max(g_cs.publish_batch, batch);
  return batch;
}

void ReportBatchState() {
  base::String writes;
  for (const PendingGuestWrite& w : g_cs.pending_guest_writes)
    base::FormatTo(writes, " {:#x}+{:#x}@{}", w.base, w.end - w.base, w.batch);
  BASE_LOGW("agc",
            "batches: open={} id={} next={} done={} last_submitted={} "
            "publish={} in_frame={} recording={} guest writes [{} ]",
            (int)g_cs.batch_open, g_cs.batch_id, g_cs.batch_next_id,
            g_cs.batch_done, g_cs.last_submitted_id, g_cs.publish_batch,
            (int)g_cs.batches[g_cs.batch_cur].in_frame, (int)g_frame.recording,
            writes.c_str());
}

bool GuestWritesPending() {
  return !g_cs.pending_guest_writes.empty() || !g_cs.own_unsubmitted.empty();
}

u64 SubmitRecordedWork() {
  if (!g_backend.device)
    return 0;
  if (g_cs.batch_open && !CsBatchSubmit())
    return 0;
  if (g_frame.recording && g_frame.draws != g_frame.draws_at_chunk &&
      !SubmitFrameChunk())
    return 0;
  return Device().LastSubmission();
}

void SubmitForPublishedLabels() {
  if (g_cs.batch_open && g_cs.publish_batch >= g_cs.batch_id) {
    ++g_cs_stats.submit_why[2];
    CsBatchSubmit();
  }
}

void RecordComputeInFrame() {
  g_cs_in_frame = true;
}

bool CsBindsImages() {
  return g_cs_in_frame && g_frame.recording && !g_cs.failed;
}

void CsProtectBeforeSubmit(rhi::CommandList* list) {
  MirrorProtectBegin(list);
}

void CsProtectSubmitted(u64 submission) {
  MirrorProtectSubmitted(submission);
}

void CsGuestRemapped(u64 base, u64 bytes) {
  if (g_cs.own && bytes)
    for (u64 block = base & ~(kMirrorBlock - 1); block < base + bytes;
         block += kMirrorBlock)
      if (InMirror(block))
        OwnAt(block).readable.store(0, base::memory_order_relaxed);
  MirrorForget(base, bytes);
  MirrorNoteRemapped(base, bytes);
}

void CsFrameListChanged() {
  if (g_cs.batch_open && g_cs.batches[g_cs.batch_cur].in_frame)
    g_cs.list = g_frame.list;
}

}  // namespace gpu::render

namespace gpu::render::cs {

bool CsBatchOpenOutOfFrame() {
  return g_cs.batch_open && !g_cs.batches[g_cs.batch_cur].in_frame;
}

}  // namespace gpu::render::cs

namespace gpu::render {

void CsSubmitBatchBeforeFrame() {
  if (CsBatchOpenOutOfFrame())
    CsBatchSubmit();
}

rhi::CommandList* FrameOrBatchList() {
  if (g_frame.recording) {
    EndRegion();
    return g_frame.list;
  }
  CsBatchBeginImpl();
  return g_cs.batch_open ? g_cs.list : nullptr;
}

}  // namespace gpu::render
