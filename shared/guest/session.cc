#include "guest/session.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#endif
#include <time.h>
#include <algorithm>
#include <memory>
#include <vector>

#include "base/atomic.h"
#include "base/logging.h"
#include "base/strings/xstring.h"
#include "base/threading/lock_guard.h"
#include "base/threading/mutex.h"
#include "base/threading/thread.h"
#include "guest/pause.h"

namespace guest {
namespace {
base::Atomic<bool> g_stopping{false};
base::Atomic<size_t> g_live{0};
thread_local bool t_worker = false;
struct StopWorker {};
#if defined(_WIN32)
using NativeThread = HANDLE;
#else
using NativeThread = pthread_t;
#endif
struct State {
  base::Mutex mutex;
  std::vector<NativeThread> threads;
  std::vector<void (*)()> resets;
};
State& Session() {
  static State state;
  return state;
}
struct Thread {
  base::String name;
  base::Function<void()> run;
};
void* Run(void* pointer) {
  std::unique_ptr<Thread> thread(static_cast<Thread*>(pointer));
  base::SetCurrentThreadName(thread->name.c_str());
  t_worker = true;
  try {
    thread->run();
  } catch (const StopWorker&) {
  }
  t_worker = false;
  g_live.fetch_sub(1);
  return nullptr;
}

// Starts Run(thread) on a new native thread; false when the OS refused.
bool StartNative(Thread* thread, size_t stack_size, NativeThread& handle) {
#if defined(_WIN32)
  handle = ::CreateThread(
      nullptr, stack_size,
      [](void* p) -> DWORD {
        Run(p);
        return 0;
      },
      thread, stack_size ? STACK_SIZE_PARAM_IS_A_RESERVATION : 0, nullptr);
  return handle != nullptr;
#else
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  if (stack_size)
    pthread_attr_setstacksize(&attributes, stack_size);
  const int error = pthread_create(&handle, &attributes, Run, thread);
  pthread_attr_destroy(&attributes);
  return error == 0;
#endif
}

void JoinNative(NativeThread thread) {
#if defined(_WIN32)
  // A thread that never notices the stop hangs the session here; say so.
  if (::WaitForSingleObject(thread, 5000) == WAIT_TIMEOUT) {
    BASE_LOGW("guest", "still waiting for a guest thread to stop");
    ::WaitForSingleObject(thread, INFINITE);
  }
  ::CloseHandle(thread);
#else
#if defined(__GLIBC__)
  // A thread that never notices the stop hangs the session here; name it.
  timespec deadline;
  clock_gettime(CLOCK_REALTIME, &deadline);
  deadline.tv_sec += 5;
  if (pthread_timedjoin_np(thread, nullptr, &deadline) == 0)
    return;
  char name[32] = "?";
  pthread_getname_np(thread, name, sizeof(name));
  BASE_LOGW("guest", "still waiting for thread '{}' to stop", name);
#endif
  pthread_join(thread, nullptr);
#endif
}
}  // namespace

void BeginSession() {
  g_stopping.store(false);
  SetPaused(false);
}
bool Stopping() {
  return g_stopping.load();
}
void RequestStop() {
  g_stopping.store(true);
  SetPaused(true);
}
bool SpawnThread(base::StringRef name,
                 base::Function<void()> run,
                 size_t stack_size) {
  auto& state = Session();
  base::LockGuard lock(state.mutex);
  // A guest worker may already own a CPU handle. Let its entry gate observe
  // stop and dispose of that handle instead of dropping its closure.
  auto thread = std::make_unique<Thread>(
      Thread{base::String(name.data(), name.size()), base::move(run)});
  NativeThread handle;
  g_live.fetch_add(1);
  if (!StartNative(thread.get(), stack_size, handle)) {
    g_live.fetch_sub(1);
    return false;
  }
  thread.release();
  state.threads.push_back(handle);
  return true;
}
void JoinThreads() {
  auto& state = Session();
  for (;;) {
    std::vector<NativeThread> threads;
    {
      base::LockGuard lock(state.mutex);
      threads.swap(state.threads);
    }
    if (threads.empty())
      break;
    for (auto thread : threads)
      JoinNative(thread);
  }
}
size_t LiveThreads() {
  return g_live.load();
}
void SleepForMicroseconds(u64 microseconds) {
  while (microseconds) {
    if (Stopping()) {
      if (t_worker && !OnGuestThread())
        throw StopWorker{};
      return;
    }
    const auto slice = std::min(microseconds, u64(20'000));
    base::SleepForMicroseconds(slice);
    microseconds -= slice;
  }
}
void SleepForMilliseconds(u64 milliseconds) {
  SleepForMicroseconds(milliseconds * 1000);
}
void RegisterSessionReset(void (*reset)()) {
  auto& state = Session();
  base::LockGuard lock(state.mutex);
  state.resets.push_back(reset);
}
void ResetSessionResources() {
  std::vector<void (*)()> resets;
  {
    auto& state = Session();
    base::LockGuard lock(state.mutex);
    resets = state.resets;
  }
  for (auto reset : resets)
    reset();
}
}  // namespace guest
