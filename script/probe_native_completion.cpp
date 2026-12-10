// SPDX-License-Identifier: Apache-2.0
// Standalone diagnostic helper; does not change the model or native extension.
#include "native_completion.h"
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <thread>
#include <time.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int kTimeoutMs = 10000;
constexpr size_t kParts[] = {8UL << 20, 4UL << 20, 512UL << 10, 256UL << 10};
constexpr size_t kExpertBytes = (8UL << 20) + (4UL << 20) + (512UL << 10) + (256UL << 10);
int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }
int64_t cpu_ns() {
  timespec t{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)) throw std::runtime_error("thread CPU clock failed");
  return static_cast<int64_t>(t.tv_sec) * 1000000000LL + t.tv_nsec;
}
void check(int rc, const char* name) {
  if (rc) throw std::runtime_error(std::string(name) + " failed: " + std::to_string(rc));
}
template <typename T> T symbol(void* lib, const char* name) {
  auto ptr = dlsym(lib, name);
  if (!ptr) throw std::runtime_error(std::string("missing API: ") + name);
  return reinterpret_cast<T>(ptr);
}
struct Barrier {
  std::mutex mutex;
  std::condition_variable cv;
  int count = 0, generation = 0;
  bool cancelled = false;
  void cancel() { std::lock_guard<std::mutex> lock(mutex); cancelled = true; cv.notify_all(); }
  void wait(int workers) {
    std::unique_lock<std::mutex> lock(mutex);
    if (cancelled) throw std::runtime_error("peer failed");
    const int old = generation;
    if (++count == workers) { count = 0; ++generation; cv.notify_all(); return; }
    if (!cv.wait_for(lock, std::chrono::milliseconds(kTimeoutMs), [&] { return generation != old || cancelled; }))
      throw std::runtime_error("worker barrier timed out");
    if (cancelled) throw std::runtime_error("peer failed");
  }
};
}

struct CompletionSample {
  int64_t submit_start_ns, sync_start_ns, sync_end_ns, thread_cpu_ns;
  uint64_t queries;
};

extern "C" int probe_completion(void* context, void** streams, void** sources, void** destinations,
                                 int workers, int samples, int warmups, int use_query, int delay_us,
                                 CompletionSample* output, char* error, size_t error_size) {
  void* library = nullptr;
  try {
    if (!context || !streams || !sources || !destinations || !output || workers < 1 || workers > 2 ||
        samples < 1 || warmups < 0 || delay_us < 0 || (use_query != 0 && use_query != 1))
      throw std::runtime_error("invalid diagnostic inputs");
    library = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error("cannot load libascendcl.so");
    auto set_context = symbol<int (*)(void*)>(library, "aclrtSetCurrentContext");
    auto copy = symbol<int (*)(void*, size_t, const void*, size_t, int, void*)>(library, "aclrtMemcpyAsync");
    auto sync = symbol<int (*)(void*, int32_t)>(library, "aclrtSynchronizeStreamWithTimeout");
    auto query = use_query ? symbol<int (*)(void*, int*)>(library, "aclrtStreamQuery") : nullptr;
    Barrier barrier;
    std::mutex error_mutex;
    std::string first_error;
    std::vector<std::thread> threads;
    auto fail = [&](const std::string& message) {
      { std::lock_guard<std::mutex> lock(error_mutex); if (first_error.empty()) first_error = message; }
      barrier.cancel();
    };
    try {
      for (int worker = 0; worker < workers; ++worker) threads.emplace_back([&, worker] {
        try {
          check(set_context(context), "aclrtSetCurrentContext");
          for (int sample = -warmups; sample < samples; ++sample) {
            barrier.wait(workers);
            if (worker == 1 && delay_us) std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
            CompletionSample result{};
            result.submit_start_ns = now_ns();
            const int experts = worker == 0 ? 1 : 6;
            for (int expert = 0; expert < experts; ++expert) {
              size_t offset = expert * kExpertBytes;
              for (const size_t size : kParts) {
                auto src = static_cast<char*>(sources[worker]) + offset;
                auto dst = static_cast<char*>(destinations[worker]) + offset;
                check(copy(dst, size, src, size, 1, streams[worker]), "aclrtMemcpyAsync");
                offset += size;
              }
            }
            result.sync_start_ns = now_ns();
            const auto cpu_start = cpu_ns();
            if (use_query) {
              moe_native::query_until_complete([&](int* status) { return query(streams[worker], status); },
                  [] { return Clock::now(); }, [] { std::this_thread::yield(); },
                  std::chrono::milliseconds(kTimeoutMs), result.queries);
            } else check(sync(streams[worker], kTimeoutMs), "aclrtSynchronizeStreamWithTimeout");
            result.thread_cpu_ns = cpu_ns() - cpu_start;
            result.sync_end_ns = now_ns();
            if (sample >= 0) output[worker * samples + sample] = result;
          }
        } catch (const std::exception& e) { fail(e.what()); }
      });
    } catch (const std::exception& e) { fail(e.what()); }
    for (auto& thread : threads) thread.join();
    if (!first_error.empty()) throw std::runtime_error(first_error);
    dlclose(library);
    return 0;
  } catch (const std::exception& e) {
    if (error && error_size) {
      std::strncpy(error, e.what(), error_size - 1);
      error[error_size - 1] = '\0';
    }
    if (library) dlclose(library);
    return 1;
  }
}
