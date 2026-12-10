// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstdio>
#include <limits>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace moe_native {
// Capture-only counters. Never enable kernel schedstats or alter affinity.
// Unavailable/disabled counters stay -1, rather than looking like zero delay.
struct ThreadSchedule {
  int64_t voluntary = -1;
  int64_t involuntary = -1;
  int64_t runqueue_ns = -1;

  static ThreadSchedule sample() {
    ThreadSchedule result;
#ifdef __linux__
    rusage usage{};
    if (getrusage(RUSAGE_THREAD, &usage) == 0) {
      result.voluntary = usage.ru_nvcsw;
      result.involuntary = usage.ru_nivcsw;
    }
    int enabled = 0;
    if (auto* file = std::fopen("/proc/sys/kernel/sched_schedstats", "r")) {
      if (std::fscanf(file, "%d", &enabled) != 1) enabled = 0;
      std::fclose(file);
    }
    if (enabled == 1) {
      if (auto* file = std::fopen("/proc/thread-self/schedstat", "r")) {
        unsigned long long runtime = 0, delay = 0, slices = 0;
        if (std::fscanf(file, "%llu %llu %llu", &runtime, &delay, &slices) == 3 &&
            delay <= static_cast<unsigned long long>(std::numeric_limits<int64_t>::max()))
          result.runqueue_ns = static_cast<int64_t>(delay);
        std::fclose(file);
      }
    }
#endif
    return result;
  }
};

inline int64_t counter_delta(int64_t before, int64_t after) {
  return before >= 0 && after >= before ? after - before : -1;
}
}  // namespace moe_native
