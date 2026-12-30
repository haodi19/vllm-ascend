// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <condition_variable>
#include <chrono>
#include <thread>
#include <type_traits>
#include "native_completion.h"
#include "native_schedule_probe.h"
#include "native_task.h"
#include "native_profile.h"
#ifndef _WIN32
#include <dlfcn.h>
#include <time.h>
#endif

// Included after Policy. Python is used only while registering descriptors.
// The replay path below owns no temporary Python/Torch objects.
class NativeTransfers {
 public:
  static constexpr int kHostToDevice = 1;
  static constexpr int kDeviceToHost = 2;
  static constexpr size_t kCompletionBytes = 32;
  static constexpr int32_t kCopyTimeoutMs = 30000;
  using Addresses = std::vector<std::vector<uintptr_t>>;
  Addresses sources, destinations;
  std::vector<size_t> sizes;
  void* stream;
  bool cpu;
  std::string library_path;
  const std::string completion_mode;
  std::shared_ptr<NativeRanges> profiler;
  uint64_t batches = 0, copies = 0, bytes = 0;
  uint64_t completion_queries = 0;
  std::vector<std::pair<Id, Id>> identity_loads;
  NativeTransfers(Addresses src, Addresses dst, std::vector<size_t> lengths,
                  uintptr_t stream_ptr, const std::string& library, bool cpu_test,
                  const std::string& completion = "stream_sync")
      : sources(std::move(src)), destinations(std::move(dst)), sizes(std::move(lengths)),
        stream(reinterpret_cast<void*>(stream_ptr)), cpu(cpu_test), library_path(library), completion_mode(completion) {
    if (completion != "stream_sync" && completion != "stream_query")
      throw std::invalid_argument("unknown native completion mode");
    if (sources.empty() || destinations.empty() || sizes.empty())
      throw std::invalid_argument("empty native transfer table");
    for (auto size : sizes) if (!size) throw std::invalid_argument("zero copy size");
    for (const auto* table : {&sources, &destinations})
      for (const auto& row : *table) {
        if (row.size() != sizes.size()) throw std::invalid_argument("copy component count mismatch");
        for (size_t part = 0; part < row.size(); ++part) {
          if (!row[part]) throw std::invalid_argument("null copy address");
          if (sizes[part] > std::numeric_limits<uintptr_t>::max() - row[part])
            throw std::invalid_argument("copy address range overflow");
        }
      }
    for (size_t i = 0; i < std::min(sources.size(), destinations.size()); ++i)
      identity_loads.emplace_back(i, i);
    if (cpu) return;
    if (!stream) throw std::invalid_argument("null ACL stream");
#ifdef _WIN32
    throw std::runtime_error("ACL native copies require Linux");
#else
    library_ = dlopen(library.empty() ? "libascendcl.so" : library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library_) throw std::runtime_error("cannot load libascendcl for native copies");
    try {
      copy_ = symbol<Copy>("aclrtMemcpyAsync");
      wait_ = symbol<Wait>("aclrtSynchronizeStreamWithTimeout");
      if (completion_mode == "stream_query") query_ = symbol<Query>("aclrtStreamQuery");
    } catch (...) { dlclose(library_); library_ = nullptr; throw; }
#endif
  }
  ~NativeTransfers() {
#ifndef _WIN32
    if (library_) dlclose(library_);
#endif
  }
  // Python converts the small plan once at entry; this entire enqueue loop runs
  // without the GIL. Callers retain the owners and the existing completion gate.
  void enqueue(const std::vector<std::pair<Id, Id>>& loads) {
    // Validate the whole batch before any transfer, including a late bad entry.
    for (auto [slot, eid] : loads)
      if (slot < 0 || static_cast<size_t>(slot) >= destinations.size() ||
          eid < 0 || static_cast<size_t>(eid) >= sources.size())
        throw std::runtime_error("native copy expert/slot outside table");
    enqueue_impl(loads);
  }
  // Decode descriptors start with w13 and w2, followed by scale components.
  static constexpr size_t kWeightParts = 2;
  template <bool SplitW13 = false, class Record = std::nullptr_t, class Prefix = std::nullptr_t>
  void enqueue_impl(const std::vector<std::pair<Id, Id>>& loads,
                    NativeRanges* ranges = nullptr, const std::string& context = "",
                    Record record_after_weights = nullptr,
                    size_t prefix_count = 0, Prefix signal = nullptr) {
    {
      NativeRange load_range(ranges, "load_submit", context);
      NativeRange copy_range(ranges, "copy_submit", context);
      if constexpr (!std::is_same_v<Prefix, std::nullptr_t>) {
        if (!prefix_count) signal();  // Also release a replay with zero demand misses.
      }
      if constexpr (SplitW13) {
        if (loads.empty()) record_after_weights();
      }
      for (const auto& load : loads) {
        auto [slot, eid] = load;
        if (slot < 0 || static_cast<size_t>(slot) >= destinations.size() ||
            eid < 0 || static_cast<size_t>(eid) >= sources.size())
          throw std::runtime_error("native copy expert/slot outside table");
        for (size_t ordinal = 0; ordinal < sizes.size(); ++ordinal) {
          size_t part = ordinal;
          if constexpr (SplitW13) {
            // Only the last expert changes order. Earlier tail experts
            // already have both projections and both scales on this stream.
            constexpr size_t order[] = {0, 2, 1, 3};
            if (&load == &loads.back()) part = order[ordinal];
          }
          void* dst = reinterpret_cast<void*>(destinations[slot][part]);
          const void* src = reinterpret_cast<void*>(sources[eid][part]);
          if (cpu) std::memcpy(dst, src, sizes[part]);
          else check(copy_(dst, sizes[part], src, sizes[part], kHostToDevice, stream), "aclrtMemcpyAsync(H2D)");
          ++copies;
          bytes += sizes[part];
          if constexpr (!std::is_same_v<Record, std::nullptr_t>) {
            if (&load == &loads.back() && ordinal + 1 == kWeightParts) record_after_weights();
          }
        }
        if constexpr (!std::is_same_v<Prefix, std::nullptr_t>) {
          // Unlike the weights-only event, the first GMM also needs every scale.
          if (prefix_count && &load == &loads[prefix_count - 1]) signal();
        }
      }
    }
  }
  void enqueue_all() {
    if (sources.size() != destinations.size())
      throw std::runtime_error("full native overwrite requires one slot per expert");
    enqueue(identity_loads);
  }
  void copy_mapping(uintptr_t destination, const void* source, size_t bytes) {
    if (cpu) std::memcpy(reinterpret_cast<void*>(destination), source, bytes);
    else check(copy_(reinterpret_cast<void*>(destination), bytes, source, bytes, kHostToDevice, stream), "pipeline mapping H2D");
  }
  void copy_completion(uintptr_t host, uintptr_t device) {
    if (cpu) {
      auto generation = reinterpret_cast<std::atomic<uint64_t>*>(device)->load(std::memory_order_acquire);
      reinterpret_cast<std::atomic<uint64_t>*>(host)->store(generation, std::memory_order_release);
    }
    else check(copy_(reinterpret_cast<void*>(host), kCompletionBytes, reinterpret_cast<void*>(device),
                     kCompletionBytes, kDeviceToHost, stream), "pipeline completion D2H");
  }
  void submit(const std::vector<std::pair<Id, Id>>& loads,
              NativeRanges* ranges = nullptr, const std::string& context = "") {
    // Keep the native graph baseline's validation order and measured ranges.
    enqueue_impl(loads, ranges, context);
    finish(ranges, context);
  }
  void finish(NativeRanges* ranges, const std::string& context) {
    // Preserve the completion barrier even when this batch has no loads.
    int64_t wall_ns = 0, cpu_ns = -1;
    moe_native::ThreadSchedule schedule_before, schedule_after;
    int64_t schedule_probe_ns = 0;
    if (ranges) {
      const auto probe_start = std::chrono::steady_clock::now();
      schedule_before = moe_native::ThreadSchedule::sample();
      schedule_probe_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - probe_start).count();
    }
    const auto before_queries = completion_queries;
    {
      NativeRange wait_range(ranges, "synchronize", context);
      const auto start = ranges ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      const auto cpu_start = ranges ? thread_cpu_ns() : -1;
      if (!cpu) {
        if (completion_mode == "stream_query") {
          moe_native::query_until_complete(
              [this](int* status) { return query_(stream, status); },
              [] { return std::chrono::steady_clock::now(); },
              [] { std::this_thread::yield(); },
              std::chrono::milliseconds(kCopyTimeoutMs), completion_queries);
        } else {
          check(wait_(stream, kCopyTimeoutMs), "aclrtSynchronizeStreamWithTimeout");
        }
      }
      if (ranges) {
        const auto cpu_end = thread_cpu_ns();
        wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        if (cpu_start >= 0 && cpu_end >= cpu_start) cpu_ns = cpu_end - cpu_start;
      }
    }
    if (ranges) {
      const auto probe_start = std::chrono::steady_clock::now();
      schedule_after = moe_native::ThreadSchedule::sample();
      schedule_probe_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - probe_start).count();
      // Profile only, OUTSIDE synchronize. wall-cpu includes both blocking and
      // descheduling. No extra clocks or markers in formal timed requests.
      NativeRange evidence(ranges, "completion_evidence", context + "|mode=" + completion_mode +
          "|wall_ns=" + std::to_string(wall_ns) + "|cpu_ns=" + std::to_string(cpu_ns) +
          "|queries=" + std::to_string(completion_queries - before_queries) +
          "|voluntary_switches=" + std::to_string(moe_native::counter_delta(
              schedule_before.voluntary, schedule_after.voluntary)) +
          "|involuntary_switches=" + std::to_string(moe_native::counter_delta(
              schedule_before.involuntary, schedule_after.involuntary)) +
          "|runqueue_ns=" + std::to_string(moe_native::counter_delta(
              schedule_before.runqueue_ns, schedule_after.runqueue_ns)) +
          "|schedule_probe_ns=" + std::to_string(schedule_probe_ns));
    }
    ++batches;
  }
 private:
  friend class NativeCopyEvent;
  using Copy = int (*)(void*, size_t, const void*, size_t, int, void*);
  using Wait = int (*)(void*, int32_t);
  using Query = int (*)(void*, int*);
  void* library_ = nullptr;
  Copy copy_ = nullptr;
  Wait wait_ = nullptr;
  Query query_ = nullptr;
  static int64_t thread_cpu_ns() {
#ifndef _WIN32
    timespec value{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0)
      return static_cast<int64_t>(value.tv_sec) * 1000000000LL + value.tv_nsec;
#endif
    return -1;
  }
  static void check(int rc, const char* operation) {
    if (rc) throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(rc));
  }
  template <typename T> T symbol(const char* name) {
#ifndef _WIN32
    auto p = dlsym(library_, name);
    if (p) return reinterpret_cast<T>(p);
#endif
    throw std::runtime_error(std::string("missing ACL symbol: ") + name);
  }
};

// One reusable ACL_EVENT_SYNC per captured pair. The worker that issues
// prefetch owns the record. Only the demand stream waits and resets it.
// The pair cannot start another generation until both streams have drained.
class NativeCopyEvent {
  using Create = int (*)(void**, uint32_t);
  using Operation = int (*)(void*, void*);
  using Destroy = int (*)(void*);
  static constexpr uint32_t kAclEventSync = 0x1U;
  std::shared_ptr<NativeTransfers> owner_;  // Keep ACL symbols alive through destruction.
  void* event_ = nullptr;
  Operation record_ = nullptr, wait_ = nullptr, reset_ = nullptr;
  Destroy destroy_ = nullptr;
 public:
  explicit NativeCopyEvent(std::shared_ptr<NativeTransfers> owner) : owner_(std::move(owner)) {
    if (owner_->cpu) return;
    record_ = owner_->symbol<Operation>("aclrtRecordEvent");
    wait_ = owner_->symbol<Operation>("aclrtStreamWaitEvent");
    reset_ = owner_->symbol<Operation>("aclrtResetEvent");
    destroy_ = owner_->symbol<Destroy>("aclrtDestroyEvent");
    auto create = owner_->symbol<Create>("aclrtCreateEventWithFlag");
    NativeTransfers::check(create(&event_, kAclEventSync), "aclrtCreateEventWithFlag");
    if (!event_) throw std::runtime_error("null ACL copy event");
  }
  NativeCopyEvent(const NativeCopyEvent&) = delete;
  NativeCopyEvent& operator=(const NativeCopyEvent&) = delete;
  ~NativeCopyEvent() { if (event_) destroy_(event_); }
  void record() {
    if (event_) NativeTransfers::check(record_(event_, owner_->stream), "aclrtRecordEvent");
  }
  void enqueue_wait(void* stream) {
    if (!event_) return;  // CPU test copies complete synchronously before record().
    NativeTransfers::check(wait_(stream, event_), "aclrtStreamWaitEvent");
    NativeTransfers::check(reset_(event_, stream), "aclrtResetEvent");
  }
};

// One edge per captured demand(L) -> prefetch(L+1). The producer signals
// only after recording the last scale. The consumer may plan before then.
// Never reuse the event until the consumer stream has finished its reset.
class NativeNextFence {
  std::mutex mutex_;
  std::condition_variable changed_;
  std::unique_ptr<NativeCopyEvent> event_;
  uint64_t issued_ = 0, retired_ = 0;
  bool recorded_ = false, failed_ = false;
 public:
  void issue(const std::shared_ptr<NativeTransfers>& producer, uint64_t generation, bool nonempty) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failed_ || issued_ != retired_ || generation != issued_ + 1)
      throw std::runtime_error("stale next-prefetch event generation");
    if (nonempty) {
      if (!event_) event_ = std::make_unique<NativeCopyEvent>(producer);
      event_->record();
    }
    recorded_ = nonempty;
    issued_ = generation;
    changed_.notify_one();
  }

  void enqueue(void* stream) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!changed_.wait_for(lock, std::chrono::milliseconds(NativeTransfers::kCopyTimeoutMs),
                           [&] { return failed_ || issued_ != retired_; }))
      throw std::runtime_error("next-prefetch event record timed out");
    if (failed_) throw std::runtime_error("next-prefetch event failed");
    // Even a prefetch with no misses consumes the event before its stream sync.
    if (recorded_) event_->enqueue_wait(stream);
  }

  void retire() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failed_ || issued_ != retired_ + 1)
      throw std::runtime_error("next-prefetch event completion failed");
    retired_ = issued_;
  }

  void fail() {
    std::lock_guard<std::mutex> lock(mutex_);
    failed_ = true;
    changed_.notify_all();
  }
};

struct NativeArray {
  char* data = nullptr;
  std::vector<py::ssize_t> shape, strides;
  size_t itemsize = 0;
  explicit NativeArray(const py::array& array) {
    auto info = array.request();
    data = static_cast<char*>(info.ptr);
    shape = info.shape; strides = info.strides; itemsize = info.itemsize;
  }
  Id id(size_t r, size_t c) const {
    auto ptr = data + r * strides[0] + c * strides[1];
    return itemsize == 4 ? read_scalar<int32_t>(ptr) : read_scalar<int64_t>(ptr);
  }
  double score(size_t r, size_t c) const {
    auto ptr = data + r * strides[0] + c * strides[1];
    return itemsize == 4 ? read_scalar<float>(ptr) : read_scalar<double>(ptr);
  }
  Id mapping(size_t e) const {
    auto ptr = data + e * strides[0];
    return itemsize == 4 ? read_scalar<int32_t>(ptr) : read_scalar<int64_t>(ptr);
  }
  void write(size_t e, Id value) const {
    auto ptr = data + e * strides[0];
    if (itemsize == 4) { int32_t v = static_cast<int32_t>(value); std::memcpy(ptr, &v, 4); }
    else std::memcpy(ptr, &value, 8);
  }
};

// One captured prefetch/demand pair. No Python objects are touched on replay.
// The prospective mapping is private: it never advertises in-flight weights to
// the device. Demand publishes its final mapping only after BOTH copies finish.
struct NativeParallelState {
  std::mutex mutex;
  std::condition_variable changed;
  uint64_t produced = 0, consumed = 0;
  bool ready = false, done = false, failed = false;
  bool hold_for_cpu_test = false, demand_copied = false;
  bool completed_fastpath = false;
  bool reuse_plan = false;
  bool stage_demand_copy = false;
  bool device_ordered = false, record_issued = false, vote_third = false;
  bool scale_tail = false;
  static constexpr Id kVoteCap = 3;
  static constexpr int kMinimumRows = 2;
  std::unique_ptr<NativeCopyEvent> copy_event;
  uint64_t event_waits = 0;
  uint64_t staged_calls = 0;
  uint64_t completed_fastpath_calls = 0;
  std::vector<Id> mapping, reserved;
  std::vector<Id> resident;
  template <typename Predicate>
  void wait(std::unique_lock<std::mutex>& lock, Predicate predicate) {
    if (!changed.wait_for(lock, std::chrono::milliseconds(NativeTransfers::kCopyTimeoutMs),
                          [&] { return failed || predicate(); }))
      throw std::runtime_error("parallel prefetch dependency timed out");
    if (failed) throw std::runtime_error("parallel prefetch/demand dependency failed");
  }
};

// Separate per-capture-slot storage. Only the load stream publishes readiness.
// Replay touches raw pointers only, never Python or the GIL.
struct NativeHitPrefix {
  static constexpr size_t kLimit = 4;
  static constexpr size_t kRetain = 2;
  // Offline replay of the two-expert tail found positive mean savings
  // for moving one more expert only in the 2..6 actual-miss buckets.
  static constexpr size_t kAdaptiveMax = 6;
  // Initial calibration for 12.75 MiB experts. The dispatch / merge allowance
  // includes the notification margin. Prediction runs before the prefix wait.
  static constexpr size_t kOneCopyUs = 244;
  static constexpr size_t kFixedUs = 120;
  static constexpr size_t kExpertUs = 11;
  enum class Policy { Prefix4, Tail2, Adaptive, Window };
  Policy policy = Policy::Prefix4;
  bool prepare_tail = false;
  // Private stage-one snapshot only. -1 stays absent. A reserved slot
  // encodes dispatch order, never permission to read its weights.
  static constexpr Id kPendingBase = -2;

  size_t prefix_size(size_t misses, size_t routes) const {
    // routes counts distinct requested experts including prefetch hits, never
    // the reserved destinations of speculative copies not used by this batch.
    if (policy == Policy::Window && misses >= kRetain &&
        kFixedUs + kExpertUs * (routes - 1) <= kOneCopyUs)
      return misses - 1;
    if (policy == Policy::Adaptive && misses >= kRetain && misses <= kAdaptiveMax)
      return misses - 1;
    const size_t available = misses > kRetain ? misses - kRetain : 0;
    return policy == Policy::Prefix4 ? std::min(kLimit, available) : available;
  }
  py::array owner;
  NativeArray visible;
  uintptr_t request, ready;
  uintptr_t w13_ready = 0;
  void* library = nullptr;
  using Complete = void (*)(void*, void*, uint64_t);
  Complete complete = nullptr;
  uint64_t last = 0;
  size_t count = 0;

  NativeHitPrefix(py::array snapshot, uintptr_t req, uintptr_t signal, bool cpu, const std::string& path)
      : owner(snapshot), visible(snapshot), request(req), ready(signal) {
    if (!req || !signal || req == signal || req % alignof(uint64_t) || signal % alignof(uint64_t))
      throw std::invalid_argument("invalid demand prefix signal addresses");
    if (!cpu) {
#ifdef _WIN32
      throw std::runtime_error("device prefix completion requires Linux");
#else
      library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (library) complete = reinterpret_cast<Complete>(dlsym(library, "host_sync_pipeline_complete_launch"));
      if (!complete) {
        if (library) dlclose(library);
        throw std::runtime_error("demand prefix needs host_sync_pipeline_complete_launch");
      }
#endif
    }
  }
  ~NativeHitPrefix() {
#ifndef _WIN32
    if (library) dlclose(library);
#endif
  }

  void publish(void* stream) {
    auto generation = reinterpret_cast<std::atomic<uint64_t>*>(request)->load(std::memory_order_acquire);
    if (!generation || generation != last + 1) throw std::runtime_error("stale demand prefix generation");
    last = generation;
    notify(stream, ready);
  }

  void notify(void* stream, uintptr_t address) {
    if (complete) complete(stream, reinterpret_cast<void*>(address), last);
    else reinterpret_cast<std::atomic<uint64_t>*>(address)->store(last, std::memory_order_release);
  }
};

// Attached only to the guarded ranking experiments. The vectors belong to
// one captured layer pair. Planning on both workers holds the pair mutex.
struct GuardRanking {
  // Shared with the benchmark driver. Only one demand worker writes totals.
  enum Counter { Enabled, Pairs, Requested, Prefetched, Loaded, Reloaded,
                 Changed, PeakHits, MarginHits, Wins, Losses, Count };
  // Optional audit suffix: five margin bands x two victim histories x four demand outcomes.
  static constexpr size_t kBudgetWords = 5 * 2 * 4;
  // A live one-or-two-slot trial has its own suffix, separate from the fixed-cap replay.
  enum DynamicCounter { Eligible = Count, Reduced, SkippedNeeded, DynamicCount };
  static constexpr double kSecondSlotMargin = 0.40;
  bool dynamic;
  bool budget = false;
  Id second = -1, extra_victim = -1;
  size_t bucket = 0;
  bool margin;
  py::object owner;
  volatile uint64_t* totals = nullptr;
  std::vector<double> evidence;
  std::vector<Id> peak, alternative, evicted;
  bool audit = false;

  GuardRanking(bool use_margin, Id experts, py::object counters, bool dynamic_budget)
      : dynamic(dynamic_budget), margin(use_margin), owner(std::move(counters)), evidence(experts) {
    if (owner.is_none()) return;
    auto a = owner.cast<py::array>();
    budget = !dynamic && margin && a.ndim() == 1 && a.shape(0) == Count + kBudgetWords;
    const size_t expected = dynamic ? static_cast<size_t>(DynamicCount) : Count + (budget ? kBudgetWords : 0);
    if (a.ndim() != 1 || static_cast<size_t>(a.shape(0)) != expected || !a.dtype().is(py::dtype::of<uint64_t>()) ||
        !a.writeable() || !(a.flags() & py::array::c_style) ||
        reinterpret_cast<uintptr_t>(a.data()) % alignof(uint64_t))
      throw std::invalid_argument("invalid guarded ranking counters");
    totals = static_cast<uint64_t*>(a.mutable_data());
  }

  void select(std::vector<Id>& candidates, const std::vector<double>& best, const NativeArray& scores,
              const std::vector<std::vector<Id>>& rows, Id width, size_t cap) {
    audit = totals && totals[Enabled] != 0;
    const auto count = std::min(cap, candidates.size());
    auto by_peak = [&](Id a, Id b) { return best[a] > best[b]; };
    if (!margin && !audit) {
      std::stable_sort(candidates.begin(), candidates.end(), by_peak);
      candidates.resize(count);
      return;
    }
    if (audit) {
      peak = candidates;
      std::stable_sort(peak.begin(), peak.end(), by_peak);
      peak.resize(count);
    }
    const bool rank_by_margin = candidates.size() > count && rows.size() > 1;
    const bool check_second = (dynamic || (audit && budget)) && count == 2;
    if (rank_by_margin || check_second) {
      for (Id e : candidates) evidence[e] = 0;
      for (size_t row = 0; row < rows.size(); ++row) {
        // First guard is the best excluded score. Normalizing by the
        // candidate cancels the row softmax denominator. Ties add zero.
        const double cutoff = scores.score(row, width);
        if (!std::isfinite(cutoff) || cutoff < 0) throw std::runtime_error("invalid guard cutoff");
        for (Id c = 0; c < width; ++c) {
          const Id e = rows[row][c];
          if (best[e] == -std::numeric_limits<double>::infinity()) continue;
          const double value = scores.score(row, c);
          if (value > cutoff && std::isfinite(value)) evidence[e] += 1.0 - cutoff / value;
        }
      }
    }
    if (rank_by_margin) {
      std::stable_sort(candidates.begin(), candidates.end(), [&](Id a, Id b) {
        return evidence[a] != evidence[b] ? evidence[a] > evidence[b] : by_peak(a, b);
      });
    } else {
      std::stable_sort(candidates.begin(), candidates.end(), by_peak);
    }
    candidates.resize(count);
    second = extra_victim = -1;
    if (check_second) {
      // With exactly two misses the cap-2 path uses peak order. Use the
      // cap-1 winner for both the fixed-cache audit and the live decision.
      const bool keep_other = rows.size() > 1 && evidence[candidates[1]] > evidence[candidates[0]];
      second = candidates[keep_other ? 0 : 1];
      const double value = evidence[second];
      if (dynamic && value < kSecondSlotMargin) {
        candidates.front() = candidates[keep_other ? 1 : 0];
        candidates.resize(1);  // Choose victims and reserve slots only for the actual loads.
      }
      if (audit && budget)
        bucket = (value >= 0.05) + (value >= 0.10) + (value >= 0.20) + (value >= kSecondSlotMargin);
    }
    if (audit) {
      peak.resize(candidates.size());
      alternative = candidates;
      if (!margin) candidates = peak;
    }
  }

  void observe(const std::unordered_set<Id>& requested, size_t loads) {
    auto hits = [&](const std::vector<Id>& ids) {
      return std::count_if(ids.begin(), ids.end(), [&](Id e) { return requested.count(e); });
    };
    const auto a = hits(peak), b = hits(alternative);
    std::sort(peak.begin(), peak.end());
    std::sort(alternative.begin(), alternative.end());
    if (budget && second >= 0) {
      if (extra_victim < 0) throw std::runtime_error("missing cap-1 victim evidence");
      const size_t outcome = requested.count(second) + 2 * requested.count(extra_victim);
      totals[Count + 4 * bucket + outcome] += 1;
    }
    if (dynamic && second >= 0) {
      totals[Eligible] += 1;
      if (alternative.size() == 1) {
        totals[Reduced] += 1;
        totals[SkippedNeeded] += requested.count(second);
      }
    }
    totals[Pairs] += 1;
    totals[Requested] += requested.size();
    totals[Prefetched] += peak.size();
    totals[Loaded] += loads;
    totals[Reloaded] += hits(evicted);
    totals[Changed] += peak != alternative;
    totals[PeakHits] += a;
    totals[MarginHits] += b;
    totals[Wins] += b > a;
    totals[Losses] += b < a;
    audit = false;
  }
};

// One arena is shared by the serialized demand callbacks of a diagnostic request.
// The reader enables it between requests and reads it only after completion.
// No Python objects, allocation or file operations are needed during replay.
struct NativeDemandAudit {
  static constexpr size_t kRows = 3, kColumns = 6, kSlots = 24;
  static constexpr size_t kRoutes = 4, kMissing = kRoutes + kRows * kColumns;
  static constexpr size_t kResident = kMissing + kRows * kColumns, kWords = kResident + kSlots;
  enum Header { Enabled, Count, Error };
  enum Failure : uint64_t { Overflow = 1, Invalid = 2 };
  py::array owner;
  volatile uint64_t* arena;
  size_t capacity;
  uint64_t pending = 0;

  explicit NativeDemandAudit(py::array array) : owner(std::move(array)) {
    if (owner.ndim() != 2 || owner.shape(0) < 2 || owner.shape(1) != kWords ||
        !owner.dtype().is(py::dtype::of<uint64_t>()) || !owner.writeable() ||
        !(owner.flags() & py::array::c_style) || reinterpret_cast<uintptr_t>(owner.data()) % alignof(uint64_t))
      throw std::invalid_argument("invalid demand audit arena");
    arena = static_cast<uint64_t*>(owner.mutable_data());
    capacity = static_cast<size_t>(owner.shape(0)) - 1;
  }

  void stage(Id layer, Id experts, const std::vector<std::vector<Id>>& rows,
             const std::vector<Id>& missing, const std::vector<Id>& resident) noexcept {
    pending = 0;
    if (arena[Enabled] != 1 || arena[Error]) return;
    const uint64_t count = arena[Count];
    if (count >= capacity) {
      arena[Error] = Overflow;
      return;
    }
    if (rows.empty() || rows.size() > kRows || rows.front().empty() || rows.front().size() > kColumns ||
        missing.size() > kRows * kColumns || resident.size() > kSlots) {
      arena[Error] = Invalid;
      return;
    }
    auto* record = arena + (count + 1) * kWords;
    std::fill_n(record, kWords, std::numeric_limits<uint64_t>::max());
    record[0] = layer;
    record[1] = rows.size();
    record[2] = rows.front().size();
    record[3] = missing.size();
    size_t index = kRoutes;
    for (const auto& row : rows) {
      for (Id id : row) {
        if (id < 0 || id >= experts) {
          arena[Error] = Invalid;
          return;
        }
        record[index++] = id;
      }
    }
    std::copy(missing.begin(), missing.end(), record + kMissing);
    std::copy(resident.begin(), resident.end(), record + kResident);
    pending = count + 1;
  }

  void publish() noexcept {
    if (!pending) return;
    std::atomic_thread_fence(std::memory_order_release);
    arena[Count] = pending;
    pending = 0;
  }
};

class NativeUpdate {
 public:
  MoeNativeTask task;
  std::shared_ptr<Policy> policy;
  std::shared_ptr<NativeTransfers> transfer;
  // Owners are constructed/destroyed with the GIL, never touched by execute().
  py::array ids_owner, map_owner;
  py::object scores_owner, buffers_owner;
  NativeArray ids, mapping;
  std::unique_ptr<NativeArray> scores;
  Id layer, cap;
  std::shared_ptr<GuardRanking> ranking;
  std::unique_ptr<NativeDemandAudit> demand_audit;
  Id guard_columns = 0;  // Additional low-ranked IDs are never load candidates.
  bool prefetch;
  std::shared_ptr<NativeParallelState> parallel;
  std::unique_ptr<NativeHitPrefix> prefix;
  std::shared_ptr<NativeNextFence> next_fence;
  struct Plan {
    std::vector<std::pair<Id, Id>> loads;
    std::vector<Id> victims, missing;
    Id third = -1;
    int votes = 0;
    std::vector<Id> original_victims;  // Profile-only LRC decision before applying guards.
    size_t routes = 0;
  };

  NativeUpdate(std::shared_ptr<Policy> p, std::shared_ptr<NativeTransfers> t,
               Id layer_idx, py::array id_array, py::object score_array,
               py::array map_array, bool pf, Id limit, py::object owners)
      : policy(std::move(p)), transfer(std::move(t)), ids_owner(id_array), map_owner(map_array),
        scores_owner(score_array), buffers_owner(owners), ids(id_array), mapping(map_array),
        layer(layer_idx), cap(limit), prefetch(pf) {
    auto integer = [](const py::array& a) {
      return a.dtype().is(py::dtype::of<int32_t>()) || a.dtype().is(py::dtype::of<int64_t>());
    };
    if (ids.shape.size() != 2 || !integer(id_array) || mapping.shape.size() != 1 ||
        !integer(map_array) || !map_array.writeable() ||
        !(map_array.flags() & py::array::c_style) || cap < 1 ||
        mapping.shape[0] != policy->num_experts() ||
        mapping.shape[0] != static_cast<Id>(transfer->sources.size()))
      throw std::invalid_argument("invalid native IDs/mapping/cap/table");
    if (layer < 0 || layer >= policy->num_layers()) throw std::invalid_argument("invalid native layer");
    if (!score_array.is_none()) {
      auto arr = score_array.cast<py::array>();
      scores = std::make_unique<NativeArray>(arr);
      if (scores->shape != ids.shape ||
          !(arr.dtype().is(py::dtype::of<float>()) || arr.dtype().is(py::dtype::of<double>())))
        throw std::invalid_argument("native scores must match IDs and be float32/64");
    }
    task.context = this;
    task.run = &NativeUpdate::run_task;
  }

  static void run_task(void* self) { static_cast<NativeUpdate*>(self)->execute(); }

  // Original shared-scale serial body: retain lock lifetime and omit later evidence work.
  // Original shared-scale serial body for controlled comparisons. Keep its
  // lock and local lifetimes; opt-in only, without per-expert capture evidence.
  void execute_reference() {
    NativeMeasurement measurement(transfer->profiler);
    const std::string context = measurement.call ?
        "backend=cpp|layer=" + std::to_string(layer) + "|kind=" +
        (prefetch ? "prefetch" : "reactive") + "|rows=" + std::to_string(ids.shape[0]) +
        "|call=" + std::to_string(measurement.call) : "";
    NativeRange host_range(measurement.get(), "host_callback", context);
    NativeRange update_range(measurement.get(), "update_weights", context);
    std::lock_guard<std::recursive_mutex> guard(policy->mutex);
    const Id n = mapping.shape[0];
    std::vector<Id> resident, original(n);
    std::set<Id> occupied;
    for (Id e = 0; e < n; ++e) {
      original[e] = mapping.mapping(e);
      if (original[e] < -1 || original[e] >= static_cast<Id>(transfer->destinations.size()) ||
          (original[e] >= 0 && !occupied.insert(original[e]).second))
        throw std::runtime_error("native mapping has invalid or duplicate slots");
      if (original[e] >= 0) resident.push_back(e);
    }
    std::vector<std::vector<Id>> rows(ids.shape[0], std::vector<Id>(ids.shape[1]));
    std::vector<std::vector<double>> values;
    if (scores) values.assign(ids.shape[0], std::vector<double>(ids.shape[1]));
    std::unordered_set<Id> needed;
    std::vector<Id> candidates;
    std::vector<double> best(n, -std::numeric_limits<double>::infinity());
    for (Id r = 0; r < ids.shape[0]; ++r) for (Id c = 0; c < ids.shape[1]; ++c) {
      Id e = ids.id(r, c);
      rows[r][c] = e;
      double value = scores ? scores->score(r, c) : -static_cast<double>(c * ids.shape[0] + r);
      if (scores) values[r][c] = value;
      if (e < 0 || e >= n) {
        if (prefetch) throw std::runtime_error("invalid prefetch expert ID");
        continue;
      }
      needed.insert(e);
      if (original[e] < 0 && value > best[e]) {
        if (best[e] == -std::numeric_limits<double>::infinity()) candidates.push_back(e);
        best[e] = value;
      }
    }
    if (!prefetch) policy->observe_values(layer, rows, values, bool(scores));
    std::vector<Id> missing;
    Id third = -1;
    int votes = 0;
    if (prefetch) {
      std::stable_sort(candidates.begin(), candidates.end(), [&](Id a, Id b) { return best[a] > best[b]; });
      candidates.resize(std::min(static_cast<size_t>(cap), candidates.size()));
      if (parallel && parallel->vote_third && candidates.size() == NativeParallelState::kVoteCap) {
        // Keep the original first two misses. A row gets at most one vote.
        third = candidates.back();
        for (const auto& row : rows)
          votes += std::find(row.begin(), row.end(), third) != row.end();
        if (votes < NativeParallelState::kMinimumRows) candidates.pop_back();
      }
      missing = candidates;
    } else for (Id e : needed) if (original[e] < 0) missing.push_back(e);
    // Explicit deterministic ordering, independent of Python's hash table.
    // Expert selection and victim ordering are unchanged; physical slot pairing
    // can differ. The mapping is committed only after all transfers complete.
    std::sort(missing.begin(), missing.end());
    auto victims = policy->choose(layer, resident, needed, missing.size());
    if (victims.size() != missing.size()) throw std::runtime_error("native expert cache has insufficient slots");
    std::vector<std::pair<Id, Id>> loads;
    for (size_t i = 0; i < missing.size(); ++i) loads.emplace_back(original[victims[i]], missing[i]);
    transfer->submit(loads, measurement.get(), context);
    for (size_t i = 0; i < missing.size(); ++i) {
      mapping.write(victims[i], -1);
      mapping.write(missing[i], loads[i].first);
    }
  }

  void execute() {
    NativeMeasurement measurement(transfer->profiler);
    const std::string context = measurement.call ?
        "backend=cpp|layer=" + std::to_string(layer) + "|kind=" +
        (prefetch ? "prefetch" : "reactive") + "|rows=" + std::to_string(ids.shape[0]) +
        "|call=" + std::to_string(measurement.call) + (parallel ? "|parallel=1" : "") : "";
    NativeRange host_range(measurement.get(), "host_callback", context);
    NativeRange update_range(measurement.get(), "update_weights", context);
    Plan work;
    if (parallel) {
      work = execute_parallel(measurement.get(), context);
    } else if (next_fence) {
      // A trailing prefetch may have no consumer in this capture.
      try {
        work = plan({}, nullptr, measurement.get() != nullptr);
        next_fence->enqueue(transfer->stream);
        transfer->submit(work.loads, measurement.get(), context);
        next_fence->retire();
        commit(work);
      } catch (...) {
        next_fence->fail();
        throw;
      }
    } else {
      std::lock_guard<std::recursive_mutex> guard(policy->mutex);
      work = plan({}, nullptr, measurement.get() != nullptr);
      transfer->submit(work.loads, measurement.get(), context);
      commit(work);
    }
    // Capture-only evidence. No Python/GIL or formatting during timed requests.
    if (measurement.get()) {
      auto join = [](const std::set<Id>& values) {
        std::string result;
        for (auto value : values) {
          if (!result.empty()) result += ",";
          result += std::to_string(value);
        }
        return result;
      };
      std::set<Id> requested;
      for (size_t r = 0; r < static_cast<size_t>(ids.shape[0]); ++r)
        for (size_t c = 0; c < static_cast<size_t>(ids.shape[1] - guard_columns); ++c) {
          auto e = ids.id(r, c);
          if (e >= 0 && e < mapping.shape[0]) requested.insert(e);
        }
      size_t bytes_per_expert = 0;
      for (auto size : transfer->sizes) bytes_per_expert += size;
      NativeRange evidence(measurement.get(), "expert_load_evidence",
          context + "|requested=" + join(requested) +
          "|loaded=" + join(std::set<Id>(work.missing.begin(), work.missing.end())) +
          "|evicted=" + join(std::set<Id>(work.victims.begin(), work.victims.end())) +
          "|bytes=" + std::to_string(bytes_per_expert * work.loads.size()) +
          (guard_columns ? "|lrc_victims=" + join(std::set<Id>(work.original_victims.begin(),
                                                            work.original_victims.end())) : "") +
          (prefix ? "|shifted=" + std::to_string(prefix->count) : "") +
          (prefetch && parallel && parallel->vote_third ?
           "|third=" + std::to_string(work.third) + "|votes=" + std::to_string(work.votes) : ""));
    }
  }

  Plan execute_parallel(NativeRanges* ranges, const std::string& context) {
    auto& state = *parallel;
    try {
      Plan work;
      bool planned_inflight = false, slot_fallback = false, copied_inflight = false;
      bool completed_fastpath_used = false, event_wait = false;
      size_t reused_inflight = 0;
      {
        std::unique_lock<std::mutex> lock(state.mutex);
        if (state.failed) throw std::runtime_error("parallel pair previously failed");
        if (prefetch) {
          if (state.produced != state.consumed)
            throw std::runtime_error("parallel prefetch reused before demand completion");
          state.ready = state.done = state.demand_copied = false;
          state.record_issued = false;
          work = plan({}, nullptr, ranges != nullptr);
          // Reserve destination slots before releasing the planning lock.
          commit(work);
          state.mapping.resize(mapping.shape[0]);
          if (state.reuse_plan) {
            // plan() has validated every slot. commit() only swaps owners of
            // occupied slots. Keep that exact generation for the demand worker.
            state.resident.clear();
            for (Id e = 0; e < mapping.shape[0]; ++e) {
              state.mapping[e] = mapping.mapping(e);
              if (state.mapping[e] >= 0) state.resident.push_back(e);
            }
          } else {
            for (Id e = 0; e < mapping.shape[0]; ++e) state.mapping[e] = mapping.mapping(e);
          }
          state.reserved = work.missing;
          ++state.produced;
          state.ready = true;
          state.changed.notify_all();
          if (transfer->cpu) state.wait(lock, [&] { return !state.hold_for_cpu_test; });
        } else {
          NativeRange dependency(ranges, "prefetch_plan_wait", context);
          state.wait(lock, [&] { return state.ready && state.produced == state.consumed + 1; });
          for (Id e = 0; e < mapping.shape[0]; ++e) mapping.write(e, state.mapping[e]);
          // Checked under state.mutex after the current generation's ready
          // predicate. With no in-flight writes, normal plan() already checks
          // capacity and chooses victims; no additional protected-slot scan
          // is needed. Keep mapping refresh, transfer completion and commit.
          if (state.completed_fastpath && state.done) {
            work = plan();
            completed_fastpath_used = true;
            ++state.completed_fastpath_calls;
          } else if (state.reuse_plan) {
            // Only the matching generation can reach here. Check protected
            // capacity inside plan() before mutating the LRC history.
            InflightCheck check;
            work = plan(state.reserved, &check);
            if (check.shortage) {
              slot_fallback = true;
              NativeRange fallback(ranges, "prefetch_slot_wait", context);
              state.wait(lock, [&] { return state.done; });
              work = plan();
            } else {
              planned_inflight = true;
              reused_inflight = check.reused;
            }
          } else {
            // In-flight destinations cannot be evicted. If they occupy too much
            // of the cache, safely wait and then reclaim unused prefetched slots.
            std::unordered_set<Id> needed, protected_ids;
            for (Id r = 0; r < ids.shape[0]; ++r) for (Id c = 0; c < ids.shape[1]; ++c) {
              auto e = ids.id(r, c);
              if (e >= 0 && e < mapping.shape[0]) needed.insert(e);
            }
            protected_ids = needed;
            if (!state.done) protected_ids.insert(state.reserved.begin(), state.reserved.end());
            size_t missing = 0, available = 0;
            for (auto e : needed) if (mapping.mapping(e) < 0) ++missing;
            for (Id e = 0; e < mapping.shape[0]; ++e)
              if (mapping.mapping(e) >= 0 && !protected_ids.count(e)) ++available;
            if (missing > available) {
              slot_fallback = true;
              NativeRange fallback(ranges, "prefetch_slot_wait", context);
              state.wait(lock, [&] { return state.done; });
            }
            planned_inflight = !state.done;
            if (planned_inflight)
              for (auto e : state.reserved) reused_inflight += needed.count(e);
            work = plan(state.done ? std::vector<Id>{} : state.reserved);
          }
        }
        // Planning is complete. Gate only actual demand copies, outside the
        // plan marker. wait() releases the pair lock. Keep the final barrier.
        if (!prefetch && state.stage_demand_copy && !state.done && !work.loads.empty()) {
          NativeRange stage(ranges, "prefetch_copy_gate", context);
          ++state.staged_calls;
          state.wait(lock, [&] { return state.done; });
        }
        if (!prefetch && state.device_ordered && !state.reserved.empty()) {
          // Planning can run immediately. Never enqueue a wait on an unrecorded
          // event, even if the demand thread reached its worker first.
          state.wait(lock, [&] { return state.record_issued; });
        }
      }
      // No cache-policy mutex is held while issuing ACL calls or waiting for DMA.
      if (next_fence && prefetch) next_fence->enqueue(transfer->stream);
      if (state.device_ordered && prefetch && !work.loads.empty()) {
        if (!state.copy_event) state.copy_event = std::make_unique<NativeCopyEvent>(transfer);
        if (state.scale_tail) {
          // Only release the other stream after the last large weight. The
          // remaining scales still belong to this stream and its final fence.
          transfer->enqueue_impl(work.loads, ranges, context, [&] { state.copy_event->record(); });
        } else {
          transfer->enqueue_impl(work.loads, ranges, context);
          state.copy_event->record();
        }
        {
          std::lock_guard<std::mutex> lock(state.mutex);
          state.record_issued = true;
          state.changed.notify_all();
        }
        transfer->finish(ranges, context);
      } else {
        if (state.device_ordered && !prefetch && !state.reserved.empty()) {
          // A zero-miss demand must still consume/reset the current event.
          state.copy_event->enqueue_wait(transfer->stream);
          event_wait = true;
        }
        if (prefix) {
          const size_t n = work.loads.size();
          prefix->count = prefix->prefix_size(n, work.routes);
          // mapping is this generation's post-prefetch snapshot. Hide ALL
          // overwritten slots, then expose only the complete leading experts.
          auto& first = prefix->visible;
          std::memcpy(first.data, mapping.data, mapping.shape[0] * mapping.itemsize);
          for (auto victim : work.victims) first.write(victim, -1);
          for (size_t i = 0; i < prefix->count; ++i)
            first.write(work.loads[i].second, work.loads[i].first);
          if (prefix->prepare_tail) {
            for (size_t i = prefix->count; i < n; ++i)
              first.write(work.loads[i].second, NativeHitPrefix::kPendingBase - work.loads[i].first);
          }
          auto signal = [&] { prefix->publish(transfer->stream); };
          if (prefix->w13_ready) {
            transfer->enqueue_impl<true>(work.loads, ranges, context,
                [&] { prefix->notify(transfer->stream, prefix->w13_ready); }, prefix->count, signal);
          } else {
            transfer->enqueue_impl(work.loads, ranges, context, nullptr, prefix->count, signal);
          }
          if (next_fence) next_fence->issue(transfer, prefix->last, n != 0);
          transfer->finish(ranges, context);
        } else if (next_fence && !prefetch) {
          // Original hit-only split: no extra snapshot or readiness signal.
          // The pair cannot advance until this demand commits under its mutex.
          transfer->enqueue_impl(work.loads, ranges, context);
          next_fence->issue(transfer, state.produced, !work.loads.empty());
          transfer->finish(ranges, context);
        } else {
          transfer->submit(work.loads, ranges, context);
          if (next_fence) next_fence->retire();
        }
      }
      {
        std::unique_lock<std::mutex> lock(state.mutex);
        if (prefetch) {
          state.done = true;
          state.changed.notify_all();
        } else {
          if (event_wait) ++state.event_waits;
          copied_inflight = !state.done && !work.loads.empty();
          state.demand_copied = true;
          state.changed.notify_all();
          NativeRange dependency(ranges, "prefetch_dependency_wait", context);
          state.wait(lock, [&] { return state.done; });
          commit(work);
          ++state.consumed;
        }
      }
      if (ranges && !prefetch) {
        NativeRange evidence(ranges, "parallel_execution", context +
            "|planned_inflight=" + std::to_string(planned_inflight) +
            "|copied_inflight=" + std::to_string(copied_inflight) +
            "|slot_fallback=" + std::to_string(slot_fallback) +
            "|reused_inflight=" + std::to_string(reused_inflight) +
            "|completed_fastpath=" + std::to_string(completed_fastpath_used) +
            "|demand_loads=" + std::to_string(work.loads.size()) +
            (state.scale_tail ? "|scale_tail=1" : "") +
            (state.device_ordered ? "|event_wait=" + std::to_string(event_wait) : ""));
      }
      return work;
    } catch (...) {
      if (next_fence) next_fence->fail();
      std::lock_guard<std::mutex> lock(state.mutex);
      state.failed = true;
      state.changed.notify_all();
      throw;
    }
  }

  struct InflightCheck {
    bool shortage = false;
    size_t reused = 0;
  };

  Plan plan(const std::vector<Id>& protected_inflight = {}, InflightCheck* check = nullptr, bool audit = false) {
    std::lock_guard<std::recursive_mutex> guard(policy->mutex);
    const Id n = mapping.shape[0];
    const bool use_snapshot = !prefetch && parallel && parallel->reuse_plan;
    std::vector<Id> local_resident, local_mapping;
    if (!use_snapshot) {
      local_mapping.resize(n);
      std::set<Id> occupied;
      for (Id e = 0; e < n; ++e) {
        const auto slot = mapping.mapping(e);
        local_mapping[e] = slot;
        if (slot < -1 || slot >= static_cast<Id>(transfer->destinations.size()) ||
            (slot >= 0 && !occupied.insert(slot).second))
          throw std::runtime_error("native mapping has invalid or duplicate slots");
        if (slot >= 0) local_resident.push_back(e);
      }
    }
    const auto& resident = use_snapshot ? parallel->resident : local_resident;
    const auto& original = use_snapshot ? parallel->mapping : local_mapping;
    std::vector<std::vector<Id>> rows(ids.shape[0], std::vector<Id>(ids.shape[1]));
    std::vector<std::vector<double>> values;
    if (scores) values.assign(ids.shape[0], std::vector<double>(ids.shape[1]));
    std::unordered_set<Id> needed;
    std::vector<Id> candidates;
    std::vector<double> best(use_snapshot ? 0 : n, -std::numeric_limits<double>::infinity());
    for (Id r = 0; r < ids.shape[0]; ++r) for (Id c = 0; c < ids.shape[1] - guard_columns; ++c) {
      Id e = ids.id(r, c);
      rows[r][c] = e;
      double value = scores ? scores->score(r, c) : -static_cast<double>(c * ids.shape[0] + r);
      if (scores) values[r][c] = value;
      if (e < 0 || e >= n) {
        if (prefetch) throw std::runtime_error("invalid prefetch expert ID");
        continue;
      }
      needed.insert(e);
      if (!use_snapshot && original[e] < 0 && value > best[e]) {
        if (best[e] == -std::numeric_limits<double>::infinity()) candidates.push_back(e);
        best[e] = value;
      }
    }
    if (check) {
      // Reservations are unique and already resident in the published map.
      // Count their union with demand against occupied (not physical) slots.
      for (Id e : protected_inflight) check->reused += needed.count(e);
      if (needed.size() + protected_inflight.size() - check->reused > resident.size()) {
        check->shortage = true;
        return {};
      }
    }
    if (!prefetch) policy->observe_values(layer, rows, values, bool(scores));
    std::vector<Id> missing;
    Id third = -1;
    int votes = 0;
    if (prefetch) {
      if (ranking) {
        ranking->select(candidates, best, *scores, rows, ids.shape[1] - guard_columns, cap);
      } else {
        std::stable_sort(candidates.begin(), candidates.end(), [&](Id a, Id b) { return best[a] > best[b]; });
        candidates.resize(std::min(static_cast<size_t>(cap), candidates.size()));
      }
      if (parallel && parallel->vote_third && candidates.size() == NativeParallelState::kVoteCap) {
        // Keep the original first two misses. A row gets at most one vote.
        third = candidates.back();
        for (const auto& row : rows)
          votes += std::find(row.begin(), row.end(), third) != row.end();
        if (votes < NativeParallelState::kMinimumRows) candidates.pop_back();
      }
      missing = candidates;
    } else for (Id e : needed) if (original[e] < 0) missing.push_back(e);
    // Explicit deterministic ordering, independent of Python's hash table.
    // Sorting affects slot assignment, not which missing experts are loaded.
    std::sort(missing.begin(), missing.end());
    // Only after capacity checks succeed, before adding in-flight exclusions.
    if (!prefetch && ranking && ranking->audit) ranking->observe(needed, missing.size());
    const size_t routes = needed.size();
    needed.insert(protected_inflight.begin(), protected_inflight.end());
    // Only prefetch can have guard columns. Keep the hard exclusions and
    // inspect enough extra LRC victims to bypass every soft guard once.
    const size_t extra = guard_columns * ids.shape[0];
    auto victims = policy->choose(layer, resident, needed, missing.size() + (missing.empty() ? 0 : extra));
    if (victims.size() < missing.size()) throw std::runtime_error("native expert cache has insufficient slots");
    std::vector<Id> original_victims;
    if (extra && !missing.empty()) {
      if (audit) original_victims.assign(victims.begin(), victims.begin() + missing.size());
      std::vector<Id> guards;
      guards.reserve(extra);
      for (Id r = 0; r < ids.shape[0]; ++r) for (Id c = ids.shape[1] - guard_columns; c < ids.shape[1]; ++c) {
        Id e = ids.id(r, c);
        if (e < 0 || e >= n) throw std::runtime_error("invalid prefetch guard ID");
        if (original[e] >= 0) guards.push_back(e);
      }
      auto guarded = [&](Id id) { return std::find(guards.begin(), guards.end(), id) != guards.end(); };
      // For one slot, Guard takes the first unguarded LRC candidate,
      // falling back to the first candidate when all are guarded.
      const bool compare_one = ranking && ranking->audit && ranking->budget && ranking->second >= 0;
      Id one_victim = -1;
      if (compare_one) {
        const auto it = std::find_if_not(victims.begin(), victims.end(), guarded);
        one_victim = it == victims.end() ? victims.front() : *it;
      }
      // Replace only guarded victims with unguarded alternatives. If none
      // remain, the regular LRC victims are still safe to use.
      size_t next = missing.size();
      for (size_t i = missing.size(); i > 0; --i) {
        if (!guarded(victims[i - 1])) continue;
        while (next < victims.size() && guarded(victims[next])) ++next;
        if (next == victims.size()) break;
        victims[i - 1] = victims[next++];
      }
      victims.resize(missing.size());
      if (compare_one) {
        if (victims.size() != 2 || (victims[0] != one_victim && victims[1] != one_victim))
          throw std::runtime_error("inconsistent one- and two-slot Guard victims");
        ranking->extra_victim = victims[victims[0] == one_victim ? 1 : 0];
        ranking->bucket = 2 * ranking->bucket + policy->in_recent_window(layer, ranking->extra_victim);
      }
    }
    if (prefetch && ranking && ranking->audit) ranking->evicted = victims;
    std::vector<std::pair<Id, Id>> loads;
    for (size_t i = 0; i < missing.size(); ++i) loads.emplace_back(original[victims[i]], missing[i]);
    // Both resident sources are post-prefetch, pre-demand. A failed in-flight
    // capacity check returns before this point and its retry records only once.
    if (demand_audit) demand_audit->stage(layer, n, rows, missing, resident);
    return {std::move(loads), std::move(victims), std::move(missing), third, votes, std::move(original_victims), routes};
  }
  void commit(const Plan& work) {
    for (size_t i = 0; i < work.missing.size(); ++i) {
      mapping.write(work.victims[i], -1);
      mapping.write(work.missing[i], work.loads[i].first);
    }
    if (demand_audit) demand_audit->publish();
  }
};

inline void bind_native_update(py::module_& m) {
  py::class_<NativeRanges, std::shared_ptr<NativeRanges>>(m, "NativeRanges")
      .def(py::init<>())
      .def("start", &NativeRanges::start)
      .def("status", [](NativeRanges& p) {
        const auto s = p.status();
        py::dict out; out["active"] = s.active; out["count"] = s.count;
        out["marker_errors"] = s.errors; out["inflight"] = s.inflight;
        out["marker_attempts"] = s.marker_attempts; return out;
      })
      .def("stop", [](NativeRanges& p) {
        std::pair<uint64_t, uint64_t> result;
        { py::gil_scoped_release release; result = p.stop(); }
        const auto [count, errors] = result;
        py::dict out; out["count"] = count; out["marker_errors"] = errors; return out;
      });
  py::class_<NativeTransfers, std::shared_ptr<NativeTransfers>>(m, "NativeTransfers")
      .def(py::init<NativeTransfers::Addresses, NativeTransfers::Addresses, std::vector<size_t>,
                    uintptr_t, const std::string&, bool>())
      .def(py::init<NativeTransfers::Addresses, NativeTransfers::Addresses, std::vector<size_t>,
                    uintptr_t, const std::string&, bool, const std::string&>())
      .def_readonly("completion_mode", &NativeTransfers::completion_mode)
      .def("enqueue", [](NativeTransfers& t, const std::vector<std::pair<Id, Id>>& loads) {
        py::gil_scoped_release release;
        t.enqueue(loads);
      })
      .def("enqueue_all", &NativeTransfers::enqueue_all, py::call_guard<py::gil_scoped_release>())
      .def("set_profiler", [](NativeTransfers& t, std::shared_ptr<NativeRanges> p) { t.profiler = std::move(p); })
      .def("fork_stream", [](NativeTransfers& t, uintptr_t stream) {
        if (!t.cpu && stream == reinterpret_cast<uintptr_t>(t.stream))
          throw std::invalid_argument("parallel copies require independent streams");
        auto copy = std::make_shared<NativeTransfers>(t.sources, t.destinations, t.sizes, stream, t.library_path, t.cpu,
                                                       t.completion_mode);
        copy->profiler = t.profiler;
        return copy;
      });
  py::class_<NativeParallelState, std::shared_ptr<NativeParallelState>>(m, "NativeParallelState")
      .def_readonly("completed_fastpath", &NativeParallelState::completed_fastpath)
      .def_readonly("reuse_plan", &NativeParallelState::reuse_plan)
      .def_readonly("stage_demand_copy", &NativeParallelState::stage_demand_copy)
      .def_readonly("vote_third", &NativeParallelState::vote_third)
      .def_readonly("device_ordered", &NativeParallelState::device_ordered)
      .def_readonly("scale_tail", &NativeParallelState::scale_tail)
      .def("status", [](NativeParallelState& s) {
        std::lock_guard<std::mutex> lock(s.mutex);
        py::dict d;
        d["produced"] = s.produced; d["consumed"] = s.consumed;
        d["ready"] = s.ready; d["done"] = s.done;
        d["demand_copied"] = s.demand_copied; d["failed"] = s.failed;
        d["completed_fastpath_calls"] = s.completed_fastpath_calls;
        d["staged_calls"] = s.staged_calls;
        d["event_waits"] = s.event_waits;
        return d;
      })
      .def("release_cpu_test", [](NativeParallelState& s) {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.hold_for_cpu_test = false;
        s.changed.notify_all();
      });
  auto get = [](py::capsule c) {
    if (!c.name() || std::string(c.name()) != MoeNativeTask::capsule_name)
      throw std::invalid_argument("invalid native capsule");
    auto* task = static_cast<MoeNativeTask*>(c.get_pointer());
    if (!task || task->abi != 1 || task->run != &NativeUpdate::run_task || !task->context)
      throw std::invalid_argument("parallel pair requires native update tasks");
    return static_cast<NativeUpdate*>(task->context);
  };
  m.def("configure_demand_audit", [get](py::capsule task, py::array arena) {
    auto* update = get(task);
    if (update->prefetch || update->demand_audit)
      throw std::invalid_argument("demand audit requires an unconfigured demand task");
    update->demand_audit = std::make_unique<NativeDemandAudit>(std::move(arena));
  }, py::arg("task"), py::arg("arena").noconvert());
  m.def("link_native_next_prefetch", [get](py::capsule demand, py::capsule following) {
    auto* d = get(demand);
    auto* p = get(following);
    if (d->prefetch || !p->prefetch || !d->parallel || !d->parallel->completed_fastpath ||
        d->parallel->device_ordered || d->parallel->stage_demand_copy || d->parallel->reuse_plan ||
        d->parallel->vote_third || d->transfer->sizes.size() != 4 ||
        (d->prefix && d->prefix->policy != NativeHitPrefix::Policy::Tail2 &&
         d->prefix->policy != NativeHitPrefix::Policy::Window) ||
        d->layer + 1 != p->layer || d->policy != p->policy || d->next_fence || p->next_fence ||
        p->parallel || d->mapping.data == p->mapping.data || d->transfer->cpu != p->transfer->cpu ||
        d->transfer->sizes != p->transfer->sizes || d->transfer->destinations == p->transfer->destinations ||
        (!p->transfer->cpu && d->transfer->stream == p->transfer->stream))
      throw std::invalid_argument("invalid tail2 next-prefetch edge");
    d->next_fence = p->next_fence = std::make_shared<NativeNextFence>();
  });
  m.def("link_native_parallel_tasks", [get](py::capsule pf, py::capsule demand, bool hold_cpu_test,
                                         bool completed_fastpath, bool reuse_plan, bool stage_demand_copy,
                                         bool device_ordered, bool vote_third, bool scale_tail, py::object hit_prefix) {
    if (device_ordered && (!completed_fastpath || stage_demand_copy))
      throw std::invalid_argument("device ordering requires fast path without Host staging");
    if (stage_demand_copy && !completed_fastpath)
      throw std::invalid_argument("stage_demand_copy requires completed_fastpath");
    if (reuse_plan && !completed_fastpath)
      throw std::invalid_argument("reuse_plan requires completed_fastpath");
    auto* p = get(pf); auto* d = get(demand);
    if (!p->prefetch || d->prefetch || p->layer != d->layer || p->policy != d->policy ||
        p->parallel || d->parallel || p->transfer == d->transfer ||
        p->transfer->cpu != d->transfer->cpu ||
        p->transfer->sources != d->transfer->sources || p->transfer->destinations != d->transfer->destinations ||
        p->transfer->sizes != d->transfer->sizes || p->mapping.data == d->mapping.data ||
        (!p->transfer->cpu && p->transfer->stream == d->transfer->stream) ||
        (hold_cpu_test && (!p->transfer->cpu || !d->transfer->cpu)))
      throw std::invalid_argument("invalid parallel prefetch/demand pair");
    if (p->next_fence && device_ordered)
      throw std::invalid_argument("next-prefetch edge requires direct same-layer submission");
    if (scale_tail && (!device_ordered || p->transfer->sizes.size() <= NativeTransfers::kWeightParts))
      throw std::invalid_argument("scale tail requires device ordering, two weights and trailing components");
    if (vote_third && (p->cap != NativeParallelState::kVoteCap || !completed_fastpath ||
                       stage_demand_copy || device_ordered))
      throw std::invalid_argument("third-candidate voting requires fast path, cap 3 and direct submission");
    auto state = std::make_shared<NativeParallelState>();
    state->hold_for_cpu_test = hold_cpu_test;
    state->completed_fastpath = completed_fastpath;
    state->reuse_plan = reuse_plan;
    state->stage_demand_copy = stage_demand_copy;
    state->device_ordered = device_ordered;
    state->scale_tail = scale_tail;
    state->vote_third = vote_third;
    if (!hit_prefix.is_none()) {
      auto config = hit_prefix.cast<py::tuple>();
      if (!completed_fastpath || stage_demand_copy || device_ordered || vote_third || reuse_plan ||
          (config.size() < 4 || config.size() > 6) || d->transfer->sizes.size() != 4)
        throw std::invalid_argument("demand prefix requires direct fast path and four expert fields");
      // Legacy four-field tuples retain the cap of four. Never silently
      // accept a different policy on either side of a captured graph.
      auto policy = NativeHitPrefix::Policy::Prefix4;
      bool prepare_tail = false;
      uintptr_t w13_ready = 0;
      if (config.size() >= 5) {
        const auto mode = py::isinstance<py::str>(config[4]) ? config[4].cast<std::string>() : "";
        if (config.size() == 6) {
          if (mode != "tail2_w13") throw std::invalid_argument("unexpected extra demand prefix field");
          w13_ready = config[5].cast<uintptr_t>();
          if (!w13_ready || w13_ready % alignof(uint64_t) ||
              w13_ready == config[1].cast<uintptr_t>() || w13_ready == config[2].cast<uintptr_t>())
            throw std::invalid_argument("invalid W13 signal");
        }
        prepare_tail = mode == "tail2_prep" || w13_ready;
        if (mode == "tail2" || prepare_tail) policy = NativeHitPrefix::Policy::Tail2;
        else if (mode == "window") policy = NativeHitPrefix::Policy::Window;
        else if (mode == "adaptive") policy = NativeHitPrefix::Policy::Adaptive;
        else throw std::invalid_argument("unknown demand prefix policy");
      }
      auto map = config[0].cast<py::array>();
      if (!map.writeable() || !(map.flags() & py::array::c_style) ||
          !map.dtype().is(d->map_owner.dtype()) || map.ndim() != 1 || map.shape(0) != d->mapping.shape[0] ||
          map.data() == d->mapping.data || map.data() == p->mapping.data)
        throw std::invalid_argument("invalid demand prefix snapshot");
      d->prefix = std::make_unique<NativeHitPrefix>(
          map, config[1].cast<uintptr_t>(), config[2].cast<uintptr_t>(),
          d->transfer->cpu, config[3].cast<std::string>());
      d->prefix->policy = policy;
      d->prefix->prepare_tail = prepare_tail;
      d->prefix->w13_ready = w13_ready;
    }
    d->ranking = p->ranking;
    p->parallel = d->parallel = state;
    return state;
  }, py::arg("prefetch"), py::arg("demand"), py::arg("hold_cpu_test") = false,
     py::arg("completed_fastpath") = false, py::arg("reuse_plan") = false,
     py::arg("stage_demand_copy") = false, py::arg("device_ordered") = false,
     py::arg("vote_third") = false, py::arg("scale_tail") = false,
     py::arg("hit_prefix") = py::none());
  m.def("native_update_task", [](std::shared_ptr<Policy> policy, std::shared_ptr<NativeTransfers> table,
                                 Id layer, py::array ids, py::object scores, py::array mapping,
                                 bool prefetch, Id cap, py::object owners) {
    auto* update = new NativeUpdate(policy, table, layer, ids, scores, mapping, prefetch, cap, owners);
    return py::capsule(&update->task, MoeNativeTask::capsule_name, [](void* ptr) {
      delete static_cast<NativeUpdate*>(static_cast<MoeNativeTask*>(ptr)->context);
    });
  });
  m.def("configure_guard_ranking", [get](py::capsule task, bool margin, py::object counters, bool dynamic) {
    auto* p = get(task);
    if (!p->prefetch || p->guard_columns <= 0 || p->parallel || p->ranking)
      throw std::invalid_argument("ranking requires an unlinked guarded prefetch");
    if (dynamic && (!margin || p->cap != 2 || p->guard_columns != 2))
      throw std::invalid_argument("dynamic prefetch requires margin ranking, cap 2 and two guards");
    p->ranking = std::make_shared<GuardRanking>(margin, p->mapping.shape[0], std::move(counters), dynamic);
  }, py::arg("task"), py::arg("margin"), py::arg("counters"), py::arg("dynamic") = false);
  m.def("guarded_prefetch_task", [](std::shared_ptr<Policy> policy, std::shared_ptr<NativeTransfers> table,
                                  Id layer, py::array ids, py::object scores, py::array mapping,
                                  bool prefetch, Id cap, py::object owners, Id extra) {
    if (!prefetch || ids.ndim() != 2 || extra <= 0 || extra >= ids.shape(1) || scores.is_none())
      throw std::invalid_argument("guard columns require scored prefetch and primary IDs");
    auto* update = new NativeUpdate(policy, table, layer, ids, scores, mapping, prefetch, cap, owners);
    update->guard_columns = extra;
    return py::capsule(&update->task, MoeNativeTask::capsule_name, [](void* ptr) {
      delete static_cast<NativeUpdate*>(static_cast<MoeNativeTask*>(ptr)->context);
    });
  });
  m.def("native_reference_update_task", [](std::shared_ptr<Policy> policy, std::shared_ptr<NativeTransfers> table,
                                 Id layer, py::array ids, py::object scores, py::array mapping,
                                 bool prefetch, Id cap, py::object owners) {
    auto* update = new NativeUpdate(policy, table, layer, ids, scores, mapping, prefetch, cap, owners);
    update->task.run = [](void* self) { static_cast<NativeUpdate*>(self)->execute_reference(); };
    return py::capsule(&update->task, MoeNativeTask::capsule_name, [](void* ptr) {
      delete static_cast<NativeUpdate*>(static_cast<MoeNativeTask*>(ptr)->context);
    });
  });
  m.def("run_native_update_for_test", [](py::capsule capsule) {
    if (!capsule.name() || std::string(capsule.name()) != MoeNativeTask::capsule_name)
      throw std::invalid_argument("invalid native capsule");
    auto* task = static_cast<MoeNativeTask*>(capsule.get_pointer());
    py::gil_scoped_release release;
    task->run(task->context);
  });
}
