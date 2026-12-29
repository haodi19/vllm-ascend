// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

namespace capacity {
constexpr uint32_t kSlots = 24;
constexpr uint32_t kRoutes = 6 * 6;
constexpr uint32_t kExperts = 64;

struct Input {
  uint32_t ids[kRoutes];  // Six rows, each in Top-K order.
  uint32_t resident[kSlots];
  uint32_t score[kExperts];
  uint32_t minOverlap;
};

struct Move {
  uint32_t expert, slot;
};

struct Plan {
  uint32_t unique, hits, firstCount, overlapCount, recycledCount;
  uint64_t retained;
  Move first[kSlots], overlap[kSlots], recycled[kSlots];
  uint32_t stage[kRoutes], slot[kRoutes], finalSlots[kSlots];
};

// Separate rankings avoid comparing a miss with a hit until the overlap constraint is known.
struct Ranking {
  uint32_t ids[kRoutes];
  uint64_t prefix[kRoutes + 1];
  uint32_t count;

  void sort(const Input& in) {
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t expert = ids[i];
      uint32_t j = i;
      while (j && in.score[ids[j - 1]] > in.score[expert]) {
        ids[j] = ids[j - 1];
        --j;
      }
      ids[j] = expert;
    }
    for (uint32_t i = 0; i < count; ++i) prefix[i + 1] = prefix[i] + in.score[ids[i]];
  }
};

// Only plans an overflowing layer. The caller enforces completion before each
// consumer and waits for the last stage-0 read before writing recycled slots.
inline bool makePlan(const Input& in, Plan& out) {
  out = Plan{};
  bool needed[kExperts]{};
  bool hit[kExperts]{};
  uint32_t slotOf[kExperts]{}, stageOf[kExperts]{}, freeSlots[kSlots]{};
  Ranking hits{}, misses{};
  for (auto id : in.ids) {
    if (id >= kExperts) return false;
    needed[id] = true;
  }
  uint32_t available = 0;
  for (uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto id = in.resident[slot];
    if (id >= kExperts || hit[id]) return false;
    hit[id] = true;
    slotOf[id] = slot;
    out.finalSlots[slot] = id;
    if (!needed[id]) freeSlots[available++] = slot;
  }
  for (uint32_t id = 0; id < kExperts; ++id) {
    if (!needed[id]) continue;
    auto& list = hit[id] ? hits : misses;
    list.ids[list.count++] = id;
  }
  out.unique = hits.count + misses.count;
  if (out.unique <= kSlots) return false;
  out.hits = hits.count;
  hits.sort(in);
  misses.sort(in);
  const uint32_t overflow = out.unique - kSlots;
  const uint32_t lower = overflow > out.hits ? overflow - out.hits : 0;
  const uint32_t reserve = in.minOverlap < available - lower ? in.minOverlap : available - lower;
  const uint64_t total = hits.prefix[hits.count] + misses.prefix[misses.count];
  for (uint32_t x = lower; x <= overflow && x <= available - reserve; ++x) {
    const uint64_t retained = total - hits.prefix[overflow - x] - misses.prefix[x];
    if (x == lower || retained > out.retained) {
      out.firstCount = x;
      out.retained = retained;
    }
  }
  const auto x = out.firstCount;
  out.overlapCount = available - x;
  out.recycledCount = overflow;
  for (uint32_t i = 0; i < misses.count; ++i) {
    const auto id = misses.ids[i];
    if (i < available) {
      slotOf[id] = freeSlots[i];
      if (i < x) {
        out.first[i] = {id, slotOf[id]};
      } else {
        out.overlap[i - x] = {id, slotOf[id]};
      }
    } else {
      const uint32_t j = i - available;
      const auto victim = j < x ? misses.ids[j] : hits.ids[j - x];
      slotOf[id] = slotOf[victim];
      out.recycled[j] = {id, slotOf[id]};
    }
    stageOf[id] = i < x ? 0 : 1;
    out.finalSlots[slotOf[id]] = id;
  }
  for (uint32_t i = 0; i < kRoutes; ++i) {
    out.stage[i] = stageOf[in.ids[i]];
    out.slot[i] = slotOf[in.ids[i]];
  }
  return true;
}
}  // namespace capacity
