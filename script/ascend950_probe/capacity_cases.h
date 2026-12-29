// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "capacity_plan.h"

namespace capacity {
inline bool makeCase(uint32_t index, Input& in) {
  // Cover no free slots, no hits, a binding overlap constraint and tied scores.
  struct Case {
    uint32_t unique, hits, reserve;
  };
  constexpr Case cases[] = {{25, 24, 8}, {30, 0, 24}, {32, 14, 6}, {36, 7, 4}};
  if (index >= sizeof(cases) / sizeof(cases[0])) return false;
  const auto& c = cases[index];
  in = Input{};
  in.minOverlap = c.reserve;
  // Rotate the active IDs, including ID 63. Six consecutive ranks remain distinct.
  const uint32_t shift = kExperts - 1 - index * 7;
  for (uint32_t i = 0; i < kRoutes; ++i) in.ids[i] = (i % c.unique + shift) % kExperts;
  for (uint32_t i = 0; i < kSlots; ++i) {
    const auto id = i < c.hits ? i : c.unique + i - c.hits;
    in.resident[kSlots - 1 - i] = (id + shift) % kExperts;
  }
  for (uint32_t i = 0; i < c.unique; ++i) {
    in.score[in.ids[i]] = index == 3 ? 1 : (i < c.hits ? kExperts : 0) + i;
  }
  return true;
}

// CPU oracle. Independently rank each needed expert by pairwise comparisons.
// Enumerate every split and reject those that cannot satisfy the feasible reserve.
inline bool optimal(const Input& in, const Plan& plan, const bool* needed, const bool* resident) {
  uint32_t rank[kExperts]{};
  for (uint32_t i = 0; i < kExperts; ++i) {
    if (!needed[i]) continue;
    for (uint32_t j = 0; j < kExperts; ++j) {
      if (needed[j] && resident[j] == resident[i] &&
          (in.score[j] < in.score[i] || (in.score[j] == in.score[i] && j < i)))
        ++rank[i];
    }
  }
  uint32_t bestOverlap = 0;
  uint64_t bestScore = 0;
  uint32_t bestX = kRoutes;
  for (uint32_t x = 0; x <= plan.recycledCount; ++x) {
    const auto evictedHits = plan.recycledCount - x;
    if (evictedHits > plan.hits || plan.hits + x > kSlots) continue;
    const auto concurrent = kSlots - plan.hits - x;
    const auto met = concurrent < in.minOverlap ? concurrent : in.minOverlap;
    uint64_t score = 0;
    for (uint32_t id = 0; id < kExperts; ++id) {
      if (needed[id] && rank[id] >= (resident[id] ? evictedHits : x)) score += in.score[id];
    }
    if (bestX == kRoutes || met > bestOverlap || (met == bestOverlap && score > bestScore)) {
      bestOverlap = met;
      bestScore = score;
      bestX = x;
    }
  }
  return plan.retained == bestScore && plan.firstCount == bestX;
}

inline bool verifyPlan(const Input& in, const Plan& plan) {
  bool needed[kExperts]{}, resident[kExperts]{}, loaded[kExperts]{}, temporary[kExperts]{};
  uint32_t slots[kSlots]{}, unique = 0, hits = 0;
  for (auto id : in.ids) {
    if (id >= kExperts) return false;
    if (!needed[id]) ++unique;
    needed[id] = true;
  }
  for (uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto id = in.resident[slot];
    if (id >= kExperts || resident[id]) return false;
    resident[id] = true;
    slots[slot] = id;
    if (needed[id]) ++hits;
  }
  if (unique <= kSlots || plan.unique != unique || plan.hits != hits || plan.recycledCount != unique - kSlots ||
      plan.firstCount > kSlots - hits || plan.overlapCount != kSlots - hits - plan.firstCount)
    return false;
  const Move* groups[] = {plan.first, plan.overlap, plan.recycled};
  const uint32_t sizes[] = {plan.firstCount, plan.overlapCount, plan.recycledCount};
  for (uint32_t batch = 0; batch < 3; ++batch) {
    for (uint32_t i = 0; i < sizes[batch]; ++i) {
      const auto move = groups[batch][i];
      if (move.slot >= kSlots || move.expert >= kExperts || resident[move.expert] || !needed[move.expert] ||
          loaded[move.expert])
        return false;
      const auto previous = slots[move.slot];
      if (batch < 2 ? needed[previous] : !(resident[previous] || temporary[previous])) return false;
      slots[move.slot] = move.expert;
      loaded[move.expert] = true;
      temporary[move.expert] = batch == 0;
    }
    // At both ends of the overlapping copies all stage-0 operands must be intact.
    for (uint32_t i = 0; i < kRoutes; ++i) {
      const auto id = in.ids[i];
      const uint32_t stage = resident[id] || temporary[id] ? 0 : 1;
      if (plan.stage[i] != stage || plan.slot[i] >= kSlots) return false;
      if (stage == (batch == 2 ? 1U : 0U) && slots[plan.slot[i]] != id) return false;
    }
  }
  uint64_t retained = 0;
  bool finalSeen[kExperts]{};
  for (uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto id = slots[slot];
    if (plan.finalSlots[slot] != id || !needed[id] || temporary[id] || finalSeen[id]) return false;
    finalSeen[id] = true;
    retained += in.score[id];
  }
  for (uint32_t id = 0; id < kExperts; ++id) {
    if (loaded[id] != (needed[id] && !resident[id])) return false;
  }
  return retained == plan.retained && optimal(in, plan, needed, resident);
}
}  // namespace capacity
