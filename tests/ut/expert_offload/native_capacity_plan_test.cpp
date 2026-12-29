// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>
#include <stdio.h>

#include "../../../script/ascend950_probe/capacity_cases.h"

namespace {
using namespace capacity;

// Find the cheapest discarded set by directly adding one expert at a time.
// No sorting or prefix scores from the production planner are used.
bool minimalLoss(const Input& in, const Plan& plan, uint32_t n, uint32_t h) {
  constexpr uint32_t maxDiscard = kRoutes - kSlots;
  const uint32_t discard = n - kSlots;
  uint64_t cost[maxDiscard + 1][maxDiscard + 1];
  for (auto& row : cost)
    for (auto& v : row) v = UINT64_MAX;
  cost[0][0] = 0;
  uint64_t total = 0;
  for (uint32_t id = 0; id < n; ++id) {
    total += in.score[id];
    const uint32_t isMiss = id >= h;
    for (uint32_t k = discard; k; --k) {
      for (uint32_t m = isMiss; m <= k; ++m) {
        const auto prev = cost[k - 1][m - isMiss];
        if (prev != UINT64_MAX && prev + in.score[id] < cost[k][m]) cost[k][m] = prev + in.score[id];
      }
    }
  }
  uint64_t best = UINT64_MAX;
  uint32_t maxCovered = 0;
  for (uint32_t m = 0; m <= discard && m + h <= kSlots; ++m) {
    if (cost[discard][m] == UINT64_MAX) continue;
    auto covered = kSlots - h - m;
    if (covered > in.minOverlap) covered = in.minOverlap;
    if (covered > maxCovered || (covered == maxCovered && cost[discard][m] < best)) {
      best = cost[discard][m];
      maxCovered = covered;
    }
  }
  return plan.retained == total - best;
}

bool testErrors() {
  Input in{};
  Plan plan{};
  if (!makeCase(0, in) || !makePlan(in, plan)) return false;
  ++plan.recycledCount;
  if (verifyPlan(in, plan)) return false;
  in.ids[0] = kExperts;
  if (makePlan(in, plan)) return false;
  if (!makeCase(1, in)) return false;
  in.resident[0] = in.resident[1];
  if (makePlan(in, plan)) return false;
  if (!makeCase(2, in)) return false;
  for (uint32_t i = 0; i < kRoutes; ++i) in.ids[i] = i % kSlots;
  return !makePlan(in, plan);
}
}  // namespace

int main() {
  using namespace capacity;
  uint32_t cases = 0;
  Input in{};
  Plan plan{};
  if (!testErrors()) return 1;
  for (uint32_t i = 0; i < 4; ++i) {
    if (!makeCase(i, in) || !makePlan(in, plan) || !verifyPlan(in, plan)) return 2;
  }
  for (uint32_t n = kSlots + 1; n <= kRoutes; ++n) {
    for (uint32_t i = 0; i < kRoutes; ++i) in.ids[i] = i % n;
    for (uint32_t h = 0; h <= kSlots; ++h) {
      for (uint32_t i = 0; i < kSlots; ++i) in.resident[kSlots - 1 - i] = i < h ? i : n + i - h;
      for (uint32_t q = 0; q <= kSlots + 1; ++q) {
        in.minOverlap = q;
        for (uint32_t i = 0; i < n; ++i) in.score[i] = (i * 37 + n * h + q) % 13 + (q % 2 ? UINT32_MAX - 12 : 0);
        if (!makePlan(in, plan) || !verifyPlan(in, plan) || !minimalLoss(in, plan, n, h)) {
          fprintf(stderr, "Invalid capacity plan U=%u H=%u Q=%u\n", n, h, q);
          return 3;
        }
        ++cases;
      }
    }
  }
  printf("CAPACITY_PLAN PASS %u cases\n", cases);
  return 0;
}
