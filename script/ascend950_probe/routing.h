// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>
#include "capacity_plan.h"

constexpr uint32_t kRows = 3;
constexpr uint32_t kTopK = 6;
constexpr uint32_t kExperts = 32;
constexpr uint32_t kStages = 2;
constexpr uint32_t kSlots = 32;
constexpr uint32_t kRoutes = kRows * kTopK;

struct Assignment {
  uint32_t stage;
  uint32_t slot;
};

struct Routes {
  uint32_t generation;
  uint32_t resident;  // Bit e indicates that expert e is resident.
  uint32_t ids[kRows][kTopK];
  Assignment frozen[kExperts];  // Includes slots reserved for incoming weights.
  capacity::Input capacityInput;
};

struct Decision {
  uint32_t generation;
  uint32_t missing[kRows];  // Bit k indicates that row's k-th expert is missing.
  uint32_t counts[kStages][kSlots];
  uint32_t offsets[kStages + 1];  // Half-open ranges into packed[].
  uint32_t packed[kRoutes];       // Original row * kTopK + rank in stable slot order.
  uint32_t position[kRoutes];     // Inverse permutation for restoring each route.
  capacity::Plan capacityPlan;
};

// The launch argument is captured once. Both addresses stay fixed across replays.
struct KernelArgs {
  void* routes;
  void* decision;
};
