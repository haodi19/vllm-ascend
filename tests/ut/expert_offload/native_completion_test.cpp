// SPDX-License-Identifier: Apache-2.0
// Standalone CPU test: c++ -std=c++17 native_completion_test.cpp -o completion_test
#include "../../../csrc/lrc_policy/native_completion.h"
#include <cassert>
#include <iostream>
#include <vector>

int main() {
  using namespace std::chrono;
  auto exercise = [](std::vector<int> states, int error, int timeout_ms,
                     const char* expected_error, int expected_queries, int expected_yields) {
    int index = 0, yields = 0;
    uint64_t queries = 0;
    auto query = [&](int* status) {
      *status = states.at(index++);
      return error;
    };
    auto now = [&] { return steady_clock::time_point{} + milliseconds(yields); };
    bool failed = false;
    try {
      moe_native::query_until_complete(query, now, [&] { ++yields; }, milliseconds(timeout_ms), queries);
    } catch (const std::runtime_error& e) {
      failed = true;
      assert(expected_error && std::string(e.what()).find(expected_error) != std::string::npos);
    }
    assert(failed == (expected_error != nullptr));
    assert(queries == static_cast<uint64_t>(expected_queries));
    assert(yields == expected_yields);
  };
  exercise({0}, 0, 30, nullptr, 1, 0);  // Empty/already completed stream.
  exercise({1, 1, 1, 0}, 0, 30, nullptr, 4, 3);  // Never complete early.
  exercise({1, 1, 1}, 0, 2, "timed out", 3, 2);
  exercise({0}, 207001, 30, "207001", 1, 0);  // rc wins over COMPLETE.
  exercise({0xFFFF}, 0, 30, "invalid status", 1, 0);
  exercise({-1}, 0, 30, "invalid status", 1, 0);
  std::cout << "PASS native completion: complete, pending, timeout, error and invalid status\n";
}
