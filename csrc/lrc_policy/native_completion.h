// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>

// aclrtStreamStatus (CANN): COMPLETE=0, NOT_READY=1. Any other value fails
// closed. Query completion is not permission to publish an unfinished mapping.
namespace moe_native {
constexpr int kStreamComplete = 0;
constexpr int kStreamNotReady = 1;

template <typename Query, typename Now, typename Yield>
void query_until_complete(Query query, Now now, Yield yield,
                          std::chrono::milliseconds timeout, uint64_t& queries) {
  const auto start = now();
  while (true) {
    int status = -1;
    const int rc = query(&status);
    ++queries;
    if (rc != 0)
      throw std::runtime_error("aclrtStreamQuery failed: " + std::to_string(rc));
    if (status == kStreamComplete) return;
    if (status != kStreamNotReady)
      throw std::runtime_error("aclrtStreamQuery returned invalid status: " + std::to_string(status));
    if (now() - start >= timeout)
      throw std::runtime_error("native stream completion query timed out");
    yield();
  }
}
}  // namespace moe_native
