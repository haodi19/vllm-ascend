// SPDX-License-Identifier: Apache-2.0
// Separate, opt-in host executable. A matching protocol does not test CCU execution.
#include <cstdint>
#include <cstdio>
#include <set>
#include <utility>
#include <vector>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_rank_graph.h>
#ifdef PROBE_CCU_INSTANCE
  #include <hccl/hccl_ccu_res.h>
#endif

namespace {
constexpr uint32_t kRanks = 2;
using Candidates = std::set<std::pair<uint32_t, int>>;

bool check(int code, const char* call) {
  if (code == 0) return true;
  std::fprintf(stderr, "%s failed (code=%d)\n", call, code);
  return false;
}

#define CHECK_STATUS(call) check(static_cast<int>(call), #call)

void inspectInstance(HcclComm comm, uint32_t rank) {
#ifdef PROBE_CCU_INSTANCE
  // CANN 9.1 documents one instance per communicator. Only inspect it, never
  // register or launch any kernel. The communicator owns the handle.
  CcuInsHandle handle{};
  uint32_t count = 0;
  const auto rc = HcclCommQueryCcuIns(comm, &handle, &count);
  std::printf("CCU_INSTANCE rank=%u rc=%d count=%u result=%s\n", rank, static_cast<int>(rc), count,
              rc == HCCL_SUCCESS && count == 1 ? "FOUND" : "INCONCLUSIVE");
#else
  std::printf("CCU_INSTANCE rank=%u result=NO_QUERY_API\n", rank);
#endif
}

bool readLinks(HcclComm comm, uint32_t src, uint32_t dst, Candidates& candidates) {
  uint32_t* layers = nullptr;
  uint32_t count = 0;
  if (!CHECK_STATUS(HcclRankGraphGetLayers(comm, &layers, &count)) || !layers || !count) {
    std::fprintf(stderr, "No topology layers for rank %u\n", src);
    return false;
  }
  // The next query may invalidate library-owned data.
  const std::vector<uint32_t> layerIds(layers, layers + count);
  bool sawLink = false;
  for (const auto layer : layerIds) {
    CommLink* links = nullptr;
    uint32_t size = 0;
    if (!CHECK_STATUS(HcclRankGraphGetLinks(comm, layer, src, dst, &links, &size)) || (size && !links)) {
      std::fprintf(stderr, "Cannot query rank %u -> %u layer %u\n", src, dst, layer);
      return false;
    }
    std::printf("HCCL_LINKS src=%u dst=%u layer=%u count=%u\n", src, dst, layer, size);
    for (uint32_t i = 0; i < size; ++i) {
      const auto protocol = links[i].linkAttr.linkProtocol;
      const bool ctp = protocol == COMM_PROTOCOL_UBC_CTP;
      const bool tp = protocol == COMM_PROTOCOL_UBC_TP;
      std::printf("HCCL_LINK src=%u dst=%u layer=%u protocol=%d candidate=%s\n", src, dst, layer,
                  static_cast<int>(protocol),
                  ctp  ? "UBC_CTP"
                  : tp ? "UBC_TP"
                       : "no");
      if (ctp || tp) candidates.emplace(layer, static_cast<int>(protocol));
      sawLink = true;
    }
  }
  if (!sawLink) std::fprintf(stderr, "No links reported for rank %u -> %u\n", src, dst);
  return sawLink;
}

bool probe(bool& matched) {
  if (!CHECK_STATUS(aclInit(nullptr))) return false;
  uint32_t visible = 0;
  bool ok = CHECK_STATUS(aclrtGetDeviceCount(&visible));
  if (ok && visible != kRanks) {
    std::fprintf(stderr, "Expected exactly two visible devices, got %u\n", visible);
    ok = false;
  }

  int32_t devices[kRanks] = {0, 1};
  aclrtContext contexts[kRanks]{};
  HcclComm comms[kRanks]{};
  uint32_t opened = 0;
  for (uint32_t rank = 0; ok && rank < kRanks; ++rank) {
    ok = CHECK_STATUS(aclrtSetDevice(devices[rank]));
    if (ok) {
      ++opened;
      ok = CHECK_STATUS(aclrtGetCurrentContext(&contexts[rank]));
    }
  }
  // No collective or data transfer is issued. Read both communicators serially.
  ok = ok && CHECK_STATUS(HcclCommInitAll(kRanks, devices, comms));
  if (ok) {
    Candidates candidates[kRanks];
    for (uint32_t src = 0; src < kRanks; ++src) {
      if (!CHECK_STATUS(aclrtSetCurrentContext(contexts[src]))) {
        ok = false;
        continue;
      }
      ok &= readLinks(comms[src], src, 1U - src, candidates[src]);
      inspectInstance(comms[src], src);
    }
    for (const auto& key : candidates[0]) {
      if (candidates[1].count(key)) matched = true;
    }
    for (uint32_t rank = 0; rank < kRanks; ++rank) {
      ok &= CHECK_STATUS(aclrtSetCurrentContext(contexts[rank]));
      ok &= CHECK_STATUS(HcclCommDestroy(comms[rank]));
    }
  }
  while (opened) {
    --opened;
    ok &= CHECK_STATUS(aclrtResetDevice(devices[opened]));
  }
  ok &= CHECK_STATUS(aclFinalize());
  return ok;
}
}  // namespace

int main() {
  std::setbuf(stdout, nullptr);
  bool matched = false;
  if (!probe(matched)) {
    std::puts("CCU_LINKS INCONCLUSIVE");
    return 1;
  }
  std::puts(matched ? "CCU_LINKS BIDIRECTIONAL_CANDIDATE" : "CCU_LINKS NO_BIDIRECTIONAL_CANDIDATE");
  return 0;
}
