#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace imvk::graph {
struct ResourceStatistics {
  int64_t storage = 0;
  uint64_t source = 0;
  bool external = false;
  uint64_t allocations = 0, reallocations = 0;
  uint64_t liveAllocations = 0, liveBytes = 0;
  uint64_t peakBytes = 0;
  uint32_t format = 0, layers = 0, mips = 0;
  std::array<uint32_t, 3> extent{};
};
struct StageStatistics {
  size_t operation = 0;
  uint64_t source = 0;
  std::string name;
  double cpuMilliseconds = 0;
};
// CPU recording timings (including callbacks/lazy resource reconstruction), not
// GPU timestamps. Allocation bytes come from vkw's allocator and include all
// owned frames-in-flight copies and retired images until their deferred
// destruction.
struct RuntimeStatistics {
  uint64_t frame = 0;
  bool succeeded = false, stagesMeasured = false;
  double frameIntervalMilliseconds = 0, cpuMilliseconds = 0;
  uint64_t allocations = 0, reallocations = 0;
  uint64_t liveBytes = 0, peakBytes = 0;
  std::vector<StageStatistics> stages;
  std::vector<ResourceStatistics> resources;
};
} // namespace imvk::graph
