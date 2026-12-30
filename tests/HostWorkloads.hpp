#pragma once
#include "Test.hpp"

#include "imvk/graph/Workloads.hpp"
namespace imvk::graph {
template <typename T>
concept HostResult = std::same_as<T, uint64_t> || std::same_as<T, VkFormat>;
template <HostResult T> class SingleResultHost : public MatHostContext {
public:
  virtual T evaluate(const Frame &) = 0;
  void onHost(const Frame &frame, std::span<HostValue> results) final {
    results[0] = evaluate(frame);
  }
};
template <HostResult T> HostContext singleHost() {
  return {{std::same_as<T, VkFormat> ? ir::HostValueKind::format
                                     : ir::HostValueKind::integer},
          {},
          {}};
}
} // namespace imvk::graph
