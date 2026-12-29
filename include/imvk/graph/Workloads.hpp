#pragma once
#include "imvk/graph/Runtime.hpp"
#include <functional>
#include <memory>

namespace imvk::graph {
/// Describes a host value producer and the factory for its runtime object.
template <HostResult T> struct HostContext final {
  struct RuntimeInfo {};

  std::function<std::unique_ptr<MatHostContext<T>>(const RuntimeEnvironment &,
                                                   const RuntimeInfo &)>
      materialize;
};

template <HostResult T>
ir::WorkloadContract hostContract(const HostContext<T> &) {
  constexpr auto result = std::same_as<T, VkFormat>
                              ? ir::HostResultKind::format
                              : ir::HostResultKind::integer;
  return {ir::WorkloadKind::host, result, {}, {}};
}

/// Describes a named render workload and the factory for its runtime object.
struct Scene final {
  struct RuntimeInfo {
    RenderingInfo renderingInfo;
    FramebufferInfo framebufferInfo;
    boost::container::small_vector<MatImageAttachment, 2> attachments;
    boost::container::small_vector<MatDescriptor, 2> descriptors;
  };

  boost::container::small_vector<ir::AttachmentContract, 2> attachments;
  boost::container::small_vector<ir::DescriptorContract, 2> descriptors;
  std::function<std::unique_ptr<MatScene>(const RuntimeEnvironment &,
                                          const RuntimeInfo &)>
      materialize;
};

/// @brief ComputeContext describes a named compute workload and
/// the pass descriptor layout and creates the object that records its kernel
/// invocations. Writable descriptors become updated image results.
struct ComputeContext final {
  struct RuntimeInfo {
    boost::container::small_vector<MatDescriptor, 2> descriptors;
  };

  boost::container::small_vector<ir::DescriptorContract, 2> descriptors;
  std::function<std::unique_ptr<MatComputeContext>(const RuntimeEnvironment &,
                                                   const RuntimeInfo &)>
      materialize;
};

ir::WorkloadContract sceneContract(const Scene &scene);
ir::WorkloadContract computeContract(const ComputeContext &context);

} // namespace imvk::graph
