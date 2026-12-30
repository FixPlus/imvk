#pragma once
#include "imvk/graph/Runtime.hpp"
#include <functional>
#include <memory>

namespace imvk::graph {
/// Ordered host signature and the factory for its runtime object.
struct HostContext final {
  struct RuntimeInfo {
    std::span<const MatHostInput> inputs;
    std::span<const ir::HostValueKind> results;
  };
  std::vector<ir::HostValueKind> results;
  std::vector<ir::HostValueKind> inputs;
  std::function<std::unique_ptr<MatHostContext>(const RuntimeEnvironment &,
                                                const RuntimeInfo &)>
      materialize;
};
inline ir::WorkloadContract hostContract(const HostContext &context) {
  return {ir::WorkloadKind::host, context.results, {}, {}, context.inputs};
}

/// Describes a named render workload and the factory for its runtime object.
struct Scene final {
  struct RuntimeInfo {
    RenderingInfo renderingInfo;
    FramebufferInfo framebufferInfo;
    boost::container::small_vector<MatImageAttachment, 2> attachments;
    boost::container::small_vector<MatDescriptor, 2> descriptors;
    std::span<const MatHostInput> parameters;
  };

  boost::container::small_vector<ir::AttachmentContract, 2> attachments;
  boost::container::small_vector<ir::DescriptorContract, 2> descriptors;
  std::function<std::unique_ptr<MatScene>(const RuntimeEnvironment &,
                                          const RuntimeInfo &)>
      materialize;
  std::vector<ir::HostValueKind> parameters;
};

/// @brief ComputeContext describes a named compute workload and
/// the pass descriptor layout and creates the object that records its kernel
/// invocations. Writable descriptors become updated image results.
struct ComputeContext final {
  struct RuntimeInfo {
    boost::container::small_vector<MatDescriptor, 2> descriptors;
    std::span<const MatHostInput> parameters;
  };

  boost::container::small_vector<ir::DescriptorContract, 2> descriptors;
  std::function<std::unique_ptr<MatComputeContext>(const RuntimeEnvironment &,
                                                   const RuntimeInfo &)>
      materialize;
  std::vector<ir::HostValueKind> parameters;
};

ir::WorkloadContract sceneContract(const Scene &scene);
ir::WorkloadContract computeContract(const ComputeContext &context);

} // namespace imvk::graph
