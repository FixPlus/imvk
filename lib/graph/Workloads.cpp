#include "imvk/graph/Workloads.hpp"

namespace imvk::graph {
ir::WorkloadContract sceneContract(const Scene &scene) {
  ir::WorkloadContract result{ir::WorkloadKind::render, {}, {}, {}};
  result.hostInputs = scene.parameters;
  for (const auto &binding : scene.attachments) {
    if (ir::bindingWrites(binding))
      result.resultBindings.push_back(
          static_cast<int32_t>(result.bindings.size()));
    result.bindings.emplace_back(binding);
  }
  for (const auto &binding : scene.descriptors)
    result.bindings.emplace_back(binding);
  return result;
}
ir::WorkloadContract computeContract(const ComputeContext &context) {
  ir::WorkloadContract result{ir::WorkloadKind::compute, {}, {}, {}};
  result.hostInputs = context.parameters;
  for (const auto &binding : context.descriptors) {
    if (binding.writable)
      result.resultBindings.push_back(
          static_cast<int32_t>(result.bindings.size()));
    result.bindings.emplace_back(binding);
  }
  return result;
}
} // namespace imvk::graph
