#include "imvk/graph/Workloads.hpp"
namespace imvk::graph {
FramebufferInfoImpl::FramebufferInfoImpl(FramedEngine &ge,
                                         MatImage refAttachment)
    : FONode<FramebufferInfoFields, fon_type::cow, FramebufferInfoImpl>(
          ge, doConstructNew(ge, refAttachment),
          FOUses{&refAttachment->node()}) {}

FramebufferInfoFields FramebufferInfoImpl::constructNew(FramedEngine &engine) {
  auto *image = dynamic_cast<MatImageBase *>(&getUseRaw(0));
  assert(image);
  return doConstructNew(engine, image);
}

FramebufferInfoFields
FramebufferInfoImpl::doConstructNew(FramedEngine &ge, MatImage refAttachment) {
  FramebufferInfoFields ret{};
  ret.extents = refAttachment->info().extent;
  /// TODO: come up with better solution for swapchain identification here.
  ret.isSwapchain = refAttachment->type() == fon_type::ext;
  return ret;
}

} // namespace imvk::graph
