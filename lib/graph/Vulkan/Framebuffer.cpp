#include "imvk/graph/RuntimeObjects.hpp"
namespace imvk::graph {
RenderingInfoImpl::RenderingInfoImpl(
    FramedEngine &engine, std::span<const MatFormat> formats,
    std::span<const ir::AttachmentContract> bindings)
    : FONode(engine, FOUses{formats}) {
  assert(formats.size() == bindings.size());
  for (const auto &binding : bindings)
    m_roles.push_back(binding.role);
}
vkw::RenderingFormatInfo RenderingInfoImpl::constructNew(FramedEngine &) {
  vkw::RenderingFormatInfo result;
  for (size_t i = 0; i != m_roles.size(); ++i) {
    auto format = getUse<MatFormat>(i)->get();
    if (m_roles[i] == ir::AttachmentRole::color)
      result.addColorAttachment(format, false);
    else if (m_roles[i] == ir::AttachmentRole::depth)
      result.addDepthAttachment(format);
  }
  return result;
}

FramebufferInfoImpl::FramebufferInfoImpl(FramedEngine &ge,
                                         MatImage refAttachment,
                                         bool presentationSource)
    : FONode<FramebufferInfoFields, fon_type::cow, FramebufferInfoImpl>(
          ge, FOUses{&refAttachment->node()}),
      m_presentationSource(presentationSource) {}

bool FramebufferInfo::isPresentationSource() const {
  return static_cast<const FramebufferInfoImpl &>(**this)
             .isPresentationSource() ||
         isSwapchain();
}

bool FramebufferInfo::isSwapchain() const {
  auto *image = dynamic_cast<const MatImageBase *>(&(*this)->getUseRaw(0));
  assert(image);
  return image->type() == fon_type::ext;
}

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
