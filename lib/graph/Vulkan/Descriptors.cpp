#include "Runtime.hpp"

namespace imvk::graph::vulkan_detail {
namespace {
template <VkDescriptorType Kind>
using DescriptorPayload =
    std::conditional_t<Kind == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                       vkw::Sampler, char>;
template <VkDescriptorType Kind>
class ImageAdaptorImpl : public FONode<DescriptorPayload<Kind>, fon_type::cow,
                                       ImageAdaptorImpl<Kind>> {
public:
  using Base =
      FONode<DescriptorPayload<Kind>, fon_type::cow, ImageAdaptorImpl<Kind>>;
  ImageAdaptorImpl(FramedEngine &engine, MatImageView view,
                   VkImageLayout layout)
      : Base(engine, FOUses{&view->node()}), m_layout(layout) {
    if (view->type() == fon_type::ext)
      throw MaterializationError(
          MaterializationError::Code::unsupportedExecution,
          "descriptor images require regular offscreen storage");
  }
  DescriptorPayload<Kind> constructNew(FramedEngine &engine) {
    if constexpr (Kind == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      VkSamplerCreateInfo info{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
      info.addressModeU = info.addressModeV = info.addressModeW =
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
      info.magFilter = info.minFilter = VK_FILTER_LINEAR;
      return vkw::Sampler(engine.context().device(), info);
    } else
      return 0;
  }
  VkImageLayout layout() const { return m_layout; }

private:
  VkImageLayout m_layout;
};
template <VkDescriptorType Kind>
class ImageAdaptor : public FONodeView<ImageAdaptorImpl<Kind>> {
public:
  ImageAdaptor(FramedEngine &engine, MatImageView view, VkImageLayout layout)
      : FONodeView<ImageAdaptorImpl<Kind>>(engine, std::move(view), layout) {}
  static void descriptorWrite(FrameID frame, vkw::DescriptorSet &set,
                              FONodeBase &object, unsigned binding) {
    auto &adaptor = static_cast<ImageAdaptorImpl<Kind> &>(object);
    auto *view = dynamic_cast<MatImageViewBase *>(&object.getUseRaw(0));
    assert(view);
    VkSampler sampler = VK_NULL_HANDLE;
    if constexpr (Kind == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      sampler = adaptor.get();
    vkw::DescriptorWrite write(binding, Kind);
    write.addImage(sampler, view->view(frame), adaptor.layout());
    set.write(write);
  }
};
} // namespace
Scene::MaterializedDescriptor
createDescriptor(GraphicsEngine &engine, MatImage image, MatImageView view,
                 const ir::DescriptorContract &binding) {
  auto layout = static_cast<VkImageLayout>(binding.use.layout);
  Descriptor descriptor = [&]() -> Descriptor {
    switch (binding.kind) {
    case ir::DescriptorKind::sampledImage:
      return Descriptor(engine, ImageAdaptor<VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE>(
                                    engine, view, layout));
    case ir::DescriptorKind::combinedSampler:
      return Descriptor(engine,
                        ImageAdaptor<VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER>(
                            engine, view, layout));
    case ir::DescriptorKind::storageImage:
      return Descriptor(engine, ImageAdaptor<VK_DESCRIPTOR_TYPE_STORAGE_IMAGE>(
                                    engine, view, layout));
    }
    throw MaterializationError(MaterializationError::Code::unsupportedExecution,
                               "unsupported image descriptor kind");
  }();
  return {std::move(descriptor), std::move(image)};
}
} // namespace imvk::graph::vulkan_detail
