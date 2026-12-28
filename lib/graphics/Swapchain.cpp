#include "imvk/graphics/Swapchain.hpp"
#include "imvk/graphics/Engine.hpp"

namespace imvk {
vkw::SwapChain GraphicsEngine::m_createSwapchain() {
  if (!m_swapchainFactory)
    throw std::logic_error("offscreen engine has no swapchain");
  auto &device = context().device();
  auto swapchain = vkw::SwapChain(device, [&]() {
    auto CICopy = m_swapchainFactory->getCreateInfo(device);
    CICopy.pNext = nullptr;
    CICopy.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CICopy.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    CICopy.oldSwapchain = nullptr;
    CICopy.pQueueFamilyIndices = nullptr;
    CICopy.imageUsage = m_swapchainUsage;
    return CICopy;
  }());
  // Images belong to the presentation engine until acquired. Initialize each
  // image only on its first successful acquisition, including after recreation.
  m_initializedSwapchainImages.assign(swapchain.images().size(), false);
  return swapchain;
}
SwapchainImpl::SwapchainImpl(GraphicsEngine &engine)
    : FONode<vkw::SwapChain, fon_type::cow, SwapchainImpl>(
          engine, constructNew(engine)) {}

vkw::SwapChain SwapchainImpl::constructNew(FramedEngine &engine) {
  return static_cast<GraphicsEngine &>(engine).m_createSwapchain();
}

vkw::ImageView<vkw::COLOR, vkw::V2DA>
SwapchainViewImpl::constructOne(FramedEngine &engine, unsigned id) {
  auto &image = swapchain().images()[id];
  VkComponentMapping mapping;
  mapping.r = VK_COMPONENT_SWIZZLE_IDENTITY;
  mapping.g = VK_COMPONENT_SWIZZLE_IDENTITY;
  mapping.b = VK_COMPONENT_SWIZZLE_IDENTITY;
  mapping.a = VK_COMPONENT_SWIZZLE_IDENTITY;
  return vkw::ImageView<vkw::COLOR, vkw::V2DA>(engine.context().device(), image,
                                               image.format(), 0u, 1u, 0u, 1u,
                                               mapping);
}

} // namespace imvk
