#include "imvk/graphics/Engine.hpp"
#include "imvk/graphics/Swapchain.hpp"

#include <array>

namespace imvk {

vkw::Semaphore SSemaphoreImpl::constructOne(FramedEngine &engine,
                                            unsigned image) {
  return vkw::Semaphore(engine.context().device());
}

GraphicsEngine::GraphicsEngine(Context &context,
                               const GraphicsEngineCreateInfo &CI)
    : FramedEngine(context,
                   QueueCapsInfo{.present = CI.swapchainFactory != nullptr,
                                 .graphics = true,
                                 .compute = true,
                                 .transfer = true},
                   CI.maxFramesInFlight ? CI.maxFramesInFlight : 2),
      m_swapchainFactory(CI.swapchainFactory),
      m_swapchainUsage(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
      m_swapchain(CI.swapchainFactory ? Swapchain{*this} : Swapchain{nullptr}),
      m_renderComplete(CI.swapchainFactory ? SSemaphore{*this, m_swapchain}
                                           : SSemaphore{nullptr}),
      m_presentComplete(CI.swapchainFactory ? Semaphore{*this}
                                            : Semaphore{nullptr}) {}

bool GraphicsEngine::m_aquireSwapchainImage(const Frame &frame) {
  if (m_needToRecreateSwapchain && !m_surface_minimized()) {
    flush();
    m_swapchain->destroy(/* immediate*/ true);
    m_swapchain->construct();

    m_needToRecreateSwapchain = false;
    return false;
  }
  auto status =
      m_swapchain.get().acquireNextImage(m_presentComplete->use(frame),
                                         /* timeout in milliseconds*/ 1000);
  if (status == vkw::SwapChain::AcquireStatus::TIMEOUT) {
    return false;
  }
  if (status == vkw::SwapChain::AcquireStatus::OUT_OF_DATE ||
      status == vkw::SwapChain::AcquireStatus::SUBOPTIMAL) {
    flush();
    if (!m_surface_minimized()) {
      m_swapchain->destroy(/* immediate*/ true);
      m_swapchain->construct();
    }

    return false;
  }
  return true;
}

bool GraphicsEngine::m_surface_minimized() {
  auto extents =
      m_swapchainFactory->getSurface()
          .getSurfaceCapabilities(context().device().physicalDevice())
          .currentExtent;
  return extents.width == 0 || extents.height == 0;
}

GraphicsEngine::~GraphicsEngine() = default;

void GraphicsEngine::postSubmit(const Frame &frame) {
  if (!m_swapchainFactory)
    return;
  auto presentInfo =
      vkw::PresentInfo{swapchain()->use(frame), m_renderComplete->use(frame)};
  queue().acquire().get().present(presentInfo);
}

} // namespace imvk