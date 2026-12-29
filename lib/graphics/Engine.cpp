#include "imvk/graphics/Engine.hpp"
#include "imvk/graphics/Swapchain.hpp"

#include <array>

namespace imvk {

struct GraphicsEngine::SwapchainInitialization {
  explicit SwapchainInitialization(GraphicsEngine &engine)
      : commands(engine.commandPool()), ready(engine.context().device()) {}
  vkw::PrimaryCommandBuffer commands;
  vkw::Semaphore ready;
};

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
                                            : Semaphore{nullptr}) {
  if (m_swapchainFactory) {
    m_swapchainInitialization.reserve(getFIFCount());
    for (unsigned i = 0; i < getFIFCount(); ++i)
      m_swapchainInitialization.push_back(
          std::make_unique<SwapchainInitialization>(*this));
    m_swapchainFactory->setRecreateCallback(
        [](void *context) {
          static_cast<GraphicsEngine *>(context)->m_needToRecreateSwapchain =
              true;
        },
        this);
  }
}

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
  if (status == vkw::SwapChain::AcquireStatus::TIMEOUT ||
      status == vkw::SwapChain::AcquireStatus::NOT_READY) {
    return false;
  }
  if (status == vkw::SwapChain::AcquireStatus::OUT_OF_DATE) {
    flush();
    if (!m_surface_minimized()) {
      m_swapchain->destroy(/* immediate*/ true);
      m_swapchain->construct();
    }

    return false;
  }
  // SUBOPTIMAL still acquires an image and signals the semaphore. Consume it
  // normally, then recreate on the next frame instead of abandoning the signal.
  if (status == vkw::SwapChain::AcquireStatus::SUBOPTIMAL)
    m_needToRecreateSwapchain = true;
  return true;
}

const vkw::Semaphore &
GraphicsEngine::m_prepareSwapchainImage(const Frame &frame) {
  const auto &acquired = m_presentComplete->use(frame);
  auto &swapchain = m_swapchain.get();
  auto index = swapchain.currentImage();
  if (m_initializedSwapchainImages[index])
    return acquired;

  auto &initialization = *m_swapchainInitialization[frame.id()];
  {
    vkw::BufferRecorder recorder{initialization.commands,
                                 VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VkImageMemoryBarrier barrier{.sType =
                                     VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    const auto &image = swapchain.images()[index];
    barrier.image = image.operator VkImage();
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                image.fullInfo().arrayLayers};
    auto transfer = recorder.beginTransferPass();
    transfer.imageMemoryBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                std::array{barrier});
  }
  vkw::SubmitInfo initialize;
  initialize.addWaitCondition(acquired, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  initialize.addCommands(initialization.commands);
  initialize.addSignalTo(initialization.ready);
  queue().acquire().get().submit(initialize);
  m_initializedSwapchainImages[index] = true;
  // The frame submission consumes this signal, even if its recorder throws.
  // Its fence also protects these per-frame initialization resources from
  // reuse.
  return initialization.ready;
}

bool GraphicsEngine::m_surface_minimized() {
  auto extents =
      m_swapchainFactory->getSurface()
          .getSurfaceCapabilities(context().device().physicalDevice())
          .currentExtent;
  return extents.width == 0 || extents.height == 0;
}

GraphicsEngine::~GraphicsEngine() {
  if (m_swapchainFactory) {
    m_swapchainFactory->setRecreateCallback(nullptr);
    flush();
  }
}

void GraphicsEngine::postSubmit(const Frame &frame) {
  if (!m_swapchainFactory)
    return;
  auto presentInfo =
      vkw::PresentInfo{swapchain()->use(frame), m_renderComplete->use(frame)};
  queue().acquire().get().present(presentInfo);
}

} // namespace imvk
