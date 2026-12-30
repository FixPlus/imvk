#pragma once

#include <concepts>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "imvk/base/EngineBase.hpp"
#include "imvk/base/Object.hpp"
#include "imvk/graphics/Swapchain.hpp"

#include <vkw/CommandPool.hpp>
#include <vkw/Fence.hpp>
#include <vkw/Semaphore.hpp>

#include <functional>

namespace imvk {

struct GraphicsEngineCreateInfo {
  /// @brief Swapchain factory is used to create and maintain internal
  /// swapchain. User must provide their implementation of this interface. Pass
  /// null for no swapchain. Without swapchain engine won't be able to perform
  /// present operations.
  SwapchainFactory *swapchainFactory = nullptr;

  /// @brief Number of frames in flight to allocate resources to. Pass 0 for
  /// auto.
  unsigned maxFramesInFlight = 2;
};

class SemaphoreImpl final
    : public FONode<vkw::Semaphore, fon_type::swap_mut, SemaphoreImpl> {
public:
  SemaphoreImpl(FramedEngine &engine)
      : FONode<vkw::Semaphore, fon_type::swap_mut, SemaphoreImpl>(
            engine, [&](auto id) {
              return vkw::Semaphore(engine.context().device());
            }) {}

  void onUseAction(const Frame &frame, vkw::Semaphore &obj) {
    // do nothing
  }
};

class Semaphore : public FONodeView<SemaphoreImpl> {
public:
  Semaphore(auto &&...args)
      : FONodeView<SemaphoreImpl>(std::forward<decltype(args)>(args)...) {}
};

class SSemaphoreImpl final
    : public Swapchained<vkw::Semaphore, SSemaphoreImpl> {
public:
  template <std::convertible_to<Swapchain> T>
  SSemaphoreImpl(GraphicsEngine &engine, T &&swapchain)
      : Swapchained<vkw::Semaphore, SSemaphoreImpl>(
            engine, std::forward<T>(swapchain)) {}

  void onUseAction(const Frame &, vkw::Semaphore &obj) {
    // nothing to do.
  }

  vkw::Semaphore constructOne(FramedEngine &engine, unsigned image);
};

class SSemaphore : public FONodeView<SSemaphoreImpl> {
public:
  SSemaphore(auto &&...args)
      : FONodeView<SSemaphoreImpl>(std::forward<decltype(args)>(args)...) {}
};

/// @brief Graphics engine is used to render and present images using
/// swapchain. It supports all types of operation including compute and
/// transfer. Implements FramedEngine for swapchain image presenting sequence.
class GraphicsEngine : public FramedEngine {
public:
  GraphicsEngine(Context &context, const GraphicsEngineCreateInfo &CI);

  /// @brief override of similar template in FramedEngine.
  template <std::derived_from<FONodeBase> T, typename... Args>
  Ref<T> createNode(Args &&...args) {
    return new T(*this, std::forward<Args>(args)...);
  }
  const Swapchain &swapchain() const { return m_swapchain; }
  VkImageUsageFlags swapchainUsage() const { return m_swapchainUsage; }
  void submitFrame(auto &&frameRecord) {
    if (isRecording())
      throw std::logic_error("recursive frame recording is not allowed");
    m_recreateSwapchainIfNeeded();
    if (!m_swapchainFactory) {
      FramedEngine::submitFrame(
          [&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
            return std::invoke(std::forward<decltype(frameRecord)>(frameRecord),
                               frame);
          });
      return;
    }
    std::exception_ptr recordingFailure;
    FramedEngine::submitFrame(
        [&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
          if (!m_aquireSwapchainImage(frame))
            return std::nullopt;
          const auto &imageReady = m_prepareSwapchainImage(frame);
          // Prepare recovery synchronization before invoking user code.
          vkw::SubmitInfo submitInfo;
          submitInfo.addWaitCondition(imageReady,
                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
          submitInfo.addSignalTo(m_renderComplete->use(frame));
          try {
            auto finalInfo = std::invoke(
                std::forward<decltype(frameRecord)>(frameRecord), frame);
            finalInfo.addWaitCondition(imageReady,
                                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            finalInfo.addSignalTo(m_renderComplete->use(frame));
            submitInfo = std::move(finalInfo);
          } catch (...) {
            // Early offscreen work remains owned. Consume acquisition and
            // present the unchanged image, then rethrow the original failure.
            recordingFailure = std::current_exception();
          }
          return submitInfo;
        });
    if (recordingFailure)
      std::rethrow_exception(recordingFailure);
  }

  /// @brief Updates swapchain images usage flags. It does not do it immediately
  /// but rather delays it to next aquire image event.
  /// @param newUsage new usage flags.
  void setSwapchainUsage(VkImageUsageFlags newUsage) {
    if (!m_swapchainFactory)
      throw std::logic_error("offscreen engine has no swapchain");
    if (m_swapchainUsage != newUsage) {
      const auto capabilities =
          m_swapchainFactory->getSurface().getSurfaceCapabilities(
              context().device().physicalDevice());
      if ((capabilities.supportedUsageFlags & newUsage) != newUsage)
        throw std::invalid_argument(
            "surface does not support requested swapchain image usage");
      m_swapchainUsage = newUsage;
      m_needToRecreateSwapchain = true;
    }
  }
  ~GraphicsEngine() override;

private:
  void postSubmit(const Frame &frame) final;

  void m_recreateSwapchainIfNeeded();
  bool m_aquireSwapchainImage(const Frame &frame);
  const vkw::Semaphore &m_prepareSwapchainImage(const Frame &frame);
  bool m_surface_minimized();

  vkw::SwapChain m_createSwapchain();
  friend class SwapchainImpl;

  SwapchainFactory *m_swapchainFactory;
  VkImageUsageFlags m_swapchainUsage;
  // Construct before m_swapchain: m_createSwapchain resets this state.
  std::vector<bool> m_initializedSwapchainImages;
  Swapchain m_swapchain;
  SSemaphore m_renderComplete;
  Semaphore m_presentComplete;
  struct SwapchainInitialization;
  std::vector<std::unique_ptr<SwapchainInitialization>>
      m_swapchainInitialization;
  bool m_needToRecreateSwapchain = false;
};

} // namespace imvk
