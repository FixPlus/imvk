#include "../Test.hpp"
#include "IMVKDevice.hpp"
#include "IMVKWindow.hpp"
#include "imvk/graphics/Engine.hpp"
#include <array>
#include <chrono>
#include <thread>

namespace imvk::test {
namespace {
struct CancelRecording {};
} // namespace

TEST(Presentation, EmptyAndCancelledFirstFramesSurviveSwapchainRecreation) {
  utils::Device device{{.enableValidation = true}};
  utils::Window window{
      {.title = "imvk presentation test", .width = 128, .height = 96},
      device.get().parent()};
  Context context{device.get(), device.getAllocator(), {}};
  GraphicsEngine engine{context, {.swapchainFactory = &window}};
  const auto [width, height] = window.getSize();
  const auto extent =
      engine.swapchain().get().images().front().fullInfo().extent;
  EXPECT_EQ(extent.width, static_cast<uint32_t>(width));
  EXPECT_EQ(extent.height, static_cast<uint32_t>(height));
  auto submit = [&](bool cancel) {
    bool recorded = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!recorded && std::chrono::steady_clock::now() < deadline) {
      window.pollEvents();
      try {
        engine.submitFrame([&](const Frame &frame) -> vkw::SubmitInfo {
          recorded = true;
          EXPECT_THROW(engine.flush(), std::logic_error);
          auto early = frame.submit({});
          frame.submit({});
          EXPECT_TRUE(frame.wait(early));
          if (cancel)
            throw CancelRecording{};
          return {};
        });
        EXPECT_FALSE(recorded && cancel);
      } catch (const CancelRecording &) {
        EXPECT_TRUE(cancel);
      }
      if (!recorded)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return recorded;
  };

  // Neither path supplies commands to put a fresh image in PRESENT_SRC_KHR.
  // The engine must initialize only the acquired image and consume its signal.
  ASSERT_TRUE(submit(true));
  for (unsigned i = 0; i < 8; ++i)
    ASSERT_TRUE(submit(false));

  auto capabilities =
      window.getSurface().getSurfaceCapabilities(device.get().physicalDevice());
  if (capabilities.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) {
    for (auto usage : std::array<VkImageUsageFlags, 2>{
             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT}) {
      engine.setSwapchainUsage(usage);
      ASSERT_TRUE(submit(true));
      for (unsigned i = 0; i < 8; ++i)
        ASSERT_TRUE(submit(false));
    }
  }
  engine.flush();
}

TEST(Presentation, RecreationCallbackBorrowsEngineAndClearsOnDestruction) {
  utils::Device device{{.enableValidation = true}};
  utils::Window window{
      {.title = "imvk callback lifetime test", .width = 128, .height = 96},
      device.get().parent()};
  struct Factory : SwapchainFactory {
    explicit Factory(utils::Window &window) : window(window) {}
    const VkSwapchainCreateInfoKHR &
    getCreateInfo(vkw::Device &device) override {
      return window.getCreateInfo(device);
    }
    vkw::Surface &getSurface() noexcept override { return window.getSurface(); }
    void setRecreateCallback(RecreateCallbackType value,
                             void *data = nullptr) noexcept override {
      callback = value;
      context = data;
      window.setRecreateCallback(value, data);
    }
    utils::Window &window;
    RecreateCallbackType callback = nullptr;
    void *context = nullptr;
  } factory(window);
  Context context{device.get(), device.getAllocator(), {}};
  {
    GraphicsEngine engine{context, {.swapchainFactory = &factory}};
    EXPECT_NE(factory.callback, nullptr);
    EXPECT_EQ(factory.context, &engine);
  }
  EXPECT_EQ(factory.callback, nullptr);
  EXPECT_EQ(factory.context, nullptr);
}
} // namespace imvk::test
