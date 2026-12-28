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
  auto submit = [&](bool cancel) {
    bool recorded = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!recorded && std::chrono::steady_clock::now() < deadline) {
      window.pollEvents();
      try {
        engine.submitFrame([&](const Frame &) -> vkw::SubmitInfo {
          recorded = true;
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
} // namespace imvk::test
