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

#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"
namespace imvk::test {
TEST(Presentation,
     AutomaticReadbackStaysOffscreenAndRecoversAfterAcceptedWork) {
  utils::Device device{{.enableValidation = true}};
  utils::Window window{
      {.title = "imvk automatic presentation", .width = 128, .height = 96},
      device.get().parent()};
  Context context{device.get(), device.getAllocator(), {}};
  GraphicsEngine engine{context, {.swapchainFactory = &window}};
  auto capabilities =
      window.getSurface().getSurfaceCapabilities(device.get().physicalDevice());
  if (!(capabilities.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
    GTEST_SKIP() << "surface cannot accept the final presentation copy";
  graph::RuntimeEnvironment environment(engine);
  mlir::MLIRContext mlirContext;
  ir::GraphBuilder source(mlirContext);
  graph::WorkloadRegistry registry;
  struct Empty final : graph::MatScene {
    void onDraw(vkw::RenderPassRecorder &, const Frame &) override {}
  };
  auto format = engine.swapchain().get().images().front().fullInfo().format;
  auto attachment = ir::colorAttachment();
  ir::WorkloadContract render{ir::WorkloadKind::render, {}, {attachment}, {0}};
  registry.setRender("clear", render, [](const auto &, const auto &info) {
    EXPECT_FALSE(info.framebufferInfo.isSwapchain());
    EXPECT_TRUE(info.framebufferInfo.isPresentationSource());
    return std::make_unique<Empty>();
  });
  auto declaration = source.declareWorkload("clear", render);
  auto initial = source.makeImage(source.screenExtent(), source.format(format));
  auto cleared = source.call(*declaration, initial);
  ASSERT_TRUE(mlir::succeeded(cleared));
  auto snapshot = source.readbackImage(cleared->front());
  bool cancel = false;
  unsigned hostCalls = 0;
  struct Inspect final : graph::MatHostContext {
    Inspect(graph::MatReadback data, bool &cancel, unsigned &calls)
        : data(std::move(data)), cancel(cancel), calls(calls) {}
    void onHost(const Frame &frame, std::span<graph::HostValue>) override {
      EXPECT_FALSE(data->read(frame).bytes.empty());
      ++calls;
      if (cancel)
        throw CancelRecording{};
    }
    graph::MatReadback data;
    bool &cancel;
    unsigned &calls;
  };
  graph::HostContext inspect{{}, {ir::HostValueKind::readback}, {}};
  inspect.materialize = [&](const auto &, const auto &info) {
    return std::make_unique<Inspect>(
        std::get<graph::MatReadback>(info.inputs.front()), cancel, hostCalls);
  };
  registry.setHost("inspect", inspect);
  auto host = source.declareWorkload("inspect", graph::hostContract(inspect));
  ASSERT_TRUE(mlir::succeeded(source.call(*host, snapshot)));
  ASSERT_TRUE(
      mlir::succeeded(source.setOutputs({{"image", cleared->front(), true}})));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  for (unsigned iteration = 0; iteration != 6; ++iteration) {
    cancel = iteration % 2 == 0;
    bool attempted = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!attempted && std::chrono::steady_clock::now() < deadline) {
      window.pollEvents();
      try {
        engine.submitFrame([&](const Frame &frame) {
          attempted = true;
          return runtime->execute(frame);
        });
        EXPECT_FALSE(attempted && cancel);
      } catch (const CancelRecording &) {
        EXPECT_TRUE(cancel);
        EXPECT_EQ(runtime->statistics().acceptedBatchCount, 1u);
      }
    }
    ASSERT_TRUE(attempted);
  }
  engine.flush();
  EXPECT_EQ(hostCalls, 6u);
}
} // namespace imvk::test
