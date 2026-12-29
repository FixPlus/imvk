#include "../Test.hpp"

#include "../../lib/graph/Vulkan/Runtime.hpp"
#include "Fixture.hpp"
#include "ModuleRuntime.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <thread>

namespace imvk::test {
// Callback state is owned by the materialization. GPU resources use frame
// nodes; external buffers are borrowed and stay alive through the flush.
TEST_F(VulkanTest,
       MlirFrameResourcesSurviveSourceContextAndMaterializationDestruction) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  auto input = hostWords(*state->allocator, 40);
  auto output = hostWords(*state->allocator, 40);
  fillWords(*input, 8, 5, 1, 23);
  unsigned callbacks = 0;
  std::thread::id destroyedOn;
  struct CallbackState {
    unsigned &alive;
    std::thread::id &destroyedOn;
    CallbackState(unsigned &alive, std::thread::id &destroyedOn)
        : alive(alive), destroyedOn(destroyedOn) {
      ++alive;
    }
    CallbackState(const CallbackState &other)
        : CallbackState(other.alive, other.destroyedOn) {}
    ~CallbackState() {
      --alive;
      destroyedOn = std::this_thread::get_id();
    }
  };
  vkw::PrimaryCommandBuffer buffer(engine.commandPool());
  engine.submitFrame([&](const Frame &frame) {
    environment.commands = buffer;
    {
      vkw::BufferRecorder recorder(buffer,
                                   VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
      {
        mlir::MLIRContext context;
        graph::WorkloadRegistry registry;
        registerUpload(registry, "upload", *input);
        registerDownload(registry, "readback", *output);
        registry.setCommand("keep", {},
                            [state = CallbackState(callbacks, destroyedOn)](
                                const auto &, auto) -> graph::MatNode {
                              return [state](auto &, const auto &) {};
                            });
        ir::GraphBuilder source(context);
        auto image = commandImage(source, "upload", uploadContract(),
                                  moduleImage(source, 8, 5));
        commandImage(source, "readback", downloadContract(), image);
        auto keep = source.declareWorkload("keep", {});
        if (mlir::failed(keep) || mlir::failed(source.call(*keep)))
          throw std::runtime_error("test command declaration failed");
        graph::MaterializationContext materialization(
            environment, source.module(), registry);
        registry = {};
        materialization.run(recorder, frame);
        EXPECT_GT(callbacks, 0u);
      }
      EXPECT_EQ(callbacks, 0u);
      EXPECT_EQ(destroyedOn, std::this_thread::get_id());
    }
    vkw::SubmitInfo info;
    info.addCommands(buffer);
    return info;
  });
  engine.flush();
  expectWords(*output, 8, 5, 1, 23);
}

TEST_F(VulkanTest,
       MlirRegistryReplacementDoesNotChangeAnExistingMaterialization) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  graph::WorkloadRegistry registry;
  unsigned calls = 0;
  registry.setCommand("command", {},
                      [&calls](const auto &, auto) -> graph::MatNode {
                        return [&calls](auto &, const auto &) { ++calls; };
                      });
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload("command", {});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  {
    graph::MaterializationContext materialization(environment, source.module(),
                                                  registry);
    registry.setCommand(
        "command", {}, [](const auto &, auto) -> graph::MatNode {
          return [](auto &, const auto &) {
            FAIL() << "replacement factory affected the old plan";
          };
        });
    executeGraph(engine, environment, materialization);
    executeGraph(engine, environment, materialization);
    EXPECT_EQ(calls, 2u);
  }
  engine.flush();
}

TEST_F(VulkanTest, MlirWorkloadsMaterializeOnceAndRetainImageHandles) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  uint64_t layers = 1;
  unsigned factories = 0, calls = 0;
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload(
      "layers", {ir::WorkloadKind::host, ir::HostResultKind::integer, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto value = source.call(*declaration);
  ASSERT_TRUE(mlir::succeeded(value));
  auto image =
      source.makeImage(source.extent({8, 8, 1}),
                       source.format(VK_FORMAT_R32_UINT), value->front());
  commandImage(source, "inspect", downloadContract(), image);
  graph::WorkloadRegistry registry;
  registry.setHostInteger("layers", [&] { return layers; });
  registry.setCommand("inspect", downloadContract(),
                      [&](const auto &, auto images) -> graph::MatNode {
                        ++factories;
                        return [&, image = images.front()](auto &,
                                                           const Frame &frame) {
                          image->useImage(frame);
                          EXPECT_EQ(image->info().arrayLayers, layers);
                          ++calls;
                        };
                      });
  graph::MaterializationContext runtime(environment, source.module(), registry);
  EXPECT_EQ(factories, 1u);
  registry = {};
  executeGraph(engine, environment, runtime);
  layers = 2;
  executeGraph(engine, environment, runtime);
  executeGraph(engine, environment, runtime);
  EXPECT_EQ(factories, 1u);
  EXPECT_EQ(calls, 3u);
  EXPECT_GT(runtime.statistics().resources.front().reallocations, 0u);
}

TEST_F(VulkanTest, MlirImageTelemetryRetiresAfterItsDependentAllocations) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  graph::MatImage exported;
  graph::vulkan_detail::MatAllocationTelemetry telemetry;
  {
    mlir::MLIRContext context;
    ir::GraphBuilder source(context);
    ASSERT_TRUE(mlir::succeeded(
        source.setOutputs({{"image", moduleImage(source, 8, 5)}})));
    graph::WorkloadRegistry registry;
    graph::MaterializationContext runtime(environment, source.module(),
                                          registry);
    exported = runtime.image("image");
    for (auto &dependency : exported->node().uses())
      if (auto *node =
              dynamic_cast<graph::vulkan_detail::AllocationTelemetryNode *>(
                  &dependency))
        telemetry = node;
    ASSERT_TRUE(telemetry);
  }
  auto record = [&] {
    engine.submitFrame([&](const Frame &frame) {
      exported->useImage(frame);
      return vkw::SubmitInfo{};
    });
  };
  record();
  auto first = telemetry->get()->snapshot();
  EXPECT_EQ(first.allocations, engine.getFIFCount());
  EXPECT_EQ(first.liveAllocations, first.allocations);
  EXPECT_GT(first.liveBytes, 0u);
  exported->node().destroy();
  record();
  auto rebuilt = telemetry->get()->snapshot();
  EXPECT_EQ(rebuilt.allocations, first.allocations * 2);
  EXPECT_EQ(rebuilt.reallocations, first.allocations);
  exported.reset();
  engine.flush();
  auto retired = telemetry->get()->snapshot();
  EXPECT_EQ(retired.liveAllocations, 0u);
  EXPECT_EQ(retired.liveBytes, 0u);
  EXPECT_EQ(retired.allocations, rebuilt.allocations);
  // The final observer is also an engine-thread frame handle.
  telemetry = {};
  engine.flush();
}

TEST_F(VulkanTest, MlirMissingAndMismatchedFactoriesFailBeforeAnyInvocation) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload("writer", uploadContract());
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(
      mlir::succeeded(source.call(*declaration, moduleImage(source, 8, 5))));
  graph::WorkloadRegistry registry;
  unsigned invocations = 0;
  for (bool mismatch : {false, true}) {
    if (mismatch) {
      auto contract = uploadContract();
      std::get<ir::CommandContract>(contract.bindings[0]).format[0].bits = 16;
      registry.setCommand("writer", contract,
                          [&](const auto &, auto) -> graph::MatNode {
                            ++invocations;
                            return [](auto &, const auto &) {};
                          });
    }
    try {
      graph::MaterializationContext materialization(environment,
                                                    source.module(), registry);
      FAIL() << "bad registry accepted";
    } catch (const graph::MaterializationError &error) {
      EXPECT_EQ(error.code(),
                graph::MaterializationError::Code::missingCallback);
    }
    EXPECT_EQ(invocations, 0u);
  }
  engine.flush();
}

TEST_F(VulkanTest, MlirNullFactoriesRejectMaterializationAndAllowRecovery) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload("command", {});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  graph::WorkloadRegistry registry;
  registry.setCommand("command", {},
                      [](const auto &, auto) -> graph::MatNode { return {}; });
  try {
    graph::MaterializationContext materialization(environment, source.module(),
                                                  registry);
    FAIL() << "empty command factory result accepted";
  } catch (const graph::MaterializationError &error) {
    EXPECT_EQ(error.code(), graph::MaterializationError::Code::missingCallback);
  }
  unsigned executed = 0;
  registry.setCommand("command", {}, [&](const auto &, auto) -> graph::MatNode {
    return [&](auto &, const auto &) { ++executed; };
  });
  graph::MaterializationContext recovered(environment, source.module(),
                                          registry);
  executeGraph(engine, environment, recovered);
  EXPECT_EQ(executed, 1u);
}
TEST_F(VulkanTest,
       MlirNullRenderAndComputeFactoriesCancelBeforeStartingPasses) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  for (bool render : {false, true}) {
    graph::WorkloadRegistry registry;
    ir::WorkloadContract contract;
    if (render) {
      auto attachment = ir::colorAttachment();
      attachment.format = r32Constraint();
      contract = {ir::WorkloadKind::render, {}, {attachment}, {0}};
      registry.setRender("null", contract, [](const auto &, const auto &) {
        return std::unique_ptr<graph::MatScene>{};
      });
    } else {
      contract = {ir::WorkloadKind::compute, {}, {ir::storageImage(true)}, {0}};
      registry.setCompute("null", contract, [](const auto &, const auto &) {
        return std::unique_ptr<graph::MatComputeContext>{};
      });
    }
    ir::GraphBuilder source(context);
    auto declaration = source.declareWorkload("null", contract);
    ASSERT_TRUE(mlir::succeeded(declaration));
    ASSERT_TRUE(
        mlir::succeeded(source.call(*declaration, moduleImage(source, 8, 5))));
    try {
      graph::MaterializationContext runtime(environment, source.module(),
                                            registry);
      FAIL() << "null workload object accepted";
    } catch (const graph::MaterializationError &error) {
      EXPECT_EQ(error.code(),
                graph::MaterializationError::Code::missingCallback);
    }
    engine.flush();
  }
}
TEST_F(VulkanTest, MlirExportViewsRequireCompatiblePlannedUsage) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  ASSERT_TRUE(mlir::succeeded(
      source.setOutputs({{"color", moduleImage(source, 8, 5)}})));
  graph::WorkloadRegistry registry;
  graph::MaterializationContext runtime(environment, source.module(), registry);
  auto view = runtime.imageView("color");
  vkw::PrimaryCommandBuffer buffer(engine.commandPool());
  try {
    engine.submitFrame([&](const Frame &frame) {
      vkw::BufferRecorder recorder(buffer,
                                   VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
      runtime.run(recorder, frame);
      view->useView(frame);
      return vkw::SubmitInfo{};
    });
    FAIL() << "transfer-only image view accepted";
  } catch (const graph::MaterializationError &error) {
    EXPECT_EQ(error.code(),
              graph::MaterializationError::Code::unsupportedExecution);
  }
  engine.flush();
}

TEST_F(VulkanTest,
       MlirFramebufferExtentResolvesForFreshMaterializationsAndResize) {
  GraphicsEngine engine(state->context, {});
  graph::MatExtents extent(engine, VkExtent3D{8, 5, 1});
  // Recompilation creates a fresh image whose dynamic metadata is unresolved,
  // even when the display extent itself has not changed.
  for (unsigned generation = 0; generation != 2; ++generation) {
    graph::vulkan_detail::ImageSources sources{
        extent, graph::vulkan_detail::MatKind(engine, uint32_t{2}),
        graph::MatFormat(engine, VK_FORMAT_R32_UINT),
        graph::vulkan_detail::MatCount(engine, uint64_t{1}),
        graph::vulkan_detail::MatCount(engine, uint64_t{1})};
    VkImageCreateInfo info{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                           .imageType = VK_IMAGE_TYPE_2D,
                           .format = VK_FORMAT_R32_UINT,
                           .mipLevels = 1,
                           .arrayLayers = 1,
                           .samples = VK_SAMPLE_COUNT_1_BIT,
                           .tiling = VK_IMAGE_TILING_OPTIMAL,
                           .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                           .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    auto image = graph::vulkan_detail::createImage(
        engine, std::move(sources), info, false,
        graph::vulkan_detail::MatAllocationTelemetry(engine));
    graph::FramebufferInfo framebuffer(engine, image);
    EXPECT_FALSE(framebuffer.isSwapchain());
    EXPECT_EQ(image->info().extent.width, 0u);
    auto record = [&](VkExtent3D expected) {
      engine.submitFrame([&](const Frame &frame) {
        image->useImage(frame);
        const auto &current = framebuffer->use(frame);
        EXPECT_EQ(current.extents.width, expected.width);
        EXPECT_EQ(current.extents.height, expected.height);
        EXPECT_EQ(current.extents.depth, expected.depth);
        EXPECT_FALSE(current.isSwapchain);
        return vkw::SubmitInfo{};
      });
      engine.flush();
    };
    record({8, 5, 1});
    if (generation == 1) {
      extent.reset(engine, VkExtent3D{16, 7, 1});
      record({16, 7, 1});
    }
  }
  engine.flush();
}
} // namespace imvk::test

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
