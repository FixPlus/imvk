#include "../Test.hpp"
#include "Fixture.hpp"
#include "ModuleRuntime.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <thread>

namespace imvk::test {
TEST_F(VulkanTest,
       MlirRecordedCallbacksSurviveSourceContextAndMaterializationDestruction) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  auto output = hostWords(*state->allocator, 40);
  std::weak_ptr<HostWords> inputLifetime;
  std::weak_ptr<int> callbackLifetime;
  std::thread::id destroyedOn;
  auto ownerThread = std::this_thread::get_id();
  vkw::PrimaryCommandBuffer buffer(engine.commandPool());
  engine.submitFrame([&](const Frame &frame) {
    environment.commands = buffer;
    {
      vkw::BufferRecorder recorder(buffer,
                                   VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
      {
        mlir::MLIRContext context;
        auto input = hostWords(*state->allocator, 40);
        inputLifetime = input;
        fillWords(*input, 8, 5, 1, 23);
        auto callback = std::shared_ptr<int>(new int(0), [&](int *value) {
          destroyedOn = std::this_thread::get_id();
          delete value;
        });
        callbackLifetime = callback;
        graph::WorkloadRegistry registry;
        registerUpload(registry, "upload", input);
        registerDownload(registry, "readback", output);
        registry.setCommand(
            "keep", {}, [callback](const auto &, auto) -> graph::MatNode {
              return [callback](auto &, const auto &) { ++*callback; };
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
        input.reset();
        callback.reset();
        registry = {};
        materialization.run(recorder, frame);
      }
      EXPECT_FALSE(inputLifetime.expired());
      EXPECT_FALSE(callbackLifetime.expired());
    }
    vkw::SubmitInfo info;
    info.addCommands(buffer);
    return info;
  });
  EXPECT_FALSE(inputLifetime.expired());
  EXPECT_FALSE(callbackLifetime.expired());
  engine.flush();
  EXPECT_TRUE(inputLifetime.expired());
  EXPECT_TRUE(callbackLifetime.expired());
  EXPECT_EQ(destroyedOn, ownerThread);
  expectWords(*output, 8, 5, 1, 23);
}

TEST_F(VulkanTest,
       MlirRegistryReplacementDoesNotChangeAnExistingMaterialization) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  graph::WorkloadRegistry registry;
  auto calls = std::make_shared<unsigned>(0);
  std::weak_ptr<unsigned> lifetime = calls;
  registry.setCommand("command", {},
                      [calls](const auto &, auto) -> graph::MatNode {
                        return [calls](auto &, const auto &) { ++*calls; };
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
    calls.reset();
    executeGraph(engine, environment, materialization);
    executeGraph(engine, environment, materialization);
    ASSERT_FALSE(lifetime.expired());
    EXPECT_EQ(*lifetime.lock(), 2u);
  }
  engine.flush();
  EXPECT_TRUE(lifetime.expired());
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

TEST_F(VulkanTest, MlirNullFactoriesCancelRecordingAndAllowRecovery) {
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
  graph::MaterializationContext materialization(environment, source.module(),
                                                registry);
  try {
    executeGraph(engine, environment, materialization);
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
    graph::MaterializationContext runtime(environment, source.module(),
                                          registry);
    try {
      executeGraph(engine, environment, runtime);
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
       FrameRetainedStateReleasesOnOwnerAfterCompletionAndCancellation) {
  GraphicsEngine engine(state->context, {});
  std::thread::id destroyedOn;
  auto ownerThread = std::this_thread::get_id();
  for (bool cancel : {false, true}) {
    auto resource = std::shared_ptr<int>(new int(0), [&](int *value) {
      destroyedOn = std::this_thread::get_id();
      delete value;
    });
    std::weak_ptr<int> lifetime = resource;
    auto record = [&](const Frame &frame) -> vkw::SubmitInfo {
      engine.retainForFrame(frame, resource);
      resource.reset();
      EXPECT_FALSE(lifetime.expired());
      if (cancel)
        throw std::runtime_error("cancel after retention");
      return vkw::SubmitInfo{};
    };
    if (cancel)
      EXPECT_THROW(engine.submitFrame(record), std::runtime_error);
    else
      EXPECT_NO_THROW(engine.submitFrame(record));
    EXPECT_FALSE(lifetime.expired());
    engine.flush();
    EXPECT_TRUE(lifetime.expired());
    EXPECT_EQ(destroyedOn, ownerThread);
  }
}
} // namespace imvk::test

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
