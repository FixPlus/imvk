#include "ModuleRuntime.hpp"
#include "../HostWorkloads.hpp"
#include "../Test.hpp"
#include "ComputeShaders.hpp"
#include "Fixture.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/Support/Draft.hpp"
#include <mlir/IR/Diagnostics.h>
#include <mlir/Parser/Parser.h>
#include <thread>

namespace imvk::test {
TEST_F(VulkanTest, MlirHostObjectsAreMaterializedPerCallAndOwnedByRuntime) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  std::vector<unsigned> order;
  unsigned factories = 0, destroyed = 0;
  struct Host final : graph::SingleResultHost<uint64_t> {
    Host(GraphicsEngine &engine, std::vector<unsigned> &order, unsigned id,
         unsigned &destroyed)
        : engine(engine), order(order), id(id), destroyed(destroyed) {}
    ~Host() override { ++destroyed; }
    uint64_t evaluate(const Frame &frame) override {
      EXPECT_EQ(&frame.engine(), &engine);
      order.push_back(100 * id + ++calls);
      return calls;
    }
    GraphicsEngine &engine;
    std::vector<unsigned> &order;
    unsigned id, calls = 0;
    unsigned &destroyed;
  };
  graph::HostContext host = graph::singleHost<uint64_t>();
  host.materialize = [&](const auto &env, const auto &) {
    EXPECT_EQ(&env, &environment);
    return std::make_unique<Host>(env.engine(), order, ++factories, destroyed);
  };
  graph::WorkloadRegistry registry;
  registry.setHost("host", host);
  registry.setCommand("between", {}, [&](const auto &, auto) -> graph::MatNode {
    return [&](auto &, const auto &) { order.push_back(99); };
  });
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload("host", graph::hostContract(host));
  auto between = source.declareWorkload("between", {});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(between));
  // Unused host results still execute in order and have independent state.
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  ASSERT_TRUE(mlir::succeeded(source.call(*between)));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  EXPECT_EQ(factories, 2u);
  EXPECT_EQ(destroyed, 0u);
  EXPECT_TRUE(order.empty());
  registry.setHostInteger("host", []() -> uint64_t {
    ADD_FAILURE() << "replacement callback invoked by existing runtime";
    return 0;
  });
  registry = {};
  host.materialize = {};
  for (unsigned run = 1; run != 3; ++run) {
    order.clear();
    executeGraph(engine, environment, *runtime);
    EXPECT_EQ(order, (std::vector<unsigned>{100 + run, 99, 200 + run}));
    EXPECT_EQ(factories, 2u);
    EXPECT_EQ(destroyed, 0u);
  }
  runtime.reset();
  EXPECT_EQ(destroyed, 2u);
}

TEST_F(VulkanTest, MlirHostAdaptersRetainIndependentOwnedCallbacks) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  std::vector<uint64_t> integers;
  std::vector<VkFormat> formats;
  graph::WorkloadRegistry registry;
  registry.setHostInteger("integer",
                          [value = uint64_t{0}, &integers]() mutable {
                            integers.push_back(++value);
                            return value;
                          });
  registry.setHostFormat("format",
                         [value = VK_FORMAT_R32_UINT, &formats]() mutable {
                           formats.push_back(value);
                           auto result = value;
                           value = VK_FORMAT_R32_SFLOAT;
                           return static_cast<uint32_t>(result);
                         });
  ir::GraphBuilder source(context);
  auto integer = source.declareWorkload(
      "integer", graph::hostContract(graph::singleHost<uint64_t>()));
  auto format = source.declareWorkload(
      "format", graph::hostContract(graph::singleHost<VkFormat>()));
  ASSERT_TRUE(mlir::succeeded(integer));
  ASSERT_TRUE(mlir::succeeded(format));
  for (unsigned i = 0; i != 2; ++i) {
    ASSERT_TRUE(mlir::succeeded(source.call(*integer)));
    ASSERT_TRUE(mlir::succeeded(source.call(*format)));
  }
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  EXPECT_TRUE(integers.empty());
  EXPECT_TRUE(formats.empty());
  registry = {};
  executeGraph(engine, environment, *runtime);
  executeGraph(engine, environment, *runtime);
  EXPECT_EQ(integers, (std::vector<uint64_t>{1, 1, 2, 2}));
  EXPECT_EQ(formats, (std::vector<VkFormat>{
                         VK_FORMAT_R32_UINT, VK_FORMAT_R32_UINT,
                         VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT}));
}

TEST_F(VulkanTest,
       MlirNullHostFactoriesKeepProvenanceAndReleaseEarlierObjects) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  auto check = [&]<graph::HostResult T>(T value) {
    unsigned factories = 0, destroyed = 0, calls = 0;
    bool missing = true;
    struct Host final : graph::SingleResultHost<T> {
      Host(T value, unsigned &destroyed, unsigned &calls)
          : value(value), destroyed(destroyed), calls(calls) {}
      ~Host() override { ++destroyed; }
      T evaluate(const Frame &) override {
        ++calls;
        return value;
      }
      T value;
      unsigned &destroyed, &calls;
    };
    graph::HostContext host = graph::singleHost<T>();
    host.materialize =
        [&](const auto &,
            const auto &) -> std::unique_ptr<graph::SingleResultHost<T>> {
      if (++factories == 2 && missing)
        return {};
      return std::make_unique<Host>(value, destroyed, calls);
    };
    graph::WorkloadRegistry registry;
    registry.setHost("host", host);
    ir::GraphBuilder source(context);
    auto declaration =
        source.declareWorkload("host", graph::hostContract(host));
    ASSERT_TRUE(mlir::succeeded(declaration));
    ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
    ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
    ir::editor::GraphDraft draft(source.module());
    uint64_t lastHostID = 0;
    for (const auto &node : draft.nodes())
      if (node.is<ir::HostCallOp>())
        lastHostID = node.id;
    auto committed = draft.commit();
    ASSERT_TRUE(mlir::succeeded(committed));
    try {
      auto runtime =
          graph::materializeGraph(environment, **committed, registry);
      FAIL() << "null host object accepted";
    } catch (const graph::RuntimeError &error) {
      EXPECT_EQ(error.code(), graph::RuntimeError::Code::missingCallback);
      EXPECT_NE(lastHostID, 0u);
      EXPECT_EQ(error.sourceNode(), lastHostID);
      EXPECT_NE(std::string_view(error.what()).find("@host"),
                std::string_view::npos);
    }
    EXPECT_EQ(factories, 2u);
    EXPECT_EQ(destroyed, 1u);
    EXPECT_EQ(calls, 0u);
    missing = false;
    auto runtime = graph::materializeGraph(environment, **committed, registry);
    EXPECT_EQ(factories, 4u);
    executeGraph(engine, environment, *runtime);
    EXPECT_EQ(calls, 2u);
    runtime.reset();
    EXPECT_EQ(destroyed, 3u);
  };
  check(uint64_t{1});
  check(VK_FORMAT_R32_UINT);
}

TEST_F(VulkanTest, MlirMaterializationDiagnosticsKeepSourceProvenance) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload("missing", {});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  ir::editor::GraphDraft draft(source.module());
  uint64_t commandID = 0;
  for (const auto &node : draft.nodes())
    if (node.is<ir::CommandCallOp>())
      commandID = node.id;
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  graph::WorkloadRegistry registry;
  try {
    auto runtime = graph::materializeGraph(environment, **committed, registry);
    FAIL() << "missing callback accepted";
  } catch (const graph::RuntimeError &error) {
    EXPECT_EQ(error.code(), graph::RuntimeError::Code::missingCallback);
    EXPECT_NE(commandID, 0u);
    EXPECT_EQ(error.sourceNode(), commandID);
  }
}
TEST_F(VulkanTest,
       MlirRuntimeTelemetryCountsAllocationLifetimeChurnAndFailedStages) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  uint64_t layers = 1;
  bool fail = false;
  graph::WorkloadRegistry registry;
  registry.setHostInteger("layers", [&] { return layers; });
  registry.setCommand("inspect", downloadContract(),
                      [&](const auto &, auto images) -> graph::MatNode {
                        auto image = images.front();
                        return [&, image](auto &, const Frame &frame) {
                          image->useImage(frame);
                          if (fail)
                            throw std::runtime_error(
                                "telemetry callback failure");
                        };
                      });
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload(
      "layers", {ir::WorkloadKind::host, {ir::HostValueKind::integer}, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto currentLayers = source.call(*declaration)->front();
  auto image =
      source.makeImage(source.extent({8, 8, 1}),
                       source.format(VK_FORMAT_R32_UINT), currentLayers);
  commandImage(source, "inspect", downloadContract(), image);
  ir::editor::GraphDraft draft(source.module());
  uint64_t commandID = 0;
  for (const auto &node : draft.nodes())
    if (node.is<ir::CommandCallOp>())
      commandID = node.id;
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto runtime = graph::materializeGraph(environment, **committed, registry);
  runtime->setProfilingEnabled(true);
  executeGraph(engine, environment, *runtime);
  auto first = runtime->statistics();
  EXPECT_TRUE(first.succeeded);
  EXPECT_GT(first.allocations, 0u);
  EXPECT_EQ(first.reallocations, 0u);
  EXPECT_GE(first.liveBytes, 8u * 8 * 4);
  ASSERT_EQ(first.resources.size(), 1u);
  EXPECT_EQ(first.resources[0].extent, (std::array<uint32_t, 3>{8, 8, 1}));
  EXPECT_FALSE(first.stages.empty());
  for (const auto &stage : first.stages)
    EXPECT_GE(stage.cpuMilliseconds, 0);
  executeGraph(engine, environment, *runtime);
  EXPECT_EQ(runtime->statistics().allocations, 0u);
  EXPECT_EQ(runtime->statistics().reallocations, 0u);
  layers = 2;
  executeGraph(engine, environment, *runtime);
  auto resized = runtime->statistics();
  EXPECT_GT(resized.allocations, 0u);
  EXPECT_EQ(resized.reallocations, resized.allocations);
  EXPECT_EQ(resized.resources[0].layers, 2u);
  EXPECT_GT(resized.resources[0].allocations, first.resources[0].allocations);
  fail = true;
  try {
    executeGraph(engine, environment, *runtime);
    FAIL() << "callback failure was not reported";
  } catch (const std::runtime_error &error) {
    EXPECT_EQ(std::string(error.what()), "telemetry callback failure");
  }
  EXPECT_FALSE(runtime->statistics().succeeded);
  EXPECT_FALSE(runtime->statistics().stages.empty());
  EXPECT_EQ(runtime->statistics().stages.back().source, commandID);
  fail = false;
  runtime->setProfilingEnabled(false);
  executeGraph(engine, environment, *runtime);
  EXPECT_TRUE(runtime->statistics().succeeded);
  EXPECT_TRUE(runtime->statistics().stages.empty());
  EXPECT_EQ(runtime->statistics().allocations, 0u);
}

TEST_F(VulkanTest, MlirForeignCallbackExceptionsPropagateAndAllowRecovery) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  struct CallbackFailure {
    const void *identity;
  };
  struct DerivedFailure : graph::RuntimeError {
    explicit DerivedFailure(const void *identity)
        : RuntimeError(Code::invalidDynamicValue, "derived callback failure",
                       987, 42),
          identity(identity) {}
    const void *identity;
  };
  for (unsigned phase = 0; phase != 4; ++phase) {
    for (unsigned kind = 0; kind != 3; ++kind) {
      bool fail = true;
      auto maybeFail = [&] {
        if (!fail)
          return;
        if (kind == 0)
          throw CallbackFailure{&fail};
        if (kind == 2)
          throw DerivedFailure{&fail};
        throw std::bad_alloc();
      };
      graph::WorkloadRegistry registry;
      graph::HostContext host = graph::singleHost<uint64_t>();
      host.materialize = [&](const auto &, const auto &) {
        if (phase == 1)
          maybeFail();
        return std::make_unique<TestHostContext<uint64_t>>(
            [&, phase](const Frame &) {
              if (phase == 0)
                maybeFail();
              return uint64_t{1};
            });
      };
      registry.setHost("layers", host);
      registry.setCommand("inspect", downloadContract(),
                          [&](const auto &, auto) -> graph::MatNode {
                            if (phase == 2)
                              maybeFail();
                            return [&](auto &, const auto &) {
                              if (phase == 3)
                                maybeFail();
                            };
                          });
      ir::GraphBuilder source(context);
      auto declaration =
          source.declareWorkload("layers", graph::hostContract(host));
      ASSERT_TRUE(mlir::succeeded(declaration));
      auto value = source.call(*declaration);
      ASSERT_TRUE(mlir::succeeded(value));
      auto image =
          source.makeImage(source.extent({8, 8, 1}),
                           source.format(VK_FORMAT_R32_UINT), value->front());
      commandImage(source, "inspect", downloadContract(), image);
      std::unique_ptr<graph::Runtime> runtime;
      auto attempt = [&] {
        if (!runtime) {
          runtime =
              graph::materializeGraph(environment, source.module(), registry);
          runtime->setProfilingEnabled(true);
        }
        executeGraph(engine, environment, *runtime);
      };
      if (kind == 0) {
        try {
          attempt();
          FAIL() << "callback exception swallowed";
        } catch (const CallbackFailure &error) {
          EXPECT_EQ(error.identity, &fail);
        }
      } else if (kind == 1) {
        EXPECT_THROW(attempt(), std::bad_alloc);
      } else {
        try {
          attempt();
          FAIL() << "derived callback exception swallowed";
        } catch (const DerivedFailure &error) {
          EXPECT_EQ(error.identity, &fail);
          EXPECT_EQ(error.sourceNode(), 987u);
          EXPECT_EQ(error.operation(), 42u);
          EXPECT_EQ(std::string_view(error.what()), "derived callback failure");
        }
      }
      if (runtime) {
        EXPECT_FALSE(runtime->statistics().succeeded);
        EXPECT_FALSE(runtime->statistics().stages.empty());
      }
      fail = false;
      attempt();
      EXPECT_TRUE(runtime->statistics().succeeded);
    }
  }
}
TEST_F(VulkanTest, MlirFactoryCopyExceptionsPreserveDerivedTypeAndPayload) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  struct CopyFailure : graph::RuntimeError {
    CopyFailure()
        : RuntimeError(Code::missingCallback, "factory copy", 987, 42) {}
  };
  struct Factory {
    explicit Factory(bool &fail) : fail(fail) {}
    Factory(const Factory &other) : fail(other.fail) {
      if (fail)
        throw CopyFailure{};
    }
    graph::MatNode operator()(const graph::RuntimeEnvironment &,
                              std::span<const graph::MatImage>) const {
      return [](auto &, const auto &) {};
    }
    bool &fail;
  };
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload("command", {});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  bool fail = false;
  graph::WorkloadRegistry registry;
  registry.setCommand("command", {}, Factory(fail));
  fail = true;
  try {
    auto runtime =
        graph::materializeGraph(environment, source.module(), registry);
    FAIL() << "factory copy exception swallowed";
  } catch (const CopyFailure &error) {
    EXPECT_EQ(error.sourceNode(), 987u);
    EXPECT_EQ(error.operation(), 42u);
    EXPECT_EQ(std::string_view(error.what()), "factory copy");
  }
  fail = false;
  EXPECT_NO_THROW(
      (graph::materializeGraph(environment, source.module(), registry)));
}
TEST_F(VulkanTest, MlirRecursiveRecordingFailsCleanlyAndAllowsRecovery) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload("command", {});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  graph::Runtime *runtime = nullptr;
  bool recurse = true;
  graph::WorkloadRegistry registry;
  registry.setCommand("command", {}, [&](const auto &, auto) -> graph::MatNode {
    return [&](vkw::BufferRecorder &recorder, const Frame &frame) {
      if (recurse) {
        recurse = false;
        runtime->run(recorder, frame);
      }
    };
  });
  auto execution =
      graph::materializeGraph(environment, source.module(), registry);
  runtime = execution.get();
  runtime->setProfilingEnabled(true);
  EXPECT_THROW(executeGraph(engine, environment, *execution),
               graph::RuntimeError);
  EXPECT_FALSE(runtime->statistics().succeeded);
  EXPECT_EQ(runtime->statistics().frame, 1u);
  EXPECT_EQ(runtime->statistics().stages.size(), 1u);
  recurse = false;
  executeGraph(engine, environment, *execution);
  EXPECT_TRUE(runtime->statistics().succeeded);
  EXPECT_EQ(runtime->statistics().frame, 2u);
  EXPECT_EQ(runtime->statistics().stages.size(), 1u);
}
TEST_F(VulkanTest, MlirErrorContextAnnotatesAndRethrowsTheOriginalException) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload("command", {});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  struct DerivedFailure : graph::RuntimeError {
    DerivedFailure()
        : RuntimeError(Code::invalidDynamicValue, "reused failure") {}
  };
  auto saved = std::make_exception_ptr(DerivedFailure{});
  const graph::RuntimeError *identity = nullptr;
  graph::WorkloadRegistry registry;
  registry.setCommand("command", {},
                      [saved, &identity](const auto &, auto) -> graph::MatNode {
                        return [saved, &identity](auto &, const auto &) {
                          try {
                            std::rethrow_exception(saved);
                          } catch (const DerivedFailure &error) {
                            identity = &error;
                            throw;
                          }
                        };
                      });
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  for (unsigned i = 0; i != 2; ++i) {
    try {
      executeGraph(engine, environment, *runtime);
      FAIL() << "callback exception swallowed";
    } catch (const graph::RuntimeError &error) {
      EXPECT_EQ(&error, identity);
      EXPECT_NE(dynamic_cast<const DerivedFailure *>(&error), nullptr);
      EXPECT_TRUE(error.operation().has_value());
      EXPECT_EQ(std::string_view(error.what()), "reused failure");
    }
  }
  engine.flush();
}
TEST_F(VulkanTest, MlirMultiMipCopiesAndOldExportsPreserveGpuContents) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  for (uint32_t width : {9u, 17u, 33u}) {
    constexpr uint32_t height = 7, mips = 4;
    auto count = pixelCount(width, height, mips);
    auto initial = hostWords(*state->allocator, count),
         changed = hostWords(*state->allocator, count);
    auto oldOutput = hostWords(*state->allocator, count),
         newOutput = hostWords(*state->allocator, count),
         directOutput = hostWords(*state->allocator, count);
    fillWords(*initial, width, height, mips, 17);
    fillWords(*changed, width, height, mips, 91);
    graph::WorkloadRegistry registry;
    registerUpload(registry, "upload.initial", *initial);
    registerUpload(registry, "upload.changed", *changed);
    registerDownload(registry, "read.old", *oldOutput);
    registerDownload(registry, "read.new", *newOutput);
    registerDownload(registry, "read.copy", *directOutput);
    ir::GraphBuilder source(context);
    auto image = moduleImage(source, width, height, mips);
    auto original =
        commandImage(source, "upload.initial", uploadContract(), image);
    auto updated =
        commandImage(source, "upload.changed", uploadContract(), original);
    commandImage(source, "read.old", downloadContract(), original);
    auto copied =
        source.copyImage(original, moduleImage(source, width, height, mips));
    commandImage(source, "read.copy", downloadContract(), copied);
    commandImage(source, "read.new", downloadContract(), updated);
    ASSERT_TRUE(mlir::succeeded(
        source.setOutputs({{"old", original}, {"new", updated}})));
    std::string serialized;
    llvm::raw_string_ostream stream(serialized);
    source.module().print(stream);
    mlir::MLIRContext runtimeContext;
    runtimeContext.getOrLoadDialect<ir::ImvkDialect>();
    auto parsed =
        mlir::parseSourceString<mlir::ModuleOp>(serialized, &runtimeContext);
    ASSERT_TRUE(parsed);
    auto compiled = graph::compile(*parsed);
    ASSERT_TRUE(mlir::succeeded(compiled));
    auto candidate =
        graph::materializeGraph(environment, std::move(*compiled), registry);
    auto *address = candidate.get();
    auto execution = std::move(candidate);
    EXPECT_EQ(execution.get(), address);
    EXPECT_EQ(&execution->env(), &environment);
    auto copies = execution->compiledModule().entry().getOps<ir::CopyImageOp>();
    EXPECT_GE(std::distance(copies.begin(), copies.end()), 2);
    EXPECT_NE(&execution->image("old")->node(),
              &execution->image("new")->node());
    EXPECT_THROW(execution->image(original), graph::RuntimeError);
    auto returned = mlir::cast<mlir::func::ReturnOp>(
        execution->compiledModule().entry().getBody().front().getTerminator());
    EXPECT_EQ(&execution->image(returned.getOperand(0))->node(),
              &execution->image("old")->node());
    executeGraph(engine, environment, *execution);
    expectWords(*oldOutput, width, height, mips, 17);
    expectWords(*directOutput, width, height, mips, 17);
    expectWords(*newOutput, width, height, mips, 91);
  }
}

TEST_F(VulkanTest, MlirConsecutiveImageTransitionsPreserveGpuContents) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  constexpr uint32_t width = 17, height = 7, mips = 4;
  auto count = pixelCount(width, height, mips);
  auto initial = hostWords(*state->allocator, count);
  auto output = hostWords(*state->allocator, count);
  fillWords(*initial, width, height, mips, 31);
  graph::WorkloadRegistry registry;
  registerUpload(registry, "upload", *initial);
  registerDownload(registry, "readback", *output);
  ir::GraphBuilder source(context);
  auto original = commandImage(source, "upload", uploadContract(),
                               moduleImage(source, width, height, mips));
  auto general = source.barrier(original, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                VK_IMAGE_LAYOUT_GENERAL);
  source.imageExtent(general);
  source.barrier(general, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
  auto readable = source.barrier(original, VK_IMAGE_LAYOUT_GENERAL,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  commandImage(source, "readback", downloadContract(), readable);
  // An unused trailing transition still has to wait for the transfer reader.
  source.barrier(original, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_IMAGE_LAYOUT_GENERAL);
  auto execution =
      graph::materializeGraph(environment, source.module(), registry);
  executeGraph(engine, environment, *execution);
  expectWords(*output, width, height, mips, 31);
}

TEST_F(VulkanTest, MlirComputeStorageWritesBecomeVisibleToSampledReads) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  for (uint32_t width : {8u, 16u, 31u}) {
    constexpr uint32_t height = 5;
    auto result = hostWords(*state->allocator, size_t(width) * height);
    graph::WorkloadRegistry registry;
    ir::WorkloadContract writer{
        ir::WorkloadKind::compute, {}, {ir::storageImage(true)}, {0}};
    ir::WorkloadContract reader{
        ir::WorkloadKind::compute,
        {},
        {ir::sampledImage(VK_SHADER_STAGE_COMPUTE_BIT), ir::storageImage(true)},
        {1}};
    registry.setCompute(
        "compute.write", writer, [](const auto &env, const auto &info) {
          return std::make_unique<ImageKernel>(env, info, writeComputeSpirv);
        });
    registry.setCompute(
        "compute.read", reader, [](const auto &env, const auto &info) {
          return std::make_unique<ImageKernel>(env, info, readComputeSpirv);
        });
    registerDownload(registry, "readback", *result);
    ir::GraphBuilder source(context);
    auto sourceImage = moduleImage(source, width, height);
    auto write = source.declareWorkload("compute.write", writer),
         read = source.declareWorkload("compute.read", reader);
    ASSERT_TRUE(mlir::succeeded(write));
    ASSERT_TRUE(mlir::succeeded(read));
    auto written = source.call(*write, sourceImage);
    ASSERT_TRUE(mlir::succeeded(written));
    auto sampled = source.call(
        *read, {written->front(), moduleImage(source, width, height)});
    ASSERT_TRUE(mlir::succeeded(sampled));
    commandImage(source, "readback", downloadContract(), sampled->front());
    auto execution =
        graph::materializeGraph(environment, source.module(), registry);
    executeGraph(engine, environment, *execution);
    expectWords(*result, width, height, 1, 18);
  }
}

TEST_F(VulkanTest, MlirHostSourcesKeepOrderCountAndReconstructDynamicFormats) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  auto input = hostWords(*state->allocator, 40),
       output = hostWords(*state->allocator, 40);
  fillWords(*input, 8, 5, 1, 0x3f800000);
  graph::WorkloadRegistry registry;
  VkFormat currentFormat = VK_FORMAT_R32_UINT;
  uint64_t count = 1;
  std::vector<std::string> order;
  unsigned countFactories = 0, formatFactories = 0;
  graph::HostContext countHost = graph::singleHost<uint64_t>();
  countHost.materialize = [&](const auto &, const auto &) {
    ++countFactories;
    return std::make_unique<TestHostContext<uint64_t>>(
        [&count, &order](const Frame &) {
          order.emplace_back("count");
          return count;
        });
  };
  graph::HostContext formatHost = graph::singleHost<VkFormat>();
  formatHost.materialize = [&](const auto &, const auto &) {
    ++formatFactories;
    return std::make_unique<TestHostContext<VkFormat>>(
        [&currentFormat, &order](const Frame &) {
          order.emplace_back("format");
          return currentFormat;
        });
  };
  registry.setHost("count", countHost);
  registry.setHost("format", formatHost);
  registerUpload(registry, "upload", *input, true);
  registerDownload(registry, "readback", *output, true);
  ir::GraphBuilder source(context);
  auto countDeclaration =
      source.declareWorkload("count", graph::hostContract(countHost));
  auto formatDeclaration =
      source.declareWorkload("format", graph::hostContract(formatHost));
  ASSERT_TRUE(mlir::succeeded(countDeclaration));
  ASSERT_TRUE(mlir::succeeded(formatDeclaration));
  auto layers = source.call(*countDeclaration)->front();
  auto format = source.call(*formatDeclaration)->front();
  auto mips = source.call(*countDeclaration)->front();
  auto image = source.makeImage(source.extent({8, 5, 1}), format, layers, mips);
  auto uploaded = commandImage(source, "upload", uploadContract(true),
                               source.assumeCompatibleFormat(image));
  commandImage(source, "readback", downloadContract(true),
               source.assumeCompatibleFormat(uploaded));
  auto execution =
      graph::materializeGraph(environment, source.module(), registry);
  EXPECT_EQ(countFactories, 2u);
  EXPECT_EQ(formatFactories, 1u);
  EXPECT_TRUE(order.empty());
  for (auto format :
       {VK_FORMAT_R32_UINT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SINT}) {
    currentFormat = format;
    order.clear();
    executeGraph(engine, environment, *execution);
    EXPECT_EQ(order, (std::vector<std::string>{"count", "format", "count"}));
    expectWords(*output, 8, 5, 1, 0x3f800000);
  }
  currentFormat = VK_FORMAT_UNDEFINED;
  order.clear();
  try {
    executeGraph(engine, environment, *execution);
    FAIL() << "invalid format accepted";
  } catch (const graph::RuntimeError &error) {
    EXPECT_EQ(error.code(), graph::RuntimeError::Code::invalidDynamicValue);
  }
  EXPECT_EQ(order, (std::vector<std::string>{"count", "format"}));
  currentFormat = VK_FORMAT_R32_UINT;
  count = uint64_t{1} << 32;
  try {
    executeGraph(engine, environment, *execution);
    FAIL() << "invalid count accepted";
  } catch (const graph::RuntimeError &error) {
    EXPECT_EQ(error.code(), graph::RuntimeError::Code::invalidDynamicValue);
  }
  count = 1;
  executeGraph(engine, environment, *execution);
  expectWords(*output, 8, 5, 1, 0x3f800000);
  EXPECT_EQ(countFactories, 2u);
  EXPECT_EQ(formatFactories, 1u);
}
TEST_F(VulkanTest, MlirResizeBlitPreservesEveryMipAndRejectsIllegalConversion) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  constexpr uint32_t mips = 3;
  auto input = hostWords(*state->allocator, pixelCount(16, 8, mips));
  auto output = hostWords(*state->allocator, pixelCount(8, 4, mips));
  fillWords(*input, 16, 8, mips, 17);
  graph::WorkloadRegistry registry;
  registerUpload(registry, "upload", *input);
  registerDownload(registry, "readback", *output);
  ir::GraphBuilder source(context);
  auto original = commandImage(source, "upload", uploadContract(),
                               moduleImage(source, 16, 8, mips));
  auto resized = source.resizeImage(
      original, source.halfExtent(source.imageExtent(original)));
  commandImage(source, "readback", downloadContract(), resized);
  auto execution =
      graph::materializeGraph(environment, source.module(), registry);
  VkFormatProperties properties{};
  state->device.parent().core<1, 0>().vkGetPhysicalDeviceFormatProperties(
      state->device.physicalDevice(), VK_FORMAT_R32_UINT, &properties);
  const auto required =
      VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
  if ((properties.optimalTilingFeatures & required) == required) {
    executeGraph(engine, environment, *execution);
    expectWords(*output, 8, 4, mips, 17);
  } else {
    try {
      executeGraph(engine, environment, *execution);
      FAIL() << "unsupported device blit accepted";
    } catch (const graph::RuntimeError &error) {
      EXPECT_EQ(error.code(), graph::RuntimeError::Code::unsupportedExecution);
    }
    engine.flush();
  }
  ir::GraphBuilder invalid(context);
  auto uploaded = commandImage(invalid, "upload", uploadContract(),
                               moduleImage(invalid, 16, 8, mips));
  auto converted =
      invalid.convertFormat(uploaded, invalid.format(VK_FORMAT_R32_SFLOAT));
  ASSERT_TRUE(mlir::succeeded(invalid.setOutputs({{"invalid", converted}})));
  std::string diagnostics;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(diagnostics);
        diagnostic.print(stream);
        return mlir::success();
      });
  EXPECT_TRUE(mlir::failed(graph::compile(invalid.module())));
  EXPECT_NE(diagnostics.find("blit"), std::string::npos);
}
TEST_F(VulkanTest, MlirDynamicCopyMismatchCancelsAndRecovers) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  auto input = hostWords(*state->allocator, 40),
       output = hostWords(*state->allocator, 40);
  fillWords(*input, 8, 5, 1, 23);
  uint32_t currentFormat = VK_FORMAT_R32_UINT;
  graph::WorkloadRegistry registry;
  registry.setHostFormat("format", [&] { return currentFormat; });
  registerUpload(registry, "upload", *input);
  registerDownload(registry, "readback", *output, true);
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload(
      "format", {ir::WorkloadKind::host, {ir::HostValueKind::format}, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto format = source.call(*declaration)->front();
  auto image = commandImage(source, "upload", uploadContract(),
                            moduleImage(source, 8, 5));
  auto copied = source.copyImage(
      image, source.makeImage(source.extent({8, 5, 1}), format));
  commandImage(source, "readback", downloadContract(true),
               source.assumeCompatibleFormat(copied));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  executeGraph(engine, environment, *runtime);
  expectWords(*output, 8, 5, 1, 23);
  for (uint32_t invalid : {uint32_t{VK_FORMAT_UNDEFINED}, ~uint32_t{0}}) {
    currentFormat = invalid;
    try {
      executeGraph(engine, environment, *runtime);
      FAIL() << "invalid host format accepted";
    } catch (const graph::RuntimeError &error) {
      EXPECT_EQ(error.code(), graph::RuntimeError::Code::invalidDynamicValue);
    }
  }
  currentFormat = VK_FORMAT_R32_SFLOAT;
  try {
    executeGraph(engine, environment, *runtime);
    FAIL() << "copy with different formats accepted";
  } catch (const graph::RuntimeError &error) {
    EXPECT_EQ(error.code(), graph::RuntimeError::Code::invalidDynamicValue);
  }
  currentFormat = VK_FORMAT_R32_UINT;
  executeGraph(engine, environment, *runtime);
  expectWords(*output, 8, 5, 1, 23);
}
TEST_F(VulkanTest, MlirDynamicImageLimitsFailWithoutRematerializingWorkloads) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  VkImageFormatProperties limits{};
  auto status = state->device.parent()
                    .core<1, 0>()
                    .vkGetPhysicalDeviceImageFormatProperties(
                        state->device.physicalDevice(), VK_FORMAT_R32_UINT,
                        VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 0, &limits);
  ASSERT_EQ(status, VK_SUCCESS);
  uint64_t layers = uint64_t{limits.maxArrayLayers} + 1;
  unsigned factories = 0;
  graph::WorkloadRegistry registry;
  registry.setHostInteger("layers", [&] { return layers; });
  registry.setCommand("inspect", downloadContract(),
                      [&](const auto &, auto) -> graph::MatNode {
                        ++factories;
                        return [](auto &, const auto &) {};
                      });
  ir::GraphBuilder source(context);
  auto declaration = source.declareWorkload(
      "layers", {ir::WorkloadKind::host, {ir::HostValueKind::integer}, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto currentLayers = source.call(*declaration)->front();
  auto image =
      source.makeImage(source.extent({8, 5, 1}),
                       source.format(VK_FORMAT_R32_UINT), currentLayers);
  commandImage(source, "inspect", downloadContract(), image);
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  try {
    executeGraph(engine, environment, *runtime);
    FAIL() << "image beyond device limits accepted";
  } catch (const graph::RuntimeError &error) {
    EXPECT_EQ(error.code(), graph::RuntimeError::Code::unsupportedExecution);
  }
  EXPECT_EQ(factories, 1u);
  layers = 1;
  executeGraph(engine, environment, *runtime);
  EXPECT_EQ(factories, 1u);
}
TEST_F(VulkanTest, MlirPreservationCopiesCoverAllArrayLayersAndMips) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  constexpr uint32_t width = 17, height = 7, layers = 3, mips = 4;
  const auto count = pixelCount(width, height, mips) * layers;
  auto initial = hostWords(*state->allocator, count),
       changed = hostWords(*state->allocator, count);
  auto oldOutput = hostWords(*state->allocator, count),
       newOutput = hostWords(*state->allocator, count);
  auto fill = [&](HostWords &buffer, uint32_t base) {
    auto words = buffer.mapped();
    uint32_t w = width, h = height;
    size_t offset = 0;
    for (uint32_t mip = 0; mip != mips; ++mip) {
      for (uint32_t layer = 0; layer != layers; ++layer)
        for (size_t pixel = 0; pixel != size_t(w) * h; ++pixel)
          words[offset++] = base + mip * 10 + layer;
      w = (std::max)(1u, w / 2);
      h = (std::max)(1u, h / 2);
    }
    buffer.flush();
  };
  fill(*initial, 17);
  fill(*changed, 91);
  graph::WorkloadRegistry registry;
  registerUpload(registry, "initial", *initial);
  registerUpload(registry, "changed", *changed);
  registerDownload(registry, "old", *oldOutput);
  registerDownload(registry, "new", *newOutput);
  ir::GraphBuilder source(context);
  auto image = source.makeImage(source.extent({width, height, 1}),
                                source.format(VK_FORMAT_R32_UINT),
                                source.integer(layers), source.integer(mips));
  auto original = commandImage(source, "initial", uploadContract(), image);
  auto updated = commandImage(source, "changed", uploadContract(), original);
  commandImage(source, "old", downloadContract(), original);
  commandImage(source, "new", downloadContract(), updated);
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  executeGraph(engine, environment, *runtime);
  oldOutput->invalidate();
  newOutput->invalidate();
  EXPECT_TRUE(std::ranges::equal(initial->mapped(), oldOutput->mapped()));
  EXPECT_TRUE(std::ranges::equal(changed->mapped(), newOutput->mapped()));
}

TEST_F(VulkanTest, MlirHostEmptySignaturesExecuteEveryRun) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  unsigned calls = 0, factories = 0;
  graph::HostContext empty;
  empty.materialize = [&](const auto &, const auto &info) {
    EXPECT_TRUE(info.inputs.empty());
    EXPECT_TRUE(info.results.empty());
    ++factories;
    return std::make_unique<TestHostBatchContext>(
        [&](const Frame &, auto results) {
          EXPECT_TRUE(results.empty());
          ++calls;
        });
  };
  graph::WorkloadRegistry registry;
  registry.setHost("empty", empty);
  auto declaration =
      source.declareWorkload("empty", graph::hostContract(empty));
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  executeGraph(engine, environment, *runtime);
  executeGraph(engine, environment, *runtime);
  EXPECT_EQ(factories, 2u);
  EXPECT_EQ(calls, 4u);
}

TEST_F(VulkanTest, MlirHostMixedSignaturesChainAndValidateEveryResult) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  using K = ir::HostValueKind;
  struct Host final : graph::MatHostContext {
    std::vector<graph::MatHostInput> inputs;
    unsigned &mode;
    unsigned &calls;
    Host(const graph::HostContext::RuntimeInfo &info, unsigned &mode,
         unsigned &calls)
        : inputs(info.inputs.begin(), info.inputs.end()), mode(mode),
          calls(calls) {}
    void onHost(const Frame &frame,
                std::span<graph::HostValue> results) override {
      ++calls;
      if (mode == 4)
        throw 42;
      if (results.empty()) {
        EXPECT_EQ(std::get<graph::MatCount>(inputs[0])->use(frame),
                  uint64_t{3});
        EXPECT_EQ(std::get<graph::MatFormat>(inputs[1])->use(frame),
                  VK_FORMAT_R32_UINT);
        EXPECT_EQ(std::get<graph::MatExtents>(inputs[2])->use(frame).width, 8u);
        EXPECT_EQ(std::get<graph::MatKind>(inputs[3])->use(frame), 2u);
        return;
      }
      EXPECT_EQ(inputs.size(), 8u);
      results[0] =
          mode ? uint64_t{9} : std::get<graph::MatCount>(inputs[0])->use(frame);
      if (mode != 1)
        results[1] =
            mode == 2
                ? graph::HostValue(uint32_t{0})
                : graph::HostValue(
                      mode == 3
                          ? VK_FORMAT_UNDEFINED
                          : std::get<graph::MatFormat>(inputs[1])->use(frame));
      results[2] = std::get<graph::MatExtents>(inputs[2])->use(frame);
      results[3] = std::get<graph::MatKind>(inputs[3])->use(frame);
    }
  };
  unsigned mode = 0, calls = 0, factories = 0;
  graph::HostContext producer{{K::integer, K::format, K::extent, K::imageKind},
                              {K::integer, K::format, K::extent, K::imageKind,
                               K::integer, K::format, K::extent, K::imageKind},
                              {}};
  graph::MatCount observed;
  producer.materialize = [&](const auto &, const auto &info) {
    if (info.results.empty())
      observed = std::get<graph::MatCount>(info.inputs[0]);
    ++factories;
    return std::make_unique<Host>(info, mode, calls);
  };
  graph::HostContext consumer{{}, producer.results, producer.materialize};
  graph::WorkloadRegistry registry;
  registry.setHost("produce", producer);
  registry.setHost("consume", consumer);
  auto declaration =
      source.declareWorkload("produce", graph::hostContract(producer));
  auto sink = source.declareWorkload("consume", graph::hostContract(consumer));
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(sink));
  auto extent = source.extent({8, 8, 1});
  llvm::SmallVector<mlir::Value> inputs{source.integer(3),
                                        source.format(VK_FORMAT_R32_UINT),
                                        extent.components, extent.kind};
  auto repeated = inputs;
  inputs.append(repeated.begin(), repeated.end());
  auto values = source.call(*declaration, inputs);
  ASSERT_TRUE(mlir::succeeded(values));
  ASSERT_TRUE(mlir::succeeded(source.call(*sink, *values)));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  EXPECT_EQ(factories, 2u);
  executeGraph(engine, environment, *runtime);
  for (mode = 1; mode != 4; ++mode) {
    EXPECT_THROW(executeGraph(engine, environment, *runtime),
                 graph::RuntimeError);
    EXPECT_EQ(observed->get(), uint64_t{3});
  }
  mode = 4;
  try {
    executeGraph(engine, environment, *runtime);
    FAIL();
  } catch (int value) {
    EXPECT_EQ(value, 42);
  }
  mode = 0;
  executeGraph(engine, environment, *runtime);
  EXPECT_EQ(calls, 8u);
  EXPECT_EQ(factories, 2u);
}
} // namespace imvk::test

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
