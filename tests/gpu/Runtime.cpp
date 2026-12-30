#include "../Test.hpp"

#include "ComputeShaders.hpp"
#include "Fixture.hpp"
#include "imvk/base/DescriptorSet.hpp"
#include <barrier>
#include <chrono>
#include <thread>
#include <vector>

namespace imvk::test {
TEST_F(VulkanTest, DescriptorPoolsConcurrentLastSetDestruction) {
  DescriptorPoolImpl pools{state->device,
                           vkw::DescriptorSetLayout{state->device}, 2};
  constexpr int threads = 8;
  std::barrier rendezvous{threads};
  std::vector<std::jthread> workers;
  for (int i = 0; i < threads; ++i)
    workers.emplace_back([&] {
      for (int iteration = 0; iteration < 100; ++iteration) {
        std::vector<DescriptorPoolImpl::SetHandle> sets;
        for (int n = 0; n < 4; ++n)
          sets.push_back(pools.createSet());
        rendezvous.arrive_and_wait();
        sets.clear();
        rendezvous.arrive_and_wait();
      }
    });
  workers.clear();
  EXPECT_EQ(pools.poolCount(), 1);
}
} // namespace imvk::test

#include "imvk/copy/Engine.hpp"
namespace imvk::test {
class TestEngine : public FramedEngine {
public:
  TestEngine(Context &context) : FramedEngine(context, {.transfer = true}, 3) {}
  void postSubmit(const Frame &) override {}
};
TEST_F(VulkanTest, LatestSubmittedFrameCancellationAndFlush) {
  TestEngine engine{state->context};
  FrameID latest = 0;
  for (int i = 0; i < 10; ++i) {
    engine.submitFrame(
        [&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
          latest = frame.ordinal();
          EXPECT_THROW(engine.waitTill(latest), std::runtime_error);
          return vkw::SubmitInfo{};
        });
    EXPECT_NO_THROW(engine.waitTill(latest));
  }
  EXPECT_THROW(engine.submitFrame(
                   [&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
                     latest = frame.ordinal();
                     throw std::runtime_error("cancel recording");
                   }),
               std::runtime_error);
  EXPECT_NO_THROW(engine.waitTill(latest));
  engine.submitFrame([&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
    latest = frame.ordinal();
    return std::nullopt;
  });
  engine.flush();
  EXPECT_NO_THROW(engine.waitTill(latest));
}
TEST_F(VulkanTest,
       SubmissionFutureOutlivesCopyEngineAndExchangeReturnsRetiredValue) {
  std::future<void> future;
  {
    CopyEngine engine{state->context, {}};
    future = engine.oneTimeSubmit([](auto &) {});
  }
  EXPECT_NO_THROW(future.get());
  TestEngine engine{state->context};
  struct Leaf : FONode<int, fon_type::cow, Leaf> {
    Leaf(FramedEngine &engine) : FONode(engine, 1) {}
    int constructNew(FramedEngine &) { return 1; }
  };
  auto node = engine.createNode<Leaf>();
  engine.submitFrame([&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
    node->use(frame);
    return vkw::SubmitInfo{};
  });
  auto previous = node->exchange(2);
  EXPECT_EQ(previous.get(), 1);
  EXPECT_EQ(node->get(), 2);
  node.reset();
  engine.flush();
}
} // namespace imvk::test

#include "imvk/base/Pipeline.hpp"
namespace imvk::test {
TEST_F(VulkanTest,
       SparseOutOfOrderDescriptorBindingsUsePositionalDependencies) {
  TestEngine engine{state->context};
  DescriptorPool pool{
      engine, std::make_unique<DescriptorPoolImpl>(
                  state->device, vkw::DescriptorSetLayout{state->device}, 2)};
  NullDescriptor first{engine}, second{engine}, replacement{engine};
  DescriptorSet set =
      DescriptorSetBuilder{engine, pool}.addDescriptor(first, 7).addDescriptor(
          second, 3);
  EXPECT_NO_THROW(set.replaceDescriptor(replacement, 7));
  EXPECT_EQ(&set->getUseRaw(1), &*replacement);
  EXPECT_EQ(&set->getUseRaw(2), &*second);
  EXPECT_THROW(set.replaceDescriptor(first, 99), std::out_of_range);
  EXPECT_EQ(&set->getUseRaw(1), &*replacement);
}
TEST_F(VulkanTest, StageSetPreservesAtLeastThreeInternalSetIndices) {
  TestEngine engine{state->context};
  Stage::Description description;
  for (unsigned num : {3u, 7u, 9u})
    description.sets.emplace_back(Stage::Description::ExternalSet{
        num, vkw::DescriptorSetLayout{state->device}, 2});
  StageLayout<Stage> stage{engine, std::move(description)};
  EXPECT_EQ(stage.getSetId(3), 0);
  EXPECT_EQ(stage.getSetId(7), 1);
  EXPECT_EQ(stage.getSetId(9), 2);
  std::array<DescriptorSet, 3> sets{
      DescriptorSetBuilder{engine, stage.getSet(3)},
      DescriptorSetBuilder{engine, stage.getSet(7)},
      DescriptorSetBuilder{engine, stage.getSet(9)}};
  StageSet<Stage> stageSet{engine, stage, sets};
  EXPECT_EQ(stageSet.getSet(9), sets[2]);
}
} // namespace imvk::test

namespace imvk::test {
TEST_F(VulkanTest, ConcurrentEnginesUseThreadConfinedLinkContexts) {
  // Queue reservation changes remain externally serialized as documented.
  std::vector<std::unique_ptr<CopyEngine>> engines;
  for (int i = 0; i < 8; ++i)
    engines.push_back(
        std::make_unique<CopyEngine>(state->context, CopyEngineCreateInfo{}));
  std::barrier rendezvous{8};
  std::array<vkw::SPIRVLinkContext *, 8> contexts{};
  std::vector<std::jthread> workers;
  for (int i = 0; i < 8; ++i)
    workers.emplace_back([&, i] {
      contexts[i] = &engines[i]->context().linkContext();
      rendezvous.arrive_and_wait();
      for (int j = 0; j < 8; ++j)
        if (i != j)
          EXPECT_NE(contexts[i], contexts[j]);
      EXPECT_EQ(contexts[i], &engines[i]->context().linkContext());
      try {
        std::array modules{vkw::SPIRVModule{writeComputeSpirv}};
        for (int pass = 0; pass < 8; ++pass) {
          auto linked = contexts[i]->link(modules);
          vkw::SPIRVModuleInfo reflection{linked};
          EXPECT_EQ(std::ranges::distance(reflection.sets()), 1);
          EXPECT_FALSE(linked.code().empty());
        }
      } catch (const std::exception &error) {
        ADD_FAILURE() << "parallel link/reflection: " << error.what();
      }
      rendezvous.arrive_and_wait();
    });
  workers.clear();
}
} // namespace imvk::test

namespace imvk::test {
TEST_F(VulkanTest, QueueReservationsReleaseTwoToOneAndOneToZero) {
  QueueCapsInfo caps{.transfer = true};
  auto &first = state->context.allocateQueue(caps);
  EXPECT_FALSE(first.isSynchronized());
  auto &second = state->context.allocateQueue(caps);
  ASSERT_EQ(&first, &second);
  EXPECT_TRUE(first.isSynchronized());
  state->context.freeQueue(second);
  EXPECT_FALSE(first.isSynchronized());
  unsigned family, index;
  {
    auto handed = first.acquire();
    family = handed.get().family().index();
    index = handed.get().index();
  }
  state->context.freeQueue(first);
  auto &reallocated = state->context.allocateQueue(caps);
  EXPECT_FALSE(reallocated.isSynchronized());
  {
    auto handed = reallocated.acquire();
    EXPECT_EQ(handed.get().family().index(), family);
    EXPECT_EQ(handed.get().index(), index);
  }
  state->context.freeQueue(reallocated);
}
} // namespace imvk::test

#include "DescriptorArray.hpp"
namespace imvk::test {
TEST_F(VulkanTest, ReflectedDescriptorArraysRetainCounts) {
  TestEngine engine{state->context};
  Stage::Description description;
  description.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  description.shaders.emplace_back(engine,
                                   vkw::SPIRVModule{descriptorArraySpirv});
  description.sets.emplace_back(
      Stage::Description::Set{0, VK_SHADER_STAGE_COMPUTE_BIT, 2});
  StageLayout<Stage> stage{engine, std::move(description)};
  auto bindings = stage.getSet(0).descriptorLayout().bindings();
  ASSERT_EQ(std::ranges::distance(bindings), 1);
  EXPECT_EQ(bindings.begin()->binding, 3);
  EXPECT_EQ(bindings.begin()->descriptorCount, 4);
}
struct TestLayoutTraits {
  using StageTy = Stage;
};
TEST_F(VulkanTest, SharedConflictingSparseAndOversizedSetLayoutsAreHandled) {
  TestEngine engine{state->context};
  auto stage = [&](unsigned set, unsigned count) {
    Stage::Description description;
    std::array bindings{
        vkw::DescriptorSetLayoutBinding{3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                        VK_SHADER_STAGE_COMPUTE_BIT, count}};
    description.sets.emplace_back(Stage::Description::ExternalSet{
        set, vkw::DescriptorSetLayout{state->device, bindings}, 2});
    return StageLayout<Stage>{engine, std::move(description)};
  };
  auto first = stage(0, 4), shared = stage(0, 4), conflict = stage(0, 2),
       sparse = stage(3, 1), oversized = stage(UINT32_MAX, 1);
  EXPECT_NO_THROW((PipelineLayout<TestLayoutTraits>{engine, 0, first, shared}));
  EXPECT_THROW((PipelineLayout<TestLayoutTraits>{engine, 0, first, conflict}),
               std::invalid_argument);
  EXPECT_NO_THROW((PipelineLayout<TestLayoutTraits>{engine, 0, first, sparse}));
  EXPECT_THROW((PipelineLayout<TestLayoutTraits>{engine, 0, oversized}),
               std::out_of_range);
}
} // namespace imvk::test

#include "imvk/graph/WorkloadRegistry.hpp"
namespace imvk::test {} // namespace imvk::test

#include "ModuleRuntime.hpp"
namespace imvk::test {} // namespace imvk::test

namespace imvk::test {
class BufferCopyWorkload final : public CopyEngine::Workload {
public:
  BufferCopyWorkload(HostWords &source, HostWords &destination, int &destroyed,
                     bool failRecording = false)
      : source(source), destination(destination), destroyed(destroyed),
        failRecording(failRecording) {}
  ~BufferCopyWorkload() override { ++destroyed; }
  void record(vkw::TransferPassRecorder &commands) const override {
    if (failRecording)
      throw std::runtime_error("recording failure");
    VkBufferCopy region{0, 0, source.size() * sizeof(uint32_t)};
    commands.copyBufferToBuffer(source, destination, std::array{region});
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = destination;
    barrier.size = VK_WHOLE_SIZE;
    commands.bufferMemoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 std::array{barrier});
  }

private:
  HostWords &source, &destination;
  int &destroyed;
  bool failRecording;
};
TEST_F(VulkanTest,
       CopyWorkloadsRetireOnDiscardOverwriteUnwindAndEngineDestruction) {
  auto source = hostWords(*state->allocator, 1024),
       first = hostWords(*state->allocator, 1024),
       second = hostWords(*state->allocator, 1024);
  fillWords(*source, 1024, 1, 1, 73);
  int destroyed = 0;
  auto workload = [&](const auto &destination, bool fail = false) {
    return std::make_unique<BufferCopyWorkload>(*source, *destination,
                                                destroyed, fail);
  };
  {
    CopyEngine engine{state->context, {}};
    {
      auto discarded = engine.copy(workload(first));
    }
    EXPECT_EQ(destroyed, 1);
    expectWords(*first, 1024, 1, 1, 73);
    auto future = engine.copy(workload(first));
    future = engine.copy(workload(second));
    EXPECT_EQ(destroyed, 2);
    expectWords(*first, 1024, 1, 1, 73);
    future.get();
    EXPECT_EQ(destroyed, 3);
    expectWords(*second, 1024, 1, 1, 73);
    try {
      auto unwind = engine.copy(workload(first));
      throw std::runtime_error("unwind");
    } catch (const std::runtime_error &) {
    }
    EXPECT_EQ(destroyed, 4);
    expectWords(*first, 1024, 1, 1, 73);
    EXPECT_THROW(engine.copy(workload(first, true)), std::runtime_error);
    EXPECT_EQ(destroyed, 5);
  }
  std::future<void> outstanding;
  {
    CopyEngine engine{state->context, {}};
    outstanding = engine.copy(workload(second));
  }
  outstanding.get();
  EXPECT_EQ(destroyed, 6);
  expectWords(*second, 1024, 1, 1, 73);
}
TEST_F(VulkanTest, FailedEnginePoolCreationReleasesQueueReservation) {
  class FailingAllocator : public vkw::HostAllocator {
  public:
    explicit FailingAllocator(int &calls) : calls(calls) {}

  private:
    void *allocate(size_t, size_t, VkSystemAllocationScope) noexcept override {
      ++calls;
      return nullptr;
    }
    void *reallocate(void *, size_t, size_t,
                     VkSystemAllocationScope) noexcept override {
      ++calls;
      return nullptr;
    }
    int &calls;
  };
  struct RestoreAllocator {
    DeviceState &state;
    ~RestoreAllocator() {
      vkw::HostAllocator::set(nullptr);
      state.expectHostAllocationFailure = false;
    }
  } restore{*state};
  int calls = 0;
  state->expectHostAllocationFailure = true;
  vkw::HostAllocator::set(std::make_unique<FailingAllocator>(calls));
  bool failed = false;
  try {
    CopyEngine engine{state->context, {}};
  } catch (const vkw::VulkanError &) {
    failed = true;
  }
  vkw::HostAllocator::set(nullptr);
  state->expectHostAllocationFailure = false;
  ASSERT_GT(calls, 0);
  EXPECT_TRUE(failed);
  auto &queue = state->context.allocateQueue({.transfer = true});
  EXPECT_FALSE(queue.isSynchronized());
  state->context.freeQueue(queue);
}
} // namespace imvk::test

namespace imvk::test {

TEST_F(VulkanTest, CowReplacementAfterExplicitDestructionRemainsConstructed) {
  TestEngine engine{state->context};
  struct Leaf : FONode<int, fon_type::cow, Leaf> {
    explicit Leaf(FramedEngine &engine) : FONode(engine, 17) {}
    int constructNew(FramedEngine &) { return 17; }
  };
  auto leaf = engine.createNode<Leaf>();
  leaf->destroy();
  leaf->replace(99);
  EXPECT_FALSE(leaf->isDestroyed());
  EXPECT_EQ(leaf->get(), 99);
  engine.submitFrame([&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
    EXPECT_EQ(leaf->use(frame), 99);
    return vkw::SubmitInfo{};
  });
  engine.flush();
}
} // namespace imvk::test

namespace imvk::test {
TEST_F(VulkanTest, GraphicsQueueUploadHandoffIsSafeWithSeparateTransferFamily) {
  state.reset();
  state = std::make_unique<DeviceState>(true);
  GraphicsEngine graphics{state->context, {}};
  CopyEngine background{state->context, {}};
  if (graphics.commandPool().queueFamilyIndex() ==
      background.commandPool().queueFamilyIndex())
    GTEST_SKIP() << "device exposes no separately usable transfer family";
  auto source = hostWords(*state->allocator, 64),
       uploaded = hostWords(*state->allocator, 64),
       readback = hostWords(*state->allocator, 64);
  auto backgroundSource = hostWords(*state->allocator, 64),
       backgroundResult = hostWords(*state->allocator, 64);
  fillWords(*source, 64, 1, 1, 37);
  fillWords(*backgroundSource, 64, 1, 1, 91);
  int destroyed = 0;
  auto backgroundDone = background.copy(std::make_unique<BufferCopyWorkload>(
      *backgroundSource, *backgroundResult, destroyed));
  auto workload =
      std::make_unique<BufferCopyWorkload>(*source, *uploaded, destroyed);
  auto *upload = workload.get();
  graphics.flush();
  auto uploadedDone = graphics.oneTimeSubmit(
      [&](auto &recorder) {
        auto transfer = recorder.beginTransferPass();
        upload->record(transfer);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        transfer.memoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               std::array{barrier});
      },
      std::move(workload));
  uploadedDone.get();
  auto consume =
      std::make_unique<BufferCopyWorkload>(*uploaded, *readback, destroyed);
  auto *download = consume.get();
  graphics
      .oneTimeSubmit(
          [&](auto &recorder) {
            auto transfer = recorder.beginTransferPass();
            download->record(transfer);
          },
          std::move(consume))
      .get();
  backgroundDone.get();
  expectWords(*readback, 64, 1, 1, 37);
  expectWords(*backgroundResult, 64, 1, 1, 91);
}
} // namespace imvk::test

#include <iostream>
#include <sstream>
namespace imvk::test {
TEST_F(VulkanTest,
       LibraryDiagnosticsAreExplicitAndReflectionFailureReachesCaller) {
  GraphicsEngine engine{state->context, {}};
  graph::RuntimeEnvironment environment{engine};
  mlir::MLIRContext context;
  ir::GraphBuilder source{context};
  graph::WorkloadRegistry registry;
  auto readback = hostWords(*state->allocator, 16);
  registerDownload(registry, "readback", *readback);
  commandImage(source, "readback", downloadContract(),
               moduleImage(source, 4, 4));
  std::ostringstream output, errors, dump;
  bool reflectionFailed = false, missingStageFailed = false;
  struct Capture {
    std::ostream &stream;
    std::streambuf *original;
    Capture(std::ostream &stream, std::streambuf *destination)
        : stream(stream), original(stream.rdbuf(destination)) {}
    ~Capture() { stream.rdbuf(original); }
  };
  {
    Capture stdoutCapture{std::cout, output.rdbuf()},
        stderrCapture{std::cerr, errors.rdbuf()};
    auto execution =
        graph::materializeGraph(environment, source.module(), registry);
    execution->dumpResourcePlan(dump);
    Stage::Description description;
    description.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    const std::array<unsigned, 5> invalidSpirv{};
    description.shaders.emplace_back(engine, vkw::SPIRVModule{invalidSpirv});
    try {
      StageLayout<Stage> invalid{engine, std::move(description)};
    } catch (const vkw::SPIRVReflectError &) {
      reflectionFailed = true;
    }
    Stage::Description missingStage;
    missingStage.shaders.emplace_back(engine, vkw::SPIRVModule{invalidSpirv});
    try {
      StageLayout<Stage> invalid{engine, std::move(missingStage)};
    } catch (const std::invalid_argument &) {
      missingStageFailed = true;
    }
  }
  EXPECT_TRUE(output.str().empty());
  EXPECT_TRUE(errors.str().empty());
  EXPECT_NE(dump.str().find("imvk.resource_plan"), std::string::npos);
  EXPECT_TRUE(reflectionFailed);
  EXPECT_TRUE(missingStageFailed);
}
} // namespace imvk::test

#include "LinkageFragments.hpp"
namespace imvk::test {
TEST_F(VulkanTest, LinkageOnlyFragmentsRequireExplicitReflectionOptOut) {
  GraphicsEngine engine{state->context, {}};
  Stage::Description strict;
  strict.stage = VK_SHADER_STAGE_VERTEX_BIT;
  strict.shaders.emplace_back(engine, vkw::SPIRVModule{generalVertex});
  EXPECT_THROW((StageLayout<Stage>{engine, std::move(strict)}),
               vkw::SPIRVReflectError);
  Stage::Description linked;
  linked.stage = VK_SHADER_STAGE_VERTEX_BIT;
  linked.shaders.emplace_back(engine, vkw::SPIRVModule{geometryVertex});
  linked.unreflectedShaders.emplace_back(engine,
                                         vkw::SPIRVModule{generalVertex});
  linked.sets.emplace_back(
      Stage::Description::Set{1, VK_SHADER_STAGE_VERTEX_BIT, 2});
  StageLayout<Stage> stage{engine, std::move(linked)};
  EXPECT_TRUE(stage.get().hasShader());
  EXPECT_TRUE(stage.hasSet(1));
}
} // namespace imvk::test

namespace imvk::test {} // namespace imvk::test

namespace imvk::test {
TEST_F(VulkanTest, ExchangeReplacesDuringRecordingAndDefersItsWait) {
  TestEngine engine{state->context};
  struct Leaf : FONode<std::unique_ptr<int>, fon_type::cow, Leaf> {
    explicit Leaf(FramedEngine &engine)
        : FONode(engine, std::make_unique<int>(17)) {}
    std::unique_ptr<int> constructNew(FramedEngine &) {
      return std::make_unique<int>(17);
    }
  };
  auto node = engine.createNode<Leaf>();
  std::future<std::unique_ptr<int>> previous;
  engine.submitFrame([&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
    EXPECT_EQ(*node->use(frame), 17);
    previous = node->exchange(std::make_unique<int>(29));
    EXPECT_EQ(*node->get(), 29);
    EXPECT_EQ(previous.wait_for(std::chrono::seconds{0}),
              std::future_status::deferred);
    return vkw::SubmitInfo{};
  });
  auto old = previous.get();
  ASSERT_NE(old, nullptr);
  EXPECT_EQ(*old, 17);
  EXPECT_EQ(*node->get(), 29);
  node.reset();
  engine.flush();
}
TEST_F(VulkanTest, PostSubmitFailureKeepsSubmittedFrameOwned) {
  struct ThrowingEngine : TestEngine {
    using TestEngine::TestEngine;
    bool fail = true;
    void postSubmit(const Frame &) override {
      if (fail)
        throw std::runtime_error("postSubmit failure");
    }
  } engine{state->context};
  FrameID submitted = 0;
  EXPECT_THROW(engine.submitFrame([&](const Frame &frame) {
    submitted = frame.ordinal();
    return std::optional{vkw::SubmitInfo{}};
  }),
               std::runtime_error);
  EXPECT_NO_THROW(engine.waitTill(submitted));
  engine.fail = false;
  EXPECT_NO_THROW(engine.submitFrame(
      [](const Frame &) { return std::optional{vkw::SubmitInfo{}}; }));
  engine.flush();
}
} // namespace imvk::test

namespace imvk::test {
TEST_F(VulkanTest, MultipleSubmissionsRemainActiveUntilRecordingCloses) {
  TestEngine engine{state->context};
  SubmissionID expired;
  FrameID ordinal = 0;
  engine.submitFrame([&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
    ordinal = frame.ordinal();
    frame.waitSubmitted();
    Frame fabricated(engine, frame.id());
    EXPECT_THROW(fabricated.submit({}), std::logic_error);
    auto first = frame.submit({});
    auto second = frame.submit({});
    EXPECT_TRUE(frame.wait(second));
    EXPECT_TRUE(frame.isComplete(first));
    frame.submit({});
    frame.waitSubmitted();
    EXPECT_THROW(engine.flush(), std::logic_error);
    EXPECT_THROW(engine.submitFrame([](const Frame &) {
      return std::optional{vkw::SubmitInfo{}};
    }),
                 std::logic_error);
    for (unsigned i = 0; i != 20; ++i) {
      auto token = frame.submit({});
      EXPECT_TRUE(frame.wait(token));
      EXPECT_TRUE(frame.isComplete(token));
      EXPECT_TRUE(frame.wait(token, 0));
      EXPECT_THROW(engine.waitTill(ordinal), std::runtime_error);
      expired = token;
    }
    auto foreign = expired;
    foreign.engine = nullptr;
    EXPECT_THROW(frame.wait(foreign), std::logic_error);
    foreign = expired;
    foreign.index += 100;
    EXPECT_THROW(frame.isComplete(foreign), std::logic_error);
    frame.waitSubmitted();
    return std::nullopt;
  });
  EXPECT_NO_THROW(engine.waitTill(ordinal));
  for (unsigned i = 0; i != 8; ++i)
    engine.submitFrame(
        [&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
          EXPECT_THROW(frame.wait(expired), std::logic_error);
          frame.submit({});
          return std::nullopt;
        });
  engine.flush();
}

TEST_F(VulkanTest, CallbackFailurePreservesEarlierSubmissions) {
  TestEngine engine{state->context};
  struct Failure {
    int value;
  };
  FrameID ordinal = 0;
  try {
    engine.submitFrame(
        [&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
          ordinal = frame.ordinal();
          frame.submit({});
          frame.submit({});
          throw Failure{73};
        });
    FAIL() << "callback failure was swallowed";
  } catch (const Failure &failure) {
    EXPECT_EQ(failure.value, 73);
  }
  EXPECT_NO_THROW(engine.waitTill(ordinal));
  EXPECT_NO_THROW(engine.flush());
}

TEST_F(VulkanTest, ReadbackAndHostDependentSubmissionShareOneFrame) {
  TestEngine engine{state->context};
  auto source = hostWords(*state->allocator, 16);
  auto readback = hostWords(*state->allocator, 16);
  auto continuation = hostWords(*state->allocator, 16);
  auto output = hostWords(*state->allocator, 16);
  std::ranges::fill(source->mapped(), 37u);
  source->flush();
  vkw::PrimaryCommandBuffer first(engine.commandPool()),
      second(engine.commandPool());
  auto recordCopy = [&](auto &commands, auto &input, auto &destination) {
    vkw::BufferRecorder recorder{commands,
                                 VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    auto transfer = recorder.beginTransferPass();
    transfer.copyBufferToBuffer(
        input, destination,
        std::array{VkBufferCopy{0, 0, 16 * sizeof(uint32_t)}});
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = destination;
    barrier.size = VK_WHOLE_SIZE;
    transfer.bufferMemoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 std::array{barrier});
    vkw::SubmitInfo info;
    info.addCommands(commands);
    return info;
  };
  FrameID ordinal = 0;
  engine.submitFrame([&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
    ordinal = frame.ordinal();
    auto token = frame.submit(recordCopy(first, *source, *readback));
    EXPECT_TRUE(frame.wait(token));
    readback->invalidate();
    for (size_t i = 0; i != 16; ++i) {
      EXPECT_EQ(readback->mapped()[i], 37u);
      continuation->mapped()[i] = readback->mapped()[i] + 5;
    }
    continuation->flush();
    EXPECT_THROW(engine.waitTill(ordinal), std::runtime_error);
    return recordCopy(second, *continuation, *output);
  });
  engine.waitTill(ordinal);
  output->invalidate();
  for (auto word : output->mapped())
    EXPECT_EQ(word, 42u);
  engine.flush();
}
} // namespace imvk::test

namespace imvk::test {
TEST_F(VulkanTest, AwaitedSubmissionDoesNotRetireActiveFrameResources) {
  std::atomic<unsigned> destroyed = 0;
  TestEngine engine{state->context};
  struct Payload {
    explicit Payload(std::atomic<unsigned> &counter) : counter(counter) {}
    ~Payload() { ++counter; }
    std::atomic<unsigned> &counter;
  };
  struct Node : FONode<std::unique_ptr<Payload>, fon_type::cow, Node> {
    Node(FramedEngine &engine, std::atomic<unsigned> &counter)
        : FONode(engine, std::make_unique<Payload>(counter)) {}
    std::unique_ptr<Payload> constructNew(FramedEngine &) { return nullptr; }
  };
  auto node = engine.createNode<Node>(destroyed);
  engine.submitFrame([&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
    node->use(frame);
    frame.wait(frame.submit({}));
    node.reset();
    engine.waitTill(frame.ordinal() - 1);
    EXPECT_EQ(destroyed.load(), 0u);
    frame.submit({});
    return std::nullopt;
  });
  engine.flush();
  EXPECT_EQ(destroyed.load(), 1u);
}
} // namespace imvk::test
