#include "../HostWorkloads.hpp"
#include "../Test.hpp"
#include "Fixture.hpp"
#include "ModuleRuntime.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <cstdlib>
#include <new>

namespace {
// Only count allocations on the recording thread inside Runtime::run. Driver
// setup, frame submission, test assertions and collector threads are excluded.
thread_local bool countAllocations = false;
thread_local std::size_t recordingAllocations = 0;
class CountAllocations {
public:
  explicit CountAllocations(std::size_t &total) : total(total) {
    recordingAllocations = 0;
    countAllocations = true;
  }
  ~CountAllocations() {
    total = recordingAllocations;
    countAllocations = false;
  }

private:
  std::size_t &total;
};
} // namespace

void *operator new(std::size_t size) {
  if (countAllocations)
    ++recordingAllocations;
  if (void *storage = std::malloc(size ? size : 1))
    return storage;
  throw std::bad_alloc();
}
void *operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void *storage) noexcept { std::free(storage); }
void operator delete[](void *storage) noexcept { std::free(storage); }
void operator delete(void *storage, std::size_t) noexcept {
  std::free(storage);
}
void operator delete[](void *storage, std::size_t) noexcept {
  std::free(storage);
}

namespace imvk::test {
TEST_F(VulkanTest, MlirWarmedRecordingDoesNotAllocateWithOrWithoutProfiling) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  unsigned hostFactories = 0, hostCalls = 0;
  graph::HostContext host{
      {ir::HostValueKind::integer, ir::HostValueKind::integer},
      {ir::HostValueKind::integer},
      {}};
  host.materialize = [&](const auto &, const auto &info) {
    auto input = std::get<graph::MatCount>(info.inputs[0]);
    ++hostFactories;
    return std::make_unique<TestHostBatchContext>(
        [&hostCalls, input](const Frame &frame,
                            std::span<graph::HostValue> results) {
          ++hostCalls;
          results[0] = input->use(frame);
          results[1] = uint64_t{2};
        });
  };
  auto declaration =
      source.declareWorkload("layers", graph::hostContract(host));
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto layers = source.call(*declaration, source.integer(1));
  ASSERT_TRUE(mlir::succeeded(layers));
  // Metadata-only image use needs no Vulkan commands. This isolates imvk's
  // allocations from validation-layer bookkeeping for recorded commands.
  ir::CommandContract binding;
  binding.use.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  ir::WorkloadContract contract{ir::WorkloadKind::command, {}, {binding}, {}};
  auto image =
      source.makeImage(source.extent({8, 8, 1}),
                       source.format(VK_FORMAT_R32_UINT), layers->front());
  commandImage(source, "inspect", contract, image);
  unsigned factories = 0, calls = 0;
  struct Failure : graph::RuntimeError {
    Failure() : RuntimeError(Code::invalidDynamicValue, "callback failure") {}
  } failure;
  bool fail = false;
  graph::WorkloadRegistry registry;
  registry.setHost("layers", host);
  registry.setCommand(
      "inspect", contract, [&](const auto &, auto images) -> graph::MatNode {
        ++factories;
        return [&, image = images.front()](auto &, const Frame &frame) {
          image->useImage(frame);
          ++calls;
          if (fail)
            throw failure;
        };
      });
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  EXPECT_TRUE(
      runtime->compiledModule().entry().getOps<ir::BarrierOp>().empty());
  vkw::PrimaryCommandBuffer buffer(engine.commandPool());
  std::size_t allocations = 0;
  auto record = [&](bool measure) {
    allocations = 0;
    engine.submitFrame([&](const Frame &frame) {
      {
        vkw::BufferRecorder recorder(
            buffer, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
        if (measure) {
          CountAllocations probe(allocations);
          runtime->run(recorder, frame);
        } else
          runtime->run(recorder, frame);
      }
      vkw::SubmitInfo info;
      info.addCommands(buffer);
      return info;
    });
    engine.flush();
    return allocations;
  };
  for (bool profiling : {false, true}) {
    runtime->setProfilingEnabled(profiling);
    // Warm both snapshot buffers and all in-flight image slots.
    record(false);
    record(false);
    for (unsigned i = 0; i != 4; ++i)
      EXPECT_EQ(record(true), 0u);
    EXPECT_EQ(runtime->statistics().stages.empty(), !profiling);
    EXPECT_TRUE(runtime->statistics().succeeded);
    ASSERT_EQ(runtime->statistics().resources.size(), 1u);
    EXPECT_GT(runtime->statistics().liveBytes, 0u);
    auto retained = runtime->statistics();
    fail = true;
    EXPECT_THROW(record(true), Failure);
    EXPECT_EQ(allocations, 0u);
    EXPECT_FALSE(runtime->statistics().succeeded);
    EXPECT_EQ(runtime->statistics().frame, retained.frame + 1);
    EXPECT_TRUE(retained.succeeded);
    fail = false;
    record(false);
    EXPECT_TRUE(runtime->statistics().succeeded);
    EXPECT_EQ(runtime->statistics().frame, retained.frame + 2);
  }
  EXPECT_EQ(factories, 1u);
  EXPECT_EQ(calls, 16u);
  EXPECT_EQ(hostFactories, 1u);
  EXPECT_EQ(hostCalls, 16u);
}
} // namespace imvk::test

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
