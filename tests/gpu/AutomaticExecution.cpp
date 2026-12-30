#include "../Test.hpp"
#include "Fixture.hpp"
#include "ModuleRuntime.hpp"
#include <bit>
#include <cstring>

namespace imvk::test {
class AutomaticExecution : public VulkanTest {
  void SetUp() override { state = std::make_unique<DeviceState>(false, true); }
};
namespace {
class ClearOnly final : public graph::MatScene {
public:
  void onDraw(vkw::RenderPassRecorder &, const Frame &) override {}
};
uint32_t word(graph::ReadbackView view, size_t index = 0) {
  uint32_t result = 0;
  if ((index + 1) * sizeof(result) > view.bytes.size())
    throw std::runtime_error("invalid test readback size");
  std::memcpy(&result, view.bytes.data() + index * sizeof(result),
              sizeof(result));
  return result;
}
mlir::Value clear(ir::GraphBuilder &source, graph::WorkloadRegistry &registry,
                  unsigned &factories, VkFormat format = VK_FORMAT_R32_UINT) {
  auto attachment = ir::colorAttachment();
  if (format == VK_FORMAT_R32_UINT)
    attachment.format = r32Constraint();
  attachment.clear = {
      format == VK_FORMAT_R32_UINT ? std::bit_cast<float>(uint32_t{23}) : 1.0F,
      0, 0, 0};
  ir::WorkloadContract contract{
      ir::WorkloadKind::render, {}, {attachment}, {0}};
  registry.setRender("clear", contract, [&](const auto &, const auto &) {
    ++factories;
    return std::make_unique<ClearOnly>();
  });
  auto declaration = source.declareWorkload("clear", contract);
  auto image =
      source.makeImage(source.extent({32, 3, 1}), source.format(format));
  auto result = source.call(*declaration, image);
  if (mlir::failed(result))
    throw std::runtime_error("invalid clear test graph");
  return result->front();
}
} // namespace

TEST_F(AutomaticExecution,
       DelayedOldAndUpdatedReadbacksPreserveEveryPixelAcrossFrames) {
  GraphicsEngine engine(state->context, {});
  graph::RuntimeEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  graph::WorkloadRegistry registry;
  unsigned factories = 0, checks = 0;
  auto original = clear(source, registry, factories);
  auto attachment = ir::colorAttachment();
  attachment.format = r32Constraint();
  attachment.clear = {std::bit_cast<float>(uint32_t{71}), 0, 0, 0};
  ir::WorkloadContract contract{
      ir::WorkloadKind::render, {}, {attachment}, {0}};
  registry.setRender("overwrite", contract, [&](const auto &, const auto &) {
    ++factories;
    return std::make_unique<ClearOnly>();
  });
  auto declaration = source.declareWorkload("overwrite", contract);
  auto updated = source.call(*declaration, original);
  ASSERT_TRUE(mlir::succeeded(updated));
  auto oldSnapshot = source.readbackImage(original);
  auto newSnapshot = source.readbackImage(updated->front());
  graph::HostContext inspect{
      {}, {ir::HostValueKind::readback, ir::HostValueKind::readback}, {}};
  inspect.materialize = [&](const auto &, const auto &info) {
    ++factories;
    auto oldPixels = std::get<graph::MatReadback>(info.inputs[0]);
    auto newPixels = std::get<graph::MatReadback>(info.inputs[1]);
    return std::make_unique<TestHostBatchContext>(
        [&, oldPixels, newPixels](const Frame &frame, auto) {
          auto oldView = oldPixels->read(frame),
               newView = newPixels->read(frame);
          ASSERT_EQ(oldView.bytes.size(), 32u * 3u * sizeof(uint32_t));
          ASSERT_EQ(newView.bytes.size(), oldView.bytes.size());
          for (unsigned i = 0; i < 32u * 3u; ++i) {
            EXPECT_EQ(word(oldView, i), 23u);
            EXPECT_EQ(word(newView, i), 71u);
          }
          ++checks;
        });
  };
  registry.setHost("inspect", inspect);
  auto host = source.declareWorkload("inspect", graph::hostContract(inspect));
  ASSERT_TRUE(mlir::succeeded(source.call(*host, {oldSnapshot, newSnapshot})));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  EXPECT_EQ(factories, 3u);
  for (unsigned iteration = 0; iteration < 8; ++iteration) {
    engine.submitFrame(
        [&](const Frame &frame) { return runtime->execute(frame); });
    EXPECT_EQ(runtime->statistics().acceptedBatchCount, 2u);
    EXPECT_TRUE(runtime->statistics().succeeded);
    EXPECT_EQ(factories, 3u);
  }
  engine.flush();
  EXPECT_EQ(checks, 8u);
  EXPECT_EQ(factories, 3u);
}

TEST_F(AutomaticExecution,
       ImageReadbackFeedsDynamicGpuContinuationWithoutRematerialization) {
  GraphicsEngine engine(state->context, {});
  graph::RuntimeEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  graph::WorkloadRegistry registry;
  unsigned factories = 0, hostCalls = 0, checked = 0, width = 23;
  auto initial = clear(source, registry, factories);
  auto snapshot = source.readbackImage(initial);
  graph::HostContext decode{
      {ir::HostValueKind::integer, ir::HostValueKind::extent},
      {ir::HostValueKind::readback},
      {}};
  graph::MatReadback retained;
  decode.materialize = [&](const auto &, const auto &info) {
    ++factories;
    auto input = std::get<graph::MatReadback>(info.inputs.front());
    retained = input;
    return std::make_unique<TestHostBatchContext>(
        [&, input](const Frame &frame, auto output) {
          auto view = input->read(frame);
          EXPECT_EQ(view.format, VK_FORMAT_R32_UINT);
          EXPECT_EQ(view.mips.size(), 1u);
          EXPECT_EQ(view.layers, 1u);
          EXPECT_EQ(word(view), 23u);
          ++hostCalls;
          output[0] = uint64_t{word(view) - (width == 11 ? 12 : 0)};
          output[1] = VkExtent3D{width, 3, 1};
        });
  };
  registry.setHost("decode", decode);
  auto declaration =
      source.declareWorkload("decode", graph::hostContract(decode));
  auto values = source.call(*declaration, snapshot);
  ASSERT_TRUE(mlir::succeeded(values));
  auto destination =
      source.makeImage({(*values)[1], source.kind(ir::ImageKind::twoD)},
                       source.format(VK_FORMAT_R32_UINT));
  auto copyContract = uploadContract();
  auto input =
      std::get<ir::CommandContract>(downloadContract().bindings.front());
  copyContract.bindings.insert(copyContract.bindings.begin(), input);
  copyContract.resultBindings = {1};
  copyContract.hostInputs = {ir::HostValueKind::integer};
  registry.setParameterizedCommand(
      "copy", copyContract,
      graph::WorkloadRegistry::ParameterizedCommandFactory{
          [&](const auto &,
              const graph::WorkloadRegistry::CommandRuntimeInfo &info)
              -> graph::MatNode {
            ++factories;
            auto src = info.images[0], dst = info.images[1];
            auto count = std::get<graph::MatCount>(info.parameters.front());
            return [src, dst, count](auto &recorder, const Frame &frame) {
              auto a = src->useImage(frame), b = dst->useImage(frame);
              auto extent = dst->info().extent;
              EXPECT_EQ(count->use(frame), extent.width);
              VkImageCopy region{};
              region.srcSubresource =
                  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
              region.extent = extent;
              auto transfer = recorder.beginTransferPass();
              transfer.copyImageToImage(a, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        b, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        std::array{region});
            };
          }});
  auto copy = source.declareWorkload("copy", copyContract);
  auto copied = source.call(*copy, {initial, destination, (*values)[0]});
  ASSERT_TRUE(mlir::succeeded(copied));
  auto outputSnapshot = source.readbackImage(copied->front());
  graph::HostContext check{{},
                           {ir::HostValueKind::readback,
                            ir::HostValueKind::readback,
                            ir::HostValueKind::readback},
                           {}};
  check.materialize = [&](const auto &, const auto &info) {
    ++factories;
    auto original = std::get<graph::MatReadback>(info.inputs[0]);
    auto input = std::get<graph::MatReadback>(info.inputs[1]);
    EXPECT_EQ(input, std::get<graph::MatReadback>(info.inputs[2]));
    return std::make_unique<TestHostBatchContext>(
        [&, input, original](const Frame &frame, auto) {
          EXPECT_EQ(word(original->read(frame)), 23u);
          auto view = input->read(frame);
          EXPECT_EQ(view.mips[0].extent.width, width);
          for (unsigned i = 0; i != width * 3; ++i)
            EXPECT_EQ(word(view, i), 23u);
          ++checked;
        });
  };
  registry.setHost("check", check);
  auto checker = source.declareWorkload("check", graph::hostContract(check));
  ASSERT_TRUE(mlir::succeeded(
      source.call(*checker, {snapshot, outputSnapshot, outputSnapshot})));
  ASSERT_TRUE(mlir::succeeded(source.setOutputs({{"image", copied->front()}})));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  EXPECT_EQ(factories, 4u);
  for (unsigned iteration = 0; iteration != 8; ++iteration) {
    width = iteration % 2 ? 11 : 23;
    engine.submitFrame([&](const Frame &frame) {
      vkw::PrimaryCommandBuffer unused(engine.commandPool());
      {
        vkw::BufferRecorder recorder(
            unused, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
        EXPECT_THROW(runtime->run(recorder, frame), graph::RuntimeError);
      }
      auto tail = runtime->execute(frame);
      EXPECT_THROW(retained->read(frame), graph::RuntimeError);
      EXPECT_THROW(runtime->execute(frame), std::logic_error);
      return tail;
    });
    EXPECT_EQ(runtime->statistics().acceptedBatchCount, 2u);
    EXPECT_TRUE(runtime->statistics().succeeded);
  }
  engine.flush();
  EXPECT_EQ(hostCalls, 8u);
  EXPECT_EQ(checked, 8u);
  EXPECT_EQ(factories, 4u);
  retained.reset();
  graph::CompileOptions split;
  split.maxGpuWorkloadsPerBatch = 1;
  auto budgeted =
      graph::materializeGraph(environment, source.module(), registry, split);
  engine.submitFrame(
      [&](const Frame &frame) { return budgeted->execute(frame); });
  engine.flush();
  EXPECT_EQ(budgeted->statistics().acceptedBatchCount, 4u);
  EXPECT_TRUE(budgeted->statistics().succeeded);
  EXPECT_EQ(factories, 8u);
  retained.reset();
}

TEST_F(AutomaticExecution,
       PartialFailureKeepsAcceptedResourcesAndOriginalException) {
  GraphicsEngine engine(state->context, {});
  graph::RuntimeEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  graph::WorkloadRegistry registry;
  unsigned factories = 0, calls = 0;
  auto image = clear(source, registry, factories);
  auto snapshot = source.readbackImage(image);
  clear(source, registry,
        factories); // independent batch must not be awaited with the snapshot
  bool allocationFailure = false;
  struct Failure {
    int payload;
  };
  graph::HostContext host{{}, {ir::HostValueKind::readback}, {}};
  host.materialize = [&](const auto &, const auto &info) {
    auto input = std::get<graph::MatReadback>(info.inputs.front());
    return std::make_unique<TestHostBatchContext>(
        [&, input](const Frame &frame, auto) {
          EXPECT_EQ(word(input->read(frame)), 23u);
          ++calls;
          if (allocationFailure)
            throw std::bad_alloc{};
          throw Failure{91};
        });
  };
  registry.setHost("fail", host);
  auto declaration = source.declareWorkload("fail", graph::hostContract(host));
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration, snapshot)));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  FrameID ordinal = 0;
  try {
    engine.submitFrame([&](const Frame &frame) {
      ordinal = frame.ordinal();
      return runtime->execute(frame);
    });
    FAIL() << "host exception was swallowed";
  } catch (const Failure &failure) {
    EXPECT_EQ(failure.payload, 91);
  }
  EXPECT_EQ(runtime->statistics().acceptedBatchCount, 2u);
  EXPECT_FALSE(runtime->statistics().succeeded);
  EXPECT_EQ(calls, 1u);
  allocationFailure = true;
  EXPECT_THROW(engine.submitFrame([&](const Frame &frame) {
    ordinal = frame.ordinal();
    return runtime->execute(frame);
  }),
               std::bad_alloc);
  EXPECT_EQ(runtime->statistics().acceptedBatchCount, 2u);
  EXPECT_FALSE(runtime->statistics().succeeded);
  EXPECT_EQ(calls, 2u);
  runtime.reset();
  EXPECT_NO_THROW(engine.waitTill(ordinal));
  engine.flush();
}

TEST_F(AutomaticExecution, ReadbackPackingCoversMipsLayersAndByteFormats) {
  GraphicsEngine engine(state->context, {});
  graph::RuntimeEnvironment environment(engine);
  mlir::MLIRContext context;
  for (auto format : {VK_FORMAT_R32_UINT, VK_FORMAT_R8_UNORM}) {
    graph::WorkloadRegistry registry;
    ir::GraphBuilder source(context);
    unsigned factories = 0, checks = 0;
    auto initial = clear(source, registry, factories, format);
    auto destination =
        source.makeImage(source.extent({5, 3, 1}), source.format(format),
                         source.integer(2), source.integer(3));
    auto write =
        std::get<ir::CommandContract>(uploadContract().bindings.front());
    auto read =
        std::get<ir::CommandContract>(downloadContract().bindings.front());
    write.format = read.format = {};
    ir::WorkloadContract contract{
        ir::WorkloadKind::command, {}, {read, write}, {1}};
    registry.setCommand(
        "copy_mips", contract,
        [](const auto &,
           std::span<const graph::MatImage> images) -> graph::MatNode {
          auto src = images[0], dst = images[1];
          return [src, dst](auto &recorder, const Frame &frame) {
            auto a = src->useImage(frame), b = dst->useImage(frame);
            std::array<VkImageCopy, 6> regions{};
            auto extent = dst->info().extent;
            for (unsigned mip = 0; mip != 3; ++mip) {
              for (unsigned layer = 0; layer != 2; ++layer) {
                auto &region = regions[2 * mip + layer];
                region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer,
                                         1};
                region.extent = extent;
              }
              extent = {(std::max)(1u, extent.width / 2),
                        (std::max)(1u, extent.height / 2), 1};
            }
            auto transfer = recorder.beginTransferPass();
            transfer.copyImageToImage(a, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      b, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      regions);
          };
        });
    auto declaration = source.declareWorkload("copy_mips", contract);
    auto result = source.call(*declaration, {initial, destination});
    ASSERT_TRUE(mlir::succeeded(result));
    auto snapshot = source.readbackImage(result->front());
    graph::HostContext inspect{{}, {ir::HostValueKind::readback}, {}};
    inspect.materialize = [&](const auto &, const auto &info) {
      auto snapshot = std::get<graph::MatReadback>(info.inputs.front());
      return std::make_unique<TestHostBatchContext>(
          [&, snapshot](const Frame &frame, auto) {
            auto data = snapshot->read(frame);
            EXPECT_EQ(data.layers, 2u);
            ASSERT_EQ(data.mips.size(), 3u);
            EXPECT_EQ(data.bytes.size(),
                      data.mips.back().offset + data.mips.back().bytes);
            auto texelBytes = format == VK_FORMAT_R32_UINT ? 4u : 1u;
            for (const auto &mip : data.mips) {
              EXPECT_EQ(mip.offset % 4, 0u);
              EXPECT_EQ(mip.bytes, size_t(mip.extent.width) *
                                       mip.extent.height * 2 * texelBytes);
              for (size_t byte = 0; byte != mip.bytes; byte += texelBytes) {
                if (texelBytes == 4)
                  EXPECT_EQ(word(data, (mip.offset + byte) / 4), 23u);
                else
                  EXPECT_EQ(data.bytes[mip.offset + byte], std::byte{255});
              }
            }
            ++checks;
          });
    };
    registry.setHost("inspect", inspect);
    auto host = source.declareWorkload("inspect", graph::hostContract(inspect));
    ASSERT_TRUE(mlir::succeeded(source.call(*host, snapshot)));
    auto runtime =
        graph::materializeGraph(environment, source.module(), registry);
    engine.submitFrame(
        [&](const Frame &frame) { return runtime->execute(frame); });
    engine.flush();
    EXPECT_EQ(checks, 1u);
    EXPECT_GT(runtime->statistics().stagingLiveBytes, 0u);
  }
  engine.flush();
}

TEST_F(AutomaticExecution, DistinctRuntimesCannotOvertakeAnUnsubmittedTail) {
  GraphicsEngine engine(state->context, {});
  graph::RuntimeEnvironment environment(engine);
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  graph::WorkloadRegistry registry;
  unsigned calls = 0;
  registry.setHostInteger("tick", [&] {
    ++calls;
    return uint64_t{7};
  });
  ir::WorkloadContract contract{
      ir::WorkloadKind::host, {ir::HostValueKind::integer}, {}, {}};
  auto declaration = source.declareWorkload("tick", contract);
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration)));
  auto first = graph::materializeGraph(environment, source.module(), registry);
  auto second = graph::materializeGraph(environment, source.module(), registry);
  engine.submitFrame([&](const Frame &frame) {
    auto tail = first->execute(frame);
    EXPECT_THROW(second->execute(frame), std::logic_error);
    EXPECT_EQ(calls, 1u);
    return tail;
  });
  engine.submitFrame(
      [&](const Frame &frame) { return second->execute(frame); });
  engine.flush();
  EXPECT_EQ(calls, 2u);
}
} // namespace imvk::test
