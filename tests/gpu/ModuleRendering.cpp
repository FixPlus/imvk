#include "../Test.hpp"
#include "Fixture.hpp"
#include "ModuleRuntime.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <bit>

namespace imvk::test {
class VulkanRenderTest : public VulkanTest {
  void SetUp() override { state = std::make_unique<DeviceState>(false, true); }
};
namespace {
class EmptyScene final : public graph::MatScene {
public:
  explicit EmptyScene(unsigned &draws) : m_draws(draws) {}
  void onDraw(vkw::RenderPassRecorder &, const Frame &) override { ++m_draws; }

private:
  unsigned &m_draws;
};
// Exercise the real pipeline node/dependency path without shader linkage.
class FormatProbeStage : public Stage {
public:
  FormatProbeStage(FramedEngine &engine, graph::RenderingInfo info,
                   unsigned &constructions)
      : Stage(engine, Stage::Description{}), info(&*info),
        constructions(constructions) {
    pipelineInputs.addUse(info);
  }
  graph::RenderingInfo::BaseNode *info;
  unsigned &constructions;
};
struct FormatProbeTraits {
  using HandleTy = VkFormat;
  using StageTy = FormatProbeStage;
  static VkFormat create(FramedEngine &,
                         PipelineLayout<FormatProbeTraits> &layout) {
    const auto &stage = (*layout.stages().begin()).get();
    ++stage.constructions;
    return stage.info->get().get().pColorAttachmentFormats[0];
  }
};
class FormatProbeScene : public graph::MatScene {
public:
  FormatProbeScene(GraphicsEngine &engine, graph::RenderingInfo info,
                   unsigned &constructions, VkFormat &expected)
      : pipeline(engine, PipelineLayout<FormatProbeTraits>(
                             engine, 0,
                             StageLayout<FormatProbeStage>(
                                 engine, std::move(info), constructions))),
        expected(expected) {}
  void onDraw(vkw::RenderPassRecorder &, const Frame &frame) override {
    EXPECT_EQ(pipeline->use(frame), expected);
  }
  Pipeline<FormatProbeTraits> pipeline;
  VkFormat &expected;
};
} // namespace
TEST_F(VulkanRenderTest, MlirColorClearAndLoadPreserveAllPixels) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  for (uint32_t width : {8u, 17u, 31u}) {
    constexpr uint32_t height = 5;
    auto output = hostWords(*state->allocator, size_t(width) * height);
    unsigned draws = 0, factories = 0;
    graph::WorkloadRegistry registry;
    auto clear = ir::colorAttachment();
    clear.format = r32Constraint();
    clear.clear = {std::bit_cast<float>(uint32_t{23}), 0, 0, 0};
    auto load = ir::colorAttachment(ir::LoadOp::load);
    load.format = r32Constraint();
    ir::WorkloadContract clearContract{
        ir::WorkloadKind::render, {}, {clear}, {0}};
    ir::WorkloadContract loadContract{
        ir::WorkloadKind::render, {}, {load}, {0}};
    auto factory = [&](const auto &, const graph::Scene::RuntimeInfo &info) {
      ++factories;
      EXPECT_FALSE(info.framebufferInfo.isPresentationSource());
      EXPECT_EQ(info.attachments.size(), 1u);
      EXPECT_TRUE(info.descriptors.empty());
      EXPECT_EQ(info.attachments.front().image->info().extent.width, width);
      return std::make_unique<EmptyScene>(draws);
    };
    registry.setRender("clear", clearContract, factory);
    registry.setRender("load", loadContract, factory);
    registerDownload(registry, "readback", *output);
    ir::GraphBuilder source(context);
    auto clearDeclaration = source.declareWorkload("clear", clearContract);
    auto loadDeclaration = source.declareWorkload("load", loadContract);
    ASSERT_TRUE(mlir::succeeded(clearDeclaration));
    ASSERT_TRUE(mlir::succeeded(loadDeclaration));
    auto cleared =
        source.call(*clearDeclaration, moduleImage(source, width, height));
    ASSERT_TRUE(mlir::succeeded(cleared));
    auto loaded = source.call(*loadDeclaration, *cleared);
    ASSERT_TRUE(mlir::succeeded(loaded));
    commandImage(source, "readback", downloadContract(), loaded->front());
    ASSERT_TRUE(
        mlir::succeeded(source.setOutputs({{"color", loaded->front()}})));
    auto execution =
        graph::materializeGraph(environment, source.module(), registry);
    for (unsigned frame = 0; frame != 3; ++frame) {
      executeGraph(engine, environment, *execution);
      expectWords(*output, width, height, 1, 23);
    }
    EXPECT_EQ(draws, 6u);
    EXPECT_EQ(factories, 2u);
  }
}
TEST_F(VulkanRenderTest, MlirColorAndDepthAttachmentsRespectReorderedResults) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  constexpr uint32_t width = 17, height = 5;
  auto colorOutput = hostWords(*state->allocator, width * height);
  auto depthOutput = hostWords(*state->allocator, width * height);
  auto color = ir::colorAttachment();
  color.format = r32Constraint();
  color.clear = {std::bit_cast<float>(uint32_t{47}), 0, 0, 0};
  auto depth = ir::depthAttachment();
  depth.store = ir::StoreOp::store;
  depth.clear = {0.25F, 0, 0, 0};
  depth.use.layout = depth.definition.layout =
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  ir::WorkloadContract render{
      ir::WorkloadKind::render, {}, {color, depth}, {1, 0}};
  auto depthRead = downloadContract();
  auto &depthFormat =
      std::get<ir::CommandContract>(depthRead.bindings.front()).format;
  depthFormat[0] = {ir::ChannelPresence::absent};
  depthFormat[4] = {ir::ChannelPresence::present, 32,
                    ir::NumericFormat::sfloat};
  graph::WorkloadRegistry registry;
  unsigned draws = 0;
  registry.setRender("render", render,
                     [&](const auto &, const graph::Scene::RuntimeInfo &info) {
                       EXPECT_EQ(info.attachments.size(), 2u);
                       EXPECT_EQ(info.attachments[0].image->info().format,
                                 VK_FORMAT_R32_UINT);
                       EXPECT_EQ(info.attachments[1].image->info().format,
                                 VK_FORMAT_D32_SFLOAT);
                       return std::make_unique<EmptyScene>(draws);
                     });
  registerDownload(registry, "read.color", *colorOutput);
  registerReadback(registry, "read.depth", *depthOutput, depthRead);
  ir::GraphBuilder source(context);
  auto depthImage = source.makeImage(source.extent({width, height, 1}),
                                     source.format(VK_FORMAT_D32_SFLOAT));
  auto declaration = source.declareWorkload("render", render);
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto results = source.call(*declaration,
                             {moduleImage(source, width, height), depthImage});
  ASSERT_TRUE(mlir::succeeded(results));
  commandImage(source, "read.color", downloadContract(), (*results)[1]);
  commandImage(source, "read.depth", depthRead, (*results)[0]);
  auto execution =
      graph::materializeGraph(environment, source.module(), registry);
  executeGraph(engine, environment, *execution);
  expectWords(*colorOutput, width, height, 1, 47);
  expectWords(*depthOutput, width, height, 1, std::bit_cast<uint32_t>(0.25F));
  EXPECT_EQ(draws, 1u);
}
TEST_F(VulkanRenderTest,
       MlirDynamicFormatsReconstructPipelinesWithoutRematerializing) {
  GraphicsEngine engine(state->context, {});
  GraphTestEnvironment environment(engine);
  mlir::MLIRContext context;
  VkFormat format = VK_FORMAT_R32_UINT;
  uint64_t layers = 1;
  unsigned factories = 0, pipelines = 0;
  graph::WorkloadRegistry registry;
  registry.setHostFormat("format", [&] { return uint32_t(format); });
  registry.setHostInteger("layers", [&] { return layers; });
  auto attachment = ir::colorAttachment();
  attachment.format = r32Constraint(true);
  ir::WorkloadContract contract{
      ir::WorkloadKind::render, {}, {attachment}, {0}};
  registry.setRender("draw", contract, [&](const auto &, const auto &info) {
    ++factories;
    EXPECT_TRUE(info.renderingInfo->isDestroyed());
    return std::make_unique<FormatProbeScene>(engine, info.renderingInfo,
                                              pipelines, format);
  });
  ir::GraphBuilder source(context);
  auto producer = source.declareWorkload(
      "format", {ir::WorkloadKind::host, {ir::HostValueKind::format}, {}, {}});
  ASSERT_TRUE(mlir::succeeded(producer));
  auto value = source.call(*producer);
  ASSERT_TRUE(mlir::succeeded(value));
  auto layerProducer = source.declareWorkload(
      "layers", {ir::WorkloadKind::host, {ir::HostValueKind::integer}, {}, {}});
  ASSERT_TRUE(mlir::succeeded(layerProducer));
  auto layerValue = source.call(*layerProducer);
  ASSERT_TRUE(mlir::succeeded(layerValue));
  auto image = source.makeImage(source.extent({8, 8, 1}), value->front(),
                                layerValue->front());
  auto draw = source.declareWorkload("draw", contract);
  ASSERT_TRUE(mlir::succeeded(draw));
  ASSERT_TRUE(mlir::succeeded(
      source.call(*draw, source.assumeCompatibleFormat(image))));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  EXPECT_EQ(factories, 1u);
  EXPECT_EQ(pipelines, 0u);
  ASSERT_NO_THROW(executeGraph(engine, environment, *runtime));
  EXPECT_EQ(pipelines, 1u);
  ASSERT_NO_THROW(executeGraph(engine, environment, *runtime));
  EXPECT_EQ(pipelines, 1u);
  layers = 2;
  ASSERT_NO_THROW(executeGraph(engine, environment, *runtime));
  EXPECT_EQ(pipelines, 1u);
  EXPECT_GT(runtime->statistics().resources.front().reallocations, 0u);
  format = VK_FORMAT_R32_SFLOAT;
  ASSERT_NO_THROW(executeGraph(engine, environment, *runtime));
  EXPECT_EQ(pipelines, 2u);
  ASSERT_NO_THROW(executeGraph(engine, environment, *runtime));
  EXPECT_EQ(pipelines, 2u);
  EXPECT_EQ(factories, 1u);
}
} // namespace imvk::test

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
