#include "../Test.hpp"
#include "Fixture.hpp"
#include "ModuleRuntime.hpp"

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
    auto factory = [&](const auto &,
                       const graph::Scene::MaterializationInfo &info) {
      ++factories;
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
    graph::MaterializationContext materialization(environment, source.module(),
                                                  registry);
    for (unsigned frame = 0; frame != 3; ++frame) {
      executeGraph(engine, environment, materialization);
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
  registry.setRender(
      "render", render,
      [&](const auto &, const graph::Scene::MaterializationInfo &info) {
        EXPECT_EQ(info.attachments.size(), 2u);
        EXPECT_EQ(info.attachments[0].image->info().format, VK_FORMAT_R32_UINT);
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
  graph::MaterializationContext materialization(environment, source.module(),
                                                registry);
  executeGraph(engine, environment, materialization);
  expectWords(*colorOutput, width, height, 1, 47);
  expectWords(*depthOutput, width, height, 1, std::bit_cast<uint32_t>(0.25F));
  EXPECT_EQ(draws, 1u);
}
} // namespace imvk::test

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
