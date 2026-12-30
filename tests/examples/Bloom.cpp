#include "../Test.hpp"
#include "IMVKDevice.hpp"
#include "IMVKScene.hpp"
#include "Workshop.hpp"
#include <cstring>

namespace imvk::utils {
namespace {
class EmptyScene final : public graph::MatScene {
  void onDraw(vkw::RenderPassRecorder &, const Frame &) override {}
};
class Host final : public graph::MatHostContext {
public:
  explicit Host(
      std::function<void(const Frame &, std::span<graph::HostValue>)> callback)
      : m_callback(std::move(callback)) {}
  void onHost(const Frame &frame,
              std::span<graph::HostValue> results) override {
    m_callback(frame, results);
  }

private:
  std::function<void(const Frame &, std::span<graph::HostValue>)> m_callback;
};
} // namespace

TEST(Bloom, ConstantRadianceSurvivesEightPassesAndOddTinyResizes) {
  Device device{{.enableValidation = true}};
  Window window{
      {.title = "Bloom readback validation", .width = 64, .height = 64},
      device.get().parent()};
  Context context{device.get(), device.getAllocator(), {}};
  GraphicsEngine engine{context, {}};
  RuntimeEnvironment environment{engine, window};
  mlir::MLIRContext mlirContext;
  ir::GraphBuilder source(mlirContext);
  graph::WorkloadRegistry registry;
  auto workloads = workshopWorkloads();
  for (auto name : {"compute.bloom_prefilter", "compute.bloom_downsample",
                    "compute.bloom_upsample"}) {
    const auto &record = workloads.at(name);
    registry.set(name, record.contract, record.factory);
  }

  VkExtent3D extent{1, 1, 1};
  graph::HostContext size{{ir::HostValueKind::extent}, {}, {}};
  size.materialize = [&](const auto &, const auto &) {
    return std::make_unique<Host>(
        [&](const Frame &, auto results) { results[0] = extent; });
  };
  registry.setHost("test.size", size);
  auto sizeDeclaration =
      source.declareWorkload("test.size", graph::hostContract(size));
  ASSERT_TRUE(mlir::succeeded(sizeDeclaration));
  auto dimensions = source.call(*sizeDeclaration);
  ASSERT_TRUE(mlir::succeeded(dimensions));

  graph::Scene clear;
  clear.attachments.push_back(ir::colorAttachment());
  clear.attachments.front().clear = {2.f, .5f, 4.f, 1.f};
  clear.materialize = [](const auto &, const auto &) {
    return std::make_unique<EmptyScene>();
  };
  registry.setScene("test.clear", clear);
  auto clearDeclaration =
      source.declareWorkload("test.clear", graph::sceneContract(clear));
  ASSERT_TRUE(mlir::succeeded(clearDeclaration));
  auto input =
      source.makeImage({dimensions->front(), source.kind(ir::ImageKind::twoD)},
                       source.format(VK_FORMAT_R32G32B32A32_SFLOAT));
  auto cleared = source.call(*clearDeclaration, input);
  ASSERT_TRUE(mlir::succeeded(cleared));
  auto bloom = workshopBloom(source, cleared->front(), workloads);
  unsigned passes = 0;
  source.module().walk([&](ir::ComputePassOp) { ++passes; });
  ASSERT_EQ(passes, 8u);

  unsigned checks = 0;
  graph::HostContext inspect{{}, {ir::HostValueKind::readback}, {}};
  inspect.materialize = [&](const auto &, const auto &info) {
    auto readback = std::get<graph::MatReadback>(info.inputs.front());
    return std::make_unique<Host>([&, readback](const Frame &frame, auto) {
      auto view = readback->read(frame);
      ASSERT_EQ(view.format, VK_FORMAT_R32G32B32A32_SFLOAT);
      ASSERT_EQ(view.bytes.size(),
                size_t(extent.width) * extent.height * 4 * sizeof(float));
      constexpr std::array expected{2.f, .5f, 4.f, 1.f};
      for (size_t offset = 0; offset < view.bytes.size();
           offset += sizeof(float)) {
        float value;
        std::memcpy(&value, view.bytes.data() + offset, sizeof(value));
        ASSERT_NEAR(value, expected[(offset / sizeof(float)) % 4], .0001f)
            << "byte " << offset;
      }
      ++checks;
    });
  };
  registry.setHost("test.inspect", inspect);
  auto inspectDeclaration =
      source.declareWorkload("test.inspect", graph::hostContract(inspect));
  ASSERT_TRUE(mlir::succeeded(inspectDeclaration));
  ASSERT_TRUE(mlir::succeeded(
      source.call(*inspectDeclaration, source.readbackImage(bloom))));
  ASSERT_TRUE(mlir::succeeded(source.setOutputs({{"bloom", bloom}})));
  auto runtime =
      graph::materializeGraph(environment, source.module(), registry);
  // Reuse one materialized runtime while every pyramid allocation reconstructs.
  for (auto size :
       {VkExtent3D{1, 1, 1}, VkExtent3D{7, 3, 1}, VkExtent3D{65, 33, 1},
        VkExtent3D{32, 32, 1}, VkExtent3D{1, 1, 1}}) {
    extent = size;
    engine.submitFrame(
        [&](const Frame &frame) { return runtime->execute(frame); });
    EXPECT_EQ(runtime->statistics().resources.size(), 6u);
  }
  engine.flush();
  EXPECT_EQ(checks, 5u);
}
} // namespace imvk::utils
