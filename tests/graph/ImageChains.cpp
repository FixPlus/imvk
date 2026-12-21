#include "GraphTestUtils.hpp"
#include "imvk/graph/ImageSupport.hpp"
#include <gtest/gtest.h>
namespace imvk::graph {
TEST(ImageChains, CopyRegionsCoverEveryMipAndArrayLayer) {
  VkImageCreateInfo image{};
  image.imageType = VK_IMAGE_TYPE_2D;
  image.format = VK_FORMAT_R8G8B8A8_UNORM;
  image.extent = {15, 9, 1};
  image.arrayLayers = 3;
  image.mipLevels = 4;
  image.samples = VK_SAMPLE_COUNT_1_BIT;
  const auto regions = imageCopyRegions(image, image);
  ASSERT_EQ(regions.size(), 4);
  const std::array<VkExtent3D, 4> expected{
      {{15, 9, 1}, {7, 4, 1}, {3, 2, 1}, {1, 1, 1}}};
  for (uint32_t i = 0; i < regions.size(); ++i) {
    EXPECT_EQ(regions[i].extent, expected[i]);
    EXPECT_EQ(regions[i].srcSubresource.mipLevel, i);
    EXPECT_EQ(regions[i].dstSubresource.mipLevel, i);
    EXPECT_EQ(regions[i].srcSubresource.layerCount, 3);
  }
  auto incompatible = image;
  incompatible.mipLevels = 1;
  EXPECT_THROW(imageCopyRegions(image, incompatible), std::invalid_argument);
}
TEST(ImageChains, DirectMultiMipCopyPreservesAttributes) {
  Context ctx;
  Workflow workflow{ctx};
  WorkflowBuilder builder{workflow, workflow.end()};
  auto &source =
      createImage(builder, {16, 16, 1}, VK_FORMAT_R8G8B8A8_UNORM, 1, 4)
          ->results()
          .front();
  auto &destination =
      createImage(builder, {16, 16, 1}, VK_FORMAT_R8G8B8A8_UNORM, 1, 4)
          ->results()
          .front();
  auto *copy = builder.create<Copy<ImageTy>>(source, destination);
  ASSERT_FALSE(verifyWorkflow(workflow));
  AttributesAnalysis attributes{workflow};
  EXPECT_EQ(
      attributes.getAttributesFor<Attributes<ImageTy>>(copy->results().front())
          .levels.getConstant(),
      4);
}
TEST(ImageChains, InterleavedPassthroughWritersAndReadersPreserveSource) {
  Context ctx;
  ComputeContext writer, reader;
  writer.descriptors.emplace_back(DescriptorUseInfo::storageImage(true));
  reader.descriptors.emplace_back(DescriptorUseInfo::sampledImage());
  writer.materialization =
      reader.materialization = [](const auto &, const auto &) {
        return std::unique_ptr<MatComputeContext>{};
      };
  Workflow workflow{ctx};
  WorkflowBuilder builder{workflow, workflow.end()};
  auto &image =
      createImage(builder, {16, 16, 1}, VK_FORMAT_R8G8B8A8_UNORM, 1, 4)
          ->results()
          .front();
  auto &initialized = builder.create<ComputePass>(std::array{&image}, writer)
                          ->results()
                          .front();
  for (int i = 0; i < 3; ++i) {
    builder.create<ComputePass>(std::array{&initialized}, writer);
    builder.create<ComputePass>(std::array{&initialized}, reader);
  }
  ASSERT_FALSE(verifyWorkflow(workflow));
  auto chains = prepareWorkflowForMaterialization(workflow);
  EXPECT_FALSE(chains.empty());
  EXPECT_FALSE(verifyWorkflow(workflow));
  EXPECT_GE(
      std::ranges::count_if(
          workflow, [](const auto &node) { return isa<Copy<ImageTy>>(&node); }),
      3);
  AttributesAnalysis attributes{workflow};
  for (auto &node : workflow)
    if (isa<Copy<ImageTy>>(&node)) {
      EXPECT_EQ(
          attributes
              .getAttributesFor<Attributes<ImageTy>>(node.results().front())
              .levels.getConstant(),
          4);
      EXPECT_TRUE(node.uses()[0].hasValue());
      EXPECT_TRUE(node.uses()[1].hasValue());
    }
}
} // namespace imvk::graph
