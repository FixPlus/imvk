#include "GraphTestUtils.hpp"
#include "imvk/graph/ImageSupport.hpp"
#include <gtest/gtest.h>

namespace imvk::graph {
TEST(ImageSupport, UnsupportedFormatsAndSubresourcesAreRejected) {
  for (auto format :
       {VK_FORMAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
        VK_FORMAT_UNDEFINED, static_cast<VkFormat>(999999)}) {
    EXPECT_FALSE(supportedImageFormat(format));
    Context ctx;
    Workflow workflow{ctx};
    WorkflowBuilder builder{workflow, workflow.end()};
    createImage(builder, {16, 16, 1}, format);
    EXPECT_TRUE(verifyWorkflow(workflow));
  }
  EXPECT_EQ(imageAspectMask(VK_FORMAT_D32_SFLOAT), VK_IMAGE_ASPECT_DEPTH_BIT);
  EXPECT_EQ(imageAspectMask(VK_FORMAT_R8G8B8A8_UNORM),
            VK_IMAGE_ASPECT_COLOR_BIT);
  VkImageCreateInfo info{};
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = VK_FORMAT_R8G8B8A8_UNORM;
  info.extent = {16, 16, 1};
  info.arrayLayers = 6;
  info.mipLevels = 1;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  EXPECT_FALSE(invalidImageParameters(info));
  info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
  EXPECT_TRUE(invalidImageParameters(info));
  EXPECT_FALSE(imageTypeForViewType(VK_IMAGE_VIEW_TYPE_CUBE));
}
TEST(BlitSupport, NumericAndDepthBoundaries) {
  EXPECT_FALSE(blitFormatsCompatible(VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UINT));
  EXPECT_FALSE(blitFormatsCompatible(VK_FORMAT_R8_SINT, VK_FORMAT_R8_UINT));
  EXPECT_TRUE(blitFormatsCompatible(VK_FORMAT_R8_UINT, VK_FORMAT_R32_UINT));
  EXPECT_TRUE(blitFormatsCompatible(VK_FORMAT_R8_UNORM, VK_FORMAT_R32_SFLOAT));
  EXPECT_FALSE(
      blitFormatsCompatible(VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32_SFLOAT));
  EXPECT_FALSE(
      blitFormatsCompatible(VK_FORMAT_D16_UNORM, VK_FORMAT_D32_SFLOAT));
  EXPECT_TRUE(
      blitFormatsCompatible(VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT));
  EXPECT_FALSE(blitFormatsCompatible(VK_FORMAT_UNDEFINED, VK_FORMAT_R8_UNORM));
}
TEST(BlitSupport, DeviceFeaturesAndSubresourcesAreRequired) {
  VkImageCreateInfo source{};
  source.format = VK_FORMAT_R8_UNORM;
  source.samples = VK_SAMPLE_COUNT_1_BIT;
  source.arrayLayers = source.mipLevels = 1;
  auto destination = source;
  constexpr auto src = VK_FORMAT_FEATURE_BLIT_SRC_BIT;
  constexpr auto dst = VK_FORMAT_FEATURE_BLIT_DST_BIT;
  EXPECT_FALSE(unsupportedBlit(source, destination, src, dst));
  ASSERT_TRUE(unsupportedBlit(source, destination, 0, dst));
  EXPECT_NE(unsupportedBlit(source, destination, 0, dst)->find("BLIT_SRC"),
            std::string_view::npos);
  EXPECT_TRUE(unsupportedBlit(source, destination, src, 0));
  destination.samples = VK_SAMPLE_COUNT_4_BIT;
  EXPECT_TRUE(unsupportedBlit(source, destination, src, dst));
}
TEST(BlitSupport, AutomaticUnsupportedConversionsFailWithDiagnostic) {
  for (VkFormat source : {VK_FORMAT_R8_UNORM, VK_FORMAT_D32_SFLOAT}) {
    Context context;
    Workflow workflow{context};
    WorkflowBuilder builder{workflow, workflow.end()};
    auto &image =
        builder.create<ImageSource>(std::optional{source})->results().front();
    builder.create<Sink>(
        image, constraint(8, FormatConstraintInfo::NumericFormat::UINT));
    try {
      InsertFormatConversionsPass{}.run(workflow);
      FAIL() << "unsupported conversion accepted";
    } catch (const std::runtime_error &error) {
      EXPECT_NE(std::string_view(error.what()).find("blit"),
                std::string_view::npos);
    }
  }
}
} // namespace imvk::graph
