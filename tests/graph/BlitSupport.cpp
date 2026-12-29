#include "../Test.hpp"

#include "imvk/graph/Runtime.hpp"
#include "imvk/utils/ImageSupport.hpp"

namespace imvk::graph {
TEST(ImageSupport, UnsupportedFormatsAndSubresourcesAreRejected) {
  for (auto format :
       {VK_FORMAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
        VK_FORMAT_UNDEFINED, static_cast<VkFormat>(999999)}) {
    EXPECT_FALSE(imvk::utils::supportedImageFormat(format));
  }
  EXPECT_EQ(imvk::utils::imageAspectMask(VK_FORMAT_D32_SFLOAT),
            VK_IMAGE_ASPECT_DEPTH_BIT);
  EXPECT_EQ(imvk::utils::imageAspectMask(VK_FORMAT_R8G8B8A8_UNORM),
            VK_IMAGE_ASPECT_COLOR_BIT);
  VkImageCreateInfo info{};
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = VK_FORMAT_R8G8B8A8_UNORM;
  info.extent = {16, 16, 1};
  info.arrayLayers = 6;
  info.mipLevels = 1;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  EXPECT_FALSE(imvk::utils::invalidImageParameters(info));
  info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
  EXPECT_TRUE(imvk::utils::invalidImageParameters(info));
  EXPECT_FALSE(imvk::utils::imageTypeForViewType(VK_IMAGE_VIEW_TYPE_CUBE));
}
TEST(BlitSupport, NumericAndDepthBoundaries) {
  EXPECT_FALSE(imvk::utils::blitFormatsCompatible(VK_FORMAT_R8_UNORM,
                                                  VK_FORMAT_R8_UINT));
  EXPECT_FALSE(
      imvk::utils::blitFormatsCompatible(VK_FORMAT_R8_SINT, VK_FORMAT_R8_UINT));
  EXPECT_TRUE(imvk::utils::blitFormatsCompatible(VK_FORMAT_R8_UINT,
                                                 VK_FORMAT_R32_UINT));
  EXPECT_TRUE(imvk::utils::blitFormatsCompatible(VK_FORMAT_R8_UNORM,
                                                 VK_FORMAT_R32_SFLOAT));
  EXPECT_FALSE(imvk::utils::blitFormatsCompatible(VK_FORMAT_D32_SFLOAT,
                                                  VK_FORMAT_R32_SFLOAT));
  EXPECT_FALSE(imvk::utils::blitFormatsCompatible(VK_FORMAT_D16_UNORM,
                                                  VK_FORMAT_D32_SFLOAT));
  EXPECT_TRUE(imvk::utils::blitFormatsCompatible(VK_FORMAT_D32_SFLOAT,
                                                 VK_FORMAT_D32_SFLOAT));
  EXPECT_FALSE(imvk::utils::blitFormatsCompatible(VK_FORMAT_UNDEFINED,
                                                  VK_FORMAT_R8_UNORM));
}
TEST(BlitSupport, DeviceFeaturesAndSubresourcesAreRequired) {
  VkImageCreateInfo source{};
  source.format = VK_FORMAT_R8_UNORM;
  source.samples = VK_SAMPLE_COUNT_1_BIT;
  source.arrayLayers = source.mipLevels = 1;
  auto destination = source;
  constexpr auto src = VK_FORMAT_FEATURE_BLIT_SRC_BIT;
  constexpr auto dst = VK_FORMAT_FEATURE_BLIT_DST_BIT;
  EXPECT_FALSE(imvk::utils::unsupportedBlit(source, destination, src, dst));
  ASSERT_TRUE(imvk::utils::unsupportedBlit(source, destination, 0, dst));
  EXPECT_NE(imvk::utils::unsupportedBlit(source, destination, 0, dst)
                ->find("BLIT_SRC"),
            std::string_view::npos);
  EXPECT_TRUE(imvk::utils::unsupportedBlit(source, destination, src, 0));
  destination.samples = VK_SAMPLE_COUNT_4_BIT;
  EXPECT_TRUE(imvk::utils::unsupportedBlit(source, destination, src, dst));
}
} // namespace imvk::graph
