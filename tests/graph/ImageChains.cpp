#include "../Test.hpp"

#include "imvk/utils/ImageSupport.hpp"
#include <array>
#include <stdexcept>
namespace imvk::graph {
TEST(ImageChains, CopyRegionsCoverEveryMipAndArrayLayer) {
  VkImageCreateInfo image{};
  image.imageType = VK_IMAGE_TYPE_2D;
  image.format = VK_FORMAT_R8G8B8A8_UNORM;
  image.extent = {15, 9, 1};
  image.arrayLayers = 3;
  image.mipLevels = 4;
  image.samples = VK_SAMPLE_COUNT_1_BIT;
  const auto regions = imvk::utils::imageCopyRegions(image, image);
  ASSERT_EQ(regions.size(), 4);
  const std::array<VkExtent3D, 4> expected{
      {{15, 9, 1}, {7, 4, 1}, {3, 2, 1}, {1, 1, 1}}};
  for (uint32_t i = 0; i < regions.size(); ++i) {
    EXPECT_EQ(regions[i].extent.width, expected[i].width);
    EXPECT_EQ(regions[i].extent.height, expected[i].height);
    EXPECT_EQ(regions[i].extent.depth, expected[i].depth);
    EXPECT_EQ(regions[i].srcSubresource.mipLevel, i);
    EXPECT_EQ(regions[i].dstSubresource.mipLevel, i);
    EXPECT_EQ(regions[i].srcSubresource.layerCount, 3);
  }
  auto incompatible = image;
  incompatible.mipLevels = 1;
  EXPECT_THROW(imvk::utils::imageCopyRegions(image, incompatible),
               std::invalid_argument);
}
} // namespace imvk::graph
