#include "imvk/graph/ImageSupport.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <string_view>
#include <vulkan/vulkan_format_traits.hpp>

namespace imvk::graph {
namespace {
bool ordinaryFormat(VkFormat format) {
  auto f = static_cast<vk::Format>(format);
  return f != vk::Format::eUndefined && !vk::isCompressed(f) &&
         vk::planeCount(f) == 1 &&
         vk::blockExtent(f) == std::array<uint8_t, 3>{1, 1, 1};
}
bool depthStencil(VkFormat format) {
  auto f = static_cast<vk::Format>(format);
  for (uint8_t i = 0; i < vk::componentCount(f); ++i) {
    std::string_view name = vk::componentName(f, i);
    if (name == "D" || name == "S")
      return true;
  }
  return false;
}
} // namespace
std::optional<std::string_view>
invalidImageParameters(const VkImageCreateInfo &info) {
  if (!info.extent.width || !info.extent.height || !info.extent.depth)
    return "image extents must be positive";
  if (info.format == VK_FORMAT_UNDEFINED || info.format == VK_FORMAT_MAX_ENUM)
    return "image format must be defined";
  if (!info.arrayLayers || !info.mipLevels)
    return "image layer and mip counts must be positive";
  if (info.mipLevels >
      std::bit_width((std::max)(
          {info.extent.width, info.extent.height, info.extent.depth})))
    return "image mip count exceeds its extent chain";
  if (info.imageType == VK_IMAGE_TYPE_1D &&
      (info.extent.height != 1 || info.extent.depth != 1))
    return "1D images require height and depth one";
  if (info.imageType == VK_IMAGE_TYPE_2D && info.extent.depth != 1)
    return "2D images require depth one";
  if (info.imageType == VK_IMAGE_TYPE_3D && info.arrayLayers != 1)
    return "3D images require one array layer";
  if (info.imageType != VK_IMAGE_TYPE_1D &&
      info.imageType != VK_IMAGE_TYPE_2D && info.imageType != VK_IMAGE_TYPE_3D)
    return "unsupported image dimensionality";
  return std::nullopt;
}
bool blitFormatsCompatible(VkFormat source, VkFormat destination) {
  if (!ordinaryFormat(source) || !ordinaryFormat(destination))
    return false;
  if (depthStencil(source) || depthStencil(destination))
    return source == destination;
  auto numeric = [](VkFormat f) {
    return std::string_view(
        vk::componentNumericFormat(static_cast<vk::Format>(f), 0));
  };
  auto src = numeric(source), dst = numeric(destination);
  for (auto integer : {"UINT", "SINT"})
    if ((src == integer) != (dst == integer))
      return false;
  return true;
}
std::optional<std::string_view>
unsupportedBlit(const VkImageCreateInfo &source,
                const VkImageCreateInfo &destination,
                VkFormatFeatureFlags sourceFeatures,
                VkFormatFeatureFlags destinationFeatures) {
  if (!blitFormatsCompatible(source.format, destination.format))
    return "unsupported blit format conversion (integer signedness or "
           "depth/stencil mismatch)";
  if (!(sourceFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT))
    return "source format/tiling lacks VK_FORMAT_FEATURE_BLIT_SRC_BIT";
  if (!(destinationFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT))
    return "destination format/tiling lacks VK_FORMAT_FEATURE_BLIT_DST_BIT";
  if (source.samples != VK_SAMPLE_COUNT_1_BIT ||
      destination.samples != VK_SAMPLE_COUNT_1_BIT)
    return "blits require single-sample images";
  if (source.arrayLayers != destination.arrayLayers ||
      source.mipLevels != destination.mipLevels)
    return "blits require matching layer and mip counts in this backend";
  return std::nullopt;
}
} // namespace imvk::graph
