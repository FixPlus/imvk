#include "imvk/utils/ImageSupport.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <string_view>
#include <vulkan/vulkan_format_traits.hpp>

namespace imvk::utils {
VkImageType imageTypeForExtents(VkExtent3D extents) {
  if (extents.depth > 1)
    return VK_IMAGE_TYPE_3D;
  if (extents.height > 1)
    return VK_IMAGE_TYPE_2D;
  return VK_IMAGE_TYPE_1D;
}

VkImageViewType imageViewTypeForImage(const VkImageCreateInfo &info) {
  switch (info.imageType) {
  case VK_IMAGE_TYPE_1D:
    return info.arrayLayers > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                : VK_IMAGE_VIEW_TYPE_1D;
  case VK_IMAGE_TYPE_2D:
    return info.arrayLayers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                : VK_IMAGE_VIEW_TYPE_2D;
  case VK_IMAGE_TYPE_3D:
    return VK_IMAGE_VIEW_TYPE_3D;
  default:
    return VK_IMAGE_VIEW_TYPE_MAX_ENUM;
  }
}

std::optional<VkImageType> imageTypeForViewType(VkImageViewType viewType) {
  switch (viewType) {
  case VK_IMAGE_VIEW_TYPE_1D:
  case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
    return VK_IMAGE_TYPE_1D;
  case VK_IMAGE_VIEW_TYPE_2D:
  case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
    return VK_IMAGE_TYPE_2D;
  case VK_IMAGE_VIEW_TYPE_3D:
    return VK_IMAGE_TYPE_3D;
  default:
    return std::nullopt;
  }
}

bool imageViewTypeAcceptsLayers(VkImageViewType viewType, size_t layers) {
  switch (viewType) {
  case VK_IMAGE_VIEW_TYPE_1D:
  case VK_IMAGE_VIEW_TYPE_2D:
  case VK_IMAGE_VIEW_TYPE_3D:
    return layers == 1;
  case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
  case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
    return layers > 1;
  default:
    return false;
  }
}

namespace {
bool ordinaryFormat(VkFormat format) {
  auto f = static_cast<vk::Format>(format);
  static const auto known = vk::getAllFormats();
  return std::ranges::find(known, f) != known.end() &&
         f != vk::Format::eUndefined && !vk::isCompressed(f) &&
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
bool supportedImageFormat(VkFormat format) {
  if (!ordinaryFormat(format))
    return false;
  auto f = static_cast<vk::Format>(format);
  for (uint8_t i = 0; i < vk::componentCount(f); ++i)
    if (std::string_view(vk::componentName(f, i)) == "S")
      return false;
  return true;
}
VkImageAspectFlags imageAspectMask(VkFormat format) {
  if (!supportedImageFormat(format))
    throw std::invalid_argument("unsupported image format/aspects");
  return depthStencil(format) ? VK_IMAGE_ASPECT_DEPTH_BIT
                              : VK_IMAGE_ASPECT_COLOR_BIT;
}
std::optional<std::string_view>
invalidImageParameters(const VkImageCreateInfo &info) {
  if (!info.extent.width || !info.extent.height || !info.extent.depth)
    return "image extents must be positive";
  if (!supportedImageFormat(info.format))
    return "image format must be uncompressed single-plane color or pure depth "
           "(stencil is unsupported)";
  if (info.flags != 0)
    return "special image creation flags, including cube/sparse/protected "
           "images, are unsupported";
  if (info.samples != VK_SAMPLE_COUNT_1_BIT)
    return "only single-sample graph images are supported";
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
std::vector<VkImageCopy>
imageCopyRegions(const VkImageCreateInfo &source,
                 const VkImageCreateInfo &destination) {
  if (invalidImageParameters(source) || invalidImageParameters(destination) ||
      source.format != destination.format ||
      source.imageType != destination.imageType ||
      source.extent.width != destination.extent.width ||
      source.extent.height != destination.extent.height ||
      source.extent.depth != destination.extent.depth ||
      source.arrayLayers != destination.arrayLayers ||
      source.mipLevels != destination.mipLevels ||
      source.samples != destination.samples)
    throw std::invalid_argument(
        "image copy requires compatible complete images");
  std::vector<VkImageCopy> regions;
  regions.reserve(source.mipLevels);
  auto extent = source.extent;
  for (uint32_t level = 0; level < source.mipLevels; ++level) {
    VkImageCopy region{};
    region.extent = extent;
    region.srcSubresource = {
        static_cast<VkImageAspectFlags>(depthStencil(source.format)
                                            ? VK_IMAGE_ASPECT_DEPTH_BIT
                                            : VK_IMAGE_ASPECT_COLOR_BIT),
        level, 0, source.arrayLayers};
    region.dstSubresource = region.srcSubresource;
    regions.push_back(region);
    extent = {(std::max)(1u, extent.width / 2),
              (std::max)(1u, extent.height / 2),
              (std::max)(1u, extent.depth / 2)};
  }
  return regions;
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
} // namespace imvk::utils
