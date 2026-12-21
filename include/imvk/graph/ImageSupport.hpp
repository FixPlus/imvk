#pragma once
#include <optional>
#include <string_view>
#include <vector>
#include <vulkan/vulkan.h>

namespace imvk::graph {
std::optional<std::string_view>
invalidImageParameters(const VkImageCreateInfo &info);

// Logical format legality is device independent; actual blit support
// additionally requires the format features for each image's tiling on the
// selected device.
std::vector<VkImageCopy> imageCopyRegions(const VkImageCreateInfo &source,
                                          const VkImageCreateInfo &destination);

bool blitFormatsCompatible(VkFormat source, VkFormat destination);
std::optional<std::string_view>
unsupportedBlit(const VkImageCreateInfo &source,
                const VkImageCreateInfo &destination,
                VkFormatFeatureFlags sourceFeatures,
                VkFormatFeatureFlags destinationFeatures);
} // namespace imvk::graph
