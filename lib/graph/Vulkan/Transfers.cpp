#include "Runtime.hpp"
#include "imvk/graph/ImageSupport.hpp"

namespace imvk::graph::vulkan_detail {
namespace {
VkImageSubresourceRange wholeImage(const VkImageCreateInfo &info) {
  return {imageAspectMask(info.format), 0, info.mipLevels, 0, info.arrayLayers};
}
VkExtent3D mipExtent(VkExtent3D extent, uint32_t level) {
  while (level--)
    extent = {(std::max)(1u, extent.width / 2),
              (std::max)(1u, extent.height / 2),
              (std::max)(1u, extent.depth / 2)};
  return extent;
}
VkFormatFeatureFlags formatFeatures(vkw::Device &device,
                                    const VkImageCreateInfo &info) {
  VkFormatProperties properties{};
  device.parent().core<1, 0>().vkGetPhysicalDeviceFormatProperties(
      device.physicalDevice(), info.format, &properties);
  return info.tiling == VK_IMAGE_TILING_LINEAR
             ? properties.linearTilingFeatures
             : properties.optimalTilingFeatures;
}
} // namespace
void Runtime::addBarrier(ir::BarrierOp operation) {
  auto handle = image(operation.getImage());
  auto source = *operation.getSourceScope(),
       destination = *operation.getDestinationScope();
  VkImageMemoryBarrier barrier{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.srcAccessMask = source.getAccess();
  barrier.dstAccessMask = destination.getAccess();
  barrier.oldLayout = static_cast<VkImageLayout>(source.getLayout());
  barrier.newLayout = static_cast<VkImageLayout>(destination.getLayout());
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
      VK_QUEUE_FAMILY_IGNORED;
  addJob(*operation,
         [handle, barrier, sourceStages = source.getStages(),
          destinationStages = destination.getStages()](
             vkw::BufferRecorder &recorder, const Frame &frame) mutable {
           barrier.image = handle->useImage(frame);
           barrier.subresourceRange = wholeImage(handle->info());
           auto transfer = recorder.beginTransferPass();
           transfer.imageMemoryBarrier(sourceStages, destinationStages,
                                       std::array{barrier});
         });
}
void Runtime::addTransfer(mlir::Operation &operation) {
  auto source = image(operation.getOperand(0)),
       destination = image(operation.getOperand(1));
  bool blit = mlir::isa<ir::BlitImageOp>(operation);
  addJob(operation, [source, destination, blit](vkw::BufferRecorder &recorder,
                                                const Frame &frame) {
    auto sourceImage = source->useImage(frame),
         destinationImage = destination->useImage(frame);
    const auto &sourceInfo = source->info(),
               &destinationInfo = destination->info();
    if (!blit) {
      std::vector<VkImageCopy> regions;
      try {
        regions = imageCopyRegions(sourceInfo, destinationInfo);
      } catch (const std::invalid_argument &error) {
        throw MaterializationError(
            MaterializationError::Code::invalidDynamicValue, error.what());
      }
      auto transfer = recorder.beginTransferPass();
      transfer.copyImageToImage(
          sourceImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destinationImage,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions);
      return;
    }
    auto &device = frame.engine().context().device();
    if (auto reason = unsupportedBlit(sourceInfo, destinationInfo,
                                      formatFeatures(device, sourceInfo),
                                      formatFeatures(device, destinationInfo)))
      throw MaterializationError(
          MaterializationError::Code::unsupportedExecution,
          std::string(*reason));
    std::vector<VkImageBlit> regions;
    for (uint32_t level = 0; level != sourceInfo.mipLevels; ++level) {
      auto a = mipExtent(sourceInfo.extent, level),
           b = mipExtent(destinationInfo.extent, level);
      VkImageBlit region{};
      region.srcSubresource = {imageAspectMask(sourceInfo.format), level, 0,
                               sourceInfo.arrayLayers};
      region.dstSubresource = {imageAspectMask(destinationInfo.format), level,
                               0, destinationInfo.arrayLayers};
      region.srcOffsets[1] = {static_cast<int32_t>(a.width),
                              static_cast<int32_t>(a.height),
                              static_cast<int32_t>(a.depth)};
      region.dstOffsets[1] = {static_cast<int32_t>(b.width),
                              static_cast<int32_t>(b.height),
                              static_cast<int32_t>(b.depth)};
      regions.push_back(region);
    }
    auto transfer = recorder.beginTransferPass();
    transfer.blitImage(sourceImage, destinationImage, regions,
                       VK_FILTER_NEAREST);
  });
}
} // namespace imvk::graph::vulkan_detail
