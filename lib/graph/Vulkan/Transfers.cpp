#include "Runtime.hpp"
#include "imvk/utils/ImageSupport.hpp"

namespace imvk::graph::vulkan_detail {
namespace {
VkImageSubresourceRange wholeImage(const VkImageCreateInfo &info) {
  return {imvk::utils::imageAspectMask(info.format), 0, info.mipLevels, 0,
          info.arrayLayers};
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
  if (operation.getImages().empty())
    return;
  std::vector<MatImage> handles;
  std::vector<VkImageMemoryBarrier> barriers;
  VkPipelineStageFlags sourceStages = 0, destinationStages = 0;
  for (auto [i, value] : llvm::enumerate(operation.getImages())) {
    handles.push_back(image(value));
    auto source = *operation.getSourceScope(i),
         destination = *operation.getDestinationScope(i);
    VkImageMemoryBarrier barrier{.sType =
                                     VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = source.getAccess();
    barrier.dstAccessMask = destination.getAccess();
    barrier.oldLayout = static_cast<VkImageLayout>(source.getLayout());
    barrier.newLayout = static_cast<VkImageLayout>(destination.getLayout());
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    barriers.push_back(barrier);
    sourceStages |= source.getStages();
    destinationStages |= destination.getStages();
  }
  addJob(*operation, [handles = std::move(handles),
                      barriers = std::move(barriers), sourceStages,
                      destinationStages](vkw::BufferRecorder &recorder,
                                         const Frame &frame) mutable {
    for (size_t i = 0; i < handles.size(); ++i) {
      barriers[i].image = handles[i]->useImage(frame);
      barriers[i].subresourceRange = wholeImage(handles[i]->info());
    }
    auto transfer = recorder.beginTransferPass();
    transfer.imageMemoryBarrier(sourceStages, destinationStages, barriers);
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
        regions = imvk::utils::imageCopyRegions(sourceInfo, destinationInfo);
      } catch (const std::invalid_argument &error) {
        throw RuntimeError(RuntimeError::Code::invalidDynamicValue,
                           error.what());
      }
      auto transfer = recorder.beginTransferPass();
      transfer.copyImageToImage(
          sourceImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destinationImage,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions);
      return;
    }
    auto &device = frame.engine().context().device();
    if (auto reason = imvk::utils::unsupportedBlit(
            sourceInfo, destinationInfo, formatFeatures(device, sourceInfo),
            formatFeatures(device, destinationInfo)))
      throw RuntimeError(RuntimeError::Code::unsupportedExecution,
                         std::string(*reason));
    std::vector<VkImageBlit> regions;
    for (uint32_t level = 0; level != sourceInfo.mipLevels; ++level) {
      auto a = mipExtent(sourceInfo.extent, level),
           b = mipExtent(destinationInfo.extent, level);
      VkImageBlit region{};
      region.srcSubresource = {imvk::utils::imageAspectMask(sourceInfo.format),
                               level, 0, sourceInfo.arrayLayers};
      region.dstSubresource = {
          imvk::utils::imageAspectMask(destinationInfo.format), level, 0,
          destinationInfo.arrayLayers};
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
