#include "../HostWorkloads.hpp"
#pragma once

#include "GraphRuntime.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Transforms/Storage.hpp"

namespace imvk::test {
template <graph::HostResult T>
class TestHostContext final : public graph::SingleResultHost<T> {
public:
  explicit TestHostContext(
      boost::compat::move_only_function<T(const Frame &)> callback)
      : m_callback(std::move(callback)) {}
  T evaluate(const Frame &frame) override { return m_callback(frame); }

private:
  boost::compat::move_only_function<T(const Frame &)> m_callback;
};

class TestHostBatchContext final : public graph::MatHostContext {
public:
  using Callback = boost::compat::move_only_function<void(
      const Frame &, std::span<graph::HostValue>)>;
  explicit TestHostBatchContext(Callback callback)
      : callback(std::move(callback)) {}
  void onHost(const Frame &frame,
              std::span<graph::HostValue> results) override {
    callback(frame, results);
  }

private:
  Callback callback;
};

inline ir::FormatConstraint r32Constraint(bool anyNumeric = false) {
  ir::FormatConstraint result;
  for (auto &channel : result)
    channel.presence = ir::ChannelPresence::absent;
  result[0] = {ir::ChannelPresence::present, 32,
               anyNumeric ? ir::NumericFormat::any : ir::NumericFormat::uint};
  return result;
}
inline ir::WorkloadContract uploadContract(bool anyNumeric = false) {
  ir::CommandContract binding;
  binding.writable = true;
  binding.format = r32Constraint(anyNumeric);
  binding.use = {0, 0, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL};
  binding.definition = {
      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL};
  return {ir::WorkloadKind::command, {}, {binding}, {0}};
}
inline ir::WorkloadContract downloadContract(bool anyNumeric = false) {
  ir::CommandContract binding;
  binding.format = r32Constraint(anyNumeric);
  binding.use = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
  return {ir::WorkloadKind::command, {}, {binding}, {}};
}
inline auto rawR32Regions(const VkImageCreateInfo &info) {
  if (info.format != VK_FORMAT_R32_UINT && info.format != VK_FORMAT_R32_SINT &&
      info.format != VK_FORMAT_R32_SFLOAT &&
      info.format != VK_FORMAT_D32_SFLOAT)
    throw graph::RuntimeError(
        graph::RuntimeError::Code::invalidDynamicValue,
        "test transfer requires a single 32-bit component");
  std::vector<VkBufferImageCopy> regions;
  VkDeviceSize offset = 0;
  auto extent = info.extent;
  for (uint32_t mip = 0; mip != info.mipLevels; ++mip) {
    VkBufferImageCopy region{};
    region.bufferOffset = offset;
    region.imageSubresource = {utils::imageAspectMask(info.format), mip, 0,
                               info.arrayLayers};
    region.imageExtent = extent;
    regions.push_back(region);
    offset += VkDeviceSize(extent.width) * extent.height * extent.depth *
              info.arrayLayers * sizeof(uint32_t);
    extent = {(std::max)(1u, extent.width / 2),
              (std::max)(1u, extent.height / 2),
              (std::max)(1u, extent.depth / 2)};
  }
  return regions;
}
inline void registerUpload(graph::WorkloadRegistry &registry,
                           llvm::StringRef name, HostWords &buffer,
                           bool anyNumeric = false) {
  registry.setCommand(
      name, uploadContract(anyNumeric),
      [buffer =
           &buffer](const graph::RuntimeEnvironment &environment,
                    std::span<const graph::MatImage> images) -> graph::MatNode {
        auto image = images.front();
        auto *env = &static_cast<const GraphTestEnvironment &>(environment);
        return [image, buffer, env](vkw::BufferRecorder &recorder,
                                    const Frame &frame) {
          auto handle = image->useImage(frame);
          auto regions = rawR32Regions(image->info());
          auto transfer = recorder.beginTransferPass();
          env->engine().context().device().core<1, 0>().vkCmdCopyBufferToImage(
              env->commands, *buffer, handle,
              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
              static_cast<uint32_t>(regions.size()), regions.data());
        };
      });
}
inline void registerReadback(graph::WorkloadRegistry &registry,
                             llvm::StringRef name, HostWords &buffer,
                             ir::WorkloadContract contract) {
  registry.setCommand(
      name, contract,
      [buffer =
           &buffer](const graph::RuntimeEnvironment &environment,
                    std::span<const graph::MatImage> images) -> graph::MatNode {
        auto image = images.front();
        auto *env = &static_cast<const GraphTestEnvironment &>(environment);
        return [image, buffer, env](vkw::BufferRecorder &recorder,
                                    const Frame &frame) {
          auto handle = image->useImage(frame);
          auto regions = rawR32Regions(image->info());
          auto transfer = recorder.beginTransferPass();
          env->engine().context().device().core<1, 0>().vkCmdCopyImageToBuffer(
              env->commands, handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
              *buffer, static_cast<uint32_t>(regions.size()), regions.data());
          VkBufferMemoryBarrier barrier{
              .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
          barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
          barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
          barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
              VK_QUEUE_FAMILY_IGNORED;
          barrier.buffer = *buffer;
          barrier.size = VK_WHOLE_SIZE;
          transfer.bufferMemoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_HOST_BIT,
                                       std::array{barrier});
        };
      });
}
inline void registerDownload(graph::WorkloadRegistry &registry,
                             llvm::StringRef name, HostWords &buffer,
                             bool anyNumeric = false) {
  registerReadback(registry, name, buffer, downloadContract(anyNumeric));
}
inline mlir::Value moduleImage(ir::GraphBuilder &graph, uint32_t width,
                               uint32_t height, uint32_t mips = 1) {
  return graph.makeImage(graph.extent({width, height, 1}),
                         graph.format(VK_FORMAT_R32_UINT), graph.integer(1),
                         graph.integer(mips));
}
inline mlir::Value commandImage(ir::GraphBuilder &graph, llvm::StringRef name,
                                ir::WorkloadContract contract,
                                mlir::Value image) {
  auto declaration = graph.declareWorkload(name, contract);
  if (mlir::failed(declaration))
    throw std::runtime_error("test workload declaration failed");
  auto result = graph.call(*declaration, image);
  if (mlir::failed(result))
    throw std::runtime_error("test workload call failed");
  return result->empty() ? mlir::Value{} : result->front();
}
} // namespace imvk::test

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
