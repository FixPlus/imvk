#include "Runtime.hpp"
#include "imvk/utils/ImageSupport.hpp"
#include <limits>
#include <numeric>
#include <vkw/Buffer.hpp>
#include <vulkan/vulkan_format_traits.hpp>

namespace imvk::graph::vulkan_detail {
namespace {
using Buffer = vkw::Buffer<std::byte>;
struct StagingAllocation {
  StagingAllocation(FramedEngine &engine, VkDeviceSize bytes,
                    AllocationTelemetry &telemetry)
      : buffer(engine.context().getDeviceAllocator(), bytes,
               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
               {.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT,
                .usage = VMA_MEMORY_USAGE_GPU_TO_CPU}),
        telemetry(telemetry) {
    ++telemetry.resource.allocations;
    telemetry.liveAllocations.fetch_add(1, std::memory_order_relaxed);
    telemetry.liveBytes.fetch_add(buffer.allocationSize(),
                                  std::memory_order_relaxed);
  }
  ~StagingAllocation() {
    telemetry.liveAllocations.fetch_sub(1, std::memory_order_relaxed);
    telemetry.liveBytes.fetch_sub(buffer.allocationSize(),
                                  std::memory_order_relaxed);
  }
  Buffer buffer;
  AllocationTelemetry &telemetry;
};
struct ReadbackData {
  std::unique_ptr<StagingAllocation> allocation;
  std::vector<VkBufferImageCopy> regions;
  std::vector<ReadbackMip> mips;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t layers = 0;
  mutable bool readable = false;
  bool ready = false;
  FrameID recorded = 0;
  const FramedEngine *engine = nullptr;
};
VkDeviceSize multiply(VkDeviceSize a, VkDeviceSize b) {
  if (b && a > std::numeric_limits<VkDeviceSize>::max() / b)
    throw RuntimeError(RuntimeError::Code::invalidDynamicValue,
                       "readback size overflow");
  return a * b;
}
VkDeviceSize add(VkDeviceSize a, VkDeviceSize b) {
  if (a > std::numeric_limits<VkDeviceSize>::max() - b)
    throw RuntimeError(RuntimeError::Code::invalidDynamicValue,
                       "readback size overflow");
  return a + b;
}
class Readback final : public FONode<ReadbackData, fon_type::swap, Readback>,
                       public MatReadbackBase {
public:
  Readback(GraphicsEngine &engine, MatImage image,
           AllocationTelemetryRef telemetry)
      : FONode(engine, FOUses{FONodeRef{&image->node()}, telemetry}),
        m_image(std::move(image)), m_telemetry(std::move(telemetry)),
        m_engine(engine) {}
  FOReconstructible &node() override { return *this; }
  ReadbackData constructNew(FramedEngine &, FrameID) { return {}; }
  void onUseAction(const Frame &, ReadbackData &data) {
    data.ready = data.readable = false;
  }
  void record(vkw::BufferRecorder &recorder, const Frame &frame,
              VkCommandBuffer commands) override {
    auto image = m_image->useImage(frame);
    const auto info = m_image->info();
    if (!utils::supportedImageFormat(info.format) ||
        utils::imageAspectMask(info.format) != VK_IMAGE_ASPECT_COLOR_BIT ||
        info.samples != VK_SAMPLE_COUNT_1_BIT)
      throw RuntimeError(
          RuntimeError::Code::unsupportedExecution,
          "readback requires a single-sample uncompressed color image");
    auto &data = use(frame);
    auto texel = vk::blockSize(static_cast<vk::Format>(info.format));
    auto alignment = std::lcm(VkDeviceSize{4}, VkDeviceSize{texel});
    if (!texel)
      throw RuntimeError(RuntimeError::Code::unsupportedExecution,
                         "unknown readback texel size");
    data.regions.resize(info.mipLevels);
    data.mips.resize(info.mipLevels);
    auto extent = info.extent;
    VkDeviceSize bytes = 0;
    for (uint32_t mip = 0; mip != info.mipLevels; ++mip) {
      auto padding = (alignment - bytes % alignment) % alignment;
      auto offset = add(bytes, padding);
      auto size = multiply(
          multiply(multiply(extent.width, extent.height), extent.depth),
          multiply(info.arrayLayers, texel));
      data.mips[mip] = {offset, size, extent};
      data.regions[mip] = {
          offset, 0,
          0,      {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, info.arrayLayers},
          {},     extent};
      bytes = add(offset, size);
      extent = {(std::max)(1u, extent.width / 2),
                (std::max)(1u, extent.height / 2),
                (std::max)(1u, extent.depth / 2)};
    }
    if (!bytes || bytes > std::numeric_limits<size_t>::max())
      throw RuntimeError(RuntimeError::Code::invalidDynamicValue,
                         "invalid readback byte size");
    if (!data.allocation || data.allocation->buffer.size() != bytes)
      data.allocation = std::make_unique<StagingAllocation>(
          frame.engine(), bytes, *m_telemetry->get());
    data.recorded = frame.ordinal();
    data.engine = &frame.engine();
    data.format = info.format;
    data.layers = info.arrayLayers;
    auto &buffer = data.allocation->buffer;
    frame.engine().context().device().core<1, 0>().vkCmdCopyImageToBuffer(
        commands, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
        static_cast<uint32_t>(data.regions.size()), data.regions.data());
    VkBufferMemoryBarrier barrier{.sType =
                                      VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.size = VK_WHOLE_SIZE;
    auto transfer = recorder.beginTransferPass();
    transfer.bufferMemoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 std::array{barrier});
  }
  void makeReadable(const Frame &frame) override {
    auto &data = use(frame);
    if (!data.allocation || data.recorded != frame.ordinal() ||
        data.engine != &frame.engine())
      throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                         "readback was not recorded");
    if (!data.ready) {
      data.allocation->buffer.invalidate();
      data.ready = true;
    }
    data.readable = true;
  }
  void hide(const Frame &frame) noexcept override {
    if (!isDestroyed())
      get(frame.id()).readable = false;
  }
  ReadbackView read(const Frame &frame) const override {
    if (frame.id() >= m_engine.getFIFCount() || &frame.engine() != &m_engine ||
        isDestroyed() || !get(frame.id()).readable ||
        get(frame.id()).recorded != frame.ordinal())
      throw RuntimeError(
          RuntimeError::Code::invalidWorkflow,
          "readback view is only valid in its consuming host callback");
    const auto &data = get(frame.id());
    auto &buffer = data.allocation->buffer;
    return {buffer.mapped().first(static_cast<size_t>(buffer.size())),
            data.format, data.layers, data.mips};
  }
  VkDeviceSize byteSize(const Frame &frame) const override {
    VkDeviceSize bytes = 0;
    for (const auto &mip : get(frame.id()).mips)
      bytes += mip.bytes;
    return bytes;
  }

private:
  MatImage m_image;
  AllocationTelemetryRef m_telemetry;
  FramedEngine &m_engine;
};
} // namespace
MatReadback createReadback(GraphicsEngine &engine, MatImage image,
                           AllocationTelemetryRef telemetry) {
  return new Readback(engine, std::move(image), std::move(telemetry));
}
void Runtime::addReadback(ir::ReadbackImageOp operation) {
  AllocationTelemetryRef telemetry(m_environment.engine());
  auto snapshot = createReadback(m_environment.engine(),
                                 image(operation.getImage()), telemetry);
  m_readbacks.push_back({snapshot, std::move(telemetry)});
  m_values.try_emplace(operation.getResult(), snapshot);
  addJob(*operation,
         [this, snapshot](vkw::BufferRecorder &recorder, const Frame &frame) {
           snapshot->record(recorder, frame, m_currentCommands);
         });
  m_jobs.back().snapshot = snapshot;
}
} // namespace imvk::graph::vulkan_detail
