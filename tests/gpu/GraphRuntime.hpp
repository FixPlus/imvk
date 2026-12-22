#pragma once

#include "../Test.hpp"

#include "imvk/base/Pipeline.hpp"
#include "imvk/graph/ImageSupport.hpp"
#include "imvk/graph/Nodes.hpp"
#include <algorithm>
#include <memory>
#include <span>
#include <vector>
#include <vkw/Buffer.hpp>

namespace imvk::test {
struct GraphTestEnvironment : graph::MaterializationEnvironment {
  using MaterializationEnvironment::MaterializationEnvironment;
  VkCommandBuffer commands = VK_NULL_HANDLE;
};
using HostWords = vkw::Buffer<uint32_t>;
inline size_t pixelCount(uint32_t width, uint32_t height, uint32_t mips) {
  size_t result = 0;
  for (uint32_t mip = 0; mip < mips; ++mip) {
    result += size_t(width) * height;
    width = std::max(1u, width / 2);
    height = std::max(1u, height / 2);
  }
  return result;
}
inline auto hostWords(vkw::DeviceAllocator &allocator, size_t count) {
  return std::make_shared<HostWords>(
      allocator, count,
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      vkw::AllocationCreateInfo{.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                .usage = VMA_MEMORY_USAGE_CPU_ONLY});
}
inline auto imageBufferRegions(const VkImageCreateInfo &info) {
  if (info.format != VK_FORMAT_R32_UINT || info.arrayLayers != 1 ||
      info.extent.depth != 1)
    throw std::invalid_argument(
        "test readback supports complete R32_UINT 2D images");
  std::vector<VkBufferImageCopy> regions;
  VkDeviceSize offset = 0;
  auto extent = info.extent;
  for (uint32_t level = 0; level < info.mipLevels; ++level) {
    VkBufferImageCopy region{};
    region.bufferOffset = offset;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
    region.imageExtent = extent;
    regions.push_back(region);
    offset += VkDeviceSize(extent.width) * extent.height * sizeof(uint32_t);
    extent.width = std::max(1u, extent.width / 2);
    extent.height = std::max(1u, extent.height / 2);
  }
  return regions;
}
inline void fillWords(HostWords &buffer, uint32_t width, uint32_t height,
                      uint32_t mips, uint32_t base) {
  auto words = buffer.mapped();
  size_t offset = 0;
  for (uint32_t level = 0; level < mips; ++level) {
    const auto count = size_t(width) * height;
    std::fill_n(words.begin() + offset, count, base + level);
    offset += count;
    width = std::max(1u, width / 2);
    height = std::max(1u, height / 2);
  }
  buffer.flush();
}
inline void expectWords(HostWords &buffer, uint32_t width, uint32_t height,
                        uint32_t mips, uint32_t base) {
  buffer.invalidate();
  auto words = buffer.mapped();
  size_t offset = 0;
  for (uint32_t level = 0; level < mips; ++level) {
    for (size_t pixel = 0; pixel < size_t(width) * height; ++pixel)
      EXPECT_EQ(words[offset++], base + level)
          << "mip " << level << ", pixel " << pixel;
    width = std::max(1u, width / 2);
    height = std::max(1u, height / 2);
  }
}
inline graph::Value &makeImage(graph::WorkflowBuilder &builder, uint32_t width,
                               uint32_t height, uint32_t mips) {
  auto &extent = builder
                     .create<graph::Constant<graph::ExtentsTy>>(
                         VkExtent3D{width, height, 1})
                     ->results()
                     .front();
  auto &format =
      builder.create<graph::Constant<graph::FormatTy>>(VK_FORMAT_R32_UINT)
          ->results()
          .front();
  auto &layers = builder.create<graph::Constant<graph::IntegerScalarTy>>(1)
                     ->results()
                     .front();
  auto &levels = builder.create<graph::Constant<graph::IntegerScalarTy>>(mips)
                     ->results()
                     .front();
  return builder.create<graph::MakeImage>(extent, format, layers, levels)
      ->results()
      .front();
}
class UploadImage final : public graph::Node {
public:
  UploadImage(graph::Context &context, graph::Value &image,
              std::shared_ptr<HostWords> buffer)
      : Node(context,
             std::array{Node::Use{
                 &image, new graph::ImageUseInfo{access(), 0, "upload"}}},
             std::array{
                 Node::Def{&image.type(),
                           new graph::ImageDefInfo{access(), 0, "upload"}}}),
        m_buffer(std::move(buffer)) {}
  std::optional<graph::VerifyError>
  verify(graph::Context &, const graph::AttributesAnalysis &) const override {
    return std::nullopt;
  }
  std::string_view name() const override { return "test_upload"; }
  void dumpAttributes(std::ostream &) const override {}
  bool hasVisibleSideEffects() const override { return false; }
  const graph::AttributesBase *
  getAttributes(graph::Context &, const graph::Value &,
                std::span<const graph::AttributesBase *> uses) const override {
    return uses.front();
  }
  bool materialize(graph::MaterializationContext &context) override {
    auto image = context.get<graph::MatImage>(uses().front().value());
    const auto &environment =
        static_cast<const GraphTestEnvironment &>(context.env());
    context.materializeNode(*this, [image, buffer = m_buffer,
                                    &environment](vkw::BufferRecorder &recorder,
                                                  const Frame &frame) {
      auto handle = image->useImage(frame);
      auto regions = imageBufferRegions(image->info());
      auto transfer = recorder.beginTransferPass();
      environment.engine()
          .context()
          .device()
          .core<1, 0>()
          .vkCmdCopyBufferToImage(environment.commands, *buffer, handle,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  static_cast<uint32_t>(regions.size()),
                                  regions.data());
    });
    return true;
  }

private:
  static graph::ImageAccessInfo access() {
    return {.accessFlags = VK_ACCESS_TRANSFER_WRITE_BIT,
            .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL};
  }
  explicit UploadImage(std::shared_ptr<HostWords> buffer)
      : m_buffer(std::move(buffer)) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new UploadImage(m_buffer)};
  }
  std::shared_ptr<HostWords> m_buffer;
};
class DownloadImage final : public graph::Node {
public:
  DownloadImage(graph::Context &context, graph::Value &image,
                std::shared_ptr<HostWords> buffer)
      : Node(context,
             std::array{
                 Node::Use{&image,
                           new graph::ImageUseInfo{
                               {.accessFlags = VK_ACCESS_TRANSFER_READ_BIT,
                                .stageFlags = VK_PIPELINE_STAGE_TRANSFER_BIT,
                                .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                               "readback"}}},
             Node::EmptyResults),
        m_buffer(std::move(buffer)) {}
  std::optional<graph::VerifyError>
  verify(graph::Context &, const graph::AttributesAnalysis &) const override {
    return std::nullopt;
  }
  std::string_view name() const override { return "test_readback"; }
  void dumpAttributes(std::ostream &) const override {}
  bool hasVisibleSideEffects() const override { return true; }
  const graph::AttributesBase *
  getAttributes(graph::Context &, const graph::Value &,
                std::span<const graph::AttributesBase *>) const override {
    return nullptr;
  }
  bool materialize(graph::MaterializationContext &context) override {
    auto image = context.get<graph::MatImage>(uses().front().value());
    const auto &environment =
        static_cast<const GraphTestEnvironment &>(context.env());
    context.materializeNode(*this, [image, buffer = m_buffer,
                                    &environment](vkw::BufferRecorder &recorder,
                                                  const Frame &frame) {
      auto handle = image->useImage(frame);
      auto regions = imageBufferRegions(image->info());
      auto transfer = recorder.beginTransferPass();
      environment.engine()
          .context()
          .device()
          .core<1, 0>()
          .vkCmdCopyImageToBuffer(environment.commands, handle,
                                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *buffer,
                                  static_cast<uint32_t>(regions.size()),
                                  regions.data());
      VkBufferMemoryBarrier barrier{};
      barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
          VK_QUEUE_FAMILY_IGNORED;
      barrier.buffer = *buffer;
      barrier.size = VK_WHOLE_SIZE;
      transfer.bufferMemoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_HOST_BIT,
                                   std::array{barrier});
    });
    return true;
  }

private:
  explicit DownloadImage(std::shared_ptr<HostWords> buffer)
      : m_buffer(std::move(buffer)) {}
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new DownloadImage(m_buffer)};
  }
  std::shared_ptr<HostWords> m_buffer;
};
struct ComputeTraits {
  using HandleTy = vkw::ComputePipeline;
  using StageTy = Stage;
  static vkw::ComputePipeline create(FramedEngine &engine,
                                     PipelineLayout<ComputeTraits> &layout) {
    auto stages = layout.stages();
    auto stage = *stages.begin();
    auto &device = engine.context().device();
    vkw::ComputeShader shader{device, stage.get().getShader()};
    vkw::ComputePipelineCreateInfo info{layout->get(), shader};
    return vkw::ComputePipeline{device, info};
  }
};
class ImageKernel final : public graph::MatComputeContext {
public:
  ImageKernel(const graph::MaterializationEnvironment &environment,
              const graph::ComputeContext::MaterializationInfo &info,
              std::span<const unsigned> spirv)
      : m_output(*info.descriptors.back().image()),
        m_layout(environment.engine(),
                 description(environment.engine(), spirv)),
        m_sets([&] {
          StageSetBuilder builder{environment.engine(), m_layout};
          auto &set = builder.addDescriptorSet(0);
          for (unsigned index = 0; index < info.descriptors.size(); ++index)
            set.addDescriptor(info.descriptors[index].descriptor, index);
          return builder;
        }()),
        m_pipeline(
            environment.engine(),
            PipelineLayout<ComputeTraits>{environment.engine(), 0, m_layout}) {}
  void onCompute(vkw::ComputePassRecorder &commands,
                 const Frame &frame) override {
    const auto &pipeline = m_pipeline->use(frame);
    const auto &layout = m_pipeline.layout()->use(frame);
    const auto &set = *m_sets.getSet(0)->use(frame);
    commands.bindPipeline(pipeline);
    commands.bindDescriptorSet(layout, VK_PIPELINE_BIND_POINT_COMPUTE, set, 0);
    const auto extent = m_output->info().extent;
    commands.dispatch(extent.width, extent.height, 1);
  }

private:
  static Stage::Description description(FramedEngine &engine,
                                        std::span<const unsigned> spirv) {
    Stage::Description result;
    result.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    result.shaders.emplace_back(engine, vkw::SPIRVModule{spirv});
    result.sets.emplace_back(
        Stage::Description::Set{0, VK_SHADER_STAGE_COMPUTE_BIT, 4});
    return result;
  }
  graph::MatImage m_output;
  StageLayout<Stage> m_layout;
  StageSet<Stage> m_sets;
  Pipeline<ComputeTraits> m_pipeline;
};
inline void executeGraph(GraphicsEngine &engine,
                         GraphTestEnvironment &environment,
                         graph::MaterializationContext &materialization) {
  vkw::PrimaryCommandBuffer buffer{engine.commandPool()};
  engine.submitFrame([&](const Frame &frame) {
    environment.commands = buffer;
    {
      vkw::BufferRecorder recorder{buffer,
                                   VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
      materialization.run(recorder, frame);
    }
    vkw::SubmitInfo info;
    info.addCommands(buffer);
    return info;
  });
  engine.flush();
}
} // namespace imvk::test
