#pragma once

#include "../Test.hpp"

#include "imvk/base/Pipeline.hpp"
#include "imvk/graph/ImageSupport.hpp"
#include "imvk/graph/Workloads.hpp"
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
