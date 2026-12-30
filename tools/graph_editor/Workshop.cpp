#include "Workshop.hpp"
#include "IMVKBuffers.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include <cmath>
#include <cstring>

namespace imvk::utils {
namespace {
class Clock final : public graph::MatHostContext {
public:
  explicit Clock(const RuntimeEnvironment &env) : m_window(env.window()) {}
  void onHost(const Frame &, std::span<graph::HostValue> results) override {
    results[0] = uint64_t(m_window.clock().totalTime().count());
  }

private:
  Window &m_window;
};
class Meter final : public graph::MatHostContext {
public:
  explicit Meter(graph::MatReadback pixels) : m_pixels(std::move(pixels)) {}
  void onHost(const Frame &frame,
              std::span<graph::HostValue> results) override {
    auto view = m_pixels->read(frame);
    if (view.format != VK_FORMAT_R32G32B32A32_SFLOAT || view.bytes.empty())
      throw graph::RuntimeError(graph::RuntimeError::Code::invalidDynamicValue,
                                "Exposure meter requires RGBA32F pixels");
    double sum = 0;
    size_t count = view.bytes.size() / (4 * sizeof(float));
    for (size_t i = 0; i < count; ++i) {
      float luminance;
      std::memcpy(&luminance, view.bytes.data() + i * 4 * sizeof(float),
                  sizeof(float));
      sum +=
          std::log(std::isfinite(luminance) ? std::max(double(luminance), .0001)
                                            : .0001);
    }
    results[0] =
        uint64_t(std::clamp(.24 / std::exp(sum / count), .25, 4.) * 1000);
  }

private:
  graph::MatReadback m_pixels;
};
class Kernel final : public graph::MatComputeContext {
public:
  Kernel(const RuntimeEnvironment &env,
         const graph::ComputeContext::RuntimeInfo &info,
         const std::string &shader)
      : m_output(*info.descriptors.back().image()),
        m_parameter(std::get<graph::MatCount>(info.parameters.front())),
        m_uniform(env.engine(),
                  [parameter = m_parameter](const Frame &frame, auto &buffer) {
                    buffer.mapped().front() = {float(parameter->use(frame)), 0,
                                               0, 0};
                    buffer.flush();
                  }),
        m_layout(env.engine(), env.shaderLoader(), shader), m_sets([&] {
          StageSetBuilder builder(env.engine(), m_layout);
          auto &set = builder.addDescriptorSet(0);
          for (unsigned i = 0; i < info.descriptors.size(); ++i)
            set.addDescriptor(info.descriptors[i].descriptor, i);
          set.addDescriptor(m_uniform, 4);
          return builder;
        }()),
        m_pipeline(env.engine(),
                   ComputePipelineLayout(env.engine(), 0, m_layout)) {}
  void onCompute(vkw::ComputePassRecorder &commands,
                 const Frame &frame) override {
    const auto &pipeline = m_pipeline->use(frame);
    const auto &layout = m_pipeline.layout()->use(frame);
    const auto &set = *m_sets.getSet(0)->use(frame);
    commands.bindPipeline(pipeline);
    commands.bindDescriptorSet(layout, VK_PIPELINE_BIND_POINT_COMPUTE, set, 0);
    auto extent = m_output->info().extent;
    commands.dispatch((extent.width + 15) / 16, (extent.height + 15) / 16, 1);
  }

private:
  graph::MatImage m_output;
  graph::MatCount m_parameter;
  UniformBuffer<std::array<float, 4>, fon_type::swap_mut> m_uniform;
  StageLayout<ComputeStage> m_layout;
  StageSet<ComputeStage> m_sets;
  ComputePipeline m_pipeline;
};
void caption(mlir::Value value, llvm::StringRef name) {
  value.getDefiningOp()->setAttr(
      "imvk.editor_label", mlir::StringAttr::get(value.getContext(), name));
}
} // namespace

EditorWorkloads workshopWorkloads() {
  EditorWorkloads result;
  graph::HostContext clock{
      {ir::HostValueKind::integer}, {}, [](const auto &env, const auto &) {
        return std::make_unique<Clock>(
            static_cast<const RuntimeEnvironment &>(env));
      }};
  result.emplace("host.animation_ms",
                 graph::WorkloadRegistry::Record{graph::hostContract(clock),
                                                 clock.materialize});
  graph::HostContext meter{
      {ir::HostValueKind::integer},
      {ir::HostValueKind::readback},
      [](const auto &, const auto &info) {
        return std::make_unique<Meter>(
            std::get<graph::MatReadback>(info.inputs.front()));
      }};
  result.emplace("host.exposure_milli",
                 graph::WorkloadRegistry::Record{graph::hostContract(meter),
                                                 meter.materialize});
  for (auto name : {"pattern", "shuffle", "invert", "posterize", "bright",
                    "blur_horizontal", "blur_vertical", "luminance", "inspect",
                    "composite", "comparison", "bloom_prefilter",
                    "bloom_downsample", "bloom_upsample", "shadow_preview"}) {
    graph::ComputeContext compute;
    for (unsigned i = 0; i < 3; ++i)
      compute.descriptors.push_back(
          ir::sampledImage(VK_SHADER_STAGE_COMPUTE_BIT));
    auto output = ir::storageImage(true);
    output.view = ir::ViewType::twoD;
    for (auto &channel : output.format)
      channel.presence = ir::ChannelPresence::absent;
    for (unsigned i = 0; i < 4; ++i)
      output.format[i] = {ir::ChannelPresence::present, 32,
                          ir::NumericFormat::sfloat};
    compute.descriptors.push_back(output);
    compute.parameters = {ir::HostValueKind::integer};
    compute.materialize = [shader = std::string("workshop_") +
                                    name](const auto &env, const auto &info) {
      return std::make_unique<Kernel>(
          static_cast<const RuntimeEnvironment &>(env), info, shader);
    };
    result.emplace(std::string("compute.") + name,
                   graph::WorkloadRegistry::Record{
                       graph::computeContract(compute), compute.materialize});
  }
  ir::CommandContract source, destination;
  source.view = destination.view = ir::ViewType::twoD;
  source.format[4].presence = source.format[5].presence =
      ir::ChannelPresence::absent;
  destination.format = source.format;
  source.use = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
  destination.writable = true;
  destination.use = {0, 0, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL};
  destination.definition = {
      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL};
  graph::WorkloadRegistry::CommandFactory factory =
      [](const auto &, auto images) -> graph::MatNode {
    auto source = images[0], destination = images[1];
    return [source, destination](auto &commands, const Frame &frame) {
      auto a = source->useImage(frame), b = destination->useImage(frame);
      const auto &info = source->info();
      const auto &other = destination->info();
      if (info.format != other.format ||
          info.extent.width != other.extent.width ||
          info.extent.height != other.extent.height ||
          info.extent.depth != other.extent.depth || info.arrayLayers != 1 ||
          other.arrayLayers != 1 || info.mipLevels != 1 || other.mipLevels != 1)
        throw graph::RuntimeError(
            graph::RuntimeError::Code::invalidDynamicValue,
            "Workshop copy requires matching single-layer, single-mip images");
      VkImageCopy region{};
      region.srcSubresource =
          region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.extent = info.extent;
      auto transfer = commands.beginTransferPass();
      transfer.copyImageToImage(a, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                {&region, 1});
    };
  };
  result.emplace(
      "command.copy_texture",
      graph::WorkloadRegistry::Record{
          {ir::WorkloadKind::command, {}, {source, destination}, {1}},
          factory});
  return result;
}

mlir::Value workshopBloom(ir::GraphBuilder &graph, mlir::Value hdrInput,
                          const EditorWorkloads &workloads) {
  auto hdr = graph.format(VK_FORMAT_R32G32B32A32_SFLOAT);
  auto one = graph.integer(1000), resolve = graph.integer(0);
  caption(resolve, "Bloom: resolve and normalize four levels");
  auto kernel = [&](const char *name, mlir::Value input, mlir::Value target,
                    mlir::Value parameter) {
    auto symbol = std::string("compute.bloom_") + name;
    auto declaration =
        graph.declareWorkload(symbol, workloads.at(symbol).contract);
    if (mlir::failed(declaration))
      throw std::runtime_error("Invalid bloom declaration");
    auto results =
        graph.call(*declaration, {input, input, input, target, parameter});
    if (mlir::failed(results))
      throw std::runtime_error("Invalid bloom call");
    return results->front();
  };
  std::array<mlir::Value, 4> down;
  auto input = hdrInput;
  for (unsigned i = 0; i < down.size(); ++i) {
    auto extent = graph.halfExtent(graph.imageExtent(input));
    down[i] = kernel(i == 0 ? "prefilter" : "downsample", input,
                     graph.makeImage(extent, hdr), one);
    caption(down[i], "Bloom: downsample " + std::to_string(i + 1));
    input = down[i];
  }
  auto bloom = down.back();
  for (int i = 2; i >= -1; --i) {
    // Update the downsample value after its last read. A separate full-size
    // resolve preserves the original HDR image for exposure and composition.
    auto target =
        i >= 0 ? down[i] : graph.makeImage(graph.imageExtent(hdrInput), hdr);
    bloom = kernel("upsample", bloom, target, i >= 0 ? one : resolve);
    caption(bloom, "Bloom: upsample " + std::to_string(3 - i));
  }
  return bloom;
}

mlir::OwningOpRef<mlir::ModuleOp>
workshopModule(mlir::MLIRContext &context, const graph::Scene &scene,
               const graph::Scene &offscreen, const graph::Scene &shadow,
               const EditorWorkloads &workloads) {
  ir::GraphBuilder graph(context);
  std::map<std::string, ir::ExternOp> declarations;
  for (const auto &[name, record] : workloads) {
    auto declaration = graph.declareWorkload(name, record.contract);
    if (mlir::failed(declaration))
      throw std::runtime_error("Invalid workshop declaration");
    declarations.emplace(name, *declaration);
  }
  auto main = graph.declareWorkload("scene.Main", graph::sceneContract(scene));
  auto offscreenDeclaration =
      graph.declareWorkload("scene.Offscreen", graph::sceneContract(offscreen));
  auto shadowDeclaration =
      graph.declareWorkload("scene.Shadow", graph::sceneContract(shadow));
  auto surface = graph.declareWorkload(
      "surface.format",
      {ir::WorkloadKind::host, {ir::HostValueKind::format}, {}, {}});
  auto call = [&](ir::ExternOp declaration, mlir::ValueRange operands) {
    auto values = graph.call(declaration, operands);
    if (mlir::failed(values))
      throw std::runtime_error("Invalid workshop call");
    return *values;
  };
  if (mlir::failed(main) || mlir::failed(surface) ||
      mlir::failed(offscreenDeclaration) || mlir::failed(shadowDeclaration))
    throw std::runtime_error("Invalid workshop scene");
  auto screen = graph.screenExtent();
  auto half = graph.halfExtent(screen);
  auto hdr = graph.format(VK_FORMAT_R32G32B32A32_SFLOAT);
  auto rgba = graph.format(VK_FORMAT_R8G8B8A8_UNORM);
  // Share resource constants so the starter graph stays readable when fitted.
  auto layers = graph.integer(1), mips = graph.integer(1);
  caption(layers, "Array layers");
  caption(mips, "Mip levels");
  auto image = [&](ir::ExtentValue extent, mlir::Value format) {
    return graph.makeImage(extent, format, layers, mips);
  };

  auto time = call(declarations.at("host.animation_ms"), {}).front();
  auto one = graph.integer(1000);
  caption(one, "Manual exposure (1000 = 1x)");
  auto paletteImage =
      image(graph.extent({256, 256, 1}, ir::ImageKind::twoD), rgba);
  auto palette = call(*offscreenDeclaration, paletteImage).front();
  auto kernel = [&](const char *name, mlir::Value a, mlir::Value b,
                    mlir::Value c, mlir::Value target, mlir::Value parameter) {
    return call(declarations.at(std::string("compute.") + name),
                {a, b, c, target, parameter})
        .front();
  };
  auto pattern =
      kernel("pattern", palette, palette, palette, image(half, hdr), time);
  caption(pattern, "Animated neon pattern");
  auto copied = graph.copyImage(pattern, graph.cloneImage(pattern));
  auto copy = call(declarations.at("command.copy_texture"),
                   {copied, graph.cloneImage(copied)})
                  .front();
  auto edited =
      kernel("shuffle", copy, copy, copy, graph.cloneImage(pattern), one);
  caption(copied, "Explicit copy of original");
  caption(copy, "Custom transfer command");
  caption(edited, "Texture effect (select workload)");
  auto texture = graph.convertFormat(edited, rgba);
  caption(texture, "RGBA8 display texture");
  auto depth = graph.format(VK_FORMAT_D32_SFLOAT);
  auto shadowMap =
      call(*shadowDeclaration, image(graph.extent({2048, 2048, 1}), depth))
          .front();
  caption(shadowMap, "Directional shadow map (2048 x 2048)");
  auto world = call(*main, {image(screen, hdr), image(screen, depth),
                            image(screen, hdr), texture, shadowMap});
  auto beauty = world[0];
  caption(beauty, "Workshop: HDR + depth + normals");
  auto bloom = workshopBloom(graph, beauty, workloads);
  auto meter = kernel("luminance", beauty, beauty, beauty,
                      image(graph.extent({32, 18, 1}), hdr), one);
  auto exposure =
      call(declarations.at("host.exposure_milli"), graph.readbackImage(meter))
          .front();
  caption(exposure, "Measured exposure (milli-units)");
  auto inspect =
      kernel("inspect", world[1], world[2], pattern, image(half, hdr), one);
  auto composite =
      kernel("composite", beauty, bloom, inspect, image(screen, hdr), exposure);
  auto shadowPreview = kernel("shadow_preview", shadowMap, shadowMap, shadowMap,
                              image(half, hdr), one);
  caption(shadowPreview, "Directional shadow depth preview");
  caption(meter, "32 x 18 luminance samples");
  caption(inspect, "Depth and normals inspector");
  caption(composite, "Tone map + bloom (or comparison)");
  auto color = graph.assumeCompatibleFormat(
      graph.convertFormat(composite, call(*surface, {}).front()));
  if (mlir::failed(graph.setOutputs({{"color", color, true},
                                     {"texture", texture},
                                     {"original", pattern},
                                     {"hdr", beauty},
                                     {"bloom", bloom},
                                     {"diagnostics", inspect},
                                     {"shadow", shadowPreview}})))
    throw std::runtime_error("Invalid workshop outputs");
  return graph.takeModule();
}
} // namespace imvk::utils
