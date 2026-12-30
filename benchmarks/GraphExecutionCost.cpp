#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <imvk/graph/IR/Builders.hpp>
#include <imvk/graph/WorkloadRegistry.hpp>
#include <iostream>

namespace g = imvk::graph;
namespace ir = imvk::ir;
using Clock = std::chrono::steady_clock;
class Clear final : public g::MatScene {
public:
  void onDraw(vkw::RenderPassRecorder &, const imvk::Frame &) override {}
};
class Inspect final : public g::MatHostContext {
public:
  Inspect(g::MatReadback snapshot, bool extent)
      : snapshot(std::move(snapshot)), extent(extent) {}
  void onHost(const imvk::Frame &frame,
              std::span<g::HostValue> results) override {
    auto view = snapshot->read(frame);
    if (view.format != VK_FORMAT_R32_UINT || view.bytes.empty())
      throw std::runtime_error("unexpected benchmark readback format");
    uint32_t first = 0;
    for (const auto &mip : view.mips)
      for (size_t offset = 0; offset < mip.bytes; offset += 4) {
        uint32_t value = 0;
        std::memcpy(&value, view.bytes.data() + mip.offset + offset, 4);
        if (value != 37)
          throw std::runtime_error("graph readback content mismatch");
        first = value;
      }
    if (extent)
      results[0] = VkExtent3D{first, first % 16 + 1, 1};
  }

private:
  g::MatReadback snapshot;
  bool extent;
};
int main() try {
  vkw::Library library{nullptr};
  vkw::Instance instance{library, [] {
                           vkw::InstanceCreateInfo ci;
                           ci.apiVersion = {1, 3, 0};
                           return ci;
                         }()};
  vkw::Device device{
      instance, [&] {
        for (auto &physical : vkw::PhysicalDevice::enumerate(instance)) {
          if (physical.supportedApiVersion() < vkw::ApiVersion{1, 3, 0})
            continue;
          auto queues = physical.queueFamilies();
          auto queue = std::ranges::find_if(queues, [](auto &q) {
            return q.graphics() && q.compute() && q.transfer();
          });
          if (queue == queues.end())
            continue;
          physical.requestApiVersion({1, 3, 0});
          if (!physical.isFeatureSupported(
                  vkw::PhysicalDevice::feature_v13::dynamicRendering))
            continue;
          physical.enableFeature(
              vkw::PhysicalDevice::feature_v13::dynamicRendering);
          queue->requestQueue();
          return std::move(physical);
        }
        throw std::runtime_error(
            "Streaming benchmark requires a Vulkan 1.3 queue");
      }()};
  const auto &properties = device.physicalDevice().properties();
  std::cerr << "device=" << properties.deviceName
            << ", vendor=" << properties.vendorID
            << ", driverVersion=" << properties.driverVersion << '\n';
  auto allocator = vkw::DeviceAllocator::createDefault(device);
  imvk::Context context{device, *allocator, {}};
  imvk::GraphicsEngine engine{context, {}};
  g::RuntimeEnvironment environment(engine);
  mlir::MLIRContext mlirContext;
  std::cout
      << "gpu_calls,dependent,budget,early_submissions,compile_us,materialize_"
         "us,cpu_ms,submit_ms,wait_ms,host_ms,total_ms,staging_bytes\n";
  for (unsigned count : {4u, 16u, 64u}) {
    for (bool dependent : {false, true}) {
      for (unsigned budget : {0u, 4u, 16u}) {
        g::WorkloadRegistry registry;
        ir::GraphBuilder source(mlirContext);
        auto attachment = ir::colorAttachment();
        attachment.clear = {std::bit_cast<float>(uint32_t{37}), 0, 0, 0};
        ir::WorkloadContract render{
            ir::WorkloadKind::render, {}, {attachment}, {0}};
        registry.setRender("clear", render, [](const auto &, const auto &) {
          return std::make_unique<Clear>();
        });
        auto declaration = source.declareWorkload("clear", render);
        auto image = source.makeImage(source.extent({32, 16, 1}),
                                      source.format(VK_FORMAT_R32_UINT));
        auto inspect = [&](mlir::Value image, bool extent) -> mlir::Value {
          auto snapshot = source.readbackImage(image);
          g::HostContext host{extent ? std::vector{ir::HostValueKind::extent}
                                     : std::vector<ir::HostValueKind>{},
                              {ir::HostValueKind::readback},
                              {}};
          host.materialize = [extent](const auto &, const auto &info) {
            return std::make_unique<Inspect>(
                std::get<g::MatReadback>(info.inputs.front()), extent);
          };
          auto name = extent ? "extent" : "check";
          registry.setHost(name, host);
          auto contract = source.declareWorkload(name, g::hostContract(host));
          auto result = source.call(*contract, snapshot);
          if (mlir::failed(result))
            throw std::runtime_error("invalid benchmark host call");
          return extent ? result->front() : mlir::Value{};
        };
        for (unsigned job = 0; job != count; ++job) {
          auto result = source.call(*declaration, image);
          if (mlir::failed(result))
            throw std::runtime_error("invalid benchmark GPU call");
          image = result->front();
          if (dependent && job == 0) {
            auto extent = inspect(image, true);
            image = source.makeImage({extent, source.kind(ir::ImageKind::twoD)},
                                     source.format(VK_FORMAT_R32_UINT));
          }
        }
        inspect(image, false);
        g::CompileOptions options;
        options.maxGpuWorkloadsPerBatch = budget;
        auto before = Clock::now();
        auto compiled = g::compile(source.module(), options);
        if (mlir::failed(compiled))
          return 1;
        auto compiledAt = Clock::now();
        auto runtime =
            g::materializeGraph(environment, std::move(*compiled), registry);
        auto materializedAt = Clock::now();
        double cpu = 0, submit = 0, wait = 0, host = 0, total = 0;
        for (unsigned sample = 0; sample != 14; ++sample) {
          auto start = Clock::now();
          engine.submitFrame([&](const imvk::Frame &frame) {
            return runtime->execute(frame);
          });
          engine.flush();
          if (sample >= 2) {
            const auto &stats = runtime->statistics();
            cpu += stats.cpuMilliseconds;
            submit += stats.submitMilliseconds;
            wait += stats.waitMilliseconds;
            host += stats.hostMilliseconds;
            total +=
                std::chrono::duration<double, std::milli>(Clock::now() - start)
                    .count();
          }
        }
        const auto &stats = runtime->statistics();
        std::cout << count << ',' << dependent << ',' << budget << ','
                  << stats.acceptedBatchCount << ','
                  << std::chrono::duration<double, std::micro>(compiledAt -
                                                               before)
                         .count()
                  << ','
                  << std::chrono::duration<double, std::micro>(materializedAt -
                                                               compiledAt)
                         .count()
                  << ',' << cpu / 12 << ',' << submit / 12 << ',' << wait / 12
                  << ',' << host / 12 << ',' << total / 12 << ','
                  << stats.stagingLiveBytes << '\n';
      }
    }
  }
  engine.flush();
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
