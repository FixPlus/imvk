#include "imvk/graph/WorkloadRegistry.hpp"
#include <imvk/copy/Engine.hpp>
#include <imvk/graph/IR/Builders.hpp>
#include <imvk/graph/Workloads.hpp>
#include <imvk/graphics/Engine.hpp>
#include <memory>

// The caller owns a device/allocator/Context that outlive this entire routine.
void graphLifetimeExample(imvk::Context &context) {
  imvk::GraphicsEngine engine{context, {}}; // offscreen; two in-flight slots
  mlir::MLIRContext ir;
  imvk::graph::RuntimeEnvironment environment{engine};
  {
    imvk::ir::GraphBuilder source{ir};
    auto image = source.makeImage(source.extent({4, 4, 1}),
                                  source.format(VK_FORMAT_R8G8B8A8_UNORM));
    if (mlir::failed(source.setOutputs({{"image", image}})))
      throw std::runtime_error("invalid graph outputs");
    auto plan = imvk::graph::compile(source.module());
    if (mlir::failed(plan))
      throw std::runtime_error("graph compilation failed");
    imvk::graph::WorkloadRegistry registry;
    auto execution =
        imvk::graph::materializeGraph(environment, std::move(*plan), registry);
    vkw::PrimaryCommandBuffer commands{engine.commandPool()};
    engine.submitFrame([&](const imvk::Frame &frame) {
      {
        vkw::BufferRecorder recorder{
            commands, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        execution->run(recorder, frame);
      }
      vkw::SubmitInfo submit;
      submit.addCommands(commands);
      return submit;
    });
    engine.flush(); // commands can now leave scope
  } // execution and every frame handle are released before engine destruction
  engine.flush(); // collect retirement work enqueued by released handles
}

void copyCompletionExample(
    imvk::Context &context,
    std::unique_ptr<imvk::CopyEngine::Workload> workload) {
  std::future<void> completed;
  {
    imvk::CopyEngine copy{context, {}};
    completed = copy.copy(std::move(workload));
  } // submission owns its pool and workload independently of CopyEngine
  completed.get(); // Context, allocator and all workload resource owners live
}

// Conservative upload path for buffers consumed by this graphics engine.
void uploadOnGraphicsQueue(imvk::GraphicsEngine &graphics,
                           std::shared_ptr<imvk::CopyEngine::Workload> upload) {
  graphics.flush();
  auto completed = graphics.oneTimeSubmit(
      [&](auto &recorder) {
        auto transfer = recorder.beginTransferPass();
        upload->record(transfer);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        transfer.memoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               std::array{barrier});
      },
      upload);
  completed.get();
}

// Workloads record the appropriate device-to-host visibility dependency.
// The caller retains their resources and invalidates mapped memory in onHost.
void frameReadbackExample(imvk::GraphicsEngine &engine,
                          const imvk::CopyEngine::Workload &readback,
                          const imvk::CopyEngine::Workload &continuation,
                          const std::function<void()> &onHost) {
  vkw::PrimaryCommandBuffer first{engine.commandPool()};
  vkw::PrimaryCommandBuffer second{engine.commandPool()};
  // Borrowed command buffers must survive exceptions after an early submit.
  boost::scope::scope_exit complete{[&] { engine.flush(); }};
  engine.submitFrame([&](const imvk::Frame &frame) {
    {
      vkw::BufferRecorder recorder{first,
                                   VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
      auto transfer = recorder.beginTransferPass();
      readback.record(transfer);
    }
    vkw::SubmitInfo info;
    info.addCommands(first);
    frame.wait(frame.submit(std::move(info)));
    onHost();
    {
      vkw::BufferRecorder recorder{second,
                                   VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
      auto transfer = recorder.beginTransferPass();
      continuation.record(transfer);
    }
    vkw::SubmitInfo tail;
    tail.addCommands(second);
    return tail;
  });
}

// Requires a Vulkan 1.3 device with dynamicRendering enabled.
void automaticGraphReadbackExample(imvk::Context &context) {
  namespace g = imvk::graph;
  namespace ir = imvk::ir;
  imvk::GraphicsEngine engine{context, {}};
  g::RuntimeEnvironment environment{engine};
  mlir::MLIRContext mlirContext;
  ir::GraphBuilder source{mlirContext};
  g::WorkloadRegistry registry;
  struct Clear final : g::MatScene {
    void onDraw(vkw::RenderPassRecorder &, const imvk::Frame &) override {}
  };
  ir::WorkloadContract render{
      ir::WorkloadKind::render, {}, {ir::colorAttachment()}, {0}};
  registry.setRender("clear", render, [](const auto &, const auto &) {
    return std::make_unique<Clear>();
  });
  struct ExtentFromPixels final : g::MatHostContext {
    explicit ExtentFromPixels(g::MatReadback input) : input(std::move(input)) {}
    void onHost(const imvk::Frame &frame,
                std::span<g::HostValue> results) override {
      auto view = input->read(frame);
      auto width = 1u + std::to_integer<unsigned>(view.bytes.front()) % 16;
      results[0] = VkExtent3D{width, 8, 1};
    }
    g::MatReadback input;
  };
  g::HostContext host{
      {ir::HostValueKind::extent}, {ir::HostValueKind::readback}, {}};
  host.materialize = [](const auto &, const auto &info) {
    return std::make_unique<ExtentFromPixels>(
        std::get<g::MatReadback>(info.inputs.front()));
  };
  registry.setHost("extent", host);
  auto clear = source.declareWorkload("clear", render);
  auto decode = source.declareWorkload("extent", g::hostContract(host));
  auto image = source.makeImage(source.extent({8, 8, 1}),
                                source.format(VK_FORMAT_R8G8B8A8_UNORM));
  auto first = source.call(*clear, image);
  if (mlir::failed(first))
    throw std::runtime_error("invalid initial render");
  auto snapshot = source.readbackImage(first->front());
  auto extent = source.call(*decode, snapshot);
  if (mlir::failed(extent))
    throw std::runtime_error("invalid host continuation");
  auto continuation =
      source.makeImage({extent->front(), source.kind(ir::ImageKind::twoD)},
                       source.format(VK_FORMAT_R8G8B8A8_UNORM));
  auto last = source.call(*clear, continuation);
  if (mlir::failed(last) ||
      mlir::failed(source.setOutputs({{"image", last->front()}})))
    throw std::runtime_error("invalid final render");
  auto runtime = g::materializeGraph(environment, source.module(), registry);
  engine.submitFrame(
      [&](const imvk::Frame &frame) { return runtime->execute(frame); });
  engine.flush();
}

int main() {
  // Link/compile acceptance only. GPU execution is covered by the runtime lane.
  auto volatile graph = &graphLifetimeExample;
  auto volatile copy = &copyCompletionExample;
  auto volatile upload = &uploadOnGraphicsQueue;
  auto volatile readback = &frameReadbackExample;
  auto volatile automatic = &automaticGraphReadbackExample;
  return graph && copy && upload && readback && automatic ? 0 : 1;
}
