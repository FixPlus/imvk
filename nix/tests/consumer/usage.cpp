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

int main() {
  // Link/compile acceptance only. GPU execution is covered by the runtime lane.
  auto volatile graph = &graphLifetimeExample;
  auto volatile copy = &copyCompletionExample;
  auto volatile upload = &uploadOnGraphicsQueue;
  auto volatile readback = &frameReadbackExample;
  return graph && copy && upload && readback ? 0 : 1;
}
