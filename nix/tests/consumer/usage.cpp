#include <imvk/copy/Engine.hpp>
#include <imvk/graph/Nodes.hpp>
#include <imvk/graphics/Engine.hpp>
#include <memory>

// The caller owns a device/allocator/Context that outlive this entire routine.
void graphLifetimeExample(imvk::Context &context) {
  imvk::GraphicsEngine engine{context, {}}; // offscreen; two in-flight slots
  imvk::graph::Context ir;
  imvk::graph::MaterializationEnvironment environment{engine};
  {
    imvk::graph::Workflow source{ir};
    imvk::graph::WorkflowBuilder builder{source, source.end()};
    auto *constant =
        builder.create<imvk::graph::Constant<imvk::graph::IntegerScalarTy>>(42);
    imvk::graph::CompiledWorkflow plan{source};
    constant->setValue(99); // applies to the next compile
    imvk::graph::MaterializationContext execution{environment, std::move(plan)};
    vkw::PrimaryCommandBuffer commands{engine.commandPool()};
    engine.submitFrame([&](const imvk::Frame &frame) {
      {
        vkw::BufferRecorder recorder{
            commands, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        execution.run(recorder, frame);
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

int main() {
  // Link/compile acceptance only. GPU execution is covered by the runtime lane.
  auto volatile graph = &graphLifetimeExample;
  auto volatile copy = &copyCompletionExample;
  auto volatile upload = &uploadOnGraphicsQueue;
  return graph && copy && upload ? 0 : 1;
}
