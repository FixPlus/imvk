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

int main() {
  // Link/compile acceptance only. GPU execution is covered by the runtime lane.
  auto volatile graph = &graphLifetimeExample;
  auto volatile copy = &copyCompletionExample;
  return graph && copy ? 0 : 1;
}
