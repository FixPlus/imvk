#include "imvk/copy/Engine.hpp"
#include "vkw/CommandRecorder.hpp"
#include "vkw/Fence.hpp"

namespace imvk {

CopyEngine::CopyEngine(Context &context, const CopyEngineCreateInfo &CI)
    : EngineBase(context, []() {
        imvk::QueueCapsInfo info;
        info.transfer = true;
        return info;
      }()) {}

std::future<void> CopyEngine::copy(std::unique_ptr<Workload> &&command) {

  if (!command)
    throw std::invalid_argument("CopyEngine::copy requires a workload");
  auto *workload = command.get();
  return oneTimeSubmit(
      [workload](auto &recorder) {
        auto transfer = recorder.beginTransferPass();
        workload->record(transfer);
      },
      std::move(command));
}

} // namespace imvk