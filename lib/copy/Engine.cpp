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
  auto retained = std::shared_ptr<Workload>(std::move(command));
  return oneTimeSubmit(
      [&retained](auto &recorder) {
        auto transfer = recorder.beginTransferPass();
        retained->record(transfer);
      },
      retained);
}

} // namespace imvk