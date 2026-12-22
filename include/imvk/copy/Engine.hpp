#pragma once
#include "imvk/base/EngineBase.hpp"

#include <functional>
#include <future>
#include <memory>

namespace imvk {

struct CopyEngineCreateInfo {
  // TODO
};

/// @brief Transfers on a Context-selected queue. Completion retains the
/// workload; it does not supply cross-queue dependencies or ownership transfer.
/// Use GraphicsEngine::oneTimeSubmit for graphics-owned uploads as described in
/// docs/transfers.md. Independent background transfers may use CopyEngine.
class CopyEngine : public EngineBase {
public:
  struct Workload {
    virtual void record(vkw::TransferPassRecorder &) const = 0;
    virtual ~Workload() = default;
  };
  CopyEngine(Context &context, const CopyEngineCreateInfo &CI);

  std::future<void> copy(std::unique_ptr<Workload> &&command);
};

} // namespace imvk