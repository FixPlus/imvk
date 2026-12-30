#pragma once

#include "imvk/graph/Runtime.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Execution.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <array>
#include <atomic>
#include <boost/compat/function_ref.hpp>
#include <chrono>
#include <llvm/ADT/DenseMap.h>
#include <unordered_map>

namespace imvk::graph::vulkan_detail {
using HostValue = std::variant<std::monostate, MatCount, MatKind, MatFormat,
                               MatExtents, MatReadback>;
struct ImageSources {
  MatExtents extent;
  MatKind kind;
  MatFormat format;
  MatCount layers, mips;
};
struct AllocationTelemetry {
  ResourceStatistics resource;
  // Only retirement updates these from the garbage collector thread.
  std::atomic<uint64_t> liveAllocations = 0, liveBytes = 0;
  ResourceStatistics snapshot() const noexcept {
    auto result = resource;
    result.liveAllocations = liveAllocations.load(std::memory_order_relaxed);
    result.liveBytes = liveBytes.load(std::memory_order_relaxed);
    return result;
  }
};
class AllocationTelemetryNode final
    : public FONode<std::unique_ptr<AllocationTelemetry>, fon_type::mut,
                    AllocationTelemetryNode> {
public:
  AllocationTelemetryNode(FramedEngine &engine)
      : FONode(engine, std::make_unique<AllocationTelemetry>()) {}
};
using AllocationTelemetryRef = FONodeView<AllocationTelemetryNode>;
MatImage createImage(GraphicsEngine &engine, ImageSources sources,
                     const VkImageCreateInfo &info, bool presented,
                     AllocationTelemetryRef telemetry);
MatImageView createImageView(GraphicsEngine &engine, MatImage image,
                             VkImageViewType type, bool singleMip);
MatDescriptor createDescriptor(GraphicsEngine &engine, MatImage image,
                               MatImageView view,
                               const ir::DescriptorContract &binding);

MatReadback createReadback(GraphicsEngine &engine, MatImage image,
                           AllocationTelemetryRef telemetry);
class CommandBuffers final
    : public FONode<std::vector<vkw::PrimaryCommandBuffer>, fon_type::swap_mut,
                    CommandBuffers> {
public:
  CommandBuffers(FramedEngine &engine, size_t count)
      : FONode(engine, [&](FrameID) {
          std::vector<vkw::PrimaryCommandBuffer> result;
          result.reserve(count);
          for (size_t i = 0; i != count; ++i)
            result.emplace_back(engine.commandPool());
          return result;
        }) {}
  void onUseAction(const Frame &, std::vector<vkw::PrimaryCommandBuffer> &) {}
};
class Runtime final : public graph::Runtime {
public:
  Runtime(const RuntimeEnvironment &environment, CompiledModule compiled,
          const WorkloadRegistry &registry);
  const CompiledModule &compiledModule() const override { return m_compiled; }
  const MatImage &image(llvm::StringRef name) const override;
  const MatImage &image(mlir::Value value) const override;
  MatImageView imageView(llvm::StringRef name) override;
  const RuntimeEnvironment &env() const override { return m_environment; }
  MatImageView view(mlir::Value value,
                    VkImageViewType type = VK_IMAGE_VIEW_TYPE_MAX_ENUM,
                    bool singleMip = false);
  void run(vkw::BufferRecorder &recorder, const Frame &frame) override;
  vkw::SubmitInfo execute(const Frame &frame) override;
  void dumpResourcePlan(std::ostream &stream) const override;
  void setProfilingEnabled(bool enabled) override { m_profiling = enabled; }
  const RuntimeStatistics &statistics() const override {
    return m_statistics[m_statisticsIndex];
  }

private:
  template <typename T> const T &host(mlir::Value value) const {
    auto found = m_values.find(value);
    if (found == m_values.end() || !std::holds_alternative<T>(found->second))
      throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                         "missing or incorrectly typed compiled host value");
    return std::get<T>(found->second);
  }
  void addHostOperation(mlir::Operation &operation);
  void addImage(mlir::OpResult value, const ir::PlannedStorage &plan);
  void addReadback(ir::ReadbackImageOp operation);
  void addBarrier(ir::BarrierOp operation);
  void addTransfer(mlir::Operation &operation);
  void addWorkload(mlir::Operation &operation, const WorkloadRegistry &registry,
                   llvm::ArrayRef<bool> presentationSources);
  WorkloadRegistry::Record
  resolveWorkload(mlir::Operation &operation,
                  const WorkloadRegistry &registry) const;
  void addJob(mlir::Operation &operation, MatNode job);
  struct ImageStorage {
    MatImage image;
    std::unordered_map<uint64_t, MatImageView> views;
    AllocationTelemetryRef telemetry;
  };
  CompiledModule m_compiled;
  const RuntimeEnvironment &m_environment;
  llvm::DenseMap<mlir::Value, HostValue> m_values;
  std::vector<ImageStorage> m_storage;
  std::unordered_map<std::string, mlir::Value> m_outputs;
  struct Job {
    MatNode callback;
    StageStatistics stage;
    ir::ExecutionStep step;
    std::vector<MatReadback> readbacks;
    MatReadback snapshot;
  };
  std::vector<Job> m_jobs;
  llvm::SmallVector<ir::ExecutionStep> m_executionPlan;
  struct ReadbackStorage {
    MatReadback snapshot;
    AllocationTelemetryRef telemetry;
  };
  std::vector<ReadbackStorage> m_readbacks;
  FONodeView<CommandBuffers> m_commands{nullptr};
  std::vector<SubmissionID> m_tokens;
  VkCommandBuffer m_currentCommands = VK_NULL_HANDLE;
  void runJobs(const Frame &frame,
               boost::compat::function_ref<void(Job &)> dispatch);

  size_t m_operation = 0;
  bool m_profiling = false;
  std::array<RuntimeStatistics, 2> m_statistics;
  unsigned m_statisticsIndex = 0;
  bool m_running = false;
  size_t m_resourceCount = 0;
  std::chrono::steady_clock::time_point m_previousStart{};
  void finishStatistics(RuntimeStatistics &frame, uint64_t allocations,
                        uint64_t reallocations) noexcept;
};
} // namespace imvk::graph::vulkan_detail

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
