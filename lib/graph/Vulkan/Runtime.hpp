#pragma once

#include "imvk/graph/Materialization.hpp"
#include "imvk/graph/Workloads.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <llvm/ADT/DenseMap.h>
#include <unordered_map>

namespace imvk::graph::vulkan_detail {
using MatCount = MatHostValue<uint64_t>;
using MatKind = MatHostValue<uint32_t>;
using HostValue =
    std::variant<std::monostate, MatCount, MatKind, MatFormat, MatExtents>;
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
using MatAllocationTelemetry = FONodeView<AllocationTelemetryNode>;
MatImage createImage(GraphicsEngine &engine, ImageSources sources,
                     const VkImageCreateInfo &info, bool presented,
                     MatAllocationTelemetry telemetry);
MatImageView createImageView(GraphicsEngine &engine, MatImage image,
                             VkImageViewType type, bool singleMip);
Scene::MaterializedDescriptor
createDescriptor(GraphicsEngine &engine, MatImage image, MatImageView view,
                 const ir::DescriptorContract &binding);

class Runtime {
public:
  Runtime(const MaterializationEnvironment &environment,
          CompiledModule compiled, const WorkloadRegistry &registry);
  const CompiledModule &compiled() const { return m_compiled; }
  const MatImage &image(llvm::StringRef name) const;
  const MatImage &image(mlir::Value value) const;
  MatImageView view(llvm::StringRef name);
  MatImageView view(mlir::Value value,
                    VkImageViewType type = VK_IMAGE_VIEW_TYPE_MAX_ENUM,
                    bool singleMip = false);
  void run(vkw::BufferRecorder &recorder, const Frame &frame);
  void dump(std::ostream &stream) const;
  void setProfilingEnabled(bool enabled) { m_profiling = enabled; }
  const RuntimeStatistics &statistics() const {
    return m_statistics[m_statisticsIndex];
  }

private:
  template <typename T> const T &host(mlir::Value value) const {
    auto found = m_values.find(value);
    if (found == m_values.end() || !std::holds_alternative<T>(found->second))
      throw MaterializationError(
          MaterializationError::Code::invalidWorkflow,
          "missing or incorrectly typed compiled host value");
    return std::get<T>(found->second);
  }
  void addHostOperation(mlir::Operation &operation,
                        const WorkloadRegistry &registry);
  void addImage(mlir::OpResult value, const ir::PlannedStorage &plan);
  void addBarrier(ir::BarrierOp operation);
  void addTransfer(mlir::Operation &operation);
  void addWorkload(mlir::Operation &operation,
                   const WorkloadRegistry &registry);
  WorkloadRegistry::Record
  resolveWorkload(mlir::Operation &operation,
                  const WorkloadRegistry &registry) const;
  void addJob(mlir::Operation &operation, MatNode job);
  struct ImageStorage {
    MatImage image;
    std::unordered_map<uint64_t, MatImageView> views;
    MatAllocationTelemetry telemetry;
  };
  CompiledModule m_compiled;
  const MaterializationEnvironment &m_environment;
  llvm::DenseMap<mlir::Value, HostValue> m_values;
  std::vector<ImageStorage> m_storage;
  std::unordered_map<std::string, mlir::Value> m_outputs;
  struct Job {
    MatNode callback;
    StageStatistics stage;
  };
  std::vector<Job> m_jobs;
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
