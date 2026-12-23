#pragma once

#include "imvk/graph/Materialization.hpp"
#include "imvk/graph/Workloads.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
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
MatImage createImage(GraphicsEngine &engine, ImageSources sources,
                     const VkImageCreateInfo &info, bool presented);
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

private:
  template <typename T> const T &host(mlir::Value value) const {
    auto found = m_values.find(value);
    if (found == m_values.end() || !std::holds_alternative<T>(found->second))
      throw MaterializationError(
          MaterializationError::Code::invalidWorkflow,
          "missing or incorrectly typed compiled host value");
    return std::get<T>(found->second);
  }
  void addHostOperation(mlir::Operation &operation);
  void addImage(mlir::OpResult value, const ir::PlannedStorage &plan);
  void addBarrier(ir::BarrierOp operation);
  void addTransfer(mlir::Operation &operation);
  void addWorkload(mlir::Operation &operation);
  void addJob(mlir::Operation &operation, MatNode job);
  struct ImageStorage {
    MatImage image;
    std::unordered_map<uint64_t, MatImageView> views;
  };
  CompiledModule m_compiled;
  const MaterializationEnvironment &m_environment;
  WorkloadRegistry::Snapshot m_workloads;
  llvm::DenseMap<mlir::Value, HostValue> m_values;
  std::vector<ImageStorage> m_storage;
  std::unordered_map<std::string, mlir::Value> m_outputs;
  std::vector<std::shared_ptr<MatNode>> m_jobs;
};
} // namespace imvk::graph::vulkan_detail

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
