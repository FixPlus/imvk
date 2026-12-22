#pragma once
#include "imvk/graph/Nodes.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/Contracts.hpp"
#include <functional>
#include <memory>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>

namespace imvk::graph {
ir::WorkloadContract sceneContract(const Scene &scene);
ir::WorkloadContract computeContract(const ComputeContext &context);

class WorkloadRegistry {
public:
  using HostInteger = std::function<uint64_t()>;
  using HostFormat = std::function<uint32_t()>;
  using RenderFactory = decltype(Scene::materialization);
  using ComputeFactory = decltype(ComputeContext::materialization);
  using CommandFactory = std::function<MatNode(
      const MaterializationEnvironment &, std::span<const MatImage>)>;
  using Factory = std::variant<HostInteger, HostFormat, RenderFactory,
                               ComputeFactory, CommandFactory>;
  struct Record {
    ir::WorkloadContract contract;
    Factory factory;
  };
  using Resolved = std::shared_ptr<const Record>;
  using Snapshot = std::unordered_map<std::string, Resolved>;

  // Replacement changes subsequent snapshots. Existing materializations retain
  // their immutable records and owned callback captures. Borrowed captures keep
  // their ordinary caller lifetime; command factory spans are call-local.
  void set(llvm::StringRef name, ir::WorkloadContract contract,
           Factory factory);
  void setHostInteger(llvm::StringRef name, HostInteger callback);
  void setHostFormat(llvm::StringRef name, HostFormat callback);
  void setScene(llvm::StringRef name, const Scene &scene);
  void setCompute(llvm::StringRef name, const ComputeContext &context);
  void setRender(llvm::StringRef name, ir::WorkloadContract contract,
                 RenderFactory factory);
  void setCompute(llvm::StringRef name, ir::WorkloadContract contract,
                  ComputeFactory factory);
  void setCommand(llvm::StringRef name, ir::WorkloadContract contract,
                  CommandFactory factory);
  mlir::FailureOr<Resolved> resolve(ir::ExternOp declaration,
                                    mlir::Operation *call = nullptr) const;
  mlir::FailureOr<Snapshot> snapshot(mlir::func::FuncOp entry) const;

private:
  Snapshot m_records;
};
} // namespace imvk::graph
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
