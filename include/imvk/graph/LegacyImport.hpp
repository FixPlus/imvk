#pragma once

#include "imvk/graph/Workloads.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/Builders.hpp"
#include <unordered_map>
#include <variant>

namespace imvk::graph {
using ImportedValue = std::variant<mlir::Value, ir::ExtentValue>;
using LegacyImportAdapter =
    std::function<mlir::FailureOr<llvm::SmallVector<ImportedValue>>(
        const Node &, ir::GraphBuilder &, llvm::ArrayRef<ImportedValue>)>;

struct LegacyImportOptions {
  std::string entry = "frame";
  std::unordered_map<const Scene *, std::string> scenes;
  std::unordered_map<const ComputeContext *, std::string> compute;
  std::unordered_map<const Node *, std::string> hostSources;
  // Temporary migration hook. An adapter emits registered MLIR operations,
  // usually a named command_call; no legacy node is retained by the module.
  std::unordered_map<const Node *, LegacyImportAdapter> adapters;
  std::vector<std::pair<std::string, const Value *>> outputs;
};

// One-way migration only. The returned module borrows the supplied MLIR context
// and owns everything else; neither the Workflow nor its Context is retained.
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
importWorkflow(const Workflow &workflow, mlir::MLIRContext &context,
               const LegacyImportOptions &options = {});
} // namespace imvk::graph

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
