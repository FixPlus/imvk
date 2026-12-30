#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <memory>
#include <mlir/Pass/Pass.h>

namespace mlir {
class OpPassManager;
}

namespace imvk::ir {
std::unique_ptr<mlir::Pass> createInsertFormatConversionsPass();
std::unique_ptr<mlir::Pass> createInsertImageKindConversionsPass();
std::unique_ptr<mlir::Pass> createCombineImageConversionsPass();
std::unique_ptr<mlir::Pass> createResolveAssumptionsPass();
std::unique_ptr<mlir::Pass> createLowerHalfExtentPass();
std::unique_ptr<mlir::Pass> createPlanImageStoragePass();
std::unique_ptr<mlir::Pass> createPlanImageBarriersPass();
std::unique_ptr<mlir::Pass> createCombineImageBarriersPass();
std::unique_ptr<mlir::Pass> createPlanExecutionPass();
std::unique_ptr<mlir::Pass> createVerifyMaterializablePass();
void buildCompilationPipeline(mlir::OpPassManager &manager);
void registerImvkPasses();
} // namespace imvk::ir

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
