#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/Contracts.hpp"
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/BuiltinOps.h>

namespace imvk::ir {
struct ImageOperandAccess {
  ImageAccess use, definition;
  std::optional<unsigned> updatedResult;
  ViewType view = ViewType::any;
  bool descriptor = false;
};
ImageOperandAccess imageOperandAccess(mlir::OpOperand &operand);
bool readsImageContents(mlir::OpOperand &operand);
bool hasLaterImageUse(mlir::Value image, mlir::Operation *writer);

struct PlannedStorage {
  int64_t id;
  mlir::Value root;
  uint32_t usage;
  llvm::SmallVector<ViewType> views;
  bool presented;
};
mlir::FailureOr<int64_t> storageId(mlir::Value image);
mlir::FailureOr<llvm::SmallVector<PlannedStorage>>
readResourcePlan(mlir::func::FuncOp entry);
mlir::LogicalResult verifyStoragePlan(mlir::func::FuncOp entry);
mlir::LogicalResult verifyBarrierPlan(mlir::func::FuncOp entry);
} // namespace imvk::ir

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
