#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"
#include <cstdint>
#include <llvm/ADT/SmallVector.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>

namespace imvk::ir {
enum class ExecutionKind { host, gpu, readback };
struct ExecutionStep {
  ExecutionKind kind = ExecutionKind::host;
  int64_t batch = -1;
  bool submitAfter = false;
  bool final = false;
  llvm::SmallVector<int64_t> waits;
};
mlir::FailureOr<llvm::SmallVector<ExecutionStep>>
readExecutionPlan(mlir::func::FuncOp entry);
mlir::LogicalResult verifyExecutionPlan(mlir::func::FuncOp entry);
} // namespace imvk::ir
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
