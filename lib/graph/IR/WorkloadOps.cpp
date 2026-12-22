#include "imvk/graph/IR/Contracts.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/SymbolTable.h>

namespace imvk::ir {
namespace {
mlir::LogicalResult verifyAttributeCounts(mlir::Operation *op,
                                          mlir::ArrayAttr arguments,
                                          mlir::ArrayAttr results,
                                          size_t numArguments,
                                          size_t numResults) {
  if ((arguments && arguments.size() != numArguments) ||
      (results && results.size() != numResults))
    return op->emitOpError(
        "argument/result attribute dictionaries must match signature counts");
  return mlir::success();
}
mlir::LogicalResult verifyCall(mlir::Operation *op,
                               mlir::FlatSymbolRefAttr name,
                               WorkloadKind expected,
                               mlir::SymbolTableCollection &symbols) {
  auto *target = symbols.lookupNearestSymbolFrom(op, name);
  if (!target)
    return op->emitOpError("unresolved workload symbol ") << name;
  auto declaration = mlir::dyn_cast<ExternOp>(target);
  if (!declaration) {
    auto diagnostic =
        op->emitOpError("callee must name an imvk.extern declaration");
    diagnostic.attachNote(target->getLoc()) << "symbol declared here";
    return mlir::failure();
  }
  auto contract = readContract(declaration);
  if (mlir::failed(contract))
    return mlir::failure();
  auto type = declaration.getFunctionType();
  if (contract->kind != expected ||
      !llvm::equal(op->getOperandTypes(), type.getInputs()) ||
      !llvm::equal(op->getResultTypes(), type.getResults())) {
    auto diagnostic = op->emitOpError(
        "workload kind or argument/result types disagree with declaration ");
    diagnostic << name;
    diagnostic.attachNote(declaration.getLoc())
        << "workload declared here with type " << type;
    return mlir::failure();
  }
  if (mlir::failed(verifyAttributeCounts(
          op, op->getAttrOfType<mlir::ArrayAttr>("arg_attrs"),
          op->getAttrOfType<mlir::ArrayAttr>("res_attrs"), op->getNumOperands(),
          op->getNumResults())))
    return mlir::failure();
  for (size_t i = 0; i != contract->bindings.size(); ++i)
    for (size_t j = i + 1; j != contract->bindings.size(); ++j)
      if (op->getOperand(i) == op->getOperand(j) &&
          (bindingWrites(contract->bindings[i]) ||
           bindingWrites(contract->bindings[j])))
        return op->emitOpError("conflicting writable aliases of the same "
                               "logical image are unsupported");
  return mlir::success();
}
int64_t updatedOperand(mlir::Operation *call, unsigned result) {
  auto name = call->getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
  auto declaration =
      mlir::SymbolTable::lookupNearestSymbolFrom<ExternOp>(call, name);
  if (!declaration || result >= declaration.getResultBindings().size())
    return -1;
  return declaration.getResultBindings()[result];
}
ImageMetadata callMetadata(mlir::Operation *call, unsigned result) {
  auto operand = updatedOperand(call, result);
  if (operand < 0 || static_cast<size_t>(operand) >= call->getNumOperands())
    return {};
  return imageMetadata(call->getOperand(operand));
}
} // namespace

mlir::LogicalResult ExternOp::verify() {
  if (!mlir::isa<mlir::ModuleOp>((*this)->getParentOp()))
    return emitOpError("workload declarations must be at module scope");
  if (mlir::failed(readContract(*this)))
    return mlir::failure();
  return verifyAttributeCounts(*this, getArgAttrsAttr(), getResAttrsAttr(),
                               getFunctionType().getNumInputs(),
                               getFunctionType().getNumResults());
}

#define IMVK_VERIFY_CALL(OP, KIND)                                             \
  mlir::LogicalResult OP::verifySymbolUses(                                    \
      mlir::SymbolTableCollection &symbols) {                                  \
    return verifyCall(*this, getCalleeAttr(), WorkloadKind::KIND, symbols);    \
  }
IMVK_VERIFY_CALL(HostCallOp, host)
IMVK_VERIFY_CALL(RenderPassOp, render)
IMVK_VERIFY_CALL(ComputePassOp, compute)
IMVK_VERIFY_CALL(CommandCallOp, command)
#undef IMVK_VERIFY_CALL
#define IMVK_CALL_METADATA(OP)                                                 \
  int64_t OP::getUpdatedOperand(unsigned result) {                             \
    return updatedOperand(*this, result);                                      \
  }                                                                            \
  ImageMetadata OP::getImageMetadata(unsigned result) {                        \
    return callMetadata(*this, result);                                        \
  }
IMVK_CALL_METADATA(RenderPassOp)
IMVK_CALL_METADATA(ComputePassOp)
IMVK_CALL_METADATA(CommandCallOp)
#undef IMVK_CALL_METADATA
} // namespace imvk::ir
