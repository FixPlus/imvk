#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <llvm/ADT/DenseSet.h>

namespace imvk::ir {
mlir::LogicalResult verifyPlannedVersion(mlir::func::FuncOp entry) {
  if (auto attr = entry->getAttr("imvk.planned_version")) {
    auto version = mlir::dyn_cast<mlir::IntegerAttr>(attr);
    if (!version || !version.getType().isInteger(32) || version.getInt() != 2)
      return entry.emitOpError(
          "unsupported planned image schema version; "
          "recompile logical IR with the current compiler");
  } else if (auto stage =
                 entry->getAttrOfType<mlir::StringAttr>("imvk.plan_stage");
             stage && stage.getValue() == "materializable")
    return entry.emitOpError("frozen plan is missing imvk.planned_version; "
                             "recompile logical IR with the current compiler");
  return mlir::success();
}

mlir::LogicalResult verifyImageStates(mlir::func::FuncOp entry) {
  struct State {
    uint64_t epoch = 0;
    mlir::Operation *barrier = nullptr;
  };
  llvm::DenseMap<int64_t, State> states;
  llvm::DenseMap<mlir::Value, uint64_t> definitions;
  for (auto &operation : entry.getBody().front()) {
    // All inputs, including barrier inputs, belong to the incoming epochs.
    for (auto &operand : operation.getOpOperands()) {
      auto image = operand.get();
      if (!mlir::isa<ImageType>(image.getType()))
        continue;
      auto id = storageId(image);
      if (mlir::failed(id))
        return operation.emitOpError("image operand has no storage binding");
      auto definition = definitions.find(image);
      if (definition == definitions.end())
        return operation.emitOpError("image state is not defined before use");
      const auto &state = states[*id];
      if (definition->second != state.epoch) {
        auto diagnostic = operation.emitOpError("stale image state at operand ")
                          << operand.getOperandNumber() << " for storage "
                          << *id << ": definition epoch " << definition->second
                          << ", current epoch " << state.epoch;
        diagnostic.attachNote(image.getLoc())
            << "image state defined by " << image.getDefiningOp()->getName();
        if (state.barrier)
          diagnostic.attachNote(state.barrier->getLoc())
              << "intervening barrier starts the current image state epoch";
        return mlir::failure();
      }
    }
    if (auto barrier = mlir::dyn_cast<BarrierOp>(operation)) {
      llvm::SmallDenseSet<int64_t, 8> affected;
      for (auto image : barrier.getImages()) {
        auto id = *storageId(image);
        if (!affected.insert(id).second)
          return barrier.emitOpError(
              "batched images must have distinct storage");
        auto &state = states[id];
        ++state.epoch;
        state.barrier = &operation;
      }
    }
    for (auto image : operation.getResults()) {
      if (!mlir::isa<ImageType>(image.getType()))
        continue;
      auto id = storageId(image);
      if (mlir::failed(id))
        return operation.emitOpError("image result has no storage binding");
      definitions[image] = states[*id].epoch;
    }
  }
  return mlir::success();
}
} // namespace imvk::ir
