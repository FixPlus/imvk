#include "imvk/graph/Transforms/Execution.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <llvm/ADT/DenseMap.h>
#include <mlir/IR/Builders.h>
#include <vulkan/vulkan_format_traits.hpp>

namespace imvk::ir {
namespace {
mlir::FailureOr<llvm::SmallVector<ExecutionStep>>
analyze(mlir::func::FuncOp entry) {
  if (mlir::failed(verifyBarrierPlan(entry)))
    return mlir::failure();
  auto resources = readResourcePlan(entry);
  if (mlir::failed(resources))
    return mlir::failure();
  auto budgetAttr =
      entry->getAttrOfType<mlir::IntegerAttr>("imvk.batch_budget");
  if ((entry->hasAttr("imvk.batch_budget") && !budgetAttr) ||
      (budgetAttr &&
       (!budgetAttr.getType().isInteger(64) || budgetAttr.getInt() < 0)))
    return entry.emitOpError("invalid execution batch budget"), mlir::failure();
  uint64_t budget = budgetAttr ? budgetAttr.getInt() : 0;
  llvm::SmallVector<ExecutionStep> result;
  llvm::DenseMap<mlir::Value, int64_t> producers;
  llvm::SmallVector<bool> defined(resources->size(), false);
  int64_t batch = 0;
  size_t work = 0, lastGpu = 0;
  bool pending = false, final = false;
  auto cut = [&] {
    if (pending) {
      result[lastGpu].submitAfter = true;
      ++batch;
      work = 0;
      pending = false;
    }
  };
  for (auto &operation : entry.getBody().front()) {
    ExecutionStep step;
    bool readback = mlir::isa<ReadbackImageOp>(operation);
    bool gpu =
        (mlir::isa<BarrierOp>(operation) && operation.getNumOperands()) ||
        readback ||
        mlir::isa<CopyImageOp, BlitImageOp, RenderPassOp, ComputePassOp,
                  CommandCallOp>(operation);
    if (auto host = mlir::dyn_cast<HostCallOp>(operation)) {
      for (auto input : host.getInputs())
        if (mlir::isa<ReadbackType>(input.getType())) {
          auto found = producers.find(input);
          if (found == producers.end())
            return host.emitOpError("readback input has no preceding producer"),
                   mlir::failure();
          if (!llvm::is_contained(step.waits, found->second))
            step.waits.push_back(found->second);
        }
      if (!step.waits.empty()) {
        if (final)
          return host.emitOpError(
                     "host readback cannot follow swapchain recording"),
                 mlir::failure();
        cut();
      }
    }
    bool copyDefined = true;
    if (mlir::isa<CopyImageOp, BlitImageOp>(operation))
      copyDefined = defined[*storageId(operation.getOperand(0))];
    if (gpu) {
      for (auto &operand : operation.getOpOperands())
        if (mlir::isa<ImageType>(operand.get().getType())) {
          auto id = storageId(operand.get());
          if (mlir::failed(id))
            return operation.emitOpError("missing execution storage"),
                   mlir::failure();
          final |= (*resources)[*id].presented;
          if (readback && (!defined[*id] || (*resources)[*id].presented))
            return operation.emitOpError(
                       "readback requires defined offscreen image contents"),
                   mlir::failure();
          auto access = imageOperandAccess(operand);
          if (access.updatedResult && !mlir::isa<BarrierOp>(operation)) {
            defined[*id] = copyDefined;
            if (auto render = mlir::dyn_cast<RenderPassOp>(operation)) {
              auto declaration =
                  mlir::SymbolTable::lookupNearestSymbolFrom<ExternOp>(
                      render, render.getCalleeAttr());
              auto binding =
                  declaration.getBindings()[operand.getOperandNumber()];
              if (auto attachment = mlir::dyn_cast<AttachmentAttr>(binding);
                  attachment && attachment.getStore() == StoreOp::dontCare)
                defined[*id] = false;
            }
          }
        }
      step.kind = readback ? ExecutionKind::readback : ExecutionKind::gpu;
      step.batch = batch;
      step.final = final;
      pending = true;
      lastGpu = result.size();
      if (!mlir::isa<BarrierOp>(operation))
        ++work;
    }
    result.push_back(step);
    if (readback) {
      for (auto &use : operation.getResult(0).getUses())
        if (!mlir::isa<HostCallOp>(use.getOwner()))
          return operation.emitOpError(
                     "readback values are host-call inputs only"),
                 mlir::failure();
      auto format =
          constantFormat(imageMetadata(operation.getOperand(0)).format);
      if (format) {
        auto f = static_cast<vk::Format>(*format);
        bool color = isSupportedFormat(*format);
        for (uint8_t i = 0; i < vk::componentCount(f); ++i)
          color &= std::string_view(vk::componentName(f, i)) != "D";
        if (!color)
          return operation.emitOpError("readback requires an uncompressed "
                                       "single-plane color format"),
                 mlir::failure();
      }
      if (final)
        return operation.emitOpError(
                   "readback cannot follow swapchain recording"),
               mlir::failure();
      producers[operation.getResult(0)] = batch;
      cut();
    } else if (gpu && !final && budget && work >= budget)
      cut();
  }
  return result;
}
mlir::ArrayAttr encode(mlir::MLIRContext *context,
                       llvm::ArrayRef<ExecutionStep> steps) {
  mlir::Builder b(context);
  llvm::SmallVector<mlir::Attribute> items;
  for (const auto &step : steps)
    items.push_back(b.getDictionaryAttr(
        {b.getNamedAttr("kind",
                        b.getI32IntegerAttr(static_cast<int>(step.kind))),
         b.getNamedAttr("batch", b.getI64IntegerAttr(step.batch)),
         b.getNamedAttr("submit_after", b.getBoolAttr(step.submitAfter)),
         b.getNamedAttr("final", b.getBoolAttr(step.final)),
         b.getNamedAttr("waits", b.getDenseI64ArrayAttr(step.waits))}));
  return b.getArrayAttr(items);
}
mlir::LogicalResult verifyEncodedPlan(mlir::func::FuncOp entry,
                                      llvm::ArrayRef<ExecutionStep> steps) {
  auto version =
      entry->getAttrOfType<mlir::IntegerAttr>("imvk.execution_version");
  auto plan = entry->getAttr("imvk.execution_plan");
  if (!entry->hasAttr("imvk.execution_version") && !plan)
    return mlir::success();
  if (!version || !version.getType().isInteger(32) || version.getInt() != 1 ||
      !plan)
    return entry.emitOpError("unsupported execution plan schema");
  if (encode(entry.getContext(), steps) != plan)
    return entry.emitOpError("execution plan is stale or malformed");
  return mlir::success();
}
struct PlanExecution
    : mlir::PassWrapper<PlanExecution, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanExecution)
  llvm::StringRef getArgument() const override { return "imvk-plan-execution"; }
  void runOnOperation() override {
    for (auto entry : getOperation().getOps<mlir::func::FuncOp>()) {
      if (!entry->hasAttr("imvk.entry"))
        continue;
      auto steps = analyze(entry);
      if (mlir::failed(steps) || mlir::failed(verifyEncodedPlan(entry, *steps)))
        return signalPassFailure();
      mlir::Builder b(&getContext());
      entry->setAttr("imvk.execution_version", b.getI32IntegerAttr(1));
      entry->setAttr("imvk.execution_plan", encode(&getContext(), *steps));
    }
  }
};
} // namespace
mlir::LogicalResult verifyExecutionPlan(mlir::func::FuncOp entry) {
  auto plan = entry->getAttr("imvk.execution_plan");
  if (!entry->hasAttr("imvk.execution_version") && !plan)
    return mlir::success();
  auto expected = analyze(entry);
  if (mlir::failed(expected))
    return mlir::failure();
  return verifyEncodedPlan(entry, *expected);
}
mlir::FailureOr<llvm::SmallVector<ExecutionStep>>
readExecutionPlan(mlir::func::FuncOp entry) {
  auto steps = analyze(entry);
  if (mlir::failed(steps) || mlir::failed(verifyEncodedPlan(entry, *steps)))
    return mlir::failure();
  return steps;
}
std::unique_ptr<mlir::Pass> createPlanExecutionPass() {
  return std::make_unique<PlanExecution>();
}
} // namespace imvk::ir
