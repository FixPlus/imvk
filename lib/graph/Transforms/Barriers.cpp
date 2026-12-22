#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Pass/PassRegistry.h>
#include <vulkan/vulkan_core.h>

namespace imvk::ir {
namespace {
constexpr uint32_t allStages =
    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT;
constexpr uint32_t allAccess =
    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
struct AccessState {
  uint32_t layout = VK_IMAGE_LAYOUT_UNDEFINED;
  uint32_t stages = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  uint32_t access = 0;
  bool writes = false;
  // A resolved broad destination scope admits the next operation without a
  // second dependency. Once actual access occurs, track its precise source.
  bool prepared = false;
};
ImageAccess incoming(ImageOperandAccess access) {
  return {access.use.stages | access.definition.stages,
          access.use.access | access.definition.access,
          access.use.usage | access.definition.usage,
          access.use.layout ? access.use.layout : access.definition.layout};
}
bool needsBarrier(AccessState state, ImageOperandAccess access) {
  auto scope = incoming(access);
  if (!scope.layout && !scope.access && !access.updatedResult)
    return false;
  if (state.layout != scope.layout)
    return true;
  return !state.prepared && state.access &&
         (state.writes || access.updatedResult.has_value());
}
void recordAccess(AccessState &state, ImageOperandAccess access) {
  auto scope = incoming(access);
  if (!scope.layout && !scope.access && !access.updatedResult)
    return;
  if (state.prepared)
    state = {state.layout, 0, 0, false, false};
  if (access.updatedResult)
    state = {access.definition.layout, access.definition.stages,
             access.definition.access, true, false};
  else {
    state.layout = scope.layout;
    state.stages |= scope.stages;
    state.access |= scope.access;
  }
}
ImageAccess sourceScope(AccessState state) {
  return {state.stages ? state.stages
                       : uint32_t{VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT},
          state.access, 0, state.layout};
}
ImageAccess destinationScope(uint32_t layout) {
  return {allStages, allAccess, 0, layout};
}
AccessState transitioned(uint32_t layout) {
  return {layout, allStages, allAccess, true, true};
}
ImageAccessAttr encode(mlir::Builder &builder, ImageAccess access) {
  return ImageAccessAttr::get(builder.getContext(), access.stages,
                              access.access, access.usage, access.layout);
}
bool equalScope(ImageAccessAttr attr, ImageAccess scope) {
  return attr && attr.getStages() == scope.stages &&
         attr.getAccess() == scope.access && attr.getUsage() == scope.usage &&
         attr.getLayout() == scope.layout;
}
bool validTransitionLayout(uint32_t layout, bool source, bool presented) {
  switch (layout) {
  case VK_IMAGE_LAYOUT_UNDEFINED:
    return source;
  case VK_IMAGE_LAYOUT_GENERAL:
  case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
  case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
  case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
  case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
  case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
  case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
  case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
  case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
  case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
  case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
    return true;
  case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
    return presented;
  default:
    return false;
  }
}
mlir::LogicalResult checkLayouts(mlir::Operation *operation, uint32_t source,
                                 uint32_t destination, bool presented) {
  if (!validTransitionLayout(source, true, presented) ||
      !validTransitionLayout(destination, false, presented))
    return operation->emitOpError(
        "unsupported image layout transition for planned storage");
  return mlir::success();
}
mlir::LogicalResult checkCallLayouts(mlir::Operation *operation) {
  llvm::DenseMap<int64_t, uint32_t> layouts;
  for (auto &operand : operation->getOpOperands())
    if (mlir::isa<ImageType>(operand.get().getType())) {
      auto scope = incoming(imageOperandAccess(operand));
      if (!scope.layout)
        continue;
      auto id = storageId(operand.get());
      if (mlir::failed(id))
        return operation->emitOpError("image operand has no storage binding");
      auto [found, inserted] = layouts.try_emplace(*id, scope.layout);
      if (!inserted && found->second != scope.layout)
        return operation->emitOpError(
            "aliased image operands require conflicting simultaneous layouts");
    }
  return mlir::success();
}
mlir::LogicalResult planBarriers(mlir::func::FuncOp entry) {
  if (mlir::failed(verifyStoragePlan(entry)))
    return mlir::failure();
  auto resources = readResourcePlan(entry);
  if (mlir::failed(resources))
    return mlir::failure();
  llvm::SmallVector<AccessState> states(resources->size());
  mlir::IRRewriter rewriter(entry.getContext());
  auto barrierBefore = [&](mlir::OpOperand &operand,
                           uint32_t destination) -> mlir::LogicalResult {
    auto id = *storageId(operand.get());
    auto &state = states[id];
    auto *operation = operand.getOwner();
    if (mlir::failed(checkLayouts(operation, state.layout, destination,
                                  (*resources)[id].presented)))
      return mlir::failure();
    rewriter.setInsertionPoint(operation);
    auto barrier = rewriter.create<BarrierOp>(
        operation->getLoc(), operand.get().getType(), operand.get(),
        rewriter.getI32IntegerAttr(state.layout),
        rewriter.getI32IntegerAttr(destination),
        encode(rewriter, sourceScope(state)),
        encode(rewriter, destinationScope(destination)));
    barrier->setAttr("imvk.storage_ids", rewriter.getDenseI64ArrayAttr({id}));
    barrier->setAttr("imvk.storage_roots", rewriter.getDenseI64ArrayAttr({-1}));
    rewriter.modifyOpInPlace(operation, [&] { operand.set(barrier); });
    state = transitioned(destination);
    return mlir::success();
  };
  for (auto &operation : llvm::make_early_inc_range(entry.getBody().front())) {
    if (auto barrier = mlir::dyn_cast<BarrierOp>(operation)) {
      auto id = *storageId(barrier.getImage());
      auto &state = states[id];
      if (state.layout != barrier.getOldLayout()) {
        if (mlir::failed(barrierBefore(operation.getOpOperand(0),
                                       barrier.getOldLayout())))
          return mlir::failure();
      }
      if (mlir::failed(checkLayouts(barrier, state.layout,
                                    barrier.getNewLayout(),
                                    (*resources)[id].presented)))
        return mlir::failure();
      barrier.setSourceScopeAttr(encode(rewriter, sourceScope(state)));
      barrier.setDestinationScopeAttr(
          encode(rewriter, destinationScope(barrier.getNewLayout())));
      state = transitioned(barrier.getNewLayout());
      continue;
    }
    if (mlir::failed(checkCallLayouts(&operation)))
      return mlir::failure();
    for (auto &operand : operation.getOpOperands()) {
      if (!mlir::isa<ImageType>(operand.get().getType()))
        continue;
      auto id = *storageId(operand.get());
      auto access = imageOperandAccess(operand);
      if (needsBarrier(states[id], access) &&
          mlir::failed(barrierBefore(operand, incoming(access).layout)))
        return mlir::failure();
      recordAccess(states[id], access);
    }
  }
  entry->setAttr("imvk.plan_stage", rewriter.getStringAttr("barriers"));
  return verifyBarrierPlan(entry);
}
struct PlanImageBarriers
    : mlir::PassWrapper<PlanImageBarriers,
                        mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanImageBarriers)
  llvm::StringRef getArgument() const override {
    return "imvk-plan-image-barriers";
  }
  llvm::StringRef getDescription() const override {
    return "Resolve whole-image hazards and explicit transitions over planned "
           "storage aliases";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<ImvkDialect, mlir::arith::ArithDialect,
                    mlir::func::FuncDialect>();
  }
  void runOnOperation() override {
    for (auto entry : getOperation().getOps<mlir::func::FuncOp>())
      if (entry->hasAttr("imvk.entry")) {
        auto stage = entry->getAttrOfType<mlir::StringAttr>("imvk.plan_stage");
        if (stage && (stage.getValue() == "barriers" ||
                      stage.getValue() == "materializable")) {
          if (mlir::failed(verifyBarrierPlan(entry)))
            return signalPassFailure();
        } else if (mlir::failed(planBarriers(entry)))
          return signalPassFailure();
      }
  }
};
} // namespace
mlir::LogicalResult verifyBarrierPlan(mlir::func::FuncOp entry) {
  if (mlir::failed(verifyStoragePlan(entry)))
    return mlir::failure();
  auto resources = readResourcePlan(entry);
  if (mlir::failed(resources))
    return mlir::failure();
  llvm::SmallVector<AccessState> states(resources->size());
  for (auto &operation : entry.getBody().front()) {
    if (auto barrier = mlir::dyn_cast<BarrierOp>(operation)) {
      auto id = *storageId(barrier.getImage());
      auto &state = states[id];
      if (barrier.getOldLayout() != state.layout ||
          !equalScope(barrier.getSourceScopeAttr(), sourceScope(state)) ||
          !equalScope(barrier.getDestinationScopeAttr(),
                      destinationScope(barrier.getNewLayout())))
        return barrier.emitOpError(
            "planned barrier scopes are missing or stale");
      if (mlir::failed(checkLayouts(barrier, state.layout,
                                    barrier.getNewLayout(),
                                    (*resources)[id].presented)))
        return mlir::failure();
      state = transitioned(barrier.getNewLayout());
      continue;
    }
    if (mlir::failed(checkCallLayouts(&operation)))
      return mlir::failure();
    for (auto &operand : operation.getOpOperands()) {
      if (!mlir::isa<ImageType>(operand.get().getType()))
        continue;
      auto id = *storageId(operand.get());
      auto access = imageOperandAccess(operand);
      if (needsBarrier(states[id], access))
        return operation.emitOpError(
            "planned image access is missing a required barrier");
      recordAccess(states[id], access);
    }
  }
  return mlir::success();
}
std::unique_ptr<mlir::Pass> createPlanImageBarriersPass() {
  return std::make_unique<PlanImageBarriers>();
}
void registerBarrierPasses() {
  mlir::registerPass(createPlanImageBarriersPass);
}
} // namespace imvk::ir
