#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <mlir/Pass/PassRegistry.h>
#include <vulkan/vulkan_core.h>

namespace imvk::ir {
namespace {
struct AccessState {
  uint32_t layout = VK_IMAGE_LAYOUT_UNDEFINED;
  uint32_t stages = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  uint32_t access = 0;
  bool writes = false;
  // The destination scope admits the next access without a second dependency.
  // Until then, retain its stages to chain consecutive transitions. Transition
  // writes are automatically available and need no source access mask.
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
AccessState transitioned(uint32_t layout,
                         uint32_t stages = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) {
  return {layout, stages, 0, true, true};
}
using DestinationScopes = llvm::DenseMap<mlir::OpOperand *, ImageAccess>;
DestinationScopes collectDestinationScopes(mlir::func::FuncOp entry,
                                           size_t resourceCount) {
  struct PendingAccess {
    uint32_t stages = 0, access = 0;
    uint32_t nextStages = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
  };
  llvm::SmallVector<PendingAccess> pending(resourceCount);
  DestinationScopes scopes;
  // Physical storage, rather than SSA users, determines the scope. Include all
  // readers up to the next barrier, including repeated/aliased operands, and
  // both the incoming use and the definition of the next writer.
  for (auto &operation : llvm::reverse(entry.getBody().front())) {
    if (auto barrier = mlir::dyn_cast<BarrierOp>(operation)) {
      for (auto &operand : operation.getOpOperands()) {
        auto &state = pending[*storageId(operand.get())];
        ImageAccess scope{state.stages ? state.stages : state.nextStages,
                          state.access, 0,
                          barrier.getNewLayout(operand.getOperandNumber())};
        scopes[&operand] = scope;
        // With no intervening access, consecutive transitions share a stage
        // for their execution dependency chain, but require no visibility.
        state = {0, 0, scope.stages};
      }
      continue;
    }
    for (auto &operand : operation.getOpOperands()) {
      if (!mlir::isa<ImageType>(operand.get().getType()))
        continue;
      auto scope = incoming(imageOperandAccess(operand));
      auto &state = pending[*storageId(operand.get())];
      state.stages |= scope.stages;
      state.access |= scope.access;
    }
  }
  return scopes;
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
  struct ImageState {
    uint64_t epoch;
    mlir::Value content;
  };
  llvm::DenseMap<mlir::Value, ImageState> definitions;
  llvm::SmallVector<uint64_t> epochs(resources->size(), 0);
  llvm::SmallVector<mlir::Value> representatives(resources->size());
  auto rebind = [&](mlir::Operation &operation) -> mlir::LogicalResult {
    for (auto &operand : operation.getOpOperands()) {
      auto image = operand.get();
      if (!mlir::isa<ImageType>(image.getType()))
        continue;
      auto id = *storageId(image);
      auto definition = definitions.find(image);
      if (definition == definitions.end())
        return operation.emitOpError("image state is not defined before use");
      if (definition->second.epoch == epochs[id])
        continue;
      auto replacement = representatives[id];
      if (readsImageContents(operand) &&
          definition->second.content != definitions.lookup(replacement).content)
        return operation.emitOpError("storage/content planning error: no "
                                     "equivalent current image state");
      operand.set(replacement);
    }
    return mlir::success();
  };
  auto publishBarrier = [&](BarrierOp barrier) {
    for (auto [input, result] :
         llvm::zip(barrier.getImages(), barrier.getResults())) {
      auto id = *storageId(input);
      definitions[result] = {++epochs[id], definitions.lookup(input).content};
      representatives[id] = result;
    }
  };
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
        operation->getLoc(), mlir::TypeRange{operand.get().getType()},
        mlir::ValueRange{representatives[id]},
        rewriter.getDenseI32ArrayAttr({static_cast<int32_t>(state.layout)}),
        rewriter.getDenseI32ArrayAttr({static_cast<int32_t>(destination)}),
        mlir::ArrayAttr{}, mlir::ArrayAttr{});
    barrier->setAttr("imvk.storage_ids", rewriter.getDenseI64ArrayAttr({id}));
    barrier->setAttr("imvk.storage_roots", rewriter.getDenseI64ArrayAttr({-1}));
    publishBarrier(barrier);
    state = transitioned(destination);
    return rebind(*operation);
  };
  for (auto &operation : llvm::make_early_inc_range(entry.getBody().front())) {
    if (mlir::failed(rebind(operation)))
      return mlir::failure();
    if (auto barrier = mlir::dyn_cast<BarrierOp>(operation)) {
      llvm::DenseSet<int64_t> ids;
      for (unsigned i = 0; i < barrier.getNumOperands(); ++i) {
        auto id = *storageId(barrier.getImages()[i]);
        if (!ids.insert(id).second)
          return barrier.emitOpError(
              "batched images must have distinct storage");
        auto &state = states[id];
        if (state.layout != barrier.getOldLayout(i)) {
          if (mlir::failed(barrierBefore(operation.getOpOperand(i),
                                         barrier.getOldLayout(i))))
            return mlir::failure();
        }
        if (mlir::failed(checkLayouts(barrier, state.layout,
                                      barrier.getNewLayout(i),
                                      (*resources)[id].presented)))
          return mlir::failure();
        state = transitioned(barrier.getNewLayout(i));
      }
      publishBarrier(barrier);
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
    // Writers publish only after every input has been consumed. Read-only
    // results within an epoch may still fan out without artificial threading.
    for (auto result : operation.getResults())
      if (mlir::isa<ImageType>(result.getType())) {
        auto id = *storageId(result);
        definitions[result] = {epochs[id], result};
        representatives[id] = result;
      }
  }
  entry->removeAttr("imvk.execution_plan");
  entry->removeAttr("imvk.execution_version");
  // Barrier placement delimits the destination access groups. Resolve them in
  // reverse, then replay forwards to preserve precise source scopes as well.
  auto destinations = collectDestinationScopes(entry, resources->size());
  states.assign(resources->size(), AccessState{});
  for (auto &operation : entry.getBody().front()) {
    if (auto barrier = mlir::dyn_cast<BarrierOp>(operation)) {
      llvm::SmallVector<mlir::Attribute> sources, scopes;
      for (auto &operand : operation.getOpOperands()) {
        auto &state = states[*storageId(operand.get())];
        auto destination = destinations.lookup(&operand);
        sources.push_back(encode(rewriter, sourceScope(state)));
        scopes.push_back(encode(rewriter, destination));
        state = transitioned(destination.layout, destination.stages);
      }
      barrier.setSourceScopesAttr(rewriter.getArrayAttr(sources));
      barrier.setDestinationScopesAttr(rewriter.getArrayAttr(scopes));
    } else
      for (auto &operand : operation.getOpOperands())
        if (mlir::isa<ImageType>(operand.get().getType()))
          recordAccess(states[*storageId(operand.get())],
                       imageOperandAccess(operand));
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

using StorageSet = llvm::SmallDenseSet<int64_t, 8>;
StorageSet barrierStorage(BarrierOp barrier) {
  StorageSet ids;
  for (auto image : barrier.getImages())
    ids.insert(*storageId(image));
  return ids;
}
bool disjoint(const StorageSet &a, const StorageSet &b) {
  return llvm::none_of(a, [&](int64_t id) { return b.contains(id); });
}
bool canCross(mlir::Operation *operation, const StorageSet &moving) {
  // Regions, unknown effects and observable runtime/command effects are motion
  // boundaries. Pure metadata queries do not access the image's pixel storage.
  if (mlir::isa<ReadbackImageOp>(operation))
    return false;
  if (operation->getNumRegions() ||
      operation->hasTrait<mlir::OpTrait::IsTerminator>())
    return false;
  if (mlir::isMemoryEffectFree(operation))
    return true;
  if (auto barrier = mlir::dyn_cast<BarrierOp>(operation))
    return disjoint(barrierStorage(barrier), moving);
  // These allocations have an unscoped Allocate effect as well as a scoped
  // root effect. Clone only copies immutable metadata, not image contents.
  if (mlir::isa<MakeImageOp, CloneImageOp>(operation)) {
    for (auto result : operation->getResults()) {
      auto id = storageId(result);
      if (mlir::failed(id) || moving.contains(*id))
        return false;
    }
    return true;
  }
  auto interface = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(operation);
  if (!interface)
    return false;
  llvm::SmallVector<mlir::MemoryEffects::EffectInstance> effects;
  interface.getEffects(effects);
  for (const auto &effect : effects) {
    if (effect.getResource() != ImageStorageResource::get() ||
        !effect.getValue())
      return false;
    auto id = storageId(effect.getValue());
    if (mlir::failed(id) || moving.contains(*id))
      return false;
  }
  return true;
}

mlir::Operation *mergePoint(BarrierOp earlier, BarrierOp later) {
  auto left = barrierStorage(earlier), right = barrierStorage(later);
  if (!disjoint(left, right))
    return nullptr;
  // Find the earliest place the later barrier can reach without crossing an
  // operand definition or an effect on its storage. This can be between the
  // original barriers, e.g. after a new allocation but before an earlier use.
  auto *point = later.getOperation();
  auto *operation = later->getPrevNode();
  for (; operation != earlier; operation = operation->getPrevNode()) {
    if (!canCross(operation, right) ||
        llvm::any_of(later.getImages(), [&](mlir::Value image) {
          return image.getDefiningOp() == operation;
        }))
      break;
    point = operation;
  }
  if (operation == earlier)
    point = earlier;
  for (auto image : later.getImages()) {
    auto *definition = image.getDefiningOp();
    if (!definition || definition->getBlock() != point->getBlock() ||
        !definition->isBeforeInBlock(point))
      return nullptr;
  }
  // Hoisting invalidates incoming state handles in the crossed interval.
  // Only immutable metadata can be rebound across this motion; pixel effects
  // remain boundaries even if a future operation advertises itself as pure.
  for (auto *between = point; between != later;
       between = between->getNextNode()) {
    if (between == earlier)
      continue;
    for (auto &operand : between->getOpOperands())
      if (mlir::isa<ImageType>(operand.get().getType()) &&
          right.contains(*storageId(operand.get())) &&
          imageUseKind(operand) != ImageUseKind::metadata)
        return nullptr;
  }
  // Moving the earlier barrier must keep every replacement result dominating
  // its users, including metadata-only users which have no memory effects.
  for (auto result : earlier.getResults())
    for (auto *user : result.getUsers())
      if (user->getBlock() != point->getBlock() || user->isBeforeInBlock(point))
        return nullptr;
  if (point != earlier)
    for (auto *between = earlier->getNextNode(); between != point;
         between = between->getNextNode())
      if (!canCross(between, left))
        return nullptr;
  return point;
}

BarrierOp combineBarriers(BarrierOp earlier, BarrierOp later,
                          mlir::Operation *point, mlir::IRRewriter &rewriter) {
  llvm::SmallVector<mlir::Value> images(earlier.getImages());
  llvm::append_range(images, later.getImages());
  auto layouts = [&](bool source) {
    llvm::SmallVector<int32_t> values(source ? earlier.getOldLayouts()
                                             : earlier.getNewLayouts());
    llvm::append_range(values,
                       source ? later.getOldLayouts() : later.getNewLayouts());
    return rewriter.getDenseI32ArrayAttr(values);
  };
  auto scopes = [&](bool source) {
    llvm::SmallVector<mlir::Attribute> values(
        source ? earlier.getSourceScopesAttr().getValue()
               : earlier.getDestinationScopesAttr().getValue());
    llvm::append_range(values,
                       source ? later.getSourceScopesAttr().getValue()
                              : later.getDestinationScopesAttr().getValue());
    return rewriter.getArrayAttr(values);
  };
  rewriter.setInsertionPoint(point);
  auto merged = rewriter.create<BarrierOp>(
      rewriter.getFusedLoc({earlier.getLoc(), later.getLoc()}),
      mlir::TypeRange(images), images, layouts(true), layouts(false),
      scopes(true), scopes(false));
  llvm::SmallVector<int64_t> ids, roots(images.size(), -1);
  for (auto image : images)
    ids.push_back(*storageId(image));
  merged->setAttr("imvk.storage_ids", rewriter.getDenseI64ArrayAttr(ids));
  merged->setAttr("imvk.storage_roots", rewriter.getDenseI64ArrayAttr(roots));
  auto leftCount = earlier.getNumResults();
  auto *end = later->getNextNode();
  rewriter.replaceOp(earlier, merged.getResults().take_front(leftCount));
  rewriter.replaceOp(later, merged.getResults().drop_front(leftCount));
  // Repair only the hoisted resources in the interval whose epoch changed.
  // The next candidate therefore sees consistent SSA without a global repair.
  for (auto *operation = merged->getNextNode(); operation != end;
       operation = operation->getNextNode())
    for (auto &operand : operation->getOpOperands())
      if (mlir::isa<ImageType>(operand.get().getType())) {
        auto id = *storageId(operand.get());
        for (unsigned i = leftCount; i < ids.size(); ++i)
          if (ids[i] == id)
            operand.set(merged.getResult(i));
      }
  return merged;
}

struct CombineImageBarriers
    : mlir::PassWrapper<CombineImageBarriers,
                        mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CombineImageBarriers)
  llvm::StringRef getArgument() const override {
    return "imvk-combine-image-barriers";
  }
  llvm::StringRef getDescription() const override {
    return "Batch planned barriers where storage effects and SSA allow motion";
  }
  void runOnOperation() override {
    for (auto entry : getOperation().getOps<mlir::func::FuncOp>()) {
      if (!entry->hasAttr("imvk.entry"))
        continue;
      if (mlir::failed(verifyBarrierPlan(entry)))
        return signalPassFailure();
      mlir::IRRewriter rewriter(entry.getContext());
      bool changed = false;
      for (auto &operation :
           llvm::make_early_inc_range(entry.getBody().front())) {
        auto current = mlir::dyn_cast<BarrierOp>(operation);
        if (!current)
          continue;
        if (current.getImages().empty()) {
          rewriter.eraseOp(current);
          changed = true;
          continue;
        }
        auto *before = current->getPrevNode();
        while (before) {
          if (auto previous = mlir::dyn_cast<BarrierOp>(before)) {
            if (auto *point = mergePoint(previous, current)) {
              current = combineBarriers(previous, current, point, rewriter);
              changed = true;
              before = current->getPrevNode();
              continue;
            }
          } else if (!canCross(before, StorageSet{}))
            break;
          before = before->getPrevNode();
        }
      }
      if (changed) {
        entry->removeAttr("imvk.execution_plan");
        entry->removeAttr("imvk.execution_version");
      }
      if (mlir::failed(verifyBarrierPlan(entry)))
        return signalPassFailure();
    }
  }
};
} // namespace
mlir::LogicalResult verifyBarrierPlan(mlir::func::FuncOp entry) {
  if (mlir::failed(verifyStoragePlan(entry)) ||
      mlir::failed(verifyImageStates(entry)))
    return mlir::failure();
  auto resources = readResourcePlan(entry);
  if (mlir::failed(resources))
    return mlir::failure();
  llvm::SmallVector<AccessState> states(resources->size());
  auto destinations = collectDestinationScopes(entry, resources->size());
  for (auto &operation : entry.getBody().front()) {
    if (auto barrier = mlir::dyn_cast<BarrierOp>(operation)) {
      llvm::DenseSet<int64_t> ids;
      for (unsigned i = 0; i < barrier.getNumOperands(); ++i) {
        auto id = *storageId(barrier.getImages()[i]);
        if (!ids.insert(id).second)
          return barrier.emitOpError(
              "batched images must have distinct storage");
        auto &state = states[id];
        auto destination = destinations.lookup(&operation.getOpOperand(i));
        if (barrier.getOldLayout(i) != state.layout ||
            !equalScope(barrier.getSourceScope(i).value_or(ImageAccessAttr{}),
                        sourceScope(state)) ||
            !equalScope(
                barrier.getDestinationScope(i).value_or(ImageAccessAttr{}),
                destination))
          return barrier.emitOpError(
              "planned barrier scopes are missing or stale");
        if (mlir::failed(checkLayouts(barrier, state.layout,
                                      barrier.getNewLayout(i),
                                      (*resources)[id].presented)))
          return mlir::failure();
        state = transitioned(destination.layout, destination.stages);
      }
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
std::unique_ptr<mlir::Pass> createCombineImageBarriersPass() {
  return std::make_unique<CombineImageBarriers>();
}
void registerBarrierPasses() {
  mlir::registerPass(createPlanImageBarriersPass);
  mlir::registerPass(createCombineImageBarriersPass);
}
} // namespace imvk::ir
