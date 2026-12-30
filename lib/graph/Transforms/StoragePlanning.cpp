#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <llvm/ADT/DenseMap.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Pass/PassRegistry.h>
#include <vulkan/vulkan_core.h>

namespace imvk::ir {
namespace {
mlir::LogicalResult lowerConversions(mlir::func::FuncOp entry,
                                     mlir::IRRewriter &rewriter) {
  for (auto &operation : llvm::make_early_inc_range(entry.getBody().front())) {
    if (!mlir::isa<ResizeImageOp, ConvertFormatOp, ConvertResizeImageOp>(
            operation))
      continue;
    auto result = operation.getResult(0);
    auto metadata = imageMetadata(result);
    if (!metadata.extent || !metadata.kind || !metadata.format ||
        !metadata.layers || !metadata.mips)
      return operation.emitOpError(
          "conversion requires complete symbolic image metadata");
    rewriter.setInsertionPoint(&operation);
    auto destination = rewriter.create<MakeImageOp>(
        operation.getLoc(), result.getType(), metadata.extent, metadata.format,
        metadata.layers, metadata.mips, metadata.kind);
    auto blit =
        rewriter.create<BlitImageOp>(operation.getLoc(), result.getType(),
                                     operation.getOperand(0), destination);
    rewriter.replaceOp(&operation, blit.getResult());
  }
  return mlir::success();
}
struct StoragePlanner {
  struct Storage {
    mlir::Value root;
    bool defined = false;
    uint32_t usage = 0;
    llvm::SmallVector<ViewType> views;
    bool presented = false;
  };
  mlir::func::FuncOp entry;
  mlir::IRRewriter rewriter;
  llvm::DenseMap<mlir::Value, int64_t> ids;
  llvm::SmallVector<mlir::Value> knownImages;
  llvm::SmallVector<Storage> storages;
  ImageContentLiveness liveness;

  explicit StoragePlanner(mlir::func::FuncOp entry)
      : entry(entry), rewriter(entry.getContext()), liveness(entry) {}
  int64_t addRoot(mlir::Value image) {
    auto id = static_cast<int64_t>(storages.size());
    storages.push_back({image});
    bind(image, id);
    return id;
  }
  void bind(mlir::Value image, int64_t id) {
    ids[image] = id;
    knownImages.push_back(image);
  }
  bool needsPreservation(int64_t id, mlir::Operation *writer) {
    return llvm::any_of(knownImages, [&](mlir::Value image) {
      return ids.lookup(image) == id && liveness.hasLaterUse(image, writer);
    });
  }
  mlir::Value cloneForWrite(mlir::Value image, mlir::Operation *writer) {
    auto oldId = ids.lookup(image);
    bool defined = storages[oldId].defined;
    rewriter.setInsertionPoint(writer);
    auto clone =
        rewriter.create<CloneImageOp>(writer->getLoc(), image.getType(), image);
    auto id = addRoot(clone);
    if (!defined)
      return clone;
    auto copy = rewriter.create<CopyImageOp>(writer->getLoc(), image.getType(),
                                             image, clone);
    bind(copy, id);
    storages[id].defined = true;
    return copy;
  }
  mlir::LogicalResult assignStorage() {
    for (auto &operation :
         llvm::make_early_inc_range(entry.getBody().front())) {
      if (mlir::isa<AssumeCompatibleFormatOp, AssumeCompatibleExtentsOp>(
              operation))
        return operation.emitOpError(
            "resolve compatibility assumptions before storage planning");
      for (auto &operand : operation.getOpOperands()) {
        if (!mlir::isa<ImageType>(operand.get().getType()))
          continue;
        if (!ids.contains(operand.get()))
          return operation.emitOpError(
              "image storage is not defined before its use");
        auto access = imageOperandAccess(operand);
        if (!access.updatedResult)
          continue;
        auto id = ids.lookup(operand.get());
        for (auto &other : operation.getOpOperands())
          if (&other != &operand &&
              mlir::isa<ImageType>(other.get().getType()) &&
              ids.lookup(other.get()) == id)
            return operation.emitOpError("conflicting writable aliases of the "
                                         "same image storage are unsupported");
      }
      for (auto &operand : operation.getOpOperands()) {
        if (!mlir::isa<ImageType>(operand.get().getType()) ||
            !imageOperandAccess(operand).updatedResult)
          continue;
        auto id = ids.lookup(operand.get());
        if (needsPreservation(id, &operation)) {
          auto replacement = cloneForWrite(operand.get(), &operation);
          rewriter.modifyOpInPlace(&operation,
                                   [&] { operand.set(replacement); });
        }
      }
      for (auto image : operation.getResults()) {
        if (!mlir::isa<ImageType>(image.getType()))
          continue;
        auto version = mlir::dyn_cast<ImageVersionOpInterface>(&operation);
        if (!version)
          return operation.emitOpError(
              "image producer lacks version semantics");
        auto updated = version.getUpdatedOperand(image.getResultNumber());
        if (updated < 0) {
          if (!mlir::isa<MakeImageOp, CloneImageOp>(operation))
            return operation.emitOpError(
                "unsupported fresh image producer in storage planning");
          addRoot(image);
        } else {
          if (static_cast<size_t>(updated) >= operation.getNumOperands() ||
              !ids.contains(operation.getOperand(updated)))
            return operation.emitOpError("invalid updated image operand");
          auto id = ids.lookup(operation.getOperand(updated));
          bind(image, id);
          if (imageResultKind(image) == ImageResultKind::pixelUpdate)
            storages[id].defined = true;
        }
      }
    }
    return mlir::success();
  }
  void isolatePresentationDescriptors() {
    auto *returned = entry.getBody().front().getTerminator();
    for (auto &operand : returned->getOpOperands()) {
      if (!isPresentedOperand(operand))
        continue;
      auto image = operand.get();
      auto id = ids.lookup(image);
      bool descriptor = false;
      for (auto &operation : entry.getBody().front())
        for (auto &operand : operation.getOpOperands())
          if (mlir::isa<ImageType>(operand.get().getType()) &&
              ids.lookup(operand.get()) == id &&
              imageOperandAccess(operand).descriptor)
            descriptor = true;
      auto budget =
          entry->getAttrOfType<mlir::IntegerAttr>("imvk.batch_budget");
      bool split =
          budget && budget.getType().isInteger(64) && budget.getInt() > 0;
      for (auto &operation : entry.getBody().front())
        split |= mlir::isa<ReadbackImageOp>(operation);
      if (!descriptor && !split)
        continue;
      rewriter.setInsertionPoint(returned);
      auto clone = rewriter.create<CloneImageOp>(returned->getLoc(),
                                                 image.getType(), image);
      auto newId = addRoot(clone);
      auto copy = rewriter.create<CopyImageOp>(returned->getLoc(),
                                               image.getType(), image, clone);
      bind(copy, newId);
      storages[newId].defined = storages[id].defined;
      operand.set(copy);
    }
  }
  void annotate() {
    for (auto &operation : entry.getBody().front()) {
      bool images = false;
      llvm::SmallVector<int64_t> bindings, roots;
      for (auto value : operation.getResults()) {
        auto image = mlir::isa<ImageType>(value.getType());
        images |= image;
        auto id = image ? ids.lookup(value) : -1;
        bindings.push_back(id);
        roots.push_back(image && storages[id].root == value ? id : -1);
      }
      if (images) {
        operation.setAttr("imvk.storage_ids",
                          rewriter.getDenseI64ArrayAttr(bindings));
        operation.setAttr("imvk.storage_roots",
                          rewriter.getDenseI64ArrayAttr(roots));
      }
      for (auto &operand : operation.getOpOperands())
        if (mlir::isa<ImageType>(operand.get().getType())) {
          auto &storage = storages[ids.lookup(operand.get())];
          auto access = imageOperandAccess(operand);
          storage.usage |= access.use.usage | access.definition.usage;
          if (access.view != ViewType::any &&
              !llvm::is_contained(storage.views, access.view))
            storage.views.push_back(access.view);
          if (isPresentedOperand(operand))
            storage.presented = true;
        }
    }
    llvm::SmallVector<mlir::Attribute> plan;
    for (auto [i, storage] : llvm::enumerate(storages)) {
      llvm::sort(storage.views, [](ViewType a, ViewType b) {
        return static_cast<uint32_t>(a) < static_cast<uint32_t>(b);
      });
      llvm::SmallVector<int32_t> views;
      for (auto view : storage.views)
        views.push_back(static_cast<int32_t>(view));
      // Even an unused/export-only allocation has a valid image usage. Exports
      // can be copied by the supported external readback command path.
      if (!storage.usage)
        storage.usage = storage.presented ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                                          : VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      plan.push_back(rewriter.getDictionaryAttr(
          {rewriter.getNamedAttr("id", rewriter.getI64IntegerAttr(i)),
           rewriter.getNamedAttr("usage",
                                 rewriter.getI32IntegerAttr(storage.usage)),
           rewriter.getNamedAttr("views", rewriter.getDenseI32ArrayAttr(views)),
           rewriter.getNamedAttr("presented",
                                 rewriter.getBoolAttr(storage.presented))}));
    }
    entry->setAttr("imvk.resource_plan", rewriter.getArrayAttr(plan));
    entry->setAttr("imvk.plan_stage", rewriter.getStringAttr("storage"));
  }
  mlir::LogicalResult run() {
    if (mlir::failed(assignStorage()))
      return mlir::failure();
    isolatePresentationDescriptors();
    annotate();
    return verifyStoragePlan(entry);
  }
};
struct PlanImageStorage
    : mlir::PassWrapper<PlanImageStorage, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanImageStorage)
  llvm::StringRef getArgument() const override {
    return "imvk-plan-image-storage";
  }
  llvm::StringRef getDescription() const override {
    return "Preserve logical image versions and assign explicit physical image "
           "storage";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<ImvkDialect, mlir::arith::ArithDialect,
                    mlir::func::FuncDialect>();
  }
  void runOnOperation() override {
    for (auto entry : getOperation().getOps<mlir::func::FuncOp>())
      if (entry->hasAttr("imvk.entry")) {
        if (entry->hasAttr("imvk.resource_plan")) {
          if (mlir::failed(verifyStoragePlan(entry)))
            return signalPassFailure();
          continue;
        }
        if (entry->hasAttr("imvk.plan_stage") ||
            entry->hasAttr("imvk.planned_version")) {
          entry.emitOpError(
              "partial planned input is missing its resource plan");
          return signalPassFailure();
        }
        for (auto &operation : entry.getBody().front())
          if (operation.hasAttr("imvk.storage_ids") ||
              operation.hasAttr("imvk.storage_roots")) {
            operation.emitOpError("partial or stale storage annotations "
                                  "require an intact logical source");
            return signalPassFailure();
          }
        mlir::IRRewriter rewriter(entry.getContext());
        if (mlir::failed(lowerConversions(entry, rewriter)) ||
            mlir::failed(StoragePlanner(entry).run()))
          return signalPassFailure();
      }
  }
};
} // namespace
std::unique_ptr<mlir::Pass> createPlanImageStoragePass() {
  return std::make_unique<PlanImageStorage>();
}
void registerStoragePasses() { mlir::registerPass(createPlanImageStoragePass); }
} // namespace imvk::ir
