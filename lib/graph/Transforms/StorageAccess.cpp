#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <vulkan/vulkan_core.h>

namespace imvk::ir {
static ImageOperandAccess rawImageOperandAccess(mlir::OpOperand &operand) {
  auto *operation = operand.getOwner();
  auto index = operand.getOperandNumber();
  if (mlir::isa<ReadbackImageOp>(operation))
    return {{VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
             VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
            {},
            {},
            ViewType::any,
            false};
  if (mlir::isa<CopyImageOp, BlitImageOp>(operation)) {
    if (index == 0)
      return {{VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
              {},
              {},
              ViewType::any,
              false};
    ImageAccess write{
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL};
    return {{0, 0, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
            write,
            0,
            ViewType::any,
            false};
  }
  if (isPresentedOperand(operand))
    return {{VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_ACCESS_MEMORY_READ_BIT, 0,
             VK_IMAGE_LAYOUT_PRESENT_SRC_KHR},
            {},
            {},
            ViewType::twoD,
            false};
  if (!mlir::isa<RenderPassOp, ComputePassOp, CommandCallOp>(operation))
    return {};
  auto declaration = mlir::SymbolTable::lookupNearestSymbolFrom<ExternOp>(
      operation, operation->getAttrOfType<mlir::FlatSymbolRefAttr>("callee"));
  if (!declaration)
    return {};
  auto contract = readContract(declaration);
  if (mlir::failed(contract) || index >= contract->bindings.size())
    return {};
  const auto &binding = contract->bindings[index];
  std::optional<unsigned> updated;
  for (auto [i, mapped] : llvm::enumerate(contract->resultBindings))
    if (mapped == static_cast<int32_t>(index))
      updated = static_cast<unsigned>(i);
  return {bindingUse(binding), bindingDefinition(binding), updated,
          bindingView(binding),
          std::holds_alternative<DescriptorContract>(binding)};
}
static uint32_t layoutUsage(uint32_t layout) {
  switch (layout) {
  case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
    return VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
  case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
  case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
  case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
    return VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
    return VK_IMAGE_USAGE_SAMPLED_BIT;
  case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
    return VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
    return VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  default:
    return 0;
  }
}
ImageOperandAccess imageOperandAccess(mlir::OpOperand &operand) {
  auto result = rawImageOperandAccess(operand);
  result.use.usage |=
      layoutUsage(result.use.layout) | layoutUsage(result.definition.layout);
  if (auto barrier = mlir::dyn_cast<BarrierOp>(operand.getOwner()))
    result.use.usage |=
        layoutUsage(barrier.getOldLayout(operand.getOperandNumber())) |
        layoutUsage(barrier.getNewLayout(operand.getOperandNumber()));
  return result;
}
ImageResultKind imageResultKind(mlir::OpResult image) {
  auto *operation = image.getOwner();
  if (mlir::isa<BarrierOp>(operation))
    return ImageResultKind::stateAlias;
  auto version = mlir::cast<ImageVersionOpInterface>(operation);
  return version.getUpdatedOperand(image.getResultNumber()) < 0
             ? ImageResultKind::freshStorage
             : ImageResultKind::pixelUpdate;
}
ImageUseKind imageUseKind(mlir::OpOperand &operand) {
  auto *operation = operand.getOwner();
  if (mlir::isa<BarrierOp>(operation))
    return ImageUseKind::stateAlias;
  if (mlir::isa<CloneImageOp, ImageExtentOp, ImageKindOp, ImageFormatOp,
                ImageLayersOp, ImageMipsOp>(operation))
    return ImageUseKind::metadata;
  auto access = imageOperandAccess(operand);
  constexpr uint32_t writes =
      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT |
      VK_ACCESS_MEMORY_WRITE_BIT;
  if (access.updatedResult && !(access.use.access & ~writes))
    return ImageUseKind::pixelWrite;
  return ImageUseKind::pixelRead;
}
bool readsImageContents(mlir::OpOperand &operand) {
  return imageUseKind(operand) == ImageUseKind::pixelRead;
}
ImageContentLiveness::ImageContentLiveness(mlir::func::FuncOp entry) {
  for (auto &operation : entry.getBody().front()) {
    for (auto &operand : operation.getOpOperands())
      if (mlir::isa<ImageType>(operand.get().getType()) &&
          readsImageContents(operand)) {
        auto content = contents.lookup(operand.get());
        lastReaders[content ? content : operand.get()] = &operation;
      }
    for (auto result : operation.getResults())
      if (mlir::isa<ImageType>(result.getType())) {
        if (mlir::isa<BarrierOp>(operation)) {
          auto input = operation.getOperand(result.getResultNumber());
          contents[result] = contents.lookup(input);
        } else
          contents[result] = result;
      }
  }
}
bool ImageContentLiveness::hasLaterUse(mlir::Value image,
                                       mlir::Operation *writer) const {
  auto content = contents.lookup(image);
  auto *last = lastReaders.lookup(content ? content : image);
  return last && last != writer &&
         (last->getBlock() != writer->getBlock() ||
          writer->isBeforeInBlock(last));
}
mlir::FailureOr<int64_t> storageId(mlir::Value image) {
  auto result = mlir::dyn_cast<mlir::OpResult>(image);
  if (!result || !mlir::isa<ImageType>(image.getType()))
    return mlir::failure();
  auto ids = result.getOwner()->getAttrOfType<mlir::DenseI64ArrayAttr>(
      "imvk.storage_ids");
  if (!ids || ids.size() != result.getOwner()->getNumResults() ||
      ids[result.getResultNumber()] < 0)
    return mlir::failure();
  return ids[result.getResultNumber()];
}
mlir::FailureOr<llvm::SmallVector<PlannedStorage>>
readResourcePlan(mlir::func::FuncOp entry) {
  auto plan = entry->getAttrOfType<mlir::ArrayAttr>("imvk.resource_plan");
  if (!plan)
    return entry.emitOpError("missing image resource plan"), mlir::failure();
  llvm::SmallVector<PlannedStorage> result;
  for (auto [i, attr] : llvm::enumerate(plan)) {
    auto item = mlir::dyn_cast<mlir::DictionaryAttr>(attr);
    auto id = item ? item.getAs<mlir::IntegerAttr>("id") : mlir::IntegerAttr{};
    auto usage =
        item ? item.getAs<mlir::IntegerAttr>("usage") : mlir::IntegerAttr{};
    auto views = item ? item.getAs<mlir::DenseI32ArrayAttr>("views")
                      : mlir::DenseI32ArrayAttr{};
    auto presented =
        item ? item.getAs<mlir::BoolAttr>("presented") : mlir::BoolAttr{};
    if (!id || !id.getType().isInteger(64) ||
        id.getInt() != static_cast<int64_t>(i) || !usage ||
        !usage.getType().isInteger(32) || !views || !presented)
      return entry.emitOpError("malformed image resource plan entry"),
             mlir::failure();
    result.push_back({id.getInt(),
                      {},
                      static_cast<uint32_t>(usage.getValue().getZExtValue()),
                      {},
                      presented.getValue()});
    for (auto view : views.asArrayRef()) {
      auto type = symbolizeViewType(static_cast<uint32_t>(view));
      if (!type || *type == ViewType::any ||
          llvm::is_contained(result.back().views, *type))
        return entry.emitOpError("invalid or duplicate planned view"),
               mlir::failure();
      result.back().views.push_back(*type);
    }
  }
  for (auto &operation : entry.getBody().front()) {
    auto roots =
        operation.getAttrOfType<mlir::DenseI64ArrayAttr>("imvk.storage_roots");
    if (!roots)
      continue;
    if (roots.size() != operation.getNumResults())
      return operation.emitOpError("storage root mapping count mismatch"),
             mlir::failure();
    for (auto [i, root] : llvm::enumerate(roots.asArrayRef()))
      if (root != -1) {
        if (root < 0 || static_cast<size_t>(root) >= result.size() ||
            result[root].root ||
            !mlir::isa<ImageType>(operation.getResult(i).getType()))
          return operation.emitOpError(
                     "storage roots must uniquely cover image allocations"),
                 mlir::failure();
        result[root].root = operation.getResult(i);
      }
  }
  for (const auto &storage : result)
    if (!storage.root)
      return entry.emitOpError(
                 "resource plan has an allocation without a root"),
             mlir::failure();
  return result;
}
mlir::LogicalResult verifyStoragePlan(mlir::func::FuncOp entry) {
  if (mlir::failed(verifyPlannedVersion(entry)))
    return mlir::failure();
  auto resources = readResourcePlan(entry);
  if (mlir::failed(resources))
    return mlir::failure();
  llvm::SmallVector<uint32_t> usage(resources->size());
  llvm::SmallVector<llvm::SmallVector<ViewType>> views(resources->size());
  llvm::SmallVector<bool> presented(resources->size());
  llvm::SmallVector<mlir::Value> knownImages;
  ImageContentLiveness liveness(entry);
  for (auto &operation : entry.getBody().front()) {
    for (auto &operand : operation.getOpOperands()) {
      if (!mlir::isa<ImageType>(operand.get().getType()) ||
          !imageOperandAccess(operand).updatedResult)
        continue;
      auto id = storageId(operand.get());
      if (mlir::failed(id))
        return operation.emitOpError("writer has no storage binding");
      for (auto image : knownImages) {
        auto alias = storageId(image);
        if (mlir::succeeded(alias) && *alias == *id &&
            liveness.hasLaterUse(image, &operation))
          return operation.emitOpError(
              "storage plan overwrites an image version that still escapes or "
              "has later readers");
      }
      for (auto &other : operation.getOpOperands())
        if (&operand != &other && mlir::isa<ImageType>(other.get().getType())) {
          auto alias = storageId(other.get());
          if (mlir::succeeded(alias) && *alias == *id)
            return operation.emitOpError(
                "conflicting writable aliases in planned storage");
        }
    }
    auto ids =
        operation.getAttrOfType<mlir::DenseI64ArrayAttr>("imvk.storage_ids");
    auto roots =
        operation.getAttrOfType<mlir::DenseI64ArrayAttr>("imvk.storage_roots");
    bool images = llvm::any_of(operation.getResultTypes(), [](mlir::Type type) {
      return mlir::isa<ImageType>(type);
    });
    if ((images || ids || roots) &&
        (!ids || !roots || ids.size() != operation.getNumResults() ||
         roots.size() != ids.size()))
      return operation.emitOpError("incomplete storage result mappings");
    for (auto result : operation.getResults()) {
      auto index = result.getResultNumber();
      if (!mlir::isa<ImageType>(result.getType())) {
        if (ids && (ids[index] != -1 || roots[index] != -1))
          return operation.emitOpError(
              "non-image results cannot bind image storage");
        continue;
      }
      knownImages.push_back(result);
      auto id = ids[index];
      if (id < 0 || static_cast<size_t>(id) >= resources->size())
        return operation.emitOpError("image storage ID is out of bounds");
      auto version = mlir::dyn_cast<ImageVersionOpInterface>(&operation);
      if (!version)
        return operation.emitOpError("image producer lacks version semantics");
      auto updated = version.getUpdatedOperand(index);
      if (updated < 0) {
        if (!mlir::isa<MakeImageOp, CloneImageOp>(operation) ||
            roots[index] != id || (*resources)[id].root != result)
          return operation.emitOpError(
              "fresh image results require unique allocation roots");
      } else {
        auto source = static_cast<size_t>(updated) < operation.getNumOperands()
                          ? storageId(operation.getOperand(updated))
                          : mlir::FailureOr<int64_t>(mlir::failure());
        if (mlir::failed(source) || *source != id || roots[index] != -1)
          return operation.emitOpError("updated image result does not alias "
                                       "its declared operand storage");
      }
      auto metadata = imageMetadata(result),
           root = imageMetadata((*resources)[id].root);
      for (auto [a, b] : {std::pair{metadata.extent, root.extent},
                          std::pair{metadata.kind, root.kind},
                          std::pair{metadata.format, root.format},
                          std::pair{metadata.layers, root.layers},
                          std::pair{metadata.mips, root.mips}})
        if (!a || !b ||
            (a != b &&
             (!constantValue(a) || constantValue(a) != constantValue(b))))
          return operation.emitOpError(
              "storage aliases have incompatible image metadata");
    }
    for (auto &operand : operation.getOpOperands())
      if (mlir::isa<ImageType>(operand.get().getType())) {
        auto id = storageId(operand.get());
        if (mlir::failed(id) || static_cast<size_t>(*id) >= resources->size())
          return operation.emitOpError(
              "image operand has no valid storage binding");
        auto access = imageOperandAccess(operand);
        usage[*id] |= access.use.usage | access.definition.usage;
        if (access.view != ViewType::any &&
            !llvm::is_contained(views[*id], access.view))
          views[*id].push_back(access.view);
        if (isPresentedOperand(operand))
          presented[*id] = true;
      }
  }
  for (const auto &resource : *resources) {
    auto id = resource.id;
    auto expectedUsage = usage[id] ? usage[id]
                         : resource.presented
                             ? uint32_t{VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT}
                             : uint32_t{VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    if (resource.usage != expectedUsage || resource.presented != presented[id])
      return entry.emitOpError("resource plan usage or presentation is stale");
    llvm::sort(views[id], [](ViewType a, ViewType b) {
      return static_cast<uint32_t>(a) < static_cast<uint32_t>(b);
    });
    if (resource.views != views[id])
      return entry.emitOpError("resource plan view requirements are stale");
  }
  return mlir::success();
}
} // namespace imvk::ir
