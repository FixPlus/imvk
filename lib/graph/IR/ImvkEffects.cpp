#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Storage.hpp"

namespace imvk::ir {
namespace {
using Effects = llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance>;
mlir::OpResult storageRoot(mlir::Value image) {
  auto id = storageId(image);
  if (mlir::failed(id))
    return {};
  auto entry = image.getDefiningOp()->getParentOfType<mlir::func::FuncOp>();
  if (!entry || entry.isExternal() || !llvm::hasSingleElement(entry.getBody()))
    return {};
  for (auto &operation : entry.getBody().front()) {
    auto roots =
        operation.getAttrOfType<mlir::DenseI64ArrayAttr>("imvk.storage_roots");
    if (!roots || roots.size() != operation.getNumResults())
      continue;
    for (auto [i, root] : llvm::enumerate(roots.asArrayRef()))
      if (root == *id && mlir::isa<ImageType>(operation.getResult(i).getType()))
        return operation.getResult(i);
  }
  return {};
}
void commandEffects(Effects &effects) {
  effects.emplace_back(mlir::MemoryEffects::Read::get(),
                       CommandResource::get());
  effects.emplace_back(mlir::MemoryEffects::Write::get(),
                       CommandResource::get());
}
void allocateEffects(mlir::Operation *operation, Effects &effects) {
  effects.emplace_back(mlir::MemoryEffects::Allocate::get());
  if (auto root = storageRoot(operation->getResult(0)))
    effects.emplace_back(mlir::MemoryEffects::Allocate::get(), root,
                         ImageStorageResource::get());
}
void imageEffects(mlir::Operation *operation, Effects &effects) {
  for (auto &operand : operation->getOpOperands()) {
    if (!mlir::isa<ImageType>(operand.get().getType()))
      continue;
    auto root = storageRoot(operand.get());
    if (!root)
      continue;
    auto access = imageOperandAccess(operand);
    bool barrier = mlir::isa<BarrierOp>(operation);
    if (access.use.access || barrier || mlir::isa<PresentOp>(operation))
      effects.emplace_back(mlir::MemoryEffects::Read::get(), root,
                           ImageStorageResource::get());
    if (access.updatedResult || barrier)
      effects.emplace_back(mlir::MemoryEffects::Write::get(), root,
                           ImageStorageResource::get());
  }
}
} // namespace
#define IMVK_ALLOC_EFFECTS(OP)                                                 \
  void OP::getEffects(Effects &effects) { allocateEffects(*this, effects); }
IMVK_ALLOC_EFFECTS(MakeImageOp)
IMVK_ALLOC_EFFECTS(CloneImageOp)
#undef IMVK_ALLOC_EFFECTS
#define IMVK_TRANSFORM_EFFECTS(OP)                                             \
  void OP::getEffects(Effects &effects) {                                      \
    allocateEffects(*this, effects);                                           \
    commandEffects(effects);                                                   \
    imageEffects(*this, effects);                                              \
  }
IMVK_TRANSFORM_EFFECTS(ResizeImageOp)
IMVK_TRANSFORM_EFFECTS(ConvertFormatOp)
IMVK_TRANSFORM_EFFECTS(ConvertResizeImageOp)
#undef IMVK_TRANSFORM_EFFECTS
#define IMVK_COMMAND_EFFECTS(OP)                                               \
  void OP::getEffects(Effects &effects) {                                      \
    commandEffects(effects);                                                   \
    imageEffects(*this, effects);                                              \
  }
IMVK_COMMAND_EFFECTS(CopyImageOp)
IMVK_COMMAND_EFFECTS(BlitImageOp)
IMVK_COMMAND_EFFECTS(BarrierOp)
IMVK_COMMAND_EFFECTS(RenderPassOp)
IMVK_COMMAND_EFFECTS(ComputePassOp)
IMVK_COMMAND_EFFECTS(CommandCallOp)
#undef IMVK_COMMAND_EFFECTS
void PresentOp::getEffects(Effects &effects) {
  effects.emplace_back(mlir::MemoryEffects::Write::get(),
                       CommandResource::get());
  effects.emplace_back(mlir::MemoryEffects::Read::get(),
                       RuntimeResource::get());
  imageEffects(*this, effects);
}
} // namespace imvk::ir
