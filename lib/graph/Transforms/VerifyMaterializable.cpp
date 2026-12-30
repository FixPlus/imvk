#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Execution.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Pass/PassRegistry.h>
#include <vulkan/vulkan_format_traits.hpp>

namespace imvk::ir {
namespace {
uint32_t viewKind(ViewType view) {
  switch (view) {
  case ViewType::oneD:
  case ViewType::oneDArray:
    return 1;
  case ViewType::twoD:
  case ViewType::twoDArray:
    return 2;
  case ViewType::threeD:
    return 3;
  default:
    return 0;
  }
}
bool extentType(mlir::Type type) {
  auto vector = mlir::dyn_cast<mlir::VectorType>(type);
  return vector && !vector.isScalable() &&
         vector.getShape() == llvm::ArrayRef<int64_t>{3} &&
         vector.getElementType().isInteger(32);
}
bool supportedConstant(mlir::arith::ConstantOp constant) {
  auto type = constant.getType();
  return type.isSignlessInteger(32) || type.isSignlessInteger(64) ||
         extentType(type);
}
mlir::LogicalResult verifyEntry(mlir::func::FuncOp entry) {
  if (mlir::failed(verifyExecutionPlan(entry)) ||
      mlir::failed(verifyBarrierPlan(entry)))
    return mlir::failure();
  auto resources = readResourcePlan(entry);
  if (mlir::failed(resources))
    return mlir::failure();
  if (auto version = entry->getAttr("imvk.planned_version")) {
    auto integer = mlir::dyn_cast<mlir::IntegerAttr>(version);
    if (!integer || !integer.getType().isInteger(32) || integer.getInt() != 1)
      return entry.emitOpError("unsupported planned image schema version");
  }
  for (auto &operation : entry.getBody().front()) {
    if (operation.hasAttr("imvk.placeholder"))
      return operation.emitOpError("editor placeholders are not executable");
    bool supported =
        mlir::isa<FormatOp, FormatExplicitOp, ScreenExtentOp, InferImageKindOp,
                  MakeImageOp, CloneImageOp, CopyImageOp, BlitImageOp,
                  ReadbackImageOp, BarrierOp, ImageExtentOp, ImageKindOp,
                  ImageFormatOp, ImageLayersOp, ImageMipsOp, HostCallOp,
                  RenderPassOp, ComputePassOp, CommandCallOp,
                  mlir::func::ReturnOp>(operation);
    if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(operation))
      supported = supportedConstant(constant);
    if (mlir::isa<mlir::arith::DivUIOp, mlir::arith::MaxUIOp>(operation))
      supported = operation.getNumResults() == 1 &&
                  extentType(operation.getResult(0).getType());
    if (!supported || operation.getNumRegions())
      return operation.emitOpError(
          "operation is outside the materializable host/image subset");
    if (auto divide = mlir::dyn_cast<mlir::arith::DivUIOp>(operation))
      if (auto divisor = constantExtent(divide.getRhs());
          divisor && llvm::is_contained(*divisor, 0u))
        return divide.emitOpError(
            "unsigned extent division requires nonzero components");
    if (auto blit = mlir::dyn_cast<BlitImageOp>(operation)) {
      auto source = constantFormat(imageMetadata(blit.getSource()).format);
      auto destination =
          constantFormat(imageMetadata(blit.getDestination()).format);
      if (source && destination &&
          !areBlitFormatsCompatible(*source, *destination))
        return blit.emitOpError("unsupported blit format conversion (integer "
                                "signedness or depth mismatch)");
    }
    if (auto call = mlir::dyn_cast<RenderPassOp>(operation)) {
      auto declaration = mlir::SymbolTable::lookupNearestSymbolFrom<ExternOp>(
          call, call.getCalleeAttr());
      for (auto binding : declaration.getBindings())
        if (auto attachment = mlir::dyn_cast<AttachmentAttr>(binding);
            attachment && attachment.getRole() == AttachmentRole::input)
          return call.emitOpError(
              "input attachments have no validated runtime implementation");
    }
    for (auto &operand : operation.getOpOperands()) {
      if (!mlir::isa<ImageType>(operand.get().getType()))
        continue;
      auto access = imageOperandAccess(operand);
      auto metadata = imageMetadata(operand.get());
      auto layers = constantUnsigned(metadata.layers),
           kind = constantUnsigned(metadata.kind);
      auto requiredKind = viewKind(access.view);
      bool array = access.view == ViewType::oneDArray ||
                   access.view == ViewType::twoDArray;
      if (requiredKind &&
          ((kind && *kind != requiredKind) ||
           (layers && ((!array && *layers != 1) || (array && *layers <= 1)))))
        return operation.emitOpError(
            "image storage cannot satisfy its planned view");
      if (access.descriptor &&
          (*resources)[*storageId(operand.get())].presented)
        return operation.emitOpError(
            "descriptor images must use regular offscreen storage");
      if (isPresentedOperand(operand)) {
        if ((kind && *kind != 2) || (layers && *layers != 1) ||
            (constantUnsigned(metadata.mips) &&
             *constantUnsigned(metadata.mips) != 1))
          return operation.emitOpError(
              "presentation requires one 2D layer and one mip level");
        if (auto format = constantFormat(metadata.format)) {
          llvm::SmallVector<mlir::Attribute> channels;
          for (unsigned i = 0; i != 6; ++i)
            channels.push_back(ChannelConstraintAttr::get(
                entry.getContext(),
                i < 4 ? ChannelPresence::present : ChannelPresence::absent,
                i < 4 ? 8 : 0,
                i < 4 ? NumericFormat::unorm : NumericFormat::any));
          auto constraint = FormatConstraintAttr::get(
              entry.getContext(),
              mlir::ArrayAttr::get(entry.getContext(), channels));
          if (!isFormatCompatible(constraint, *format))
            return operation.emitOpError(
                "presentation requires four 8-bit UNORM color channels");
        }
      }
    }
  }
  for (const auto &storage : *resources) {
    std::optional<uint32_t> requiredKind;
    std::optional<bool> requiredArray;
    for (auto view : storage.views) {
      auto kind = viewKind(view);
      bool array = view == ViewType::oneDArray || view == ViewType::twoDArray;
      if ((requiredKind && *requiredKind != kind) ||
          (requiredArray && *requiredArray != array))
        return storage.root.getDefiningOp()->emitOpError(
            "planned views have incompatible kind or array-layer requirements");
      requiredKind = kind;
      requiredArray = array;
    }
    auto format = constantFormat(imageMetadata(storage.root).format);
    if (!format)
      continue;
    if (!isSupportedFormat(*format))
      return storage.root.getDefiningOp()->emitOpError(
          "format must be uncompressed single-plane color or pure depth "
          "(stencil is unsupported by materialization)");
    auto native = static_cast<vk::Format>(*format);
    bool depth = false;
    for (uint8_t i = 0; i != vk::componentCount(native); ++i)
      depth |= std::string_view(vk::componentName(native, i)) == "D";
    if ((depth && (storage.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) ||
        (!depth &&
         (storage.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)))
      return storage.root.getDefiningOp()->emitOpError(
          "image format aspects disagree with planned attachment usage");
  }
  return mlir::success();
}
struct VerifyMaterializable
    : mlir::PassWrapper<VerifyMaterializable,
                        mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyMaterializable)
  llvm::StringRef getArgument() const override {
    return "imvk-verify-materializable";
  }
  llvm::StringRef getDescription() const override {
    return "Verify the frozen executable image/storage/barrier subset";
  }
  void runOnOperation() override {
    auto module = getOperation();
    auto version = module->getAttrOfType<mlir::IntegerAttr>("imvk.ir_version");
    if (!version || !version.getType().isInteger(32) ||
        version.getInt() != ImvkDialect::getIRVersion()) {
      module.emitOpError("materialization requires imvk.ir_version = 2 : i32");
      return signalPassFailure();
    }
    for (auto &operation : module.getBody()->getOperations()) {
      if (mlir::isa<ExternOp>(operation))
        continue;
      auto entry = mlir::dyn_cast<mlir::func::FuncOp>(operation);
      if (!entry || !entry->hasAttr("imvk.entry")) {
        operation.emitOpError("materializable modules contain only workload "
                              "declarations and graph entries");
        return signalPassFailure();
      }
      if (mlir::failed(verifyEntry(entry)))
        return signalPassFailure();
      entry->setAttr("imvk.plan_stage",
                     mlir::StringAttr::get(&getContext(), "materializable"));
      entry->setAttr(
          "imvk.planned_version",
          mlir::IntegerAttr::get(mlir::IntegerType::get(&getContext(), 32), 1));
    }
  }
};
} // namespace
std::unique_ptr<mlir::Pass> createVerifyMaterializablePass() {
  return std::make_unique<VerifyMaterializable>();
}
void buildCompilationPipeline(mlir::OpPassManager &manager) {
  manager.addPass(createInsertFormatConversionsPass());
  manager.addPass(createInsertImageKindConversionsPass());
  manager.addPass(createCombineImageConversionsPass());
  manager.addPass(createResolveAssumptionsPass());
  manager.addPass(createLowerHalfExtentPass());
  manager.addPass(createPlanImageStoragePass());
  manager.addPass(createPlanImageBarriersPass());
  manager.addPass(createCombineImageBarriersPass());
  manager.addPass(createPlanExecutionPass());
  manager.addPass(createVerifyMaterializablePass());
}
void registerMaterializationPasses() {
  mlir::registerPass(createPlanExecutionPass);
  mlir::registerPass(createVerifyMaterializablePass);
  mlir::PassPipelineRegistration<>("imvk-compile",
                                   "Compile a logical graph into a verified "
                                   "image storage and synchronization plan",
                                   buildCompilationPipeline);
}
} // namespace imvk::ir
