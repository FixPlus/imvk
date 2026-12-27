#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include <llvm/ADT/STLExtras.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Pass/PassRegistry.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>
#include <string_view>
#include <vector>
#include <vulkan/vulkan_format_traits.hpp>

namespace imvk::ir {
namespace {
bool blitCompatible(uint32_t source, uint32_t destination) {
  return areBlitFormatsCompatible(source, destination);
}
const std::vector<uint32_t> &conversionFormats() {
  static const auto formats = [] {
    std::vector<uint32_t> result;
    for (auto format : vk::getAllFormats())
      if (isSupportedFormat(static_cast<uint32_t>(format)))
        result.push_back(static_cast<uint32_t>(format));
    return result;
  }();
  return formats;
}
struct Constraint {
  FormatConstraintAttr format;
  ViewType view = ViewType::any;
};
Constraint constraintFor(mlir::OpOperand &operand) {
  auto *operation = operand.getOwner();
  if (mlir::isa<PresentOp>(operation)) {
    auto *context = operation->getContext();
    llvm::SmallVector<mlir::Attribute> channels;
    for (unsigned i = 0; i != 6; ++i)
      channels.push_back(ChannelConstraintAttr::get(
          context, i < 4 ? ChannelPresence::present : ChannelPresence::absent,
          i < 4 ? 8 : 0, i < 4 ? NumericFormat::unorm : NumericFormat::any));
    return {FormatConstraintAttr::get(context,
                                      mlir::ArrayAttr::get(context, channels)),
            ViewType::twoD};
  }
  if (!mlir::isa<RenderPassOp, ComputePassOp, CommandCallOp>(operation))
    return {};
  auto declaration = mlir::SymbolTable::lookupNearestSymbolFrom<ExternOp>(
      operation, operation->getAttrOfType<mlir::FlatSymbolRefAttr>("callee"));
  if (!declaration ||
      operand.getOperandNumber() >= declaration.getBindings().size())
    return {};
  auto binding = declaration.getBindings()[operand.getOperandNumber()];
  if (auto attachment = mlir::dyn_cast<AttachmentAttr>(binding))
    return {attachment.getFormat(), attachment.getView().getValue()};
  if (auto descriptor = mlir::dyn_cast<DescriptorAttr>(binding))
    return {descriptor.getFormat(), descriptor.getView().getValue()};
  if (auto command = mlir::dyn_cast<CommandBindingAttr>(binding))
    return {command.getFormat(), command.getView().getValue()};
  return {};
}
bool unconstrained(FormatConstraintAttr constraint) {
  return !constraint ||
         llvm::all_of(constraint.getChannels(), [](mlir::Attribute attr) {
           auto channel = mlir::cast<ChannelConstraintAttr>(attr);
           return channel.getPresence() == ChannelPresence::any &&
                  channel.getBits() == -1 &&
                  channel.getNumeric() == NumericFormat::any;
         });
}
bool assumed(mlir::Value image, bool format) {
  while (auto *operation = image.getDefiningOp()) {
    if ((format && mlir::isa<AssumeCompatibleFormatOp>(operation)) ||
        (!format && mlir::isa<AssumeCompatibleExtentsOp>(operation)))
      return true;
    if (format
            ? mlir::isa<AssumeCompatibleExtentsOp>(operation)
            : mlir::isa<AssumeCompatibleFormatOp, ConvertFormatOp>(operation))
      image = operation->getOperand(0);
    else
      break;
  }
  return false;
}
llvm::SmallVector<mlir::OpOperand *> orderedUses(mlir::Value value) {
  llvm::SmallVector<mlir::OpOperand *> result;
  for (auto &use : value.getUses())
    result.push_back(&use);
  llvm::sort(result, [](auto *a, auto *b) {
    return a->getOwner() == b->getOwner()
               ? a->getOperandNumber() < b->getOperandNumber()
               : a->getOwner()->isBeforeInBlock(b->getOwner());
  });
  return result;
}
llvm::SmallVector<mlir::Value> imageValues(mlir::ModuleOp module) {
  llvm::SmallVector<mlir::Value> result;
  for (auto entry : module.getOps<mlir::func::FuncOp>())
    if (entry->hasAttr("imvk.entry"))
      for (auto &operation : entry.getBody().front())
        for (auto value : operation.getResults())
          if (mlir::isa<ImageType>(value.getType()))
            result.push_back(value);
  return result;
}
template <typename Derived>
struct LogicalPass
    : mlir::PassWrapper<Derived, mlir::OperationPass<mlir::ModuleOp>> {
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<ImvkDialect, mlir::arith::ArithDialect,
                    mlir::func::FuncDialect>();
  }
  bool checkLogical() {
    bool planned = false;
    this->getOperation()->walk([&](mlir::Operation *operation) {
      planned |= operation->hasAttr("imvk.storage_ids") ||
                 operation->hasAttr("imvk.storage_roots") ||
                 operation->hasAttr("imvk.plan_stage") ||
                 operation->hasAttr("imvk.planned_version") ||
                 operation->hasAttr("imvk.resource_plan");
    });
    if (planned) {
      this->getOperation().emitOpError(
          "resource-affecting rewrites require logical input without a frozen "
          "storage plan");
      this->signalPassFailure();
    }
    return !planned;
  }
};
struct InsertFormats : LogicalPass<InsertFormats> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InsertFormats)
  llvm::StringRef getArgument() const override {
    return "imvk-insert-format-conversions";
  }
  llvm::StringRef getDescription() const override {
    return "Resolve image format contracts with shared deterministic "
           "conversions";
  }
  void runOnOperation() override {
    if (!checkLogical())
      return;
    mlir::IRRewriter rewriter(&getContext());
    for (;;) {
      bool changed = false;
      const auto &analysis = getAnalysis<ImageMetadataAnalysis>();
      for (auto image : imageValues(getOperation())) {
        if (assumed(image, true))
          continue;
        auto source = analysis.get(image).format.formatConstant();
        llvm::SmallVector<std::pair<mlir::OpOperand *, FormatConstraintAttr>>
            incompatible;
        for (auto *use : orderedUses(image)) {
          if (mlir::isa<ConvertFormatOp, ConvertResizeImageOp>(use->getOwner()))
            continue;
          auto constraint = constraintFor(*use).format;
          if (!unconstrained(constraint) &&
              (!source || !isFormatCompatible(constraint, *source)))
            incompatible.emplace_back(use, constraint);
        }
        if (incompatible.empty())
          continue;
        std::optional<uint32_t> selected;
        size_t coverage = 0;
        for (auto candidate : conversionFormats()) {
          if (source && !blitCompatible(*source, candidate))
            continue;
          auto count =
              static_cast<size_t>(llvm::count_if(incompatible, [&](auto use) {
                return isFormatCompatible(use.second, candidate);
              }));
          if (count > coverage) {
            selected = candidate;
            coverage = count;
          }
        }
        if (!selected) {
          incompatible.front().first->getOwner()->emitOpError(
              "no executable Vulkan blit format satisfies the image "
              "constraint");
          return signalPassFailure();
        }
        rewriter.setInsertionPointAfter(image.getDefiningOp());
        auto location = image.getLoc();
        auto *format =
            getContext().getLoadedDialect<ImvkDialect>()->materializeConstant(
                rewriter, FormatAttr::get(&getContext(), *selected),
                FormatType::get(&getContext()), location);
        auto converted = rewriter.create<ConvertFormatOp>(
            location, image.getType(), image, format->getResult(0));
        for (auto [use, constraint] : incompatible)
          if (isFormatCompatible(constraint, *selected))
            rewriter.modifyOpInPlace(use->getOwner(),
                                     [&] { use->set(converted); });
        changed = true;
        getAnalysisManager().invalidate({});
        break;
      }
      if (!changed)
        break;
    }
    markAnalysesPreserved<ImageMetadataAnalysis>();
  }
};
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
struct InsertKinds : LogicalPass<InsertKinds> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InsertKinds)
  llvm::StringRef getArgument() const override {
    return "imvk-insert-image-kind-conversions";
  }
  llvm::StringRef getDescription() const override {
    return "Resolve image view dimensionality without losing extent provenance";
  }
  void runOnOperation() override {
    if (!checkLogical())
      return;
    mlir::IRRewriter rewriter(&getContext());
    for (;;) {
      bool changed = false;
      const auto &analysis = getAnalysis<ImageMetadataAnalysis>();
      for (auto image : imageValues(getOperation())) {
        if (assumed(image, false))
          continue;
        const auto &metadata = analysis.get(image);
        auto kind = metadata.kind.unsignedConstant(),
             layers = metadata.layers.unsignedConstant();
        llvm::SmallVector<std::pair<mlir::OpOperand *, uint32_t>> incompatible;
        for (auto *use : orderedUses(image)) {
          auto view = constraintFor(*use).view;
          if (view == ViewType::any)
            continue;
          auto required = viewKind(view);
          bool array =
              view == ViewType::oneDArray || view == ViewType::twoDArray;
          if (!required || (layers && ((!array && *layers != 1) ||
                                       (array && *layers <= 1)))) {
            use->getOwner()->emitOpError(
                "image layers cannot satisfy the supported view constraint");
            return signalPassFailure();
          }
          if (kind != required)
            incompatible.emplace_back(use, required);
        }
        if (incompatible.empty())
          continue;
        auto required = incompatible.front().second;
        rewriter.setInsertionPointAfter(image.getDefiningOp());
        auto location = image.getLoc();
        auto extent = rewriter.create<ImageExtentOp>(
            location, mlir::VectorType::get({3}, rewriter.getI32Type()), image);
        auto targetKind =
            rewriter.create<mlir::arith::ConstantIntOp>(location, required, 32);
        auto converted = rewriter.create<ResizeImageOp>(
            location, image.getType(), image, extent, targetKind);
        for (auto [use, kind] : incompatible)
          if (kind == required)
            rewriter.modifyOpInPlace(use->getOwner(),
                                     [&] { use->set(converted); });
        changed = true;
        getAnalysisManager().invalidate({});
        break;
      }
      if (!changed)
        break;
    }
    markAnalysesPreserved<ImageMetadataAnalysis>();
  }
};

// Folding fresh undefined storage preserves allocation identity: every
// conversion receives its own replacement make_image, including shared sources.
std::optional<uint64_t> extentProvenance(mlir::Value extent) {
  if (auto query = extent.getDefiningOp<ImageExtentOp>())
    return constantUnsigned(imageMetadata(query.getImage()).kind);
  if (auto half = extent.getDefiningOp<HalfExtentOp>())
    return extentProvenance(half.getInput());
  if (auto components = constantExtent(extent))
    return (*components)[2] > 1 ? 3 : (*components)[1] > 1 ? 2 : 1;
  return {};
}
template <typename Op> struct FoldFresh : mlir::OpRewritePattern<Op> {
  using mlir::OpRewritePattern<Op>::OpRewritePattern;
  mlir::LogicalResult
  matchAndRewrite(Op operation,
                  mlir::PatternRewriter &rewriter) const override {
    auto source = operation.getImage().template getDefiningOp<MakeImageOp>();
    if (!source)
      return mlir::failure();
    mlir::Value extent = source.getExtent(), format = source.getFormat(),
                kind = source.getKind();
    if constexpr (!std::is_same_v<Op, ConvertFormatOp>) {
      extent = operation.getExtent();
      kind = operation.getKind();
      // The old frontend couldn't express a make_image kind override. Retain
      // its guard when changing provenance rather than silently deleting it.
      if (!constantUnsigned(kind) ||
          constantUnsigned(kind) != extentProvenance(extent))
        return mlir::failure();
    }
    if constexpr (!std::is_same_v<Op, ResizeImageOp>)
      format = operation.getFormat();
    rewriter.replaceOpWithNewOp<MakeImageOp>(operation, source.getType(),
                                             extent, format, source.getLayers(),
                                             source.getMips(), kind);
    if (source->use_empty())
      rewriter.eraseOp(source);
    return mlir::success();
  }
};
struct FuseResizeFormat : mlir::OpRewritePattern<ConvertFormatOp> {
  using OpRewritePattern::OpRewritePattern;
  mlir::LogicalResult
  matchAndRewrite(ConvertFormatOp convert,
                  mlir::PatternRewriter &rewriter) const override {
    auto resize = convert.getImage().getDefiningOp<ResizeImageOp>();
    if (!resize || !resize.getResult().hasOneUse())
      return mlir::failure();
    auto location = mlir::FusedLoc::get(rewriter.getContext(),
                                        {resize.getLoc(), convert.getLoc()});
    auto combined = rewriter.create<ConvertResizeImageOp>(
        location, convert.getType(), resize.getImage(), resize.getExtent(),
        convert.getFormat(), resize.getKind());
    rewriter.replaceOp(convert, combined.getResult());
    rewriter.eraseOp(resize);
    return mlir::success();
  }
};
struct FuseFormatResize : mlir::OpRewritePattern<ResizeImageOp> {
  using OpRewritePattern::OpRewritePattern;
  mlir::LogicalResult
  matchAndRewrite(ResizeImageOp resize,
                  mlir::PatternRewriter &rewriter) const override {
    auto convert = resize.getImage().getDefiningOp<ConvertFormatOp>();
    if (!convert)
      return mlir::failure();
    for (auto &use : convert.getResult().getUses()) {
      if (use.getOwner() == resize.getOperation() &&
          use.getOperandNumber() == 0)
        continue;
      if (auto query = mlir::dyn_cast<ImageExtentOp>(use.getOwner());
          query && query.getResult() == resize.getExtent())
        continue;
      if (auto query = mlir::dyn_cast<ImageKindOp>(use.getOwner());
          query && query.getResult() == resize.getKind())
        continue;
      return mlir::failure();
    }
    for (auto *user :
         llvm::make_early_inc_range(convert.getResult().getUsers()))
      if (mlir::isa<ImageExtentOp, ImageKindOp>(user))
        rewriter.modifyOpInPlace(
            user, [&] { user->setOperand(0, convert.getImage()); });
    auto location = mlir::FusedLoc::get(rewriter.getContext(),
                                        {convert.getLoc(), resize.getLoc()});
    auto combined = rewriter.create<ConvertResizeImageOp>(
        location, resize.getType(), convert.getImage(), resize.getExtent(),
        convert.getFormat(), resize.getKind());
    rewriter.replaceOp(resize, combined.getResult());
    rewriter.eraseOp(convert);
    return mlir::success();
  }
};
struct CombineConversions : LogicalPass<CombineConversions> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CombineConversions)
  llvm::StringRef getArgument() const override {
    return "imvk-combine-image-conversions";
  }
  llvm::StringRef getDescription() const override {
    return "Fuse image conversions and fold conversions of undefined storage";
  }
  void runOnOperation() override {
    if (!checkLogical())
      return;
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<FoldFresh<ConvertFormatOp>, FoldFresh<ResizeImageOp>,
                 FoldFresh<ConvertResizeImageOp>, FuseResizeFormat,
                 FuseFormatResize>(&getContext());
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};
template <typename Op> struct RemoveAssumption : mlir::OpRewritePattern<Op> {
  using mlir::OpRewritePattern<Op>::OpRewritePattern;
  mlir::LogicalResult
  matchAndRewrite(Op operation,
                  mlir::PatternRewriter &rewriter) const override {
    rewriter.replaceOp(operation, operation.getImage());
    return mlir::success();
  }
};
struct ResolveAssumptions : LogicalPass<ResolveAssumptions> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ResolveAssumptions)
  llvm::StringRef getArgument() const override {
    return "imvk-resolve-assumptions";
  }
  llvm::StringRef getDescription() const override {
    return "Erase honored compatibility markers after constraint resolution";
  }
  void runOnOperation() override {
    if (!checkLogical())
      return;
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<RemoveAssumption<AssumeCompatibleFormatOp>,
                 RemoveAssumption<AssumeCompatibleExtentsOp>>(&getContext());
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};
struct LowerHalf : mlir::OpRewritePattern<HalfExtentOp> {
  using OpRewritePattern::OpRewritePattern;
  mlir::LogicalResult
  matchAndRewrite(HalfExtentOp half,
                  mlir::PatternRewriter &rewriter) const override {
    auto type = half.getType();
    auto constant = [&](int32_t value) {
      return rewriter.create<mlir::arith::ConstantOp>(
          half.getLoc(), mlir::DenseIntElementsAttr::get(
                             type, llvm::ArrayRef<int32_t>{value}));
    };
    auto two = constant(2), one = constant(1);
    auto divided = rewriter.create<mlir::arith::DivUIOp>(half.getLoc(),
                                                         half.getInput(), two);
    rewriter.replaceOpWithNewOp<mlir::arith::MaxUIOp>(half, divided, one);
    return mlir::success();
  }
};
struct LowerHalfExtent : LogicalPass<LowerHalfExtent> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerHalfExtent)
  llvm::StringRef getArgument() const override {
    return "imvk-lower-half-extent";
  }
  llvm::StringRef getDescription() const override {
    return "Lower half extents to unsigned clamped vector arithmetic";
  }
  void runOnOperation() override {
    if (!checkLogical())
      return;
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<LowerHalf>(&getContext());
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace
std::unique_ptr<mlir::Pass> createInsertFormatConversionsPass() {
  return std::make_unique<InsertFormats>();
}
std::unique_ptr<mlir::Pass> createInsertImageKindConversionsPass() {
  return std::make_unique<InsertKinds>();
}
std::unique_ptr<mlir::Pass> createCombineImageConversionsPass() {
  return std::make_unique<CombineConversions>();
}
std::unique_ptr<mlir::Pass> createResolveAssumptionsPass() {
  return std::make_unique<ResolveAssumptions>();
}
std::unique_ptr<mlir::Pass> createLowerHalfExtentPass() {
  return std::make_unique<LowerHalfExtent>();
}
void registerStoragePasses();
void registerBarrierPasses();
void registerMaterializationPasses();
void registerImvkPasses() {
  mlir::registerPass(createInsertFormatConversionsPass);
  mlir::registerPass(createInsertImageKindConversionsPass);
  mlir::registerPass(createCombineImageConversionsPass);
  mlir::registerPass(createResolveAssumptionsPass);
  mlir::registerPass(createLowerHalfExtentPass);
  registerStoragePasses();
  registerBarrierPasses();
  registerMaterializationPasses();
}
} // namespace imvk::ir
