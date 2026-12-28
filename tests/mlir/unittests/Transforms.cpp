#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include <gtest/gtest.h>
#include <memory>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Pass/PassInstrumentation.h>
#include <mlir/Pass/PassManager.h>
#include <vector>

namespace imvk::ir {
namespace {
mlir::LogicalResult run(GraphBuilder &graph, std::unique_ptr<mlir::Pass> pass) {
  mlir::PassManager manager(graph.module().getContext());
  manager.enableVerifier(true);
  manager.addPass(std::move(pass));
  return manager.run(graph.module());
}
template <typename Op> size_t count(GraphBuilder &graph) {
  auto operations = graph.entry().getOps<Op>();
  return static_cast<size_t>(
      std::distance(operations.begin(), operations.end()));
}
mlir::Value definedImage(GraphBuilder &graph, uint32_t format = 37,
                         ExtentValue extent = {}, uint64_t layers = 1) {
  if (!extent.components)
    extent = graph.extent({16, 16, 1});
  auto image =
      graph.makeImage(extent, graph.format(format), graph.integer(layers));
  auto declaration = graph.declareWorkload(
      "writer", {WorkloadKind::compute, {}, {storageImage(true)}, {0}});
  EXPECT_TRUE(mlir::succeeded(declaration));
  auto written = graph.call(*declaration, image);
  EXPECT_TRUE(mlir::succeeded(written));
  return written->front();
}
FormatConstraint channels(int32_t bits, NumericFormat numeric) {
  FormatConstraint result;
  for (size_t i = 0; i != 4; ++i)
    result[i] = {ChannelPresence::present, bits, numeric};
  result[4].presence = result[5].presence = ChannelPresence::absent;
  return result;
}
mlir::Operation *consume(GraphBuilder &graph, mlir::Value image,
                         llvm::StringRef name, FormatConstraint format = {},
                         ViewType view = ViewType::any) {
  CommandContract binding;
  binding.format = format;
  binding.view = view;
  auto declaration =
      graph.declareWorkload(name, {WorkloadKind::command, {}, {binding}, {}});
  EXPECT_TRUE(mlir::succeeded(declaration));
  EXPECT_TRUE(mlir::succeeded(graph.call(*declaration, image)));
  return graph.entry().getBody().front().getTerminator()->getPrevNode();
}

TEST(Metadata, IndependentStaticAndSymbolicFields) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto declaration = graph.declareWorkload(
      "format.source", {WorkloadKind::host, HostResultKind::format, {}, {}});
  auto format = graph.call(*declaration)->front();
  auto image = graph.makeImage(graph.halfExtent(graph.screenExtent()), format,
                               graph.integer(2), graph.integer(1));
  ImageMetadataAnalysis analysis(graph.module());
  const auto &metadata = analysis.get(image);
  EXPECT_EQ(metadata.extent.state(), MetadataField::State::symbolic);
  EXPECT_EQ(metadata.kind.state(), MetadataField::State::constant);
  EXPECT_EQ(metadata.format.state(), MetadataField::State::symbolic);
  EXPECT_EQ(mlir::cast<mlir::IntegerAttr>(metadata.kind.constant).getInt(), 2);
  EXPECT_EQ(metadata.format.expression, format);
  EXPECT_EQ(constantUnsigned(metadata.layers.expression), 2u);
  EXPECT_EQ(analysis.get({}).extent.state(), MetadataField::State::unknown);
}

struct CountMetadataAnalysis : mlir::PassInstrumentation {
  explicit CountMetadataAnalysis(std::shared_ptr<unsigned> count)
      : count(std::move(count)) {}
  void runBeforeAnalysis(llvm::StringRef, mlir::TypeID id,
                         mlir::Operation *) override {
    if (id == mlir::TypeID::get<ImageMetadataAnalysis>())
      ++*count;
  }
  std::shared_ptr<unsigned> count;
};
struct ObserveMetadata
    : mlir::PassWrapper<ObserveMetadata, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ObserveMetadata)
  explicit ObserveMetadata(std::shared_ptr<std::vector<uint32_t>> formats)
      : formats(std::move(formats)) {}
  void runOnOperation() override {
    MakeImageOp image;
    getOperation()->walk([&](MakeImageOp op) { image = op; });
    ASSERT_TRUE(image);
    auto format = getAnalysis<ImageMetadataAnalysis>()
                      .get(image.getResult())
                      .format.formatConstant();
    ASSERT_TRUE(format);
    formats->push_back(*format);
    markAnalysesPreserved<ImageMetadataAnalysis>();
  }
  std::shared_ptr<std::vector<uint32_t>> formats;
};
struct ReplaceMetadataSource
    : mlir::PassWrapper<ReplaceMetadataSource,
                        mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReplaceMetadataSource)
  void runOnOperation() override {
    MakeImageOp image;
    getOperation()->walk([&](MakeImageOp op) { image = op; });
    ASSERT_TRUE(image);
    auto oldFormat = image.getFormat().getDefiningOp();
    mlir::IRRewriter rewriter(&getContext());
    rewriter.setInsertionPoint(image);
    auto format = rewriter.create<FormatOp>(image.getLoc(),
                                            FormatType::get(&getContext()),
                                            FormatAttr::get(&getContext(), 37));
    auto replacement = rewriter.create<MakeImageOp>(
        image.getLoc(), image.getType(), image.getExtent(), format,
        image.getLayers(), image.getMips(), image.getKind());
    rewriter.replaceOp(image, replacement.getResult());
    ASSERT_TRUE(oldFormat->use_empty());
    rewriter.eraseOp(oldFormat);
    // Default pass-manager invalidation must discard cached erased SSA values.
  }
};
TEST(Metadata, ConversionPassesCacheAnalysisAndRecomputeAfterErasedValues) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = graph.makeImage(graph.extent({4, 4, 1}), graph.format(97));
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"image", image}})));
  auto count = std::make_shared<unsigned>(0);
  auto formats = std::make_shared<std::vector<uint32_t>>();
  mlir::PassManager manager(&context);
  manager.addInstrumentation(std::make_unique<CountMetadataAnalysis>(count));
  manager.addPass(createInsertFormatConversionsPass());
  manager.addPass(createInsertImageKindConversionsPass());
  manager.addPass(std::make_unique<ObserveMetadata>(formats));
  manager.addPass(std::make_unique<ReplaceMetadataSource>());
  manager.addPass(std::make_unique<ObserveMetadata>(formats));
  ASSERT_TRUE(mlir::succeeded(manager.run(graph.module())));
  EXPECT_EQ(*count, 2u);
  EXPECT_EQ(*formats, (std::vector<uint32_t>{97, 37}));
}

TEST(Conversions, SharedFormatConversionsAreDeterministicAndIdempotent) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto source = definedImage(graph, 97); // R16G16B16A16_SFLOAT
  auto constraint = channels(8, NumericFormat::unorm);
  auto *first = consume(graph, source, "first", constraint);
  auto *second = consume(graph, source, "second", constraint);
  ASSERT_TRUE(mlir::succeeded(run(graph, createInsertFormatConversionsPass())));
  EXPECT_EQ(count<ConvertFormatOp>(graph), 1u);
  EXPECT_EQ(first->getOperand(0), second->getOperand(0));
  auto result = first->getOperand(0);
  auto format = constantFormat(imageMetadata(result).format);
  ASSERT_TRUE(format);
  EXPECT_TRUE(isFormatCompatible(
      mlir::cast<CommandBindingAttr>(
          graph.module().lookupSymbol<ExternOp>("first").getBindings()[0])
          .getFormat(),
      *format));
  ASSERT_TRUE(mlir::succeeded(run(graph, createInsertFormatConversionsPass())));
  EXPECT_EQ(first->getOperand(0), result);
  EXPECT_EQ(count<ConvertFormatOp>(graph), 1u);
}

TEST(Conversions, IncompatibleFormatGroupsReceiveSeparateConversions) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto source = definedImage(graph);
  auto *first =
      consume(graph, source, "half", channels(16, NumericFormat::sfloat));
  auto *second =
      consume(graph, source, "full", channels(32, NumericFormat::sfloat));
  ASSERT_TRUE(mlir::succeeded(run(graph, createInsertFormatConversionsPass())));
  EXPECT_EQ(count<ConvertFormatOp>(graph), 2u);
  EXPECT_NE(first->getOperand(0), second->getOperand(0));
}

TEST(Conversions, SignednessAndDepthBlitRestrictionsDiagnose) {
  for (uint32_t format : {98u, 126u}) { // R32_UINT, D32_SFLOAT
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    consume(graph, definedImage(graph, format), "sink",
            channels(8, NumericFormat::unorm));
    std::string diagnostics;
    mlir::ScopedDiagnosticHandler handler(
        &context, [&](mlir::Diagnostic &diagnostic) {
          llvm::raw_string_ostream stream(diagnostics);
          diagnostic.print(stream);
          return mlir::success();
        });
    EXPECT_TRUE(mlir::failed(run(graph, createInsertFormatConversionsPass())));
    EXPECT_NE(diagnostics.find("no executable Vulkan blit"), std::string::npos);
    EXPECT_EQ(count<ConvertFormatOp>(graph), 0u);
  }
}

TEST(Conversions, SharedKindConversionsPreserveUnitDimensions) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto source =
      definedImage(graph, 37, graph.extent({16, 1, 1}, ImageKind::threeD));
  auto *first = consume(graph, source, "first", {}, ViewType::twoD);
  auto *second = consume(graph, source, "second", {}, ViewType::twoD);
  ASSERT_TRUE(
      mlir::succeeded(run(graph, createInsertImageKindConversionsPass())));
  EXPECT_EQ(count<ResizeImageOp>(graph), 1u);
  EXPECT_EQ(first->getOperand(0), second->getOperand(0));
  EXPECT_EQ(constantUnsigned(imageMetadata(first->getOperand(0)).kind), 2u);
  EXPECT_EQ(constantExtent(imageMetadata(first->getOperand(0)).extent),
            (std::array<uint32_t, 3>{16, 1, 1}));
  ASSERT_TRUE(
      mlir::succeeded(run(graph, createInsertImageKindConversionsPass())));
  EXPECT_EQ(count<ResizeImageOp>(graph), 1u);
}

TEST(Conversions, PresentationRepairsColorAndKindContractsAndIsIdempotent) {
  // Retain the former presentation format/view regressions after removing the
  // legacy Present node. Both RGBA and BGRA UNORM are already legal.
  for (uint32_t format : {37u, 44u, 23u, 100u, 41u, 126u}) {
    SCOPED_TRACE(format);
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto source = definedImage(graph, format, graph.extent({16, 1, 1}));
    ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"display", source, true}})));
    mlir::ScopedDiagnosticHandler handler(
        &context, [](mlir::Diagnostic &) { return mlir::success(); });
    const bool convertible = format != 41u && format != 126u;
    ASSERT_EQ(mlir::succeeded(run(graph, createInsertFormatConversionsPass())),
              convertible);
    if (!convertible)
      continue; // integer/depth cannot blit to UNORM color
    ASSERT_TRUE(
        mlir::succeeded(run(graph, createInsertImageKindConversionsPass())));
    auto present = mlir::cast<mlir::func::ReturnOp>(
        graph.entry().getBody().front().getTerminator());
    auto image = present.getOperand(0);
    auto metadata = imageMetadata(image);
    auto resultFormat = constantFormat(metadata.format);
    ASSERT_TRUE(resultFormat);
    EXPECT_TRUE(*resultFormat == 37u || *resultFormat == 44u);
    EXPECT_EQ(constantUnsigned(metadata.kind), 2u);
    EXPECT_EQ(constantExtent(metadata.extent),
              (std::array<uint32_t, 3>{16, 1, 1}));
    EXPECT_EQ(count<ConvertFormatOp>(graph),
              format == 37u || format == 44u ? 0u : 1u);
    EXPECT_EQ(count<ResizeImageOp>(graph), 1u);
    ASSERT_TRUE(
        mlir::succeeded(run(graph, createInsertFormatConversionsPass())));
    ASSERT_TRUE(
        mlir::succeeded(run(graph, createInsertImageKindConversionsPass())));
    EXPECT_EQ(present.getOperand(0), image);
  }
}

TEST(Conversions,
     KindRepairDistinguishesCompatibleUnknownAndIncompatibleGroups) {
  for (bool dynamic : {false, true}) {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    ExtentValue extent = graph.extent({16, 1, 1}, ImageKind::twoD);
    if (dynamic) {
      auto components = graph.screenExtent().components;
      auto kind = graph.builder().create<InferImageKindOp>(
          graph.location(), graph.builder().getI32Type(), components);
      extent = {components, kind.getResult()};
    }
    auto source = definedImage(graph, 37, extent);
    auto *twoD = consume(graph, source, "twoD", {}, ViewType::twoD);
    ASSERT_TRUE(
        mlir::succeeded(run(graph, createInsertImageKindConversionsPass())));
    EXPECT_EQ(count<ResizeImageOp>(graph), dynamic ? 1u : 0u);
    EXPECT_EQ(twoD->getOperand(0) == source, !dynamic);
    auto *oneD = consume(graph, source, "oneD", {}, ViewType::oneD);
    ASSERT_TRUE(
        mlir::succeeded(run(graph, createInsertImageKindConversionsPass())));
    EXPECT_EQ(count<ResizeImageOp>(graph), dynamic ? 2u : 1u);
    EXPECT_NE(oneD->getOperand(0), twoD->getOperand(0));
    EXPECT_EQ(constantUnsigned(imageMetadata(oneD->getOperand(0)).kind), 1u);
    EXPECT_EQ(constantUnsigned(imageMetadata(twoD->getOperand(0)).kind), 2u);
  }
}

TEST(Conversions, ArrayViewsAllowLayersAndNonArrayViewsRejectThem) {
  for (bool array : {false, true}) {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto source = definedImage(graph, 37, graph.extent({16, 1, 1}), 3);
    consume(graph, source, "sink", {},
            array ? ViewType::twoDArray : ViewType::twoD);
    mlir::ScopedDiagnosticHandler handler(
        &context, [](mlir::Diagnostic &) { return mlir::success(); });
    EXPECT_EQ(
        mlir::succeeded(run(graph, createInsertImageKindConversionsPass())),
        array);
    EXPECT_EQ(count<ResizeImageOp>(graph), array ? 1u : 0u);
  }
}

TEST(Conversions, AssumptionsSuppressRepairAcrossTheSupportedMarkerChain) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto source = definedImage(graph, 97, graph.extent({16, 1, 1}));
  auto assumed =
      graph.assumeCompatibleFormat(graph.assumeCompatibleExtents(source));
  auto *sink = consume(graph, assumed, "sink",
                       channels(8, NumericFormat::unorm), ViewType::twoD);
  ASSERT_TRUE(mlir::succeeded(run(graph, createInsertFormatConversionsPass())));
  ASSERT_TRUE(
      mlir::succeeded(run(graph, createInsertImageKindConversionsPass())));
  EXPECT_EQ(count<ConvertFormatOp>(graph), 0u);
  EXPECT_EQ(count<ResizeImageOp>(graph), 0u);
  ASSERT_TRUE(mlir::succeeded(run(graph, createResolveAssumptionsPass())));
  EXPECT_EQ(sink->getOperand(0), source);
  EXPECT_EQ(count<AssumeCompatibleFormatOp>(graph), 0u);
  EXPECT_EQ(count<AssumeCompatibleExtentsOp>(graph), 0u);
}

TEST(Conversions, BothFusionOrdersAndMetadataDependencies) {
  for (bool resizeFirst : {false, true}) {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto source = definedImage(graph);
    mlir::Value result;
    if (resizeFirst)
      result = graph.convertFormat(
          graph.resizeImage(source, graph.extent({8, 8, 1})), graph.format(97));
    else {
      auto converted = graph.convertFormat(source, graph.format(97));
      result = graph.resizeImage(converted, graph.imageExtent(converted));
    }
    auto *sink = consume(graph, result, "sink");
    ASSERT_TRUE(
        mlir::succeeded(run(graph, createCombineImageConversionsPass())));
    auto combined = sink->getOperand(0).getDefiningOp<ConvertResizeImageOp>();
    ASSERT_TRUE(combined);
    EXPECT_EQ(combined.getImage(), source);
    EXPECT_EQ(count<ConvertFormatOp>(graph), 0u);
    EXPECT_EQ(count<ResizeImageOp>(graph), 0u);
    ASSERT_TRUE(
        mlir::succeeded(run(graph, createCombineImageConversionsPass())));
    EXPECT_EQ(count<ConvertResizeImageOp>(graph), 1u);
  }
}

TEST(Conversions, SharedIntermediateConsumersPreventFusion) {
  for (bool resizeFirst : {false, true}) {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto source = definedImage(graph);
    auto intermediate = resizeFirst
                            ? graph.resizeImage(source, graph.extent({8, 8, 1}))
                            : graph.convertFormat(source, graph.format(97));
    auto result =
        resizeFirst ? graph.convertFormat(intermediate, graph.format(97))
                    : graph.resizeImage(intermediate, graph.extent({8, 8, 1}));
    consume(graph, intermediate, "branch");
    consume(graph, result, "sink");
    ASSERT_TRUE(
        mlir::succeeded(run(graph, createCombineImageConversionsPass())));
    EXPECT_EQ(count<ConvertResizeImageOp>(graph), 0u);
    EXPECT_EQ(count<ConvertFormatOp>(graph), 1u);
    EXPECT_EQ(count<ResizeImageOp>(graph), 1u);
  }
}

TEST(Conversions,
     FreshStorageFoldsKeepIndependentAllocationsAndExplicitKindGuard) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto source = graph.makeImage(graph.extent({16, 16, 1}), graph.format(37));
  consume(graph, source, "original");
  auto converted = graph.convertFormat(source, graph.format(97));
  auto *sink = consume(graph, converted, "sink");
  ASSERT_TRUE(mlir::succeeded(run(graph, createCombineImageConversionsPass())));
  auto fresh = sink->getOperand(0).getDefiningOp<MakeImageOp>();
  ASSERT_TRUE(fresh);
  EXPECT_NE(fresh.getResult(), source);
  EXPECT_EQ(count<MakeImageOp>(graph), 2u);
  auto unit = graph.makeImage(graph.extent({1, 1, 1}), graph.format(37));
  auto explicitKind = graph.convertResizeImage(
      unit, graph.extent({1, 1, 1}, ImageKind::twoD), graph.format(97));
  auto *explicitSink = consume(graph, explicitKind, "unit");
  ASSERT_TRUE(mlir::succeeded(run(graph, createCombineImageConversionsPass())));
  EXPECT_TRUE(
      explicitSink->getOperand(0).getDefiningOp<ConvertResizeImageOp>());
  EXPECT_EQ(constantUnsigned(imageMetadata(explicitSink->getOperand(0)).kind),
            2u);
}

TEST(Conversions,
     DynamicHalfLowersToUnsignedClampedArithmeticAndPreservesKind) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto half = graph.halfExtent(graph.halfExtent(graph.screenExtent()));
  auto image = graph.makeImage(half, graph.format(37));
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"color", image}})));
  ASSERT_TRUE(mlir::succeeded(run(graph, createLowerHalfExtentPass())));
  EXPECT_EQ(count<HalfExtentOp>(graph), 0u);
  EXPECT_EQ(count<mlir::arith::DivUIOp>(graph), 2u);
  EXPECT_EQ(count<mlir::arith::MaxUIOp>(graph), 2u);
  EXPECT_EQ(constantUnsigned(imageMetadata(image).kind), 2u);
  ASSERT_TRUE(mlir::succeeded(run(graph, createLowerHalfExtentPass())));
  EXPECT_EQ(count<mlir::arith::DivUIOp>(graph), 2u);
}
} // namespace
} // namespace imvk::ir
