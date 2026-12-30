#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Transforms/Execution.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <gtest/gtest.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>
#include <type_traits>

namespace imvk::graph {
namespace {
static_assert(!std::is_copy_constructible_v<CompiledModule>);
static_assert(std::is_nothrow_move_constructible_v<CompiledModule>);
std::string text(mlir::ModuleOp module) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  module.print(stream);
  return result;
}
void output(ir::GraphBuilder &graph) {
  auto image = graph.makeImage(graph.extent({16, 16, 1}), graph.format(37));
  EXPECT_TRUE(mlir::succeeded(graph.setOutputs({{"color", image}})));
}
TEST(Compilation, OwnsACloneAfterTheSourceIsDestroyed) {
  mlir::MLIRContext context;
  std::optional<CompiledModule> compiled;
  {
    ir::GraphBuilder graph(context);
    output(graph);
    auto before = text(graph.module());
    auto result = compile(graph.module());
    ASSERT_TRUE(mlir::succeeded(result));
    EXPECT_EQ(text(graph.module()), before);
    EXPECT_NE(result->module(), graph.module());
    compiled.emplace(std::move(*result));
  }
  EXPECT_EQ(compiled->entry().getSymName(), "frame");
  EXPECT_TRUE(mlir::succeeded(ir::verifyBarrierPlan(compiled->entry())));
  auto moved = std::move(*compiled);
  EXPECT_TRUE(mlir::succeeded(ir::verifyStoragePlan(moved.entry())));
}

TEST(Compilation, SourceEditsDoNotAffectAnExistingCompiledPlan) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  auto extent = graph.extent({16, 16, 1});
  auto image = graph.makeImage(extent, graph.format(37));
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"color", image}})));
  auto first = compile(graph.module());
  ASSERT_TRUE(mlir::succeeded(first));
  auto oldPlan = text(first->module());
  auto constant = extent.components.getDefiningOp<mlir::arith::ConstantOp>();
  constant.setValueAttr(mlir::DenseIntElementsAttr::get(
      mlir::cast<mlir::ShapedType>(constant.getType()),
      llvm::ArrayRef<int32_t>{32, 32, 1}));
  auto second = compile(graph.module());
  ASSERT_TRUE(mlir::succeeded(second));
  EXPECT_EQ(text(first->module()), oldPlan);
  auto resources = ir::readResourcePlan(second->entry());
  ASSERT_TRUE(mlir::succeeded(resources));
  EXPECT_EQ(
      ir::constantExtent(ir::imageMetadata(resources->front().root).extent),
      (std::array<uint32_t, 3>{32, 32, 1}));
}

TEST(Compilation, SelectsAnEntryBySymbolAndIgnoresOtherGraphEntries) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  output(graph);
  auto &builder = graph.builder();
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(graph.module().getBody());
  auto other = builder.create<mlir::func::FuncOp>(
      graph.location(), "other", builder.getFunctionType({}, {}));
  other->setAttr("imvk.entry", builder.getUnitAttr());
  builder.setInsertionPointToEnd(other.addEntryBlock());
  builder.create<mlir::func::ReturnOp>(graph.location());
  auto before = text(graph.module());
  auto compiled = compile(graph.module(), {"other", false});
  ASSERT_TRUE(mlir::succeeded(compiled));
  EXPECT_EQ(compiled->entry().getSymName(), "other");
  EXPECT_FALSE(compiled->module().lookupSymbol("frame"));
  EXPECT_EQ(text(graph.module()), before);
}

TEST(Compilation, ValidatesAndReusesSerializedPlannedInput) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  output(graph);
  auto first = compile(graph.module());
  ASSERT_TRUE(mlir::succeeded(first));
  auto before = text(first->module());
  auto second = compile(first->module());
  ASSERT_TRUE(mlir::succeeded(second));
  EXPECT_EQ(text(second->module()), before);
  first->entry()->removeAttr("imvk.resource_plan");
  auto damaged = text(first->module());
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(compile(first->module())));
  EXPECT_EQ(text(first->module()), damaged);
}

TEST(Compilation, MissingEntriesFailWithoutMutatingTheSource) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  output(graph);
  auto before = text(graph.module());
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(compile(graph.module(), {"missing"})));
  EXPECT_TRUE(mlir::failed(compile(graph.module(), {""})));
  EXPECT_EQ(text(graph.module()), before);
}

TEST(Compilation, RepresentableFormatsStillRequireRuntimeSupport) {
  // Undefined, stencil, depth/stencil, BC1 and two-plane 4:2:0 all have valid
  // format constants, but cannot currently back materialized graph images.
  for (uint32_t format : {0u, 127u, 130u, 131u, 1000156003u}) {
    SCOPED_TRACE(format);
    mlir::MLIRContext context;
    ir::GraphBuilder graph(context);
    auto image =
        graph.makeImage(graph.extent({16, 16, 1}), graph.format(format));
    ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"image", image}})));
    std::string diagnostic;
    mlir::ScopedDiagnosticHandler handler(
        &context, [&](mlir::Diagnostic &message) {
          llvm::raw_string_ostream stream(diagnostic);
          message.print(stream);
          return mlir::success();
        });
    EXPECT_TRUE(mlir::failed(compile(graph.module())));
    EXPECT_NE(
        diagnostic.find(
            "format must be uncompressed single-plane color or pure depth"),
        std::string::npos)
        << diagnostic;
  }
}
mlir::Value executionImage(ir::GraphBuilder &source) {
  auto contract = ir::WorkloadContract{
      ir::WorkloadKind::render, {}, {ir::colorAttachment()}, {0}};
  auto declaration = source.declareWorkload("clear", contract);
  return source
      .call(*declaration,
            source.makeImage(source.extent({4, 4, 1}), source.format(37)))
      ->front();
}
TEST(Compilation, ReadbackPlanPreservesSourceAndRoundtrips) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto image = executionImage(source);
  auto readback = source.readbackImage(image);
  ir::WorkloadContract host{ir::WorkloadKind::host,
                            {ir::HostValueKind::integer},
                            {},
                            {},
                            {ir::HostValueKind::readback}};
  auto declaration = source.declareWorkload("decode", host);
  ASSERT_TRUE(mlir::succeeded(source.call(*declaration, readback)));
  auto before = text(source.module());
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(before, &context);
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*parsed)));
  auto compiled = compile(source.module());
  ASSERT_TRUE(mlir::succeeded(compiled));
  EXPECT_EQ(text(source.module()), before);
  auto plan = ir::readExecutionPlan(compiled->entry());
  ASSERT_TRUE(mlir::succeeded(plan));
  unsigned cuts = 0, waits = 0;
  for (const auto &step : *plan) {
    cuts += step.submitAfter;
    waits += !step.waits.empty();
  }
  EXPECT_EQ(cuts, 1u);
  EXPECT_EQ(waits, 1u);
  auto repeated = compile(compiled->module());
  ASSERT_TRUE(mlir::succeeded(repeated));
  compiled->entry()->setAttr("imvk.execution_plan",
                             source.builder().getArrayAttr({}));
  EXPECT_TRUE(mlir::failed(ir::verifyExecutionPlan(compiled->entry())));
  EXPECT_TRUE(mlir::failed(compile(compiled->module())));
}
TEST(Compilation, ReadbackRejectsUndefinedPixelsAndHostResults) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  source.readbackImage(
      source.makeImage(source.extent({4, 4, 1}), source.format(37)));
  EXPECT_TRUE(mlir::failed(compile(source.module())));
  ir::WorkloadContract invalid{
      ir::WorkloadKind::host, {ir::HostValueKind::readback}, {}, {}};
  EXPECT_TRUE(ir::invalidContract(invalid).has_value());
}
TEST(Compilation, PerformanceCutsAreOptInAndDoNotSplitPresentedStorage) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto image = executionImage(source);
  ASSERT_TRUE(mlir::succeeded(source.setOutputs({{"image", image, true}})));
  auto ordinary = compile(source.module());
  ASSERT_TRUE(mlir::succeeded(ordinary));
  auto unsplit = ir::readExecutionPlan(ordinary->entry());
  ASSERT_TRUE(mlir::succeeded(unsplit));
  for (const auto &step : *unsplit)
    EXPECT_FALSE(step.submitAfter);
  CompileOptions options;
  options.maxGpuWorkloadsPerBatch = 1;
  auto split = compile(source.module(), options);
  ASSERT_TRUE(mlir::succeeded(split));
  auto plan = ir::readExecutionPlan(split->entry());
  ASSERT_TRUE(mlir::succeeded(plan));
  bool cut = false, presented = false;
  for (const auto &step : *plan) {
    cut |= step.submitAfter;
    if (step.final) {
      presented = true;
      EXPECT_FALSE(step.submitAfter);
    }
  }
  EXPECT_TRUE(cut);
  EXPECT_TRUE(presented);
  for (auto invalid : {mlir::Attribute(source.builder().getStringAttr("1")),
                       mlir::Attribute(source.builder().getI32IntegerAttr(1)),
                       mlir::Attribute(source.builder().getI64IntegerAttr(-1)),
                       mlir::Attribute(source.builder().getIntegerAttr(
                           source.builder().getIntegerType(128), 1))}) {
    source.entry()->setAttr("imvk.batch_budget", invalid);
    EXPECT_TRUE(mlir::failed(compile(source.module())));
  }
}
} // namespace
} // namespace imvk::graph
