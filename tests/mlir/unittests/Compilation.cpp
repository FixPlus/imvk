#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <gtest/gtest.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Diagnostics.h>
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
} // namespace
} // namespace imvk::graph
