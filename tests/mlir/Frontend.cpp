#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/IR/ImvkDialect.hpp"
#include <gtest/gtest.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>

namespace imvk::ir {
namespace {
WorkloadContract writer() {
  return {WorkloadKind::compute, std::nullopt, {storageImage(true)}, {0}};
}
TEST(Frontend, NamedOffscreenWriterSurvivesSerializationAndContextDestruction) {
  std::string text;
  {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto declaration = graph.declareWorkload("compute.writer", writer());
    ASSERT_TRUE(mlir::succeeded(declaration));
    auto image = graph.makeImage(graph.extent({16, 1, 1}, ImageKind::threeD),
                                 graph.format(37));
    auto written = graph.call(*declaration, image);
    ASSERT_TRUE(mlir::succeeded(written));
    ASSERT_EQ(written->size(), 1u);
    ASSERT_TRUE(
        mlir::succeeded(graph.setOutputs({{"color", written->front()}})));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(graph.module())));
    llvm::raw_string_ostream stream(text);
    graph.module().print(stream);
  }
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  ASSERT_TRUE(parsed);
  auto declaration = parsed->lookupSymbol<ExternOp>("compute.writer");
  ASSERT_TRUE(declaration);
  auto contract = readContract(declaration);
  ASSERT_TRUE(mlir::succeeded(contract));
  EXPECT_EQ(*contract, writer());
  EXPECT_EQ(parsed->lookupSymbol<mlir::func::FuncOp>("frame")
                .getResultAttrOfType<mlir::StringAttr>(0, "imvk.export_name")
                .getValue(),
            "color");
}

TEST(Frontend, UpdatedResultUsesItsDeclaredInputPosition) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  WorkloadContract contract{
      WorkloadKind::compute,
      std::nullopt,
      {sampledImage(0x20), storageImage(), storageImage(true)},
      {2}};
  auto declaration = graph.declareWorkload("compute.sparse", contract);
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto targetExtent = graph.extent({4, 4, 1});
  auto source = graph.makeImage(graph.extent({16, 16, 1}), graph.format(37));
  auto readOnly = graph.makeImage(graph.extent({8, 8, 1}), graph.format(37));
  auto target = graph.makeImage(targetExtent, graph.format(37));
  auto results = graph.call(*declaration, {source, readOnly, target});
  ASSERT_TRUE(mlir::succeeded(results));
  auto call = mlir::cast<ComputePassOp>(results->front().getDefiningOp());
  EXPECT_EQ(call.getUpdatedOperand(0), 2);
  EXPECT_EQ(call.getImageMetadata(0).extent, targetExtent.components);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(graph.module())));
}

TEST(Frontend, SymbolInterfacesResolveAndRenameBodylessWorkloads) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto declaration = graph.declareWorkload("compute.before", writer());
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto image = graph.makeImage(graph.extent({16, 16, 1}), graph.format(37));
  auto results = graph.call(*declaration, image);
  ASSERT_TRUE(mlir::succeeded(results));
  auto call =
      mlir::cast<mlir::CallOpInterface>(results->front().getDefiningOp());
  EXPECT_EQ(call.resolveCallable(), declaration->getOperation());
  EXPECT_EQ(mlir::cast<mlir::CallableOpInterface>(declaration->getOperation())
                .getCallableRegion(),
            nullptr);
  auto renamed = mlir::StringAttr::get(&context, "compute.after");
  ASSERT_TRUE(mlir::succeeded(mlir::SymbolTable::replaceAllSymbolUses(
      declaration->getSymNameAttr(), renamed, graph.module())));
  declaration->setSymNameAttr(renamed);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(graph.module())));
  EXPECT_EQ(
      mlir::cast<ComputePassOp>(results->front().getDefiningOp()).getCallee(),
      "compute.after");
}

TEST(Frontend, InvalidDeclarationDoesNotMutateTheModule) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  auto contract = writer();
  contract.resultBindings.clear();
  EXPECT_TRUE(mlir::failed(graph.declareWorkload("bad.writer", contract)));
  EXPECT_EQ(graph.module().lookupSymbol("bad.writer"), nullptr);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(graph.module())));
}
} // namespace
} // namespace imvk::ir
