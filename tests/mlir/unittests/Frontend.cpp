#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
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

TEST(Frontend, DuplicatePresentedOutputsLeaveThePreviousSignatureIntact) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = graph.makeImage(graph.extent({16, 16, 1}), graph.format(37));
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"color", image, true}})));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(
      mlir::failed(graph.setOutputs({{"a", image, true}, {"b", image, true}})));
  EXPECT_EQ(graph.entry().getNumResults(), 1u);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(graph.module())));
}

TEST(Frontend, DefaultRenderComputeModuleRoundTripsAndCompilesWithoutRegistry) {
  std::string text;
  {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto main = graph.declareWorkload(
        "scene.Main", {WorkloadKind::render,
                       {},
                       {colorAttachment(), depthAttachment(), sampledImage()},
                       {0, 1}});
    auto offscreen = graph.declareWorkload(
        "scene.Offscreen",
        {WorkloadKind::render, {}, {colorAttachment()}, {0}});
    auto compute = graph.declareWorkload("compute.shuffle", writer());
    auto surface = graph.declareWorkload(
        "surface.format", {WorkloadKind::host, HostResultKind::format, {}, {}});
    ASSERT_TRUE(mlir::succeeded(main));
    ASSERT_TRUE(mlir::succeeded(offscreen));
    ASSERT_TRUE(mlir::succeeded(compute));
    ASSERT_TRUE(mlir::succeeded(surface));
    auto format = graph.call(*surface);
    ASSERT_TRUE(mlir::succeeded(format));
    auto screen = graph.screenExtent();
    auto color =
        graph.assumeCompatibleFormat(graph.makeImage(screen, format->front()));
    auto depth = graph.makeImage(screen, graph.format(126)); // D32_SFLOAT
    auto textureImage =
        graph.makeImage(screen, graph.format(37)); // RGBA8_UNORM
    auto renderedTexture = graph.call(*offscreen, textureImage);
    ASSERT_TRUE(mlir::succeeded(renderedTexture));
    auto texture = graph.call(*compute, *renderedTexture);
    ASSERT_TRUE(mlir::succeeded(texture));
    auto rendered = graph.call(*main, {color, depth, texture->front()});
    ASSERT_TRUE(mlir::succeeded(rendered));
    ASSERT_TRUE(mlir::succeeded(graph.setOutputs(
        {{"color", graph.assumeCompatibleFormat(rendered->front()), true},
         {"texture", texture->front()}})));
    llvm::raw_string_ostream stream(text);
    graph.module().print(stream);
  }
  mlir::MLIRContext context;
  context.getOrLoadDialect<ImvkDialect>();
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  ASSERT_TRUE(parsed);
  auto compiled = graph::compile(*parsed);
  ASSERT_TRUE(mlir::succeeded(compiled));
  auto entry = compiled->entry();
  EXPECT_EQ(entry.getResultAttrOfType<mlir::StringAttr>(0, "imvk.export_name")
                .getValue(),
            "color");
  EXPECT_EQ(entry.getResultAttrOfType<mlir::StringAttr>(1, "imvk.export_name")
                .getValue(),
            "texture");
  auto resources = readResourcePlan(entry);
  ASSERT_TRUE(mlir::succeeded(resources));
  unsigned presented = 0;
  for (const auto &resource : *resources) {
    if (!resource.presented)
      continue;
    ++presented;
    EXPECT_EQ(resource.usage & 0xCu,
              0u); // no sampled/storage descriptors on the swapchain
  }
  EXPECT_EQ(presented, 1u);
  auto returned =
      mlir::cast<mlir::func::ReturnOp>(entry.getBody().front().getTerminator());
  auto colorStorage = storageId(returned.getOperand(0));
  auto textureStorage = storageId(returned.getOperand(1));
  ASSERT_TRUE(mlir::succeeded(colorStorage));
  ASSERT_TRUE(mlir::succeeded(textureStorage));
  EXPECT_NE(*colorStorage, *textureStorage);
  EXPECT_TRUE(compiled->module().lookupSymbol<ExternOp>("surface.format"));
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
