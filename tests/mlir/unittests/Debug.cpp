#include "imvk/graph/Support/Debug.hpp"
#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include <gtest/gtest.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/Parser/Parser.h>

namespace imvk::graph::debug {
namespace {
std::string_view line(const std::string &text, unsigned number) {
  std::string_view result(text);
  for (unsigned i = 1; i < number; ++i) {
    auto newline = result.find('\n');
    if (newline == std::string_view::npos)
      return {};
    result.remove_prefix(newline + 1);
  }
  return result.substr(0, result.find('\n'));
}
TEST(GraphDebug, PrintedLocationsMatchPlainIRAndKeepDetachedData) {
  Compilation inspection;
  {
    mlir::MLIRContext context;
    ir::GraphBuilder builder(context);
    auto image =
        builder.makeImage(builder.extent({16, 8, 1}), builder.format(37));
    ASSERT_TRUE(mlir::succeeded(builder.setOutputs({{"image", image}})));
    ir::editor::GraphDraft draft(builder.module());
    auto committed = draft.commit();
    ASSERT_TRUE(mlir::succeeded(committed));
    auto listing = source(**committed);
    EXPECT_EQ(listing.nodes.size(), draft.nodes().size());
    for (const auto &node : draft.nodes()) {
      ASSERT_TRUE(listing.nodes.contains(node.id));
      const auto &position = listing.nodes.at(node.id);
      EXPECT_GT(position.column, 0u);
      EXPECT_NE(line(listing.text, position.line).find(node.operation),
                std::string_view::npos);
    }
    EXPECT_TRUE(
        mlir::parseSourceString<mlir::ModuleOp>(listing.text, &context));
    auto compiled = graph::compile(**committed);
    ASSERT_TRUE(mlir::succeeded(compiled));
    inspection = inspect(compiled->module());
  }
  ASSERT_FALSE(inspection.nodes.empty());
  for (const auto &node : inspection.nodes) {
    EXPECT_NE(line(inspection.ir.text, node.position.line).find(node.operation),
              std::string_view::npos);
    EXPECT_FALSE(node.detail.empty());
  }
  ASSERT_EQ(inspection.resources.size(), 1u);
  EXPECT_EQ(inspection.resources[0].estimatedBytes, 16u * 8 * 4);
  EXPECT_EQ(inspection.knownOwnedBytes, 16u * 8 * 4);
}
TEST(GraphDebug, CompiledPinsKeepWorkloadSemanticsAndDetachedTypeInformation) {
  Compilation inspection;
  {
    mlir::MLIRContext context;
    ir::GraphBuilder source(context);
    auto image = [&] {
      return source.makeImage(source.extent({16, 8, 1}), source.format(37));
    };
    auto a = image(), b = image(), sampled = image();
    auto external = source.declareWorkload(
        "semantic", {ir::WorkloadKind::compute,
                     {},
                     {ir::storageImage(true), ir::storageImage(true),
                      ir::sampledImage(0x20)},
                     {1, 0}});
    ASSERT_TRUE(mlir::succeeded(external));
    auto outputs = source.call(*external, {a, b, sampled});
    ASSERT_TRUE(mlir::succeeded(outputs));
    ASSERT_TRUE(mlir::succeeded(
        source.setOutputs({{"a", (*outputs)[1]}, {"b", (*outputs)[0]}})));
    auto compiled = graph::compile(source.module());
    ASSERT_TRUE(mlir::succeeded(compiled));
    inspection = inspect(compiled->module());
  }
  bool found = false;
  for (const auto &node : inspection.nodes) {
    for (const auto &pin : node.inputs) {
      EXPECT_FALSE(pin.type.empty());
      EXPECT_EQ(pin.label.find(pin.type), std::string::npos);
      if (pin.storage) {
        EXPECT_EQ(pin.kind, ValueKind::image);
        EXPECT_NE(pin.label.find("[S" + std::to_string(*pin.storage) + "]"),
                  std::string::npos);
      }
    }
    if (node.operation == "imvk.make_image") {
      EXPECT_EQ(node.inputs[0].kind, ValueKind::extent);
      EXPECT_EQ(node.inputs[1].kind, ValueKind::format);
      EXPECT_EQ(node.inputs[2].kind, ValueKind::integer);
      EXPECT_EQ(node.inputs[4].kind, ValueKind::imageKind);
    }
    if (node.operation != "imvk.compute_pass")
      continue;
    found = true;
    auto semantic = [](const Pin &pin) {
      return pin.label.substr(0, pin.label.find(" [S"));
    };
    EXPECT_EQ(semantic(node.inputs[0]), "Storage image 0");
    EXPECT_EQ(semantic(node.inputs[1]), "Storage image 1");
    EXPECT_EQ(semantic(node.inputs[2]), "Sampled image");
    EXPECT_EQ(semantic(node.outputs[0]), "Storage image 1");
    EXPECT_EQ(semantic(node.outputs[1]), "Storage image 0");
    EXPECT_EQ(node.outputs[0].storage, node.inputs[1].storage);
    EXPECT_EQ(node.outputs[1].storage, node.inputs[0].storage);
  }
  EXPECT_TRUE(found);
}
TEST(GraphDebug, IncompleteInputDiagnosticMapsToExactDraftNode) {
  mlir::MLIRContext context;
  ir::GraphBuilder builder(context);
  auto image = builder.makeImage(builder.extent({8, 8, 1}), builder.format(37));
  ASSERT_TRUE(mlir::succeeded(builder.setOutputs({{"image", image}})));
  ir::editor::GraphDraft draft(builder.module());
  uint64_t imageID = 0;
  for (const auto &node : draft.nodes())
    if (node.is<ir::MakeImageOp>())
      imageID = node.id;
  ASSERT_NE(imageID, 0u);
  draft.disconnect(imageID, 1);
  auto listing = source(draft);
  EXPECT_NE(
      line(listing.text, listing.nodes.at(imageID).line).find("%missing_"),
      std::string_view::npos);
  bool diagnosed = false;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &diagnostic) {
        EXPECT_EQ(sourceNode(diagnostic.getLocation()), imageID);
        std::string message;
        llvm::raw_string_ostream stream(message);
        diagnostic.print(stream);
        EXPECT_NE(message.find("disconnected operand 1"), std::string::npos);
        diagnosed = true;
        return mlir::success();
      });
  EXPECT_TRUE(mlir::failed(draft.commit()));
  EXPECT_TRUE(diagnosed);
}
TEST(GraphDebug, InvalidCompleteSourceIsCapturedBeforeVerification) {
  mlir::MLIRContext context;
  ir::GraphBuilder builder(context);
  auto image = builder.makeImage(builder.extent({8, 8, 1}), builder.format(37));
  ASSERT_TRUE(mlir::succeeded(builder.setOutputs({{"image", image}})));
  ir::editor::GraphDraft draft(builder.module());
  uint64_t formatID = 0;
  for (const auto &node : draft.nodes())
    if (node.is<ir::FormatOp>())
      formatID = node.id;
  ASSERT_NE(formatID, 0u);
  draft.find(formatID)->attributes.set(
      "value", mlir::StringAttr::get(&context, "invalid"));
  Source attempted;
  bool diagnosed = false;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &diagnostic) {
        if (diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error) {
          EXPECT_EQ(sourceNode(diagnostic.getLocation()), formatID);
          EXPECT_TRUE(attempted.nodes.contains(formatID));
          EXPECT_NE(line(attempted.text, attempted.nodes.at(formatID).line)
                        .find("imvk.format"),
                    std::string_view::npos);
          diagnosed = true;
        }
        return mlir::success();
      });
  EXPECT_TRUE(mlir::failed(draft.commit(
      [&](mlir::ModuleOp module) { attempted = source(module); })));
  EXPECT_TRUE(diagnosed);
}
TEST(GraphDebug, LoweredConversionRetainsSourceProvenanceAndDistinctKind) {
  mlir::MLIRContext context;
  ir::GraphBuilder builder(context);
  auto image = builder.makeImage(builder.extent({8, 8, 1}), builder.format(37));
  auto writer = builder.declareWorkload(
      "writer", {ir::WorkloadKind::compute, {}, {ir::storageImage(true)}, {0}});
  ASSERT_TRUE(mlir::succeeded(writer));
  auto written = builder.call(*writer, image);
  ASSERT_TRUE(mlir::succeeded(written));
  auto converted = builder.convertFormat(written->front(), builder.format(44));
  ASSERT_TRUE(mlir::succeeded(builder.setOutputs({{"image", converted}})));
  ir::editor::GraphDraft draft(builder.module());
  uint64_t conversionID = 0;
  for (const auto &node : draft.nodes())
    if (node.is<ir::ConvertFormatOp>())
      conversionID = node.id;
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto compiled = graph::compile(**committed);
  ASSERT_TRUE(mlir::succeeded(compiled));
  auto data = inspect(compiled->module());
  ASSERT_EQ(data.blits, 1u);
  for (const auto &node : data.nodes)
    if (node.operation == "imvk.blit_image") {
      EXPECT_EQ(node.kind, NodeKind::transfer);
      EXPECT_TRUE(node.inserted);
      EXPECT_EQ(node.source, conversionID);
    }
}
TEST(GraphDebug, StorageAliasesBarriersTransfersAndMipEstimatesAgreeWithIR) {
  mlir::MLIRContext context;
  ir::GraphBuilder builder(context);
  auto image = builder.makeImage(builder.extent({8, 4, 1}), builder.format(37),
                                 builder.integer(2), builder.integer(3));
  auto copy = builder.copyImage(image, builder.cloneImage(image));
  ASSERT_TRUE(
      mlir::succeeded(builder.setOutputs({{"image", image}, {"copy", copy}})));
  ir::editor::GraphDraft draft(builder.module());
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto compiled = graph::compile(**committed);
  ASSERT_TRUE(mlir::succeeded(compiled));
  auto data = inspect(compiled->module());
  EXPECT_EQ(data.copies, 1u);
  EXPECT_GT(data.barriers, 0u);
  EXPECT_EQ(data.resources.size(), 2u);
  EXPECT_EQ(data.knownOwnedBytes, 2u * (8 * 4 + 4 * 2 + 2 * 1) * 2 * 4);
  EXPECT_GT(data.images, data.resources.size());
  for (const auto &edge : data.edges) {
    ASSERT_LT(edge.producer, edge.consumer);
    ASSERT_LT(edge.consumer, data.nodes.size());
    EXPECT_EQ(data.nodes[edge.producer].outputs[edge.result].storage,
              data.nodes[edge.consumer].inputs[edge.operand].storage);
  }
  for (const auto &node : data.nodes)
    if (node.kind == NodeKind::barrier) {
      EXPECT_TRUE(node.inserted);
      EXPECT_NE(node.source, 0u);
      ASSERT_EQ(node.inputs.size(), node.outputs.size());
      for (size_t i = 0; i < node.inputs.size(); ++i) {
        ASSERT_TRUE(node.inputs[i].scope);
        ASSERT_TRUE(node.outputs[i].scope);
        EXPECT_EQ(node.inputs[i].layout, node.inputs[i].scope->layout);
        EXPECT_EQ(node.outputs[i].layout, node.outputs[i].scope->layout);
        EXPECT_NE(node.inputs[i].scope->stages, 0u);
        EXPECT_EQ(node.inputs[i].storage, node.outputs[i].storage);
      }
    }
}
TEST(GraphDebug, ExternalAndDynamicImagesAreNotCountedAsKnownOwnedMemory) {
  mlir::MLIRContext context;
  ir::GraphBuilder builder(context);
  auto image = builder.makeImage(builder.screenExtent(), builder.format(37));
  auto dynamic = builder.makeImage(builder.screenExtent(), builder.format(37));
  ASSERT_TRUE(mlir::succeeded(
      builder.setOutputs({{"display", image, true}, {"dynamic", dynamic}})));
  auto compiled = graph::compile(builder.module());
  ASSERT_TRUE(mlir::succeeded(compiled));
  auto data = inspect(compiled->module());
  ASSERT_EQ(data.resources.size(), 2u);
  EXPECT_EQ(data.knownOwnedBytes, 0u);
  EXPECT_EQ(data.unknownOwnedResources, 1u);
  EXPECT_EQ(llvm::count_if(
                data.resources,
                [](const Resource &resource) { return resource.external; }),
            1);
}
} // namespace
} // namespace imvk::graph::debug
