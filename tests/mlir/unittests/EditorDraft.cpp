#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/Support/Draft.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <gtest/gtest.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/Parser/Parser.h>

namespace imvk::ir::editor {
namespace {
EditorID imageNode(const GraphDraft &draft) {
  for (const auto &node : draft.nodes())
    if (node.is<ir::MakeImageOp>())
      return node.id;
  return 0;
}
void output(ir::GraphBuilder &source) {
  auto image = source.makeImage(source.extent({16, 8, 1}), source.format(37));
  ASSERT_TRUE(mlir::succeeded(source.setOutputs({{"color", image}})));
}
TEST(EditorDraft, SourceDestructionAndRoundTripPreserveStableIDs) {
  mlir::MLIRContext context;
  std::optional<GraphDraft> draft;
  {
    ir::GraphBuilder source(context);
    output(source);
    draft.emplace(source.module());
  }
  auto committed = draft->commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
  std::string text;
  llvm::raw_string_ostream stream(text);
  (*committed)->print(stream);
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  ASSERT_TRUE(parsed);
  GraphDraft reopened(*parsed);
  ASSERT_EQ(reopened.nodes().size(), draft->nodes().size());
  for (auto [old, current] : llvm::zip(draft->nodes(), reopened.nodes())) {
    EXPECT_EQ(old.id, current.id);
    EXPECT_EQ(old.operation, current.operation);
    EXPECT_EQ(old.inputs, current.inputs);
  }
}
TEST(EditorDraft, DisconnectionsStayOutsideExecutableIRAndReconnectByType) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  output(source);
  GraphDraft draft(source.module());
  auto id = imageNode(draft);
  auto *node = draft.find(id);
  ASSERT_NE(node, nullptr);
  auto format = *node->inputs[1];
  auto extent = *node->inputs[0];
  draft.disconnect(id, 1);
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(draft.commit()));
  EXPECT_FALSE(draft.connect(id, 1, extent));
  EXPECT_TRUE(draft.connect(id, 1, format));
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
}
TEST(EditorDraft, VariadicReturnsResizeResultsAndPreserveResultAttributes) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto image = source.makeImage(source.extent({16, 8, 1}), source.format(37));
  auto clone = source.cloneImage(image);
  ASSERT_TRUE(mlir::succeeded(
      source.setOutputs({{"output0", image}, {"color", clone, true}})));
  GraphDraft draft(source.module());
  auto id = draft.nodes().back().id;
  auto first = *draft.find(id)->inputs[0];
  auto second = *draft.find(id)->inputs[1];
  EXPECT_EQ(draft.find(id)->variadicInputType(), image.getType());
  EXPECT_FALSE(draft.find(first.node)->variadicInputType());
  EXPECT_FALSE(draft.connect(id, 3, first)); // No gaps.
  EXPECT_FALSE(draft.connect(id, 2, *draft.find(first.node)->inputs[0]));
  EXPECT_FALSE(draft.connect(first.node, 5, first)); // Fixed arity.
  ASSERT_EQ(draft.find(id)->inputs.size(), 2u);
  ASSERT_TRUE(draft.connect(id, 2, first));
  ASSERT_TRUE(draft.connect(id, 3, second));
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto entry = (*committed)->lookupSymbol<mlir::func::FuncOp>("frame");
  ASSERT_EQ(entry.getNumResults(), 4u);
  EXPECT_EQ(entry.getResultAttrOfType<mlir::StringAttr>(2, "imvk.export_name")
                .getValue(),
            "output1");
  EXPECT_EQ(entry.getResultAttrOfType<mlir::StringAttr>(3, "imvk.export_name")
                .getValue(),
            "output2");
  EXPECT_TRUE(entry.getResultAttr(1, "imvk.presented"));
  EXPECT_FALSE(entry.getResultAttr(2, "imvk.presented"));
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
  EXPECT_EQ(source.entry().getNumResults(), 2u);

  // Removing the first input shifts attributes together with their values.
  draft.disconnect(id, 0);
  ASSERT_EQ(draft.find(id)->inputs.size(), 3u);
  EXPECT_EQ(draft.find(id)->inputs[0], second);
  EXPECT_EQ(draft.find(id)->operandTypes.size(), 3u);
  committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  entry = (*committed)->lookupSymbol<mlir::func::FuncOp>("frame");
  ASSERT_EQ(entry.getNumResults(), 3u);
  EXPECT_EQ(entry.getResultAttrOfType<mlir::StringAttr>(0, "imvk.export_name")
                .getValue(),
            "color");
  EXPECT_TRUE(entry.getResultAttr(0, "imvk.presented"));
  GraphDraft reopened(**committed);
  EXPECT_EQ(reopened.find(id)->inputs, draft.find(id)->inputs);
  EXPECT_TRUE(mlir::succeeded(reopened.commit()));

  // Removing the presented result is valid, including removing every result.
  draft.disconnect(id, 0);
  draft.disconnect(id, 1);
  draft.disconnect(id, 0);
  EXPECT_TRUE(draft.find(id)->inputs.empty());
  committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  entry = (*committed)->lookupSymbol<mlir::func::FuncOp>("frame");
  EXPECT_EQ(entry.getNumResults(), 0u);
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
  EXPECT_TRUE(draft.connect(id, 0, first));
  EXPECT_TRUE(mlir::succeeded(draft.commit()));
}
TEST(EditorDraft, DeletingProducerRemovesAllOfItsVariadicInputs) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto image = source.makeImage(source.extent({16, 8, 1}), source.format(37));
  auto clone = source.cloneImage(image);
  ASSERT_TRUE(mlir::succeeded(source.setOutputs(
      {{"first", clone}, {"keep", image, true}, {"last", clone}})));
  GraphDraft draft(source.module());
  auto id = draft.nodes().back().id;
  auto removed = draft.find(id)->inputs[0]->node;
  auto kept = draft.find(id)->inputs[1];
  ASSERT_TRUE(draft.erase(removed));
  ASSERT_EQ(draft.find(id)->inputs.size(), 1u);
  EXPECT_EQ(draft.find(id)->inputs[0], kept);
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto entry = (*committed)->lookupSymbol<mlir::func::FuncOp>("frame");
  EXPECT_TRUE(entry.getResultAttr(0, "imvk.presented"));
  EXPECT_EQ(entry.getResultAttrOfType<mlir::StringAttr>(0, "imvk.export_name")
                .getValue(),
            "keep");
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
}
TEST(EditorDraft, OutputNamesAndPresentationCanBeEditedAndRoundTripped) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto image = source.makeImage(source.extent({16, 8, 1}), source.format(37));
  auto clone = source.cloneImage(image);
  ASSERT_TRUE(mlir::succeeded(
      source.setOutputs({{"color", image, true}, {"texture", clone}})));
  GraphDraft draft(source.module());
  auto returned = draft.nodes().back().id;
  EXPECT_EQ(draft.outputName(0), "color");
  EXPECT_EQ(draft.presentedOutput(), 0u);
  EXPECT_TRUE(draft.outputName(2).empty());
  EXPECT_FALSE(draft.renameOutput(0, ""));
  EXPECT_FALSE(draft.renameOutput(0, "texture"));
  EXPECT_FALSE(draft.renameOutput(2, "missing"));
  EXPECT_EQ(draft.outputName(0), "color");
  EXPECT_FALSE(draft.setPresentedOutput(2));
  EXPECT_EQ(draft.presentedOutput(), 0u);
  std::string name(300, 'x');
  ASSERT_TRUE(draft.renameOutput(1, name));
  ASSERT_TRUE(draft.setPresentedOutput(1));
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto entry = (*committed)->lookupSymbol<mlir::func::FuncOp>("frame");
  EXPECT_FALSE(entry.getResultAttr(0, "imvk.presented"));
  EXPECT_TRUE(entry.getResultAttr(1, "imvk.presented"));
  EXPECT_EQ(entry.getResultAttrOfType<mlir::StringAttr>(1, "imvk.export_name")
                .getValue(),
            name);
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
  std::string text;
  llvm::raw_string_ostream stream(text);
  (*committed)->print(stream);
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  ASSERT_TRUE(parsed);
  GraphDraft reopened(*parsed);
  EXPECT_EQ(reopened.outputName(1), name);
  EXPECT_EQ(reopened.presentedOutput(), 1u);
  // Attributes and the selected image must follow the surviving input.
  reopened.disconnect(returned, 0);
  EXPECT_EQ(reopened.outputName(0), name);
  EXPECT_EQ(reopened.presentedOutput(), 0u);
  ASSERT_TRUE(reopened.setPresentedOutput(std::nullopt));
  EXPECT_FALSE(reopened.presentedOutput());
  EXPECT_TRUE(mlir::succeeded(reopened.commit()));
  EXPECT_EQ(source.entry()
                .getResultAttrOfType<mlir::StringAttr>(1, "imvk.export_name")
                .getValue(),
            "texture");
  EXPECT_TRUE(source.entry().getResultAttr(0, "imvk.presented"));
}
TEST(EditorDraft, CyclesFailBeforeCompilation) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto original =
      source.makeImage(source.extent({16, 8, 1}), source.format(37));
  auto cloned = source.cloneImage(original);
  auto copied = source.copyImage(original, cloned);
  ASSERT_TRUE(mlir::succeeded(source.setOutputs({{"color", copied}})));
  GraphDraft draft(source.module());
  EditorID cloneID = 0, copyID = 0;
  for (const auto &node : draft.nodes()) {
    if (node.is<ir::CloneImageOp>())
      cloneID = node.id;
    if (node.is<ir::CopyImageOp>())
      copyID = node.id;
  }
  ASSERT_NE(cloneID, 0u);
  ASSERT_NE(copyID, 0u);
  EXPECT_TRUE(draft.connect(cloneID, 0, {copyID, 0}));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(draft.commit()));
}
TEST(EditorDraft, ConnectionsCannotReverseObservableOperationOrder) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto extent = source.extent({16, 8, 1});
  auto format = source.format(37);
  auto a = source.makeImage(extent, format),
       b = source.makeImage(extent, format);
  auto c = source.makeImage(extent, format),
       d = source.makeImage(extent, format);
  auto first = source.copyImage(a, b);
  source.copyImage(c, d);
  ASSERT_TRUE(mlir::succeeded(source.setOutputs({{"color", first}})));
  GraphDraft draft(source.module());
  std::vector<EditorID> copies;
  for (const auto &node : draft.nodes())
    if (node.is<ir::CopyImageOp>())
      copies.push_back(node.id);
  ASSERT_EQ(copies.size(), 2u);
  // The second copy has no SSA dependency on the first. This connection would
  // be a DAG if the editor were allowed to reverse their observable order.
  EXPECT_TRUE(draft.connect(copies[0], 0, {copies[1], 0}));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(draft.commit()));
}
TEST(EditorDraft, NewComputePassesCanBeInsertedBeforeExistingEffects) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto render = source.declareWorkload(
      "scene.Offscreen",
      {ir::WorkloadKind::render, {}, {ir::colorAttachment()}, {0}});
  auto shuffle = source.declareWorkload(
      "compute.channel_shuffle",
      {ir::WorkloadKind::compute, {}, {ir::storageImage(true)}, {0}});
  ASSERT_TRUE(mlir::succeeded(render));
  ASSERT_TRUE(mlir::succeeded(shuffle));
  auto image = source.makeImage(source.extent({16, 8, 1}), source.format(37));
  auto rendered = source.call(*render, image);
  ASSERT_TRUE(mlir::succeeded(rendered));
  auto shuffled = source.call(*shuffle, *rendered);
  ASSERT_TRUE(mlir::succeeded(shuffled));
  ASSERT_TRUE(mlir::succeeded(source.setOutputs(
      {{"color", source.assumeCompatibleFormat(shuffled->front()), true}})));
  GraphDraft draft(source.module());
  auto *original = shuffled->front().getDefiningOp();
  EditorID originalID = 0;
  for (const auto &node : draft.nodes())
    if (node.is<ir::ComputePassOp>())
      originalID = node.id;
  ASSERT_NE(originalID, 0u);
  auto input = *draft.find(originalID)->inputs.front();
  auto inserted = draft.append(*original);
  ASSERT_TRUE(draft.connect(inserted, 0, input));
  ASSERT_TRUE(draft.connect(originalID, 0, {inserted, 0}));
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));

  // Insert another pass ahead of both: creation order must not constrain the
  // new effects, and committing must not freeze their order in this draft.
  auto earlier = draft.append(*original);
  ASSERT_TRUE(draft.connect(earlier, 0, input));
  ASSERT_TRUE(draft.connect(inserted, 0, {earlier, 0}));
  committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto entry = (*committed)->lookupSymbol<mlir::func::FuncOp>("frame");
  std::vector<EditorID> computeIDs;
  for (auto call : entry.getOps<ir::ComputePassOp>())
    computeIDs.push_back(
        call->getAttrOfType<mlir::IntegerAttr>("imvk.editor_id").getInt());
  EXPECT_EQ(computeIDs, (std::vector<EditorID>{earlier, inserted, originalID}));
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
  GraphDraft reopened(**committed);
  EXPECT_TRUE(mlir::succeeded(reopened.commit()));

  // A real cycle involving an appended effect must still be rejected.
  ASSERT_TRUE(draft.connect(earlier, 0, {originalID, 0}));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(draft.commit()));
}
TEST(EditorDraft, ConstantEditsCompileWithoutChangingTheOriginalSource) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  output(source);
  GraphDraft draft(source.module());
  auto id = imageNode(draft);
  auto extentID = draft.find(id)->inputs.front()->node;
  auto *extent = draft.find(extentID);
  ASSERT_TRUE(extent->is<mlir::arith::ConstantOp>());
  extent->attributes.set(
      "value", mlir::DenseIntElementsAttr::get(
                   mlir::cast<mlir::ShapedType>(extent->resultTypes.front()),
                   llvm::ArrayRef<int32_t>{32, 8, 1}));
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  auto compiled = graph::compile(**committed);
  ASSERT_TRUE(mlir::succeeded(compiled));
  auto resources = ir::readResourcePlan(compiled->entry());
  ASSERT_TRUE(mlir::succeeded(resources));
  EXPECT_EQ(
      ir::constantExtent(ir::imageMetadata(resources->front().root).extent),
      (std::array<uint32_t, 3>{32, 8, 1}));
  auto original = *source.entry().getOps<ir::MakeImageOp>().begin();
  EXPECT_EQ(ir::constantExtent(original.getExtent()),
            (std::array<uint32_t, 3>{16, 8, 1}));
}
TEST(EditorDraft, NewDisconnectedNodesAndDeletionDoNotCorruptTheSource) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  output(source);
  GraphDraft draft(source.module());
  auto image = *source.entry().getOps<ir::MakeImageOp>().begin();
  auto id = draft.append(*image.getOperation());
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(draft.commit()));
  EXPECT_TRUE(draft.erase(id));
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
  EXPECT_TRUE(mlir::succeeded(graph::compile(source.module())));
  EXPECT_FALSE(draft.erase(draft.nodes().back().id));
}
TEST(EditorDraft, NewNamedWorkloadsOwnTheirDeclarationAndKeepFullContracts) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  output(source);
  GraphDraft draft(source.module());
  {
    ir::GraphBuilder prototype(context);
    auto declaration = prototype.declareWorkload("new.command", {});
    ASSERT_TRUE(mlir::succeeded(declaration));
    auto call = prototype.call(*declaration);
    ASSERT_TRUE(mlir::succeeded(call));
    ASSERT_TRUE(mlir::succeeded(draft.addDeclaration(*declaration)));
    EXPECT_TRUE(mlir::succeeded(draft.addDeclaration(*declaration)));
    auto operation = *prototype.entry().getOps<ir::CommandCallOp>().begin();
    draft.append(*operation.getOperation());
  }
  auto description = draft.contract("new.command");
  ASSERT_TRUE(mlir::succeeded(description));
  EXPECT_EQ(*description, ir::WorkloadContract{});
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
  ir::GraphBuilder conflicting(context);
  auto declaration = conflicting.declareWorkload(
      "new.command",
      {ir::WorkloadKind::host, {ir::HostValueKind::integer}, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(draft.addDeclaration(*declaration)));
}
TEST(EditorDraft, BarrierInputsGrowAndRemoveMatchingResults) {
  mlir::MLIRContext context;
  ir::GraphBuilder source(context);
  auto a = source.makeImage(source.extent({16, 8, 1}), source.format(37));
  auto b = source.cloneImage(a);
  auto first = source.barrier(a, 0, 1);
  ASSERT_TRUE(mlir::succeeded(source.setOutputs({{"a", first}, {"b", b}})));
  GraphDraft draft(source.module());
  EditorID barrierID = 0, cloneID = 0, returnID = 0;
  for (const auto &node : draft.nodes()) {
    if (node.is<BarrierOp>())
      barrierID = node.id;
    if (node.is<CloneImageOp>())
      cloneID = node.id;
    if (node.terminator)
      returnID = node.id;
  }
  ASSERT_TRUE(barrierID && cloneID && returnID);
  ASSERT_TRUE(draft.connect(barrierID, 1, {cloneID, 0}));
  ASSERT_TRUE(draft.connect(returnID, 1, {barrierID, 1}));
  EXPECT_EQ(draft.find(barrierID)->resultTypes.size(), 2u);
  auto committed = draft.commit();
  ASSERT_TRUE(mlir::succeeded(committed));
  EXPECT_TRUE(mlir::succeeded(graph::compile(**committed)));
  draft.disconnect(barrierID, 0);
  EXPECT_EQ(draft.find(barrierID)->resultTypes.size(), 1u);
  EXPECT_FALSE(draft.find(returnID)->inputs[0]);
  EXPECT_EQ(draft.find(returnID)->inputs[1], (DraftPin{barrierID, 0}));
  ASSERT_TRUE(draft.connect(returnID, 0, {cloneID, 0}));
  EXPECT_TRUE(mlir::succeeded(draft.commit()));
}
} // namespace
} // namespace imvk::ir::editor
