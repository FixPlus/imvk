#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/IR/Draft.hpp"
#include "imvk/graph/IR/ImvkDialect.hpp"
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
  source.present(source.assumeCompatibleFormat(shuffled->front()));
  ASSERT_TRUE(
      mlir::succeeded(source.setOutputs({{"color", shuffled->front()}})));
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
      {ir::WorkloadKind::host, ir::HostResultKind::integer, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(draft.addDeclaration(*declaration)));
}
} // namespace
} // namespace imvk::ir::editor
