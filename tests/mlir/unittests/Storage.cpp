#include "imvk/graph/Transforms/Storage.hpp"
#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Transforms/Execution.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include <gtest/gtest.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Pass/PassManager.h>
#include <vulkan/vulkan_core.h>

namespace imvk::ir {
namespace {
mlir::LogicalResult plan(GraphBuilder &graph, bool barriers = true,
                         bool final = true) {
  mlir::PassManager manager(graph.module().getContext());
  manager.enableVerifier(true);
  manager.addPass(createPlanImageStoragePass());
  if (barriers)
    manager.addPass(createPlanImageBarriersPass());
  if (barriers && final)
    manager.addPass(createVerifyMaterializablePass());
  return manager.run(graph.module());
}
mlir::Value fresh(GraphBuilder &graph, uint64_t layers = 1, uint64_t mips = 1) {
  return graph.makeImage(graph.extent({16, 16, 1}), graph.format(37),
                         graph.integer(layers), graph.integer(mips));
}
mlir::Value write(GraphBuilder &graph, mlir::Value image) {
  auto declaration = graph.declareWorkload(
      "writer", {WorkloadKind::compute, {}, {storageImage(true)}, {0}});
  EXPECT_TRUE(mlir::succeeded(declaration));
  auto result = graph.call(*declaration, image);
  EXPECT_TRUE(mlir::succeeded(result));
  return result->front();
}
void read(GraphBuilder &graph, mlir::Value image) {
  CommandContract binding;
  binding.use = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
  auto declaration = graph.declareWorkload(
      "reader", {WorkloadKind::command, {}, {binding}, {}});
  EXPECT_TRUE(mlir::succeeded(declaration));
  EXPECT_TRUE(mlir::succeeded(graph.call(*declaration, image)));
}
template <typename Op> size_t count(GraphBuilder &graph) {
  auto operations = graph.entry().getOps<Op>();
  return static_cast<size_t>(
      std::distance(operations.begin(), operations.end()));
}
std::string text(mlir::ModuleOp module) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  module.print(stream);
  return result;
}
mlir::LogicalResult combine(GraphBuilder &graph, bool verify = true) {
  mlir::PassManager manager(graph.module().getContext());
  manager.enableVerifier(verify);
  manager.addPass(createCombineImageBarriersPass());
  return manager.run(graph.module());
}
void expectStableBarrierPlan(GraphBuilder &graph) {
  EXPECT_TRUE(mlir::succeeded(mlir::verify(graph.module())));
  EXPECT_TRUE(mlir::succeeded(verifyBarrierPlan(graph.entry())));
  auto combined = text(graph.module());
  ASSERT_TRUE(mlir::succeeded(combine(graph)));
  EXPECT_EQ(text(graph.module()), combined);
}

TEST(Storage, UndefinedOldVersionEscapesWithoutAPixelCopy) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto original = fresh(graph);
  auto updated = write(graph, original);
  ASSERT_TRUE(
      mlir::succeeded(graph.setOutputs({{"old", original}, {"new", updated}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_NE(*storageId(original), *storageId(updated));
  EXPECT_EQ(count<CloneImageOp>(graph), 1u);
  EXPECT_EQ(count<CopyImageOp>(graph), 0u);
  EXPECT_EQ(readResourcePlan(graph.entry())->size(), 2u);
}

TEST(Storage, DefinedOldVersionEscapesWithACompleteMipAndLayerCopy) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto original = write(graph, fresh(graph, 3, 5));
  auto updated = write(graph, original);
  ASSERT_TRUE(
      mlir::succeeded(graph.setOutputs({{"old", original}, {"new", updated}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_NE(*storageId(original), *storageId(updated));
  ASSERT_EQ(count<CopyImageOp>(graph), 1u);
  auto copy = *graph.entry().getOps<CopyImageOp>().begin();
  auto metadata = imageMetadata(copy.getResult());
  EXPECT_EQ(constantUnsigned(metadata.layers), 3u);
  EXPECT_EQ(constantUnsigned(metadata.mips), 5u);
  EXPECT_EQ(*storageId(copy.getResult()), *storageId(updated));
  EXPECT_TRUE(mlir::succeeded(verifyStoragePlan(graph.entry())));
  EXPECT_TRUE(mlir::succeeded(verifyBarrierPlan(graph.entry())));
}

TEST(Storage, InterleavedReadersWritersAndExportsPreserveIndependentVersions) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto first = write(graph, fresh(graph));
  read(graph, first);
  auto second = write(graph, first);
  auto third = write(graph, second);
  read(graph, first);
  read(graph, second);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs(
      {{"first", first}, {"second", second}, {"third", third}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_NE(*storageId(first), *storageId(second));
  EXPECT_NE(*storageId(first), *storageId(third));
  EXPECT_NE(*storageId(second), *storageId(third));
  EXPECT_EQ(count<CloneImageOp>(graph), 2u);
  EXPECT_EQ(count<CopyImageOp>(graph), 2u);
}

TEST(Storage, IgnoredWriterResultsStillExecuteAndPreserveOlderReaders) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto original = write(graph, fresh(graph));
  write(graph, original);
  read(graph, original);
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_EQ(count<ComputePassOp>(graph), 2u);
  EXPECT_EQ(count<CloneImageOp>(graph), 1u);
  EXPECT_EQ(count<CopyImageOp>(graph), 1u);
}

TEST(Storage, DelayedReadbackUsesThePreservedContentsCurrentEpoch) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto original = write(graph, fresh(graph));
  auto updated = write(graph, original);
  auto snapshot =
      graph.readbackImage(original).getDefiningOp<ReadbackImageOp>();
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"updated", updated}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  ASSERT_EQ(count<CopyImageOp>(graph), 1u);
  auto copy = *graph.entry().getOps<CopyImageOp>().begin();
  auto state = copy.getSource().getDefiningOp<BarrierOp>();
  ASSERT_TRUE(state);
  EXPECT_EQ(snapshot.getOperand(), copy.getSource());
  EXPECT_EQ(*storageId(snapshot.getOperand()), *storageId(original));
  EXPECT_NE(*storageId(original), *storageId(updated));
  EXPECT_TRUE(mlir::succeeded(verifyImageStates(graph.entry())));

  // Physical layouts/scopes and ordinary dominance still accept this wiring.
  snapshot.setOperand(original);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(graph.module())));
  EXPECT_TRUE(mlir::succeeded(verifyStoragePlan(graph.entry())));
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &message) {
        llvm::raw_string_ostream stream(diagnostic);
        message.print(stream);
        return mlir::success();
      });
  EXPECT_TRUE(mlir::failed(verifyBarrierPlan(graph.entry())));
  EXPECT_NE(diagnostic.find("stale image state at operand 0 for storage 0"),
            std::string::npos)
      << diagnostic;
}

TEST(Storage, SameLayoutBarriersAdvanceEpochsAndCheckIncomingOperands) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto original = write(graph, fresh(graph));
  auto first = graph.barrier(original, VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  auto second = graph.barrier(first, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  auto snapshot = graph.readbackImage(first).getDefiningOp<ReadbackImageOp>();
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_EQ(snapshot.getOperand(), second);
  snapshot.setOperand(first);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(graph.module())));
  EXPECT_TRUE(mlir::succeeded(verifyStoragePlan(graph.entry())));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(verifyImageStates(graph.entry())));
  snapshot.setOperand(second);
  second.getDefiningOp()->setOperand(0, original);
  EXPECT_TRUE(mlir::failed(verifyBarrierPlan(graph.entry())));
}

TEST(Storage, ExplicitLayoutReconciliationChainsThroughBothNewEpochs) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto original = write(graph, fresh(graph));
  auto requested = graph.barrier(original, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 VK_IMAGE_LAYOUT_GENERAL);
  auto extent = graph.imageExtent(original);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"image", original}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto explicitBarrier = requested.getDefiningOp<BarrierOp>();
  auto reconciliation =
      explicitBarrier.getOperand(0).getDefiningOp<BarrierOp>();
  ASSERT_TRUE(reconciliation);
  EXPECT_EQ(reconciliation.getOldLayout(), VK_IMAGE_LAYOUT_GENERAL);
  EXPECT_EQ(reconciliation.getNewLayout(),
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  EXPECT_EQ(reconciliation.getOperand(0), original);
  EXPECT_EQ(extent.components.getDefiningOp()->getOperand(0), requested);
  EXPECT_EQ(graph.entry().getBody().front().getTerminator()->getOperand(0),
            requested);
  EXPECT_TRUE(mlir::succeeded(verifyImageStates(graph.entry())));
}

TEST(Storage, ContentReadersThroughLaterBarrierAliasesForcePreservation) {
  for (bool barrierBeforeWriter : {false, true}) {
    SCOPED_TRACE(barrierBeforeWriter);
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto original = write(graph, fresh(graph));
    mlir::Value alias;
    if (barrierBeforeWriter)
      alias = graph.barrier(original, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_GENERAL);
    auto updated = write(graph, original);
    if (!barrierBeforeWriter)
      alias = graph.barrier(original, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_GENERAL);
    graph.readbackImage(alias);
    ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"updated", updated}})));
    ASSERT_TRUE(mlir::succeeded(plan(graph)));
    EXPECT_EQ(count<CopyImageOp>(graph), 1u);
    EXPECT_NE(*storageId(original), *storageId(updated));
    EXPECT_TRUE(mlir::succeeded(verifyImageStates(graph.entry())));
  }
}

TEST(Storage, StorageVerificationFindsReadersHiddenByBarrierAliases) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto original = write(graph, fresh(graph));
  auto updated = write(graph, original);
  auto alias =
      graph.barrier(original, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
  graph.readbackImage(alias);
  ASSERT_TRUE(mlir::succeeded(plan(graph, false)));
  auto *writer = updated.getDefiningOp();
  // Corrupt preservation without changing the later reader's barrier edge.
  writer->setOperand(0, original);
  writer->setAttr("imvk.storage_ids",
                  graph.builder().getDenseI64ArrayAttr({0}));
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &message) {
        llvm::raw_string_ostream stream(diagnostic);
        message.print(stream);
        return mlir::success();
      });
  EXPECT_TRUE(mlir::failed(verifyStoragePlan(graph.entry())));
  EXPECT_NE(diagnostic.find("storage plan overwrites an image version"),
            std::string::npos)
      << diagnostic;
}

TEST(Storage, MetadataThroughStateAliasesDoesNotKeepPixelsLive) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto original = write(graph, fresh(graph));
  auto alias =
      graph.barrier(original, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
  auto updated = write(graph, original);
  auto current = graph.barrier(updated, VK_IMAGE_LAYOUT_GENERAL,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  auto extent = graph.imageExtent(alias);
  auto clone = graph.cloneImage(alias);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"updated", updated}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_EQ(count<CopyImageOp>(graph), 0u);
  EXPECT_EQ(count<CloneImageOp>(graph), 1u);
  EXPECT_EQ(*storageId(original), *storageId(updated));
  EXPECT_EQ(extent.components.getDefiningOp()->getOperand(0), current);
  EXPECT_EQ(clone.getDefiningOp()->getOperand(0), current);
}

TEST(Storage, MetadataClonesAndExportsMustUseCurrentBatchedStates) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph), b = fresh(graph);
  auto states =
      graph.barrier(mlir::ValueRange{a, b},
                    {VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED},
                    {VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL});
  auto extent = graph.imageExtent(a);
  auto clone = graph.cloneImage(b);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", a}, {"b", b}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_EQ(extent.components.getDefiningOp()->getOperand(0), states[0]);
  EXPECT_EQ(clone.getDefiningOp()->getOperand(0), states[1]);
  auto *returned = graph.entry().getBody().front().getTerminator();
  EXPECT_EQ(returned->getOperands(), states);
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  for (auto *operation :
       {extent.components.getDefiningOp(), clone.getDefiningOp(), returned}) {
    auto saved = operation->getOperand(0);
    operation->setOperand(0, *storageId(saved) == *storageId(a) ? a : b);
    EXPECT_TRUE(mlir::failed(verifyImageStates(graph.entry())));
    operation->setOperand(0, saved);
  }
  EXPECT_TRUE(mlir::succeeded(verifyImageStates(graph.entry())));
}

TEST(Storage, SparseReorderedResultsBindTheirOwnUpdatedInputs) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = write(graph, fresh(graph)), b = write(graph, fresh(graph));
  auto readOnly = fresh(graph);
  auto declaration = graph.declareWorkload(
      "multi", {WorkloadKind::compute,
                {},
                {storageImage(true), sampledImage(VK_SHADER_STAGE_COMPUTE_BIT),
                 storageImage(true)},
                {2, 0}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto results = graph.call(*declaration, {a, readOnly, b});
  ASSERT_TRUE(mlir::succeeded(results));
  ASSERT_TRUE(
      mlir::succeeded(graph.setOutputs({{"a", a},
                                        {"b", b},
                                        {"updated_b", (*results)[0]},
                                        {"updated_a", (*results)[1]}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto call = mlir::cast<ComputePassOp>((*results)[0].getDefiningOp());
  EXPECT_EQ(*storageId((*results)[0]), *storageId(call.getInputs()[2]));
  EXPECT_EQ(*storageId((*results)[1]), *storageId(call.getInputs()[0]));
  EXPECT_NE(*storageId(a), *storageId((*results)[1]));
  EXPECT_NE(*storageId(b), *storageId((*results)[0]));
  EXPECT_EQ(count<CopyImageOp>(graph), 2u);
}

TEST(Storage, FreshConversionLowersToAllocationAndAnExplicitDestinationBlit) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto source = write(graph, fresh(graph, 2, 3));
  auto converted = graph.convertResizeImage(source, graph.extent({8, 8, 1}),
                                            graph.format(97));
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"color", converted}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  ASSERT_EQ(count<BlitImageOp>(graph), 1u);
  EXPECT_EQ(count<ConvertResizeImageOp>(graph), 0u);
  auto blit = *graph.entry().getOps<BlitImageOp>().begin();
  EXPECT_EQ(*storageId(blit.getResult()), *storageId(blit.getDestination()));
  EXPECT_NE(*storageId(blit.getSource()), *storageId(blit.getDestination()));
  auto metadata = imageMetadata(blit.getResult());
  EXPECT_EQ(constantFormat(metadata.format), 97u);
  EXPECT_EQ(constantExtent(metadata.extent),
            (std::array<uint32_t, 3>{8, 8, 1}));
  EXPECT_EQ(constantUnsigned(metadata.layers), 2u);
  EXPECT_EQ(constantUnsigned(metadata.mips), 3u);
}

TEST(Storage, DescriptorConsumersStayOffscreenBeforePresentation) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = write(graph, fresh(graph));
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"display", image, true}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_EQ(count<CopyImageOp>(graph), 1u);
  auto resources = readResourcePlan(graph.entry());
  ASSERT_TRUE(mlir::succeeded(resources));
  ASSERT_EQ(resources->size(), 2u);
  EXPECT_FALSE((*resources)[*storageId(image)].presented);
  auto present = mlir::cast<mlir::func::ReturnOp>(
      graph.entry().getBody().front().getTerminator());
  EXPECT_TRUE((*resources)[*storageId(present.getOperand(0))].presented);
  EXPECT_NE(*storageId(image), *storageId(present.getOperand(0)));
}

TEST(Storage, OnlyTheSelectedReturnUsesPresentedStorageAndFinalLayout) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = write(graph, fresh(graph));
  ASSERT_TRUE(mlir::succeeded(
      graph.setOutputs({{"offscreen", image}, {"display", image, true}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto returned = mlir::cast<mlir::func::ReturnOp>(
      graph.entry().getBody().front().getTerminator());
  EXPECT_FALSE(isPresentedOperand(returned->getOpOperand(0)));
  EXPECT_TRUE(isPresentedOperand(returned->getOpOperand(1)));
  auto resources = readResourcePlan(graph.entry());
  ASSERT_TRUE(mlir::succeeded(resources));
  EXPECT_FALSE((*resources)[*storageId(returned.getOperand(0))].presented);
  EXPECT_TRUE((*resources)[*storageId(returned.getOperand(1))].presented);
  auto barrier = returned.getOperand(1).getDefiningOp<BarrierOp>();
  ASSERT_TRUE(barrier);
  EXPECT_EQ(barrier.getNewLayout(), VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
  // Changing the selected return makes the frozen plan stale.
  graph.entry().removeResultAttr(1, "imvk.presented");
  graph.entry().setResultAttr(0, "imvk.presented",
                              graph.builder().getUnitAttr());
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(verifyStoragePlan(graph.entry())));
}

TEST(Storage, PresentationEscapesThroughTheEndOfRecording) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto original = fresh(graph);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"display", original, true}})));
  auto updated = write(graph, original);
  read(graph, updated);
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_NE(*storageId(original), *storageId(updated));
  EXPECT_TRUE(
      (*readResourcePlan(graph.entry()))[*storageId(original)].presented);
}

TEST(Storage, ExplicitBarrierRequestsRemainResolvedAndPlanningIsIdempotent) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto initial = fresh(graph);
  auto requested = graph.barrier(initial, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL);
  auto output = write(graph, requested);
  read(graph, output);
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto explicitBarrier = requested.getDefiningOp<BarrierOp>();
  ASSERT_TRUE(explicitBarrier.getSourceScope());
  EXPECT_EQ(explicitBarrier.getOldLayout(), VK_IMAGE_LAYOUT_UNDEFINED);
  EXPECT_EQ(explicitBarrier.getNewLayout(), VK_IMAGE_LAYOUT_GENERAL);
  auto before = text(graph.module());
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_EQ(text(graph.module()), before);
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(before, &context);
  ASSERT_TRUE(parsed);
  mlir::PassManager manager(&context);
  manager.addPass(createPlanImageStoragePass());
  manager.addPass(createPlanImageBarriersPass());
  manager.addPass(createVerifyMaterializablePass());
  ASSERT_TRUE(mlir::succeeded(manager.run(*parsed)));
  EXPECT_EQ(text(*parsed), before);
}

TEST(Storage, StaleAndPartialPlansAreRejected) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  write(graph, fresh(graph));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  auto barrier = *graph.entry().getOps<BarrierOp>().begin();
  barrier.getResult(0).replaceAllUsesWith(barrier.getImages()[0]);
  barrier.erase();
  EXPECT_TRUE(mlir::failed(plan(graph)));
  graph.entry()->removeAttr("imvk.resource_plan");
  EXPECT_TRUE(mlir::failed(plan(graph, false)));
}

TEST(Storage, AliasesThroughBarriersCannotHideConflictingWriters) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = fresh(graph);
  auto alias =
      graph.barrier(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto declaration = graph.declareWorkload(
      "alias",
      {WorkloadKind::compute, {}, {storageImage(), storageImage(true)}, {1}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, {image, alias})));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(plan(graph, false)));
}

TEST(Storage, UnsupportedDynamicArithmeticIsRejectedBeforeRuntime) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto extent = graph.screenExtent();
  auto sum = graph.builder().create<mlir::arith::AddIOp>(
      graph.location(), extent.components, extent.components);
  auto image = graph.makeImage({sum, extent.kind}, graph.format(37));
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"color", image}})));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(plan(graph)));
}

TEST(Storage, InvalidBlitSignednessAndPresentationSubresourcesDiagnose) {
  for (bool present : {false, true}) {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    if (present)
      ASSERT_TRUE(mlir::succeeded(
          graph.setOutputs({{"display", fresh(graph, 1, 2), true}})));
    else {
      auto source =
          graph.makeImage(graph.extent({16, 16, 1}), graph.format(98));
      auto converted = graph.convertFormat(source, graph.format(37));
      ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"color", converted}})));
    }
    mlir::ScopedDiagnosticHandler handler(
        &context, [](mlir::Diagnostic &) { return mlir::success(); });
    EXPECT_TRUE(mlir::failed(plan(graph)));
  }
}

TEST(Storage, ReadScopesAccumulateBeforeTheNextWriter) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = write(graph, fresh(graph));
  for (auto [name, stages] :
       {std::pair{"compute.read",
                  uint32_t{VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT}},
        std::pair{"fragment.read",
                  uint32_t{VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT}}}) {
    CommandContract binding;
    binding.use = {stages, VK_ACCESS_SHADER_READ_BIT,
                   VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_LAYOUT_GENERAL};
    auto declaration =
        graph.declareWorkload(name, {WorkloadKind::command, {}, {binding}, {}});
    ASSERT_TRUE(mlir::succeeded(declaration));
    ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, image)));
  }
  auto output = write(graph, image);
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto call = output.getDefiningOp<ComputePassOp>();
  auto barrier = call.getInputs()[0].getDefiningOp<BarrierOp>();
  ASSERT_TRUE(barrier);
  EXPECT_EQ(barrier.getSourceScope()->getStages(),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
  EXPECT_EQ(barrier.getSourceScope()->getAccess(), VK_ACCESS_SHADER_READ_BIT);
  auto reader = *graph.entry().getOps<CommandCallOp>().begin();
  auto beforeReaders = reader.getInputs()[0].getDefiningOp<BarrierOp>();
  ASSERT_TRUE(beforeReaders);
  EXPECT_EQ(beforeReaders.getDestinationScope()->getStages(),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
  EXPECT_EQ(beforeReaders.getDestinationScope()->getAccess(),
            VK_ACCESS_SHADER_READ_BIT);
  EXPECT_EQ(count<CopyImageOp>(graph), 0u);
}

TEST(Storage, DestinationIncludesImmediateUseAndDefinition) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  CommandContract binding;
  binding.writable = true;
  binding.use = {VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                 VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_USAGE_STORAGE_BIT,
                 VK_IMAGE_LAYOUT_GENERAL};
  binding.definition = {VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_USAGE_STORAGE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL};
  auto declaration = graph.declareWorkload(
      "read.write", {WorkloadKind::command, {}, {binding}, {0}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto result = graph.call(*declaration, fresh(graph));
  ASSERT_TRUE(mlir::succeeded(result));
  auto output = write(graph, result->front());
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto call = result->front().getDefiningOp<CommandCallOp>();
  auto barrier = call.getInputs()[0].getDefiningOp<BarrierOp>();
  ASSERT_TRUE(barrier);
  auto destination = *barrier.getDestinationScope();
  EXPECT_EQ(destination.getStages(), VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  EXPECT_EQ(destination.getAccess(),
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  EXPECT_EQ(destination.getUsage(), 0u);
  EXPECT_EQ(destination.getLayout(), VK_IMAGE_LAYOUT_GENERAL);
  auto next = output.getDefiningOp<ComputePassOp>()
                  .getInputs()[0]
                  .getDefiningOp<BarrierOp>();
  ASSERT_TRUE(next);
  EXPECT_EQ(next.getSourceScope()->getStages(),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  EXPECT_EQ(next.getSourceScope()->getAccess(), VK_ACCESS_SHADER_WRITE_BIT);
  expectStableBarrierPlan(graph);
}

TEST(Storage, DepthDestinationsCoverEarlyAndLateAttachmentWrites) {
  for (auto load : {LoadOp::clear, LoadOp::load, LoadOp::dontCare}) {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto depth = graph.makeImage(graph.extent({16, 16, 1}),
                                 graph.format(VK_FORMAT_D32_SFLOAT));
    auto declaration = graph.declareWorkload(
        "depth", {WorkloadKind::render, {}, {depthAttachment(load)}, {0}});
    ASSERT_TRUE(mlir::succeeded(declaration));
    auto result = graph.call(*declaration, depth);
    ASSERT_TRUE(mlir::succeeded(result));
    ASSERT_TRUE(mlir::succeeded(plan(graph)));
    auto call = result->front().getDefiningOp<RenderPassOp>();
    auto barrier = call.getInputs()[0].getDefiningOp<BarrierOp>();
    ASSERT_TRUE(barrier);
    EXPECT_EQ(barrier.getDestinationScope()->getStages(),
              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);
    EXPECT_EQ(barrier.getDestinationScope()->getAccess(),
              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                  (load == LoadOp::load
                       ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                       : 0u));
    expectStableBarrierPlan(graph);
  }
}

TEST(Storage, DestinationIncludesAllAliasedReadersUntilTheNextWriter) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = write(graph, fresh(graph));
  auto alias =
      graph.barrier(image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
  CommandContract compute, fragment, host;
  compute.use = {VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_USAGE_STORAGE_BIT,
                 VK_IMAGE_LAYOUT_GENERAL};
  fragment.use = compute.use;
  fragment.use.stages = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  host.use = {VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT, 0,
              VK_IMAGE_LAYOUT_GENERAL};
  auto readers = graph.declareWorkload(
      "read.aliases", {WorkloadKind::command, {}, {compute, fragment}, {}});
  auto hostReader = graph.declareWorkload(
      "read.host", {WorkloadKind::command, {}, {host}, {}});
  ASSERT_TRUE(mlir::succeeded(readers));
  ASSERT_TRUE(mlir::succeeded(hostReader));
  ASSERT_TRUE(mlir::succeeded(graph.call(*readers, {image, alias})));
  ASSERT_TRUE(mlir::succeeded(graph.call(*hostReader, image)));
  auto output = write(graph, image);
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto reader = *graph.entry().getOps<CommandCallOp>().begin();
  auto barrier = alias.getDefiningOp<BarrierOp>();
  ASSERT_TRUE(barrier);
  EXPECT_EQ(*storageId(reader.getInputs()[0]),
            *storageId(reader.getInputs()[1]));
  EXPECT_EQ(barrier.getDestinationScope()->getStages(),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_HOST_BIT);
  EXPECT_EQ(barrier.getDestinationScope()->getAccess(),
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT);
  auto next = output.getDefiningOp<ComputePassOp>()
                  .getInputs()[0]
                  .getDefiningOp<BarrierOp>();
  ASSERT_TRUE(next);
  EXPECT_EQ(next.getSourceScope()->getStages(),
            barrier.getDestinationScope()->getStages());
  EXPECT_EQ(next.getSourceScope()->getAccess(),
            barrier.getDestinationScope()->getAccess());
  EXPECT_EQ(next.getDestinationScope()->getStages(),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  EXPECT_EQ(next.getDestinationScope()->getAccess(),
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  EXPECT_EQ(count<BarrierOp>(graph), 3u);
  expectStableBarrierPlan(graph);
}

TEST(Storage, DestinationStopsAtTheNextLayoutTransition) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = fresh(graph);
  auto declaration = graph.declareWorkload(
      "compute.read", {WorkloadKind::compute, {}, {storageImage()}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, image)));
  read(graph, image);
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto barriers = graph.entry().getOps<BarrierOp>();
  ASSERT_EQ(count<BarrierOp>(graph), 2u);
  auto iterator = barriers.begin();
  auto first = *iterator++, second = *iterator;
  EXPECT_EQ(first.getDestinationScope()->getStages(),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  EXPECT_EQ(first.getDestinationScope()->getAccess(),
            VK_ACCESS_SHADER_READ_BIT);
  EXPECT_EQ(second.getDestinationScope()->getStages(),
            VK_PIPELINE_STAGE_TRANSFER_BIT);
  EXPECT_EQ(second.getDestinationScope()->getAccess(),
            VK_ACCESS_TRANSFER_READ_BIT);
  expectStableBarrierPlan(graph);
}

TEST(Storage, UnusedTransitionsHaveEmptyDestinationAccess) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = graph.barrier(fresh(graph), VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_GENERAL);
  graph.imageExtent(image);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"image", image}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto barrier = image.getDefiningOp<BarrierOp>();
  EXPECT_EQ(barrier.getDestinationScope()->getStages(),
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
  EXPECT_EQ(barrier.getDestinationScope()->getAccess(), 0u);
  expectStableBarrierPlan(graph);
}

TEST(Storage, ConsecutiveTransitionsChainWithoutBroadMemoryScopes) {
  for (bool used : {false, true}) {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto root = fresh(graph);
    auto first =
        graph.barrier(root, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL)
            .getDefiningOp<BarrierOp>();
    graph.imageExtent(first.getResult(0));
    // Use the original SSA value: synchronization follows physical aliases.
    auto second = graph
                      .barrier(root, VK_IMAGE_LAYOUT_GENERAL,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
                      .getDefiningOp<BarrierOp>();
    if (used)
      read(graph, second.getResult(0));
    ASSERT_TRUE(mlir::succeeded(plan(graph)));
    auto stages = used ? VK_PIPELINE_STAGE_TRANSFER_BIT
                       : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    EXPECT_EQ(first.getDestinationScope()->getStages(), stages);
    EXPECT_EQ(first.getDestinationScope()->getAccess(), 0u);
    EXPECT_EQ(second.getSourceScope()->getStages(), stages);
    EXPECT_EQ(second.getSourceScope()->getAccess(), 0u);
    EXPECT_EQ(second.getDestinationScope()->getStages(), stages);
    EXPECT_EQ(second.getDestinationScope()->getAccess(),
              used ? VK_ACCESS_TRANSFER_READ_BIT : 0u);
    EXPECT_EQ(count<BarrierOp>(graph), 2u);
    expectStableBarrierPlan(graph);
    auto parsed =
        mlir::parseSourceString<mlir::ModuleOp>(text(graph.module()), &context);
    ASSERT_TRUE(parsed);
    EXPECT_TRUE(mlir::succeeded(
        verifyBarrierPlan(parsed->lookupSymbol<mlir::func::FuncOp>("frame"))));
  }
}

TEST(Storage, BatchedDestinationsKeepIndependentConsumerScopes) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph), b = fresh(graph);
  auto images = graph.barrier(
      mlir::ValueRange{a, b},
      {VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED},
      {VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
  auto declaration = graph.declareWorkload(
      "compute.read", {WorkloadKind::compute, {}, {storageImage()}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, images[0])));
  read(graph, images[1]);
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto barrier = images[0].getDefiningOp<BarrierOp>();
  EXPECT_EQ(barrier.getDestinationScope(0)->getStages(),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  EXPECT_EQ(barrier.getDestinationScope(0)->getAccess(),
            VK_ACCESS_SHADER_READ_BIT);
  EXPECT_EQ(barrier.getDestinationScope(1)->getStages(),
            VK_PIPELINE_STAGE_TRANSFER_BIT);
  EXPECT_EQ(barrier.getDestinationScope(1)->getAccess(),
            VK_ACCESS_TRANSFER_READ_BIT);
  expectStableBarrierPlan(graph);
}

TEST(Storage, TransferDestinationsIncludeOnlyTheirActualAccess) {
  for (bool blit : {false, true}) {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto image = write(graph, fresh(graph));
    auto output = blit ? graph.resizeImage(image, graph.extent({8, 8, 1}))
                       : graph.copyImage(image, fresh(graph));
    ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"image", output}})));
    ASSERT_TRUE(mlir::succeeded(plan(graph)));
    mlir::Operation *transfer =
        blit ? (*graph.entry().getOps<BlitImageOp>().begin()).getOperation()
             : (*graph.entry().getOps<CopyImageOp>().begin()).getOperation();
    for (unsigned i = 0; i != 2; ++i) {
      auto barrier = transfer->getOperand(i).getDefiningOp<BarrierOp>();
      ASSERT_TRUE(barrier);
      EXPECT_EQ(barrier.getDestinationScope()->getStages(),
                VK_PIPELINE_STAGE_TRANSFER_BIT);
      EXPECT_EQ(barrier.getDestinationScope()->getAccess(),
                i == 0 ? VK_ACCESS_TRANSFER_READ_BIT
                       : VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    ASSERT_TRUE(mlir::succeeded(combine(graph)));
    expectStableBarrierPlan(graph);
  }
}

TEST(Storage, CompatibleRepeatedReadOnlyViewsShareOneStorage) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = fresh(graph);
  auto first = sampledImage(VK_SHADER_STAGE_COMPUTE_BIT);
  auto second = first;
  first.view = ViewType::twoD;
  second.view = ViewType::twoD;
  auto declaration = graph.declareWorkload(
      "read.views", {WorkloadKind::compute, {}, {first, second}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, {image, image})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto resources = readResourcePlan(graph.entry());
  ASSERT_TRUE(mlir::succeeded(resources));
  ASSERT_EQ(resources->size(), 1u);
  EXPECT_EQ((*resources)[0].views,
            (llvm::SmallVector<ViewType>{ViewType::twoD}));
  ASSERT_EQ(count<BarrierOp>(graph), 1u);
  auto call = *graph.entry().getOps<ComputePassOp>().begin();
  auto state = *graph.entry().getOps<BarrierOp>().begin();
  EXPECT_EQ(call.getInputs()[0], state.getResult(0));
  EXPECT_EQ(call.getInputs()[1], state.getResult(0));
}

TEST(Storage, SingleLayerArrayViewsRetainTheLegacyRestriction) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = fresh(graph);
  auto binding = sampledImage(VK_SHADER_STAGE_COMPUTE_BIT);
  binding.view = ViewType::twoDArray;
  auto declaration = graph.declareWorkload(
      "array", {WorkloadKind::compute, {}, {binding}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, image)));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  mlir::PassManager manager(&context);
  buildCompilationPipeline(manager);
  EXPECT_TRUE(mlir::failed(manager.run(graph.module())));
}

TEST(Storage, ConflictingReadOnlyLayoutsAreRejected) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = fresh(graph);
  auto declaration = graph.declareWorkload(
      "read.conflict",
      {WorkloadKind::compute,
       {},
       {sampledImage(VK_SHADER_STAGE_COMPUTE_BIT), storageImage()},
       {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, {image, image})));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(plan(graph)));
}

TEST(Storage, PlannedBarrierScopeEditsAreRejected) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  write(graph, fresh(graph));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto barrier = *graph.entry().getOps<BarrierOp>().begin();
  barrier.setDestinationScopesAttr(mlir::ArrayAttr::get(
      &context,
      {ImageAccessAttr::get(&context, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, 0,
                            barrier.getNewLayout())}));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(plan(graph)));
}

TEST(Storage, RecompilingTheSameLogicalModuleProducesAStablePlan) {
  mlir::MLIRContext context;
  GraphBuilder source(context);
  auto image = write(source, fresh(source));
  auto updated = write(source, image);
  ASSERT_TRUE(
      mlir::succeeded(source.setOutputs({{"old", image}, {"new", updated}})));
  auto logical = text(source.module());
  std::string firstPlan;
  for (unsigned iteration = 0; iteration != 2; ++iteration) {
    auto parsed = mlir::parseSourceString<mlir::ModuleOp>(logical, &context);
    ASSERT_TRUE(parsed);
    mlir::PassManager manager(&context);
    buildCompilationPipeline(manager);
    ASSERT_TRUE(mlir::succeeded(manager.run(*parsed)));
    if (!iteration)
      firstPlan = text(*parsed);
    else
      EXPECT_EQ(text(*parsed), firstPlan);
  }
  EXPECT_EQ(text(source.module()), logical);
}

TEST(Storage, PlannedMemoryEffectsIdentifyTheSharedAllocationRoot) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = fresh(graph);
  auto first = write(graph, image);
  auto second = write(graph, first);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"color", second}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto resources = readResourcePlan(graph.entry());
  ASSERT_TRUE(mlir::succeeded(resources));
  ASSERT_EQ(resources->size(), 1u);
  auto root = resources->front().root;
  for (auto call : graph.entry().getOps<ComputePassOp>()) {
    llvm::SmallVector<mlir::MemoryEffects::EffectInstance> effects;
    mlir::cast<mlir::MemoryEffectOpInterface>(call.getOperation())
        .getEffects(effects);
    bool foundWrite = false;
    for (const auto &effect : effects)
      if (effect.getResource() == ImageStorageResource::get()) {
        EXPECT_EQ(effect.getValue(), root);
        foundWrite |= mlir::isa<mlir::MemoryEffects::Write>(effect.getEffect());
      }
    EXPECT_TRUE(foundWrite);
  }
}
TEST(Storage, BatchedBarrierPreservesPerImageMetadataScopesAndRoundTrip) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph, 2, 3), b = fresh(graph);
  auto images = graph.barrier(
      mlir::ValueRange{a, b},
      {VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED},
      {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL});
  ASSERT_TRUE(
      mlir::succeeded(graph.setOutputs({{"a", images[0]}, {"b", images[1]}})));
  auto barrier = images[0].getDefiningOp<BarrierOp>();
  EXPECT_EQ(barrier.getUpdatedOperand(1), 1);
  EXPECT_EQ(imageMetadata(images[0]).mips, imageMetadata(a).mips);
  EXPECT_EQ(imageMetadata(images[1]).layers, imageMetadata(b).layers);
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_EQ(*storageId(images[0]), *storageId(a));
  EXPECT_EQ(*storageId(images[1]), *storageId(b));
  EXPECT_EQ(barrier.getDestinationScope(0)->getLayout(),
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  EXPECT_EQ(barrier.getDestinationScope(1)->getLayout(),
            VK_IMAGE_LAYOUT_GENERAL);
  auto parsed =
      mlir::parseSourceString<mlir::ModuleOp>(text(graph.module()), &context);
  ASSERT_TRUE(parsed);
  EXPECT_TRUE(mlir::succeeded(
      verifyBarrierPlan(parsed->lookupSymbol<mlir::func::FuncOp>("frame"))));
  EXPECT_TRUE(mlir::succeeded(plan(graph)));
}

TEST(Storage, AdjacentIndependentBarriersCombineAndRemainIdempotent) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph), b = fresh(graph), c = fresh(graph);
  auto x = graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto y = graph.barrier(b, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  auto z = graph.barrier(c, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
  ASSERT_TRUE(
      mlir::succeeded(graph.setOutputs({{"x", x}, {"y", y}, {"z", z}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_EQ(count<BarrierOp>(graph), 3u);
  mlir::PassManager manager(&context);
  manager.addPass(createCombineImageBarriersPass());
  ASSERT_TRUE(mlir::succeeded(manager.run(graph.module())));
  ASSERT_EQ(count<BarrierOp>(graph), 1u);
  auto barrier = *graph.entry().getOps<BarrierOp>().begin();
  ASSERT_EQ(barrier.getNumResults(), 3u);
  EXPECT_EQ(barrier.getImages()[0], a);
  EXPECT_EQ(barrier.getImages()[1], b);
  EXPECT_EQ(barrier.getImages()[2], c);
  auto returned = mlir::cast<mlir::func::ReturnOp>(
      graph.entry().getBody().front().getTerminator());
  EXPECT_EQ(returned.getOperands(), barrier.getResults());
  auto before = text(graph.module());
  ASSERT_TRUE(mlir::succeeded(manager.run(graph.module())));
  EXPECT_EQ(before, text(graph.module()));
  EXPECT_TRUE(mlir::succeeded(plan(graph)));
}

TEST(Storage, NonAdjacentBarriersHoistAcrossPureUsersAndArithmetic) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph), b = fresh(graph);
  auto x = graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto metadata = graph.imageExtent(x);
  auto two = graph.extent({2, 2, 1}).components;
  auto one = graph.extent({1, 1, 1}).components;
  auto divided = graph.builder().create<mlir::arith::DivUIOp>(
      graph.location(), metadata.components, two);
  graph.builder().create<mlir::arith::MaxUIOp>(graph.location(), divided, one);
  auto y = graph.barrier(b, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", x}, {"b", y}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  ASSERT_EQ(count<BarrierOp>(graph), 2u);
  ASSERT_TRUE(mlir::succeeded(combine(graph)));
  ASSERT_EQ(count<BarrierOp>(graph), 1u);
  auto batch = *graph.entry().getOps<BarrierOp>().begin();
  EXPECT_TRUE(batch->isBeforeInBlock(metadata.components.getDefiningOp()));
  EXPECT_EQ(imageMetadata(batch.getResult(1)).extent, imageMetadata(b).extent);
  expectStableBarrierPlan(graph);
}

TEST(Storage, NonAdjacentBarriersSinkAcrossIndependentAllocations) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph), metadataSource = fresh(graph);
  auto x = graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto b = graph.cloneImage(metadataSource);
  auto y = graph.barrier(b, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", x}, {"b", y}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  ASSERT_TRUE(mlir::succeeded(combine(graph)));
  ASSERT_EQ(count<BarrierOp>(graph), 1u);
  auto batch = *graph.entry().getOps<BarrierOp>().begin();
  EXPECT_TRUE(b.getDefiningOp()->isBeforeInBlock(batch));
  EXPECT_EQ(*storageId(batch.getResult(0)), *storageId(a));
  EXPECT_EQ(*storageId(batch.getResult(1)), *storageId(b));
  expectStableBarrierPlan(graph);
}

TEST(Storage, HoistingRethreadsIncomingMetadataAndCloneInputs) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph), b = fresh(graph);
  auto x = graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto extent = graph.imageExtent(b);
  auto clone = graph.cloneImage(b);
  auto y = graph.barrier(b, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", x}, {"b", y}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_EQ(extent.components.getDefiningOp()->getOperand(0), b);
  ASSERT_TRUE(mlir::succeeded(combine(graph)));
  ASSERT_EQ(count<BarrierOp>(graph), 1u);
  auto batch = *graph.entry().getOps<BarrierOp>().begin();
  EXPECT_EQ(extent.components.getDefiningOp()->getOperand(0),
            batch.getResult(1));
  EXPECT_EQ(clone.getDefiningOp()->getOperand(0), batch.getResult(1));
  expectStableBarrierPlan(graph);
}

TEST(Storage, NonAdjacentBarriersMeetBetweenAllocationAndAnEarlierResultUse) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph);
  auto x = graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto b = fresh(graph);
  auto metadata = graph.imageExtent(x);
  auto y = graph.barrier(b, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", x}, {"b", y}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  ASSERT_TRUE(mlir::succeeded(combine(graph)));
  ASSERT_EQ(count<BarrierOp>(graph), 1u);
  auto batch = *graph.entry().getOps<BarrierOp>().begin();
  EXPECT_TRUE(b.getDefiningOp()->isBeforeInBlock(batch));
  EXPECT_TRUE(batch->isBeforeInBlock(metadata.components.getDefiningOp()));
  EXPECT_EQ(metadata.components.getDefiningOp()->getOperand(0),
            batch.getResult(0));
  expectStableBarrierPlan(graph);
}

TEST(Storage, NonAdjacentBarriersKeepDisjointSSALiveRangesOrdered) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph);
  auto x = graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  graph.imageExtent(x);
  auto b = fresh(graph);
  auto y = graph.barrier(b, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", x}, {"b", y}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto before = text(graph.module());
  ASSERT_TRUE(mlir::succeeded(combine(graph)));
  EXPECT_EQ(count<BarrierOp>(graph), 2u);
  EXPECT_EQ(text(graph.module()), before);
  expectStableBarrierPlan(graph);
}

TEST(Storage, NonAdjacentAliasedTransitionsCannotBeBatched) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph);
  auto x = graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto alias = a;
  graph.imageExtent(x);
  auto y = graph.barrier(alias, VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", y}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  EXPECT_NE(x, alias);
  EXPECT_EQ(*storageId(x), *storageId(alias));
  auto before = text(graph.module());
  ASSERT_TRUE(mlir::succeeded(combine(graph)));
  EXPECT_EQ(count<BarrierOp>(graph), 2u);
  EXPECT_EQ(text(graph.module()), before);
  expectStableBarrierPlan(graph);
}

TEST(Storage, HostAndRuntimeSideEffectsBlockNonAdjacentBarrierMotion) {
  for (bool host : {false, true}) {
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto a = fresh(graph), b = fresh(graph);
    auto x =
        graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    if (host) {
      auto declaration = graph.declareWorkload(
          "host", {WorkloadKind::host, {ir::HostValueKind::integer}, {}, {}});
      ASSERT_TRUE(mlir::succeeded(declaration));
      ASSERT_TRUE(mlir::succeeded(graph.call(*declaration)));
    } else
      graph.screenExtent();
    auto y =
        graph.barrier(b, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", x}, {"b", y}})));
    ASSERT_TRUE(mlir::succeeded(plan(graph)));
    auto before = text(graph.module());
    ASSERT_TRUE(mlir::succeeded(combine(graph)));
    EXPECT_EQ(count<BarrierOp>(graph), 2u);
    EXPECT_EQ(text(graph.module()), before);
    expectStableBarrierPlan(graph);
  }
}

TEST(Storage, UnknownEffectsAndRegionsBlockNonAdjacentBarrierMotion) {
  for (bool region : {false, true}) {
    mlir::MLIRContext context;
    context.allowUnregisteredDialects();
    GraphBuilder graph(context);
    auto a = fresh(graph), b = fresh(graph);
    auto x =
        graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    auto y =
        graph.barrier(b, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", x}, {"b", y}})));
    ASSERT_TRUE(mlir::succeeded(plan(graph, true, false)));
    // The entry whitelist currently rejects these operations. Inject one after
    // planning and disable that verifier to test conservative motion if the
    // whitelist is extended without a complete side-effect model in future.
    graph.builder().setInsertionPoint(y.getDefiningOp());
    mlir::OperationState state(graph.location(), "test.opaque");
    if (region)
      state.addRegion();
    graph.builder().create(state);
    auto before = text(graph.module());
    ASSERT_TRUE(mlir::succeeded(combine(graph, false)));
    EXPECT_EQ(count<BarrierOp>(graph), 2u);
    EXPECT_EQ(text(graph.module()), before);
    EXPECT_TRUE(mlir::succeeded(verifyBarrierPlan(graph.entry())));
    ASSERT_TRUE(mlir::succeeded(combine(graph, false)));
    EXPECT_EQ(text(graph.module()), before);
  }
}

TEST(Storage, NonAdjacentBatchesCombineTransitivelyWithoutChangingStorage) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  llvm::SmallVector<mlir::Value> roots;
  llvm::SmallVector<NamedOutput> outputs;
  const char *names[] = {"a", "b", "c", "d"};
  for (unsigned i = 0; i < 4; ++i)
    roots.push_back(fresh(graph, i + 1));
  for (unsigned i = 0; i < 4; ++i) {
    auto image = roots[i];
    auto result = graph.barrier(image, VK_IMAGE_LAYOUT_UNDEFINED,
                                VK_IMAGE_LAYOUT_GENERAL);
    graph.imageExtent(image);
    outputs.push_back({names[i], result});
  }
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs(outputs)));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  ASSERT_EQ(count<BarrierOp>(graph), 4u);
  ASSERT_TRUE(mlir::succeeded(combine(graph)));
  ASSERT_EQ(count<BarrierOp>(graph), 1u);
  auto batch = *graph.entry().getOps<BarrierOp>().begin();
  ASSERT_EQ(batch.getNumResults(), 4u);
  for (unsigned i = 0; i < 4; ++i) {
    EXPECT_EQ(batch.getImages()[i], roots[i]);
    EXPECT_EQ(*storageId(batch.getResult(i)), *storageId(roots[i]));
    EXPECT_EQ(imageMetadata(batch.getResult(i)).layers,
              imageMetadata(roots[i]).layers);
  }
  expectStableBarrierPlan(graph);
}

TEST(Storage, DependentBarriersAndInterveningCommandsStayOrdered) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto a = fresh(graph), b = fresh(graph);
  graph.barrier(a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  auto second = graph.barrier(a, VK_IMAGE_LAYOUT_GENERAL,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  read(graph, second);
  auto third =
      graph.barrier(b, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"a", second}, {"b", third}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  auto before = text(graph.module());
  mlir::PassManager manager(&context);
  manager.addPass(createCombineImageBarriersPass());
  ASSERT_TRUE(mlir::succeeded(manager.run(graph.module())));
  EXPECT_EQ(before, text(graph.module()));
}

TEST(Storage, BatchedAliasesAreRejectedEvenWithDifferentSSAValues) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = fresh(graph);
  auto alias = graph.assumeCompatibleFormat(image);
  auto batch =
      graph.barrier(mlir::ValueRange{image, alias},
                    {VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED},
                    {VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL});
  ASSERT_TRUE(
      mlir::succeeded(graph.setOutputs({{"a", batch[0]}, {"b", batch[1]}})));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(plan(graph)));
}

TEST(Storage, EmptyBarrierIsRemovedAndMalformedBatchesAreRejected) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = fresh(graph);
  graph.barrier(mlir::ValueRange{}, {}, {});
  ASSERT_TRUE(mlir::succeeded(graph.setOutputs({{"image", image}})));
  ASSERT_TRUE(mlir::succeeded(plan(graph)));
  mlir::PassManager manager(&context);
  manager.addPass(createCombineImageBarriersPass());
  ASSERT_TRUE(mlir::succeeded(manager.run(graph.module())));
  EXPECT_EQ(count<BarrierOp>(graph), 0u);
  GraphBuilder invalid(context);
  auto bad = invalid
                 .barrier(fresh(invalid), VK_IMAGE_LAYOUT_UNDEFINED,
                          VK_IMAGE_LAYOUT_GENERAL)
                 .getDefiningOp<BarrierOp>();
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  bad.setOldLayoutsAttr(invalid.builder().getDenseI32ArrayAttr({}));
  EXPECT_TRUE(mlir::failed(mlir::verify(bad)));
  bad.setOldLayoutsAttr(invalid.builder().getDenseI32ArrayAttr({0}));
  bad.setSourceScopesAttr(invalid.builder().getArrayAttr({}));
  EXPECT_TRUE(mlir::failed(mlir::verify(bad)));
  bad.setDestinationScopesAttr(invalid.builder().getArrayAttr({}));
  EXPECT_TRUE(mlir::failed(mlir::verify(bad)));
}
} // namespace
} // namespace imvk::ir
