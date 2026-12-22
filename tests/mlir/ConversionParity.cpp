#include <gtest/gtest.h>

#include "imvk/graph/Attributes.hpp"
#include "imvk/graph/LegacyImport.hpp"
#include "imvk/graph/Passes.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <mlir/Pass/PassManager.h>

namespace imvk::graph {
namespace {
struct MetadataSummary {
  uint32_t format, kind;
  std::array<uint32_t, 3> extent;
  uint64_t layers, mips;
  bool operator==(const MetadataSummary &) const = default;
};
TEST(ConversionParity,
     ImportedAndLegacyPlansAgreeOnSharedFormatAndKindRepairs) {
  for (auto sourceFormat :
       {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT}) {
    Context legacy;
    Workflow workflow(legacy);
    WorkflowBuilder builder(workflow, workflow.end());
    auto &extent =
        builder.create<Constant<ExtentsTy>>(VkExtent3D{16, 1, 1})->results()[0];
    auto &format =
        builder.create<Constant<FormatTy>>(sourceFormat)->results()[0];
    auto &layers = builder.create<Constant<IntegerScalarTy>>(3)->results()[0];
    auto &mips = builder.create<Constant<IntegerScalarTy>>(4)->results()[0];
    auto &image =
        builder.create<MakeImage>(extent, format, layers, mips)->results()[0];
    ComputeContext writer, first, second;
    writer.descriptors.push_back(DescriptorUseInfo::storageImage(true));
    auto &defined =
        builder.create<ComputePass>(std::array{&image}, writer)->results()[0];
    auto binding = [] {
      auto descriptor = std::make_unique<ImageDescriptorUseInfo>(
          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
      descriptor->viewTypeConstraint = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
      for (unsigned i = 0; i != 4; ++i)
        descriptor->formatConstraint.channels[i].emplace(
            32, FormatConstraintInfo::NumericFormat::SFLOAT);
      descriptor->formatConstraint.channels[4].emplace(0);
      descriptor->formatConstraint.channels[5].emplace(0);
      return DescriptorUseInfo(std::move(descriptor));
    };
    first.descriptors.push_back(binding());
    second.descriptors.push_back(binding());
    builder.create<ComputePass>(std::array{&defined}, first);
    builder.create<ComputePass>(std::array{&defined}, second);
    LegacyImportOptions options;
    options.compute = {
        {&writer, "writer"}, {&first, "first"}, {&second, "second"}};
    mlir::MLIRContext context;
    auto imported = importWorkflow(workflow, context, options);
    ASSERT_TRUE(mlir::succeeded(imported));
    InsertFormatConversionsPass{}.run(workflow);
    InsertImageTypeConversionsPass{}.run(workflow);
    CombineImageConversionsPass{}.run(workflow);
    RemoveAssumeCompatibleFormatsPass{}.run(workflow);
    RemoveAssumeCompatibleExtentsPass{}.run(workflow);
    mlir::PassManager manager(&context);
    manager.enableVerifier(true);
    manager.addPass(ir::createInsertFormatConversionsPass());
    manager.addPass(ir::createInsertImageKindConversionsPass());
    manager.addPass(ir::createCombineImageConversionsPass());
    manager.addPass(ir::createResolveAssumptionsPass());
    ASSERT_TRUE(mlir::succeeded(manager.run(**imported)));
    AttributesAnalysis analysis(workflow);
    std::vector<MetadataSummary> oldSummary, newSummary;
    size_t oldConversions = 0;
    for (const auto &node : workflow) {
      oldConversions += isa<ResizeImage>(&node) || isa<ConvertFormat>(&node) ||
                        isa<ConvertResizeImage>(&node);
      if (isa<ComputePass>(&node))
        for (const auto &use : node.uses()) {
          const auto &metadata =
              analysis.getAttributesFor<Attributes<ImageTy>>(use.value());
          auto extent = *metadata.extents.getConstant();
          oldSummary.push_back(
              {static_cast<uint32_t>(*metadata.format.getConstant()),
               static_cast<uint32_t>(*metadata.imageType.getConstant()) + 1,
               {extent.width, extent.height, extent.depth},
               *metadata.layers.getConstant(),
               *metadata.levels.getConstant()});
        }
    }
    auto entry = (*imported)->lookupSymbol<mlir::func::FuncOp>("frame");
    size_t newConversions = 0;
    for (auto &operation : entry.getBody().front()) {
      newConversions += mlir::isa<ir::ResizeImageOp, ir::ConvertFormatOp,
                                  ir::ConvertResizeImageOp>(operation);
      if (auto call = mlir::dyn_cast<ir::ComputePassOp>(operation))
        for (auto image : call.getInputs()) {
          auto metadata = ir::imageMetadata(image);
          newSummary.push_back(
              {*ir::constantFormat(metadata.format),
               static_cast<uint32_t>(*ir::constantUnsigned(metadata.kind)),
               *ir::constantExtent(metadata.extent),
               *ir::constantUnsigned(metadata.layers),
               *ir::constantUnsigned(metadata.mips)});
        }
    }
    EXPECT_EQ(oldConversions, newConversions);
    EXPECT_EQ(oldSummary, newSummary);
    EXPECT_EQ(newConversions, 1u);
    auto oldChains = materializeImageValueChains(workflow);
    mlir::PassManager storageManager(&context);
    storageManager.addPass(ir::createPlanImageStoragePass());
    storageManager.addPass(ir::createPlanImageBarriersPass());
    storageManager.addPass(ir::createVerifyMaterializablePass());
    ASSERT_TRUE(mlir::succeeded(storageManager.run(**imported)));
    auto resources = ir::readResourcePlan(entry);
    ASSERT_TRUE(mlir::succeeded(resources));
    EXPECT_EQ(oldChains.size(), resources->size());
    oldSummary.clear();
    newSummary.clear();
    for (const auto &chain : oldChains) {
      const auto &image = chain.imageInfo;
      oldSummary.push_back(
          {static_cast<uint32_t>(image.format),
           static_cast<uint32_t>(image.imageType) + 1,
           {image.extent.width, image.extent.height, image.extent.depth},
           image.arrayLayers,
           image.mipLevels});
    }
    for (const auto &resource : *resources) {
      auto metadata = ir::imageMetadata(resource.root);
      newSummary.push_back(
          {*ir::constantFormat(metadata.format),
           static_cast<uint32_t>(*ir::constantUnsigned(metadata.kind)),
           *ir::constantExtent(metadata.extent),
           *ir::constantUnsigned(metadata.layers),
           *ir::constantUnsigned(metadata.mips)});
    }
    EXPECT_EQ(oldSummary, newSummary);
  }
}

TEST(ConversionParity,
     DefinedBranchPreservationMatchesStorageAndFullCopyCounts) {
  Context legacy;
  Workflow workflow(legacy);
  WorkflowBuilder builder(workflow, workflow.end());
  auto &extent =
      builder.create<Constant<ExtentsTy>>(VkExtent3D{16, 16, 1})->results()[0];
  auto &format = builder.create<Constant<FormatTy>>(VK_FORMAT_R8G8B8A8_UNORM)
                     ->results()[0];
  auto &layers = builder.create<Constant<IntegerScalarTy>>(3)->results()[0];
  auto &mips = builder.create<Constant<IntegerScalarTy>>(5)->results()[0];
  auto &image =
      builder.create<MakeImage>(extent, format, layers, mips)->results()[0];
  ComputeContext writer, reader;
  writer.descriptors.push_back(DescriptorUseInfo::storageImage(true));
  reader.descriptors.push_back(DescriptorUseInfo::sampledImage());
  auto &defined =
      builder.create<ComputePass>(std::array{&image}, writer)->results()[0];
  auto &updated =
      builder.create<ComputePass>(std::array{&defined}, writer)->results()[0];
  builder.create<ComputePass>(std::array{&defined}, reader);
  builder.create<ComputePass>(std::array{&updated}, reader);
  LegacyImportOptions options;
  options.compute = {{&writer, "writer"}, {&reader, "reader"}};
  mlir::MLIRContext context;
  auto imported = importWorkflow(workflow, context, options);
  ASSERT_TRUE(mlir::succeeded(imported));
  auto oldChains = materializeImageValueChains(workflow);
  mlir::PassManager manager(&context);
  ir::buildCompilationPipeline(manager);
  ASSERT_TRUE(mlir::succeeded(manager.run(**imported)));
  auto entry = (*imported)->lookupSymbol<mlir::func::FuncOp>("frame");
  auto resources = ir::readResourcePlan(entry);
  ASSERT_TRUE(mlir::succeeded(resources));
  EXPECT_EQ(oldChains.size(), resources->size());
  size_t oldCopies = 0;
  for (const auto &node : workflow)
    oldCopies += isa<Copy<ImageTy>>(&node);
  auto copies = entry.getOps<ir::CopyImageOp>();
  EXPECT_EQ(oldCopies,
            static_cast<size_t>(std::distance(copies.begin(), copies.end())));
  EXPECT_EQ(oldCopies, 1u);
  EXPECT_EQ(resources->size(), 2u);
  for (auto copy : copies) {
    auto metadata = ir::imageMetadata(copy.getResult());
    EXPECT_EQ(ir::constantUnsigned(metadata.layers), 3u);
    EXPECT_EQ(ir::constantUnsigned(metadata.mips), 5u);
  }
}
} // namespace
} // namespace imvk::graph

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
