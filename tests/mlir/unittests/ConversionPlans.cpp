#include <gtest/gtest.h>

#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include "imvk/graph/Transforms/Storage.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <algorithm>
#include <mlir/Pass/PassManager.h>
#include <stdexcept>
#include <vector>

namespace imvk::ir {
namespace {
struct MetadataSummary {
  uint32_t format, kind;
  std::array<uint32_t, 3> extent;
  uint64_t layers, mips;
  bool operator==(const MetadataSummary &) const = default;
};
MetadataSummary summary(mlir::Value image) {
  const auto metadata = imageMetadata(image);
  return {constantFormat(metadata.format).value(),
          static_cast<uint32_t>(constantUnsigned(metadata.kind).value()),
          constantExtent(metadata.extent).value(),
          constantUnsigned(metadata.layers).value(),
          constantUnsigned(metadata.mips).value()};
}
auto call(GraphBuilder &graph, llvm::StringRef name, WorkloadContract contract,
          mlir::Value image) {
  auto declaration = graph.declareWorkload(name, contract);
  if (mlir::failed(declaration))
    throw std::runtime_error("test workload declaration failed");
  auto result = graph.call(*declaration, image);
  if (mlir::failed(result))
    throw std::runtime_error("test workload call failed");
  return *result;
}
TEST(ConversionPlans, SharedFormatAndKindRepairsRetainBaselineMetadata) {
  // Fixed semantic expectations recorded by the one-way legacy comparison.
  for (uint32_t sourceFormat : {37u, 97u}) { // RGBA8_UNORM, RGBA16_SFLOAT
    mlir::MLIRContext context;
    GraphBuilder graph(context);
    auto image =
        graph.makeImage(graph.extent({16, 1, 1}), graph.format(sourceFormat),
                        graph.integer(3), graph.integer(4));
    auto written =
        call(graph, "writer",
             {WorkloadKind::compute, {}, {storageImage(true)}, {0}}, image)
            .front();
    auto binding = sampledImage(0x20); // compute stage
    binding.view = ViewType::twoDArray;
    for (unsigned i = 0; i != 4; ++i)
      binding.format[i] = {ChannelPresence::present, 32, NumericFormat::sfloat};
    binding.format[4].presence = binding.format[5].presence =
        ChannelPresence::absent;
    WorkloadContract reader{WorkloadKind::compute, {}, {binding}, {}};
    call(graph, "first", reader, written);
    call(graph, "second", reader, written);
    mlir::PassManager manager(&context);
    manager.addPass(createInsertFormatConversionsPass());
    manager.addPass(createInsertImageKindConversionsPass());
    manager.addPass(createCombineImageConversionsPass());
    manager.addPass(createResolveAssumptionsPass());
    ASSERT_TRUE(mlir::succeeded(manager.run(graph.module())));
    std::vector<MetadataSummary> inputs;
    size_t conversions = 0;
    for (auto &operation : graph.entry().getBody().front()) {
      conversions +=
          mlir::isa<ResizeImageOp, ConvertFormatOp, ConvertResizeImageOp>(
              operation);
      if (auto compute = mlir::dyn_cast<ComputePassOp>(operation))
        for (auto input : compute.getInputs())
          inputs.push_back(summary(input));
    }
    const MetadataSummary original{sourceFormat, 1, {16, 1, 1}, 3, 4};
    const MetadataSummary repaired{109, 2, {16, 1, 1}, 3, 4}; // RGBA32_SFLOAT
    EXPECT_EQ(inputs, (std::vector{original, repaired, repaired}));
    EXPECT_EQ(conversions, 1u);
    mlir::PassManager storage(&context);
    storage.addPass(createPlanImageStoragePass());
    storage.addPass(createPlanImageBarriersPass());
    storage.addPass(createVerifyMaterializablePass());
    ASSERT_TRUE(mlir::succeeded(storage.run(graph.module())));
    auto resources = readResourcePlan(graph.entry());
    ASSERT_TRUE(mlir::succeeded(resources));
    std::vector<MetadataSummary> roots;
    for (const auto &resource : *resources)
      roots.push_back(summary(resource.root));
    std::ranges::sort(roots, {}, &MetadataSummary::format);
    EXPECT_EQ(roots, (std::vector{original, repaired}));
  }
}
TEST(ConversionPlans,
     DefinedBranchRetainsTwoStoragesAndACompletePreservationCopy) {
  mlir::MLIRContext context;
  GraphBuilder graph(context);
  auto image = graph.makeImage(graph.extent({16, 16, 1}), graph.format(37),
                               graph.integer(3), graph.integer(5));
  WorkloadContract writer{WorkloadKind::compute, {}, {storageImage(true)}, {0}};
  auto defined = call(graph, "writer", writer, image).front();
  auto updated = call(graph, "writer", writer, defined).front();
  WorkloadContract reader{WorkloadKind::compute, {}, {sampledImage(0x20)}, {}};
  call(graph, "reader", reader, defined);
  call(graph, "reader", reader, updated);
  mlir::PassManager manager(&context);
  buildCompilationPipeline(manager);
  ASSERT_TRUE(mlir::succeeded(manager.run(graph.module())));
  auto resources = readResourcePlan(graph.entry());
  ASSERT_TRUE(mlir::succeeded(resources));
  EXPECT_EQ(resources->size(), 2u);
  auto copies = graph.entry().getOps<CopyImageOp>();
  ASSERT_EQ(std::distance(copies.begin(), copies.end()), 1);
  EXPECT_EQ(summary((*copies.begin()).getResult()),
            (MetadataSummary{37, 2, {16, 16, 1}, 3, 5}));
}
} // namespace
} // namespace imvk::ir

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
