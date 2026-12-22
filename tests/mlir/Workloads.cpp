#include <gtest/gtest.h>

#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/Workloads.hpp"
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>

namespace imvk::graph {
namespace {
TEST(Workloads,
     SnapshotOwnsStateAndSurvivesRegistryReplacementAndContextDestruction) {
  WorkloadRegistry registry;
  auto state = std::make_shared<uint64_t>(7);
  std::weak_ptr<uint64_t> weak = state;
  registry.setHostInteger("source", [state] { return *state; });
  WorkloadRegistry::Resolved retained;
  {
    mlir::MLIRContext context;
    ir::GraphBuilder graph(context);
    ir::WorkloadContract contract{
        ir::WorkloadKind::host, ir::HostResultKind::integer, {}, {}};
    auto declaration = graph.declareWorkload("source", contract);
    ASSERT_TRUE(mlir::succeeded(declaration));
    ASSERT_TRUE(mlir::succeeded(graph.call(*declaration)));
    auto snapshot = registry.snapshot(graph.entry());
    ASSERT_TRUE(mlir::succeeded(snapshot));
    retained = snapshot->at("source");
  }
  state.reset();
  registry.setHostInteger("source", [] { return uint64_t{99}; });
  EXPECT_FALSE(weak.expired());
  EXPECT_EQ(std::get<WorkloadRegistry::HostInteger>(retained->factory)(), 7u);
  retained.reset();
  EXPECT_TRUE(weak.expired());
}

TEST(Workloads, MissingAndWrongContractsFailWithoutInvokingFactories) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  ir::WorkloadContract contract{
      ir::WorkloadKind::compute, std::nullopt, {ir::storageImage(true)}, {0}};
  auto declaration = graph.declareWorkload("compute.writer", contract);
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto image = graph.makeImage(graph.extent({8, 8, 1}), graph.format(37));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, image)));
  WorkloadRegistry registry;
  unsigned factories = 0, diagnostics = 0;
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &) {
    ++diagnostics;
    return mlir::success();
  });
  EXPECT_TRUE(mlir::failed(registry.snapshot(graph.entry())));
  auto wrong = contract;
  std::get<ir::DescriptorContract>(wrong.bindings.front()).view =
      ir::ViewType::twoD;
  WorkloadRegistry::ComputeFactory factory =
      [&](const auto &, const auto &) -> std::unique_ptr<MatComputeContext> {
    ++factories;
    return {};
  };
  registry.setCompute("compute.writer", wrong, factory);
  EXPECT_TRUE(mlir::failed(registry.snapshot(graph.entry())));
  registry.setHostInteger("compute.writer", [] { return uint64_t{1}; });
  EXPECT_TRUE(mlir::failed(registry.snapshot(graph.entry())));
  registry.setCompute("compute.writer", contract, factory);
  EXPECT_TRUE(mlir::succeeded(registry.snapshot(graph.entry())));
  EXPECT_EQ(factories, 0u);
  EXPECT_EQ(diagnostics, 3u);
}

TEST(Workloads, ComputeAdapterPreservesSparseWriteMappingsAndReadOnlyStorage) {
  ComputeContext source;
  source.descriptors.push_back(DescriptorUseInfo::sampledImage());
  source.descriptors.push_back(DescriptorUseInfo::storageImage());
  source.descriptors.push_back(DescriptorUseInfo::storageImage(true));
  auto contract = computeContract(source);
  EXPECT_EQ(contract.resultBindings, std::vector<int32_t>{2});
  EXPECT_FALSE(ir::bindingWrites(contract.bindings[1]));
  EXPECT_EQ(ir::bindingDefinition(contract.bindings[1]), ir::ImageAccess{});
  EXPECT_EQ(std::get<ir::DescriptorContract>(contract.bindings[0]).stages,
            VK_SHADER_STAGE_COMPUTE_BIT);
  EXPECT_EQ(ir::bindingDefinition(contract.bindings[2]).access,
            VK_ACCESS_SHADER_WRITE_BIT);
  EXPECT_FALSE(ir::invalidContract(contract));
}

TEST(Workloads, SceneAdapterMapsAttachmentPositionsAndKeepsUnconstrainedViews) {
  Scene source;
  source.attachments.emplace_back(ImageAttachmentUseInfo::Kind::input,
                                  ImageAttachmentUseInfo::LoadOp::load);
  source.attachments.emplace_back(ImageAttachmentUseInfo::Kind::color,
                                  ImageAttachmentUseInfo::LoadOp::clear);
  source.attachments.emplace_back(ImageAttachmentUseInfo::Kind::depth,
                                  ImageAttachmentUseInfo::LoadOp::clear);
  auto contract = sceneContract(source);
  EXPECT_EQ(contract.resultBindings, (std::vector<int32_t>{1, 2}));
  EXPECT_EQ(ir::bindingView(contract.bindings[1]), ir::ViewType::any);
  EXPECT_FALSE(ir::bindingWrites(contract.bindings[0]));
  EXPECT_FALSE(ir::invalidContract(contract));
}
} // namespace
} // namespace imvk::graph
