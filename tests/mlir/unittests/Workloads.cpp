#include <gtest/gtest.h>

#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>

namespace imvk::graph {
namespace {

TEST(Workloads, MissingAndWrongContractsFailWithoutInvokingFactories) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  ir::WorkloadContract contract{
      ir::WorkloadKind::compute, std::nullopt, {ir::storageImage(true)}, {0}};
  auto declaration = graph.declareWorkload("compute.writer", contract);
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto image = graph.makeImage(graph.extent({8, 8, 1}), graph.format(37));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, image)));
  auto call = *graph.entry().getOps<ir::ComputePassOp>().begin();
  WorkloadRegistry registry;
  unsigned factories = 0, diagnostics = 0;
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &) {
    ++diagnostics;
    return mlir::success();
  });
  EXPECT_TRUE(mlir::failed(registry.resolve(*call)));
  auto wrong = contract;
  std::get<ir::DescriptorContract>(wrong.bindings.front()).view =
      ir::ViewType::twoD;
  WorkloadRegistry::ComputeFactory factory =
      [&](const auto &, const auto &) -> std::unique_ptr<MatComputeContext> {
    ++factories;
    return {};
  };
  registry.setCompute("compute.writer", wrong, factory);
  EXPECT_TRUE(mlir::failed(registry.resolve(*call)));
  registry.setHostInteger("compute.writer", [] { return uint64_t{1}; });
  EXPECT_TRUE(mlir::failed(registry.resolve(*call)));
  registry.setCompute("compute.writer", contract, factory);
  EXPECT_TRUE(mlir::succeeded(registry.resolve(*call)));
  EXPECT_EQ(factories, 0u);
  EXPECT_EQ(diagnostics, 3u);
}

TEST(Workloads, ComputeAdapterPreservesSparseWriteMappingsAndReadOnlyStorage) {
  ComputeContext source;
  source.descriptors.push_back(ir::sampledImage(VK_SHADER_STAGE_COMPUTE_BIT));
  source.descriptors.push_back(ir::storageImage());
  source.descriptors.push_back(ir::storageImage(true));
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
TEST(Workloads, MissingCalleeAndDeclarationProduceDiagnostics) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  auto declaration = graph.declareWorkload("command", {});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration)));
  auto call = *graph.entry().getOps<ir::CommandCallOp>().begin();
  WorkloadRegistry registry;
  registry.setCommand("command", {}, [](const auto &, auto) -> MatNode {
    return [](auto &, const auto &) {};
  });
  std::string diagnostics;
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &d) {
    llvm::raw_string_ostream stream(diagnostics);
    d.print(stream);
    return mlir::success();
  });
  call->removeAttr("callee");
  EXPECT_TRUE(mlir::failed(registry.resolve(*call)));
  EXPECT_NE(diagnostics.find("callee"), std::string::npos);
  call->setAttr("callee", mlir::FlatSymbolRefAttr::get(&context, "unknown"));
  diagnostics.clear();
  EXPECT_TRUE(mlir::failed(registry.resolve(*call)));
  EXPECT_NE(diagnostics.find("missing workload declaration @unknown"),
            std::string::npos);
}

TEST(Workloads, ResolvedRecordsOwnCopiesAndSurviveRegistryReplacement) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  auto declaration = graph.declareWorkload(
      "host", {ir::WorkloadKind::host, ir::HostResultKind::integer, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration)));
  auto call = *graph.entry().getOps<ir::HostCallOp>().begin();
  WorkloadRegistry registry;
  registry.setHostInteger("host", [value = uint64_t{7}] { return value; });
  auto original = registry.resolve(*call);
  ASSERT_TRUE(mlir::succeeded(original));
  registry.setHostInteger("host", [] { return uint64_t{13}; });
  auto replacement = registry.resolve(*call);
  ASSERT_TRUE(mlir::succeeded(replacement));
  registry = {};
  EXPECT_EQ(std::get<WorkloadRegistry::HostInteger>(original->factory)(), 7u);
  EXPECT_EQ(std::get<WorkloadRegistry::HostInteger>(replacement->factory)(),
            13u);
}
TEST(Workloads, ThrowingCallbackCopiesPreserveRecordsAndRegistry) {
  struct CopyFailure {};
  struct Callback {
    explicit Callback(bool &fail) : fail(fail) {}
    Callback(const Callback &other) : fail(other.fail) {
      if (fail)
        throw CopyFailure{};
    }
    uint64_t operator()() const { return 7; }
    bool &fail;
  };
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  auto declaration = graph.declareWorkload(
      "host", {ir::WorkloadKind::host, ir::HostResultKind::integer, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration)));
  auto call = *graph.entry().getOps<ir::HostCallOp>().begin();
  bool fail = false;
  WorkloadRegistry registry;
  registry.setHostInteger("host", Callback(fail));
  auto original = registry.resolve(*call);
  ASSERT_TRUE(mlir::succeeded(original));
  WorkloadRegistry::Record target{
      {ir::WorkloadKind::host, ir::HostResultKind::format, {}, {}},
      WorkloadRegistry::HostFormat([] { return uint32_t{37}; })};
  const auto before = target.contract;
  fail = true;
  EXPECT_THROW((void)registry.resolve(*call), CopyFailure);
  EXPECT_THROW((WorkloadRegistry(registry)), CopyFailure);
  EXPECT_THROW(target = *original, CopyFailure);
  EXPECT_EQ(target.contract, before);
  ASSERT_TRUE(
      std::holds_alternative<WorkloadRegistry::HostFormat>(target.factory));
  EXPECT_EQ(std::get<WorkloadRegistry::HostFormat>(target.factory)(), 37u);
  fail = false;
  target = *original;
  EXPECT_EQ(target.contract, original->contract);
  EXPECT_EQ(std::get<WorkloadRegistry::HostInteger>(target.factory)(), 7u);
  EXPECT_TRUE(mlir::succeeded(registry.resolve(*call)));
}
TEST(Workloads, SceneAdapterMapsAttachmentPositionsAndKeepsUnconstrainedViews) {
  Scene source;
  ir::AttachmentContract input;
  input.role = ir::AttachmentRole::input;
  input.load = ir::LoadOp::load;
  input.store = ir::StoreOp::dontCare;
  input.use = {VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
               VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
               VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  source.attachments = {input, ir::colorAttachment(), ir::depthAttachment()};
  auto contract = sceneContract(source);
  EXPECT_EQ(contract.resultBindings, (std::vector<int32_t>{1, 2}));
  EXPECT_EQ(ir::bindingView(contract.bindings[1]), ir::ViewType::any);
  EXPECT_FALSE(ir::bindingWrites(contract.bindings[0]));
  EXPECT_FALSE(ir::invalidContract(contract));
}
} // namespace
} // namespace imvk::graph
