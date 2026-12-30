#include "../../HostWorkloads.hpp"
#include <gtest/gtest.h>

#include "imvk/graph/IR/Builders.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>

namespace imvk::graph {
namespace {

static_assert(HostResult<uint64_t> && HostResult<VkFormat>);
static_assert(!HostResult<uint32_t> && !HostResult<int64_t>);

template <HostResult T> struct HostFactory {
  T value;
  std::unique_ptr<SingleResultHost<T>>
  operator()(const RuntimeEnvironment &,
             const typename HostContext::RuntimeInfo &) const {
    return {};
  }
};

TEST(Workloads, HostSignaturesRoundTripAndMatchAllArguments) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  using K = ir::HostValueKind;
  HostContext host{{K::integer, K::format, K::extent, K::imageKind},
                   {K::integer, K::format, K::extent, K::imageKind},
                   {}};
  auto contract = hostContract(host);
  auto declaration = graph.declareWorkload("mixed", contract);
  ASSERT_TRUE(mlir::succeeded(declaration));
  auto decoded = ir::readContract(*declaration);
  ASSERT_TRUE(mlir::succeeded(decoded));
  EXPECT_EQ(*decoded, contract);
  auto extent = graph.extent({8, 8, 1});
  llvm::SmallVector<mlir::Value> inputs{graph.integer(1),
                                        graph.format(VK_FORMAT_R32_UINT),
                                        extent.components, extent.kind};
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration, inputs)));
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(graph.call(*declaration)));
  auto wrong = inputs;
  wrong[0] = inputs[1];
  EXPECT_TRUE(mlir::failed(graph.call(*declaration, wrong)));
  auto empty = graph.declareWorkload("empty", hostContract({}));
  ASSERT_TRUE(mlir::succeeded(empty));
  ASSERT_TRUE(mlir::succeeded(graph.call(*empty)));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(graph.module())));
  auto invalid = contract;
  invalid.hostInputs.push_back(static_cast<K>(999));
  EXPECT_TRUE(ir::invalidContract(invalid));
  invalid = contract;
  invalid.bindings.push_back(ir::storageImage());
  EXPECT_TRUE(ir::invalidContract(invalid));
  WorkloadRegistry registry;
  host.materialize = [](const auto &,
                        const auto &) -> std::unique_ptr<MatHostContext> {
    return {};
  };
  registry.setHost("mixed", host);
  auto call = *graph.entry().getOps<ir::HostCallOp>().begin();
  EXPECT_TRUE(mlir::succeeded(registry.resolve(*call)));
  host.inputs[0] = K::format;
  registry.setHost("mixed", host);
  EXPECT_TRUE(mlir::failed(registry.resolve(*call)));
}

TEST(Workloads, HostContractsAndFactoriesValidateResultTypes) {
  HostContext integer = singleHost<uint64_t>();
  HostContext format = singleHost<VkFormat>();
  const auto integerContract = hostContract(integer);
  const auto formatContract = hostContract(format);
  EXPECT_EQ(integerContract.kind, ir::WorkloadKind::host);
  EXPECT_EQ(integerContract.hostResults,
            std::vector{ir::HostValueKind::integer});
  EXPECT_EQ(formatContract.kind, ir::WorkloadKind::host);
  EXPECT_EQ(formatContract.hostResults, std::vector{ir::HostValueKind::format});
  for (const auto &contract : {integerContract, formatContract}) {
    EXPECT_TRUE(contract.bindings.empty());
    EXPECT_TRUE(contract.resultBindings.empty());
    EXPECT_FALSE(ir::invalidContract(contract));
  }
  WorkloadRegistry registry;
  EXPECT_THROW(registry.setHost("integer", integer), std::invalid_argument);
  EXPECT_THROW(registry.setHost("format", format), std::invalid_argument);
  EXPECT_THROW(registry.setHostInteger("integer", {}), std::invalid_argument);
  EXPECT_THROW(registry.setHostFormat("format", {}), std::invalid_argument);
  integer.materialize = HostFactory<uint64_t>{7};
  format.materialize = HostFactory<VkFormat>{VK_FORMAT_R32_UINT};
  EXPECT_NO_THROW(
      registry.setHost("integer", integerContract, format.materialize));
  EXPECT_NO_THROW(
      registry.setHost("format", formatContract, integer.materialize));
  EXPECT_THROW(
      registry.setHost("compute", computeContract({}), integer.materialize),
      std::invalid_argument);
}

TEST(Workloads, HostResolutionDoesNotInvokeFactoriesOrAdapterCallbacks) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  WorkloadRegistry registry;
  unsigned factories = 0, callbacks = 0;
  HostContext integer = singleHost<uint64_t>();
  integer.materialize =
      [&](const auto &,
          const auto &) -> std::unique_ptr<SingleResultHost<uint64_t>> {
    ++factories;
    return {};
  };
  const auto integerContract = hostContract(integer);
  auto declaration = graph.declareWorkload("host", integerContract);
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration)));
  auto call = *graph.entry().getOps<ir::HostCallOp>().begin();
  registry.setHost("host", integer);
  EXPECT_TRUE(mlir::succeeded(registry.resolve(*call)));
  registry.setHostInteger("host", [&] {
    ++callbacks;
    return uint64_t{7};
  });
  auto adapted = registry.resolve(*call);
  ASSERT_TRUE(mlir::succeeded(adapted));
  EXPECT_TRUE(
      std::holds_alternative<WorkloadRegistry::HostFactory>(adapted->factory));
  registry.setHostFormat("host", [&] {
    ++callbacks;
    return uint32_t{VK_FORMAT_R32_UINT};
  });
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(registry.resolve(*call)));
  EXPECT_EQ(factories, 0u);
  EXPECT_EQ(callbacks, 0u);
}

TEST(Workloads, MissingAndWrongContractsFailWithoutInvokingFactories) {
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  ir::WorkloadContract contract{
      ir::WorkloadKind::compute, {}, {ir::storageImage(true)}, {0}};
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
      "host", {ir::WorkloadKind::host, {ir::HostValueKind::integer}, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration)));
  auto call = *graph.entry().getOps<ir::HostCallOp>().begin();
  WorkloadRegistry registry;
  registry.setHost("host", HostContext{singleHost<uint64_t>().results,
                                       {},
                                       HostFactory<uint64_t>{7}});
  auto original = registry.resolve(*call);
  ASSERT_TRUE(mlir::succeeded(original));
  registry.setHost("host", HostContext{singleHost<uint64_t>().results,
                                       {},
                                       HostFactory<uint64_t>{13}});
  auto replacement = registry.resolve(*call);
  ASSERT_TRUE(mlir::succeeded(replacement));
  registry = {};
  EXPECT_EQ(std::get<WorkloadRegistry::HostFactory>(original->factory)
                .target<HostFactory<uint64_t>>()
                ->value,
            7u);
  EXPECT_EQ(std::get<WorkloadRegistry::HostFactory>(replacement->factory)
                .target<HostFactory<uint64_t>>()
                ->value,
            13u);
}
TEST(Workloads, ThrowingFactoryCopiesPreserveRecordsAndRegistry) {
  struct CopyFailure {};
  struct Factory {
    explicit Factory(bool &fail) : fail(fail) {}
    Factory(const Factory &other) : fail(other.fail) {
      if (fail)
        throw CopyFailure{};
    }
    std::unique_ptr<SingleResultHost<uint64_t>>
    operator()(const RuntimeEnvironment &,
               const HostContext::RuntimeInfo &) const {
      return {};
    }
    bool &fail;
  };
  mlir::MLIRContext context;
  ir::GraphBuilder graph(context);
  auto declaration = graph.declareWorkload(
      "host", {ir::WorkloadKind::host, {ir::HostValueKind::integer}, {}, {}});
  ASSERT_TRUE(mlir::succeeded(declaration));
  ASSERT_TRUE(mlir::succeeded(graph.call(*declaration)));
  auto call = *graph.entry().getOps<ir::HostCallOp>().begin();
  bool fail = false;
  WorkloadRegistry registry;
  registry.setHost(
      "host", HostContext{singleHost<uint64_t>().results, {}, Factory(fail)});
  auto original = registry.resolve(*call);
  ASSERT_TRUE(mlir::succeeded(original));
  WorkloadRegistry::Record target{
      {ir::WorkloadKind::host, {ir::HostValueKind::format}, {}, {}},
      WorkloadRegistry::HostFactory(HostFactory<VkFormat>{VK_FORMAT_R32_UINT})};
  const auto before = target.contract;
  fail = true;
  EXPECT_THROW((void)registry.resolve(*call), CopyFailure);
  EXPECT_THROW((WorkloadRegistry(registry)), CopyFailure);
  EXPECT_THROW(target = *original, CopyFailure);
  EXPECT_EQ(target.contract, before);
  ASSERT_TRUE(
      std::holds_alternative<WorkloadRegistry::HostFactory>(target.factory));
  EXPECT_EQ(std::get<WorkloadRegistry::HostFactory>(target.factory)
                .target<HostFactory<VkFormat>>()
                ->value,
            VK_FORMAT_R32_UINT);
  fail = false;
  target = *original;
  EXPECT_EQ(target.contract, original->contract);
  EXPECT_NE(
      std::get<WorkloadRegistry::HostFactory>(target.factory).target<Factory>(),
      nullptr);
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
