#include <gtest/gtest.h>

#include "imvk/graph/LegacyImport.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/Transforms/Passes.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Pass/PassManager.h>

namespace imvk::graph {
namespace {
class CustomCommand final : public Node {
public:
  explicit CustomCommand(Context &context)
      : Node(context, EmptyUses, std::array<Node::Def, 0>{}) {}
  std::optional<VerifyError> verify(Context &,
                                    const AttributesAnalysis &) const override {
    return {};
  }
  std::string_view name() const override { return "custom_command"; }
  void dumpAttributes(std::ostream &) const override {}
  bool hasVisibleSideEffects() const override { return true; }
  const AttributesBase *
  getAttributes(Context &, const Value &,
                std::span<const AttributesBase *>) const override {
    return nullptr;
  }
  bool materialize(MaterializationContext &) override { return false; }

private:
  CustomCommand() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>(new CustomCommand);
  }
};

TEST(LegacyImport,
     DefaultRenderComputeGraphSurvivesLegacyDestructionAndReparse) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> imported;
  {
    Context legacy;
    Workflow workflow(legacy);
    WorkflowBuilder builder(workflow, workflow.end());
    Scene offscreen, main;
    offscreen.attachments.emplace_back(ImageAttachmentUseInfo::Kind::color,
                                       ImageAttachmentUseInfo::LoadOp::clear);
    main.attachments = offscreen.attachments;
    main.attachments.emplace_back(ImageAttachmentUseInfo::Kind::depth,
                                  ImageAttachmentUseInfo::LoadOp::clear);
    main.descriptors.push_back(DescriptorUseInfo::sampledImage());
    ComputeContext compute;
    compute.descriptors.push_back(DescriptorUseInfo::storageImage(true));
    auto &extent = builder.create<ScreenExtents>()->results().front();
    auto &one = builder.create<Constant<IntegerScalarTy>>(1)->results().front();
    auto image = [&](VkFormat format) -> Value & {
      auto &value =
          builder.create<Constant<FormatTy>>(format)->results().front();
      return builder.create<MakeImage>(extent, value, one, one)
          ->results()
          .front();
    };
    auto &color = image(VK_FORMAT_R8G8B8A8_UNORM);
    auto &depth = image(VK_FORMAT_D32_SFLOAT);
    auto &rendered = builder
                         .create<RenderPass>(std::array{&color},
                                             Node::EmptyValues, offscreen)
                         ->results()
                         .front();
    auto &shuffled =
        builder.create<ComputePass>(std::array{&rendered}, compute)
            ->results()
            .front();
    auto &final = builder
                      .create<RenderPass>(std::array{&color, &depth},
                                          std::array{&shuffled}, main)
                      ->results()
                      .front();
    builder.create<Present>(final);
    LegacyImportOptions options;
    options.scenes = {{&offscreen, "scene.offscreen"}, {&main, "scene.main"}};
    options.compute = {{&compute, "compute.shuffle"}};
    auto result = importWorkflow(workflow, context, options);
    ASSERT_TRUE(mlir::succeeded(result));
    imported = std::move(*result);
  }
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*imported)));
  EXPECT_TRUE(imported->lookupSymbol<ir::ExternOp>("scene.offscreen"));
  EXPECT_TRUE(imported->lookupSymbol<ir::ExternOp>("scene.main"));
  auto entry = imported->lookupSymbol<mlir::func::FuncOp>("frame");
  EXPECT_EQ(std::distance(entry.getOps<ir::RenderPassOp>().begin(),
                          entry.getOps<ir::RenderPassOp>().end()),
            2);
  EXPECT_EQ(std::distance(entry.getOps<ir::ComputePassOp>().begin(),
                          entry.getOps<ir::ComputePassOp>().end()),
            1);
  std::string text;
  llvm::raw_string_ostream stream(text);
  imported->print(stream);
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  ASSERT_TRUE(parsed);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*parsed)));
  mlir::PassManager manager(&context);
  ir::buildCompilationPipeline(manager);
  ASSERT_TRUE(mlir::succeeded(manager.run(*parsed)));
  auto planned =
      ir::readResourcePlan(parsed->lookupSymbol<mlir::func::FuncOp>("frame"));
  ASSERT_TRUE(mlir::succeeded(planned));
  EXPECT_EQ(planned->size(), 3u);
  EXPECT_EQ(
      llvm::count_if(*planned,
                     [](const auto &storage) { return storage.presented; }),
      1);
}

TEST(LegacyImport, NamedDynamicSourcesAreNotInvokedDuringImport) {
  Context legacy;
  Workflow workflow(legacy);
  WorkflowBuilder builder(workflow, workflow.end());
  unsigned invocations = 0;
  auto *layers = builder.create<Dynamic<IntegerScalarTy>>([&] {
    ++invocations;
    return size_t{1};
  });
  auto *format = builder.create<Dynamic<FormatTy>>([&] {
    ++invocations;
    return VK_FORMAT_R8G8B8A8_UNORM;
  });
  auto &extent = builder.create<Constant<ExtentsTy>>(VkExtent3D{16, 16, 1})
                     ->results()
                     .front();
  auto &image =
      builder
          .create<MakeImage>(extent, format->results()[0], layers->results()[0],
                             layers->results()[0])
          ->results()[0];
  LegacyImportOptions options;
  options.hostSources = {{layers, "host.layers"}, {format, "host.format"}};
  options.outputs = {{"image", &image}};
  mlir::MLIRContext context;
  auto result = importWorkflow(workflow, context, options);
  ASSERT_TRUE(mlir::succeeded(result));
  EXPECT_EQ(invocations, 0u);
  auto entry = (*result)->lookupSymbol<mlir::func::FuncOp>("frame");
  EXPECT_EQ(std::distance(entry.getOps<ir::HostCallOp>().begin(),
                          entry.getOps<ir::HostCallOp>().end()),
            2);
  EXPECT_EQ(entry.getNumResults(), 1u);
  mlir::ScopedDiagnosticHandler handler(
      &context, [](mlir::Diagnostic &) { return mlir::success(); });
  EXPECT_TRUE(mlir::failed(importWorkflow(workflow, context)));
}

TEST(LegacyImport, UnknownCustomNodesRequireAnExplicitAdapter) {
  Context legacy;
  Workflow workflow(legacy);
  WorkflowBuilder builder(workflow, workflow.end());
  auto *custom = builder.create<CustomCommand>();
  mlir::MLIRContext context;
  std::string diagnostics;
  mlir::ScopedDiagnosticHandler handler(
      &context, [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(diagnostics);
        diagnostic.print(stream);
        return mlir::success();
      });
  EXPECT_TRUE(mlir::failed(importWorkflow(workflow, context)));
  EXPECT_NE(diagnostics.find("unsupported custom node"), std::string::npos);
  LegacyImportOptions options;
  options.adapters[custom] = [](const Node &, ir::GraphBuilder &graph,
                                llvm::ArrayRef<ImportedValue>)
      -> mlir::FailureOr<llvm::SmallVector<ImportedValue>> {
    ir::WorkloadContract contract;
    auto declaration = graph.declareWorkload("command.custom", contract);
    if (mlir::failed(declaration) || mlir::failed(graph.call(*declaration)))
      return mlir::failure();
    return llvm::SmallVector<ImportedValue>{};
  };
  auto result = importWorkflow(workflow, context, options);
  ASSERT_TRUE(mlir::succeeded(result));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(**result)));
}
} // namespace
} // namespace imvk::graph

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
