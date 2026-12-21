#include "GraphTestUtils.hpp"
#include <gtest/gtest.h>
namespace imvk::graph {
TEST(ImageChains, InterleavedPassthroughWritersAndReadersPreserveSource) {
  Context ctx;
  ComputeContext writer, reader;
  writer.descriptors.emplace_back(DescriptorUseInfo::storageImage(true));
  reader.descriptors.emplace_back(DescriptorUseInfo::sampledImage());
  writer.materialization =
      reader.materialization = [](const auto &, const auto &) {
        return std::unique_ptr<MatComputeContext>{};
      };
  Workflow workflow{ctx};
  WorkflowBuilder builder{workflow, workflow.end()};
  auto &image =
      createImage(builder, {16, 16, 1}, VK_FORMAT_R8G8B8A8_UNORM, 1, 4)
          ->results()
          .front();
  auto &initialized = builder.create<ComputePass>(std::array{&image}, writer)
                          ->results()
                          .front();
  for (int i = 0; i < 3; ++i) {
    builder.create<ComputePass>(std::array{&initialized}, writer);
    builder.create<ComputePass>(std::array{&initialized}, reader);
  }
  ASSERT_FALSE(verifyWorkflow(workflow));
  auto chains = prepareWorkflowForMaterialization(workflow);
  EXPECT_FALSE(chains.empty());
  EXPECT_FALSE(verifyWorkflow(workflow));
  EXPECT_GE(
      std::ranges::count_if(
          workflow, [](const auto &node) { return isa<Copy<ImageTy>>(&node); }),
      3);
  AttributesAnalysis attributes{workflow};
  for (auto &node : workflow)
    if (isa<Copy<ImageTy>>(&node)) {
      EXPECT_EQ(
          attributes
              .getAttributesFor<Attributes<ImageTy>>(node.results().front())
              .levels.getConstant(),
          4);
      EXPECT_TRUE(node.uses()[0].hasValue());
      EXPECT_TRUE(node.uses()[1].hasValue());
    }
}
} // namespace imvk::graph
