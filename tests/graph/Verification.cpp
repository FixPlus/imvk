#include "GraphTestUtils.hpp"
#include <gtest/gtest.h>
namespace imvk::graph {
TEST(Verification, InvalidImageParametersAreRejectedBeforeLowering) {
  for (int bad = 0; bad < 5; ++bad) {
    Context ctx;
    Workflow workflow{ctx};
    WorkflowBuilder builder{workflow, workflow.end()};
    createImage(builder, bad == 0 ? VkExtent3D{0, 4, 1} : VkExtent3D{4, 4, 1},
                bad == 1 ? VK_FORMAT_UNDEFINED : VK_FORMAT_R8_UNORM,
                bad == 2 ? 0 : 1, bad == 3 ? 0 : (bad == 4 ? 9 : 1));
    ASSERT_TRUE(verifyWorkflow(workflow));
    try {
      prepareWorkflowForMaterialization(workflow);
      FAIL();
    } catch (const MaterializationError &error) {
      EXPECT_EQ(error.code(), MaterializationError::Code::invalidWorkflow);
    }
  }
}
TEST(Verification,
     MissingOperandsAndWrongSchemaTypesAreRejectedBeforeAnalysis) {
  Context ctx;
  Workflow workflow{ctx};
  WorkflowBuilder builder{workflow, workflow.end()};
  auto *copy = builder.create<Copy<ImageTy>>();
  EXPECT_THROW((CompiledWorkflow{workflow}), MaterializationError);
  EXPECT_TRUE(verifyWorkflow(workflow));
  EXPECT_THROW(prepareWorkflowForMaterialization(workflow),
               MaterializationError);
  workflow.erase(copy);
  auto &value = builder.create<Constant<IntegerScalarTy>>(1)->results().front();
  builder.create<Copy<ImageTy>>(value, value);
  EXPECT_TRUE(verifyWorkflow(workflow));
}
TEST(Verification,
     IncompatibleCopyAndMissingComputeRenderCallbacksAreRejected) {
  Context ctx;
  Workflow workflow{ctx};
  WorkflowBuilder builder{workflow, workflow.end()};
  auto &src =
      createImage(builder, {4, 4, 1}, VK_FORMAT_R8_UNORM)->results().front();
  auto &dst =
      createImage(builder, {8, 4, 1}, VK_FORMAT_R8_UNORM)->results().front();
  auto *copy = builder.create<Copy<ImageTy>>(src, dst);
  EXPECT_TRUE(verifyWorkflow(workflow));
  workflow.erase(copy);
  ComputeContext compute;
  auto *pass = builder.create<ComputePass>(compute);
  EXPECT_TRUE(verifyWorkflow(workflow));
  workflow.erase(pass);
  Scene scene;
  builder.create<RenderPass>(scene);
  EXPECT_TRUE(verifyWorkflow(workflow));
}
TEST(Verification, InvalidTopologyAndDeclaredValueTypeMismatchAreDiagnosed) {
  Context ctx;
  Workflow workflow{ctx};
  WorkflowBuilder builder{workflow, workflow.end()};
  auto *copy = builder.create<Copy<ImageTy>>();
  auto &image =
      createImage(builder, {4, 4, 1}, VK_FORMAT_R8_UNORM)->results().front();
  copy->uses()[0].replaceBy(&image);
  copy->uses()[1].replaceBy(&image);
  auto error = verifyWorkflow(workflow);
  ASSERT_TRUE(error);
  EXPECT_TRUE(isa<InvalidTopologyError>(error->error.get()));
  workflow.erase(copy);
  auto &integer =
      builder.create<Constant<IntegerScalarTy>>(1)->results().front();
  copy = builder.create<Copy<ImageTy>>();
  integer.addUse(copy->uses()[0]);
  copy->uses()[1].replaceBy(&image);
  error = verifyWorkflow(workflow);
  ASSERT_TRUE(error);
  EXPECT_TRUE(isa<UseTypeMismatchError>(error->error.get()));
}
TEST(Verification, MissingDynamicProducersAreRejected) {
  Context ctx;
  Workflow workflow{ctx};
  WorkflowBuilder builder{workflow, workflow.end()};
  builder.create<Dynamic<FormatTy>>(std::function<VkFormat()>{});
  EXPECT_TRUE(verifyWorkflow(workflow));
}
} // namespace imvk::graph
