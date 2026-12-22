#include "GraphTestUtils.hpp"
#include <gtest/gtest.h>
#include <sstream>
namespace imvk::graph {
static_assert(requires(const MaterializationContext &context,
                       const Value &value) { context.get<MatImage>(value); });
TEST(Compilation, SourceIsEditableRepeatableAndIndependentOfCompiledPlan) {
  Context ctx;
  auto source = std::make_unique<Workflow>(ctx);
  WorkflowBuilder builder{*source, source->end()};
  auto &image =
      createImage(builder, {16, 16, 1}, VK_FORMAT_R8_UNORM)->results().front();
  auto &format = builder.create<Constant<FormatTy>>(VK_FORMAT_R16_UNORM)
                     ->results()
                     .front();
  builder.create<ConvertFormat>(image, format);
  std::ostringstream before;
  source->dump(before);
  CompiledWorkflow first{*source};
  std::ostringstream after;
  source->dump(after);
  EXPECT_EQ(before.str(), after.str());
  ASSERT_EQ(first.imageChains().size(), 1);
  EXPECT_EQ(first.imageChains().front().imageInfo.extent,
            (VkExtent3D{16, 16, 1}));
  for (auto &node : *source)
    if (auto *extents = dyn_cast<Constant<ExtentsTy>>(&node))
      extents->setValue({32, 32, 1});
  CompiledWorkflow second{*source};
  EXPECT_EQ(first.imageChains().front().imageInfo.extent,
            (VkExtent3D{16, 16, 1}));
  EXPECT_EQ(second.imageChains().front().imageInfo.extent,
            (VkExtent3D{32, 32, 1}));
  source.reset();
  EXPECT_FALSE(verifyWorkflow(first.workflow()));
  EXPECT_FALSE(verifyWorkflow(second.workflow()));
  CompiledWorkflow moved{std::move(first)};
  EXPECT_FALSE(verifyWorkflow(moved.workflow()));
  EXPECT_EQ(moved.imageChains().size(), 1);
}
} // namespace imvk::graph
