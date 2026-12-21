#include "imvk/compute/Engine.hpp"
#include "imvk/graph/Nodes.hpp"
#include <gtest/gtest.h>
#include <type_traits>
namespace imvk {
static_assert(!ComputeEngine::available);
static_assert(!std::is_constructible_v<ComputeEngine, Context &,
                                       const ComputeEngineCreateInfo &>);
static_assert(std::is_base_of_v<graph::Node, graph::ComputePass>);
TEST(ComponentStatus, StandaloneComputeIsExplicitlyUnavailable) {
  EXPECT_FALSE(ComputeEngine::available);
}
} // namespace imvk
