#include "../Test.hpp"

#include "imvk/compute/Engine.hpp"
#include "imvk/graph/Workloads.hpp"
#include <type_traits>
namespace imvk {
static_assert(!ComputeEngine::available);
static_assert(!std::is_constructible_v<ComputeEngine, Context &,
                                       const ComputeEngineCreateInfo &>);
static_assert(std::is_default_constructible_v<graph::ComputeContext>);
TEST(ComponentStatus, StandaloneComputeIsExplicitlyUnavailable) {
  EXPECT_FALSE(ComputeEngine::available);
}
} // namespace imvk
