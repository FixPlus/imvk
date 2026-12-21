// Graph assertions execute without a Vulkan device. The volatile member
// pointers force each component's real out-of-line symbols into the link while
// keeping the consumer executable usable on builders without a GPU/display.
#include <imvk/base/Context.hpp>

#if defined(IMVK_CONSUMER_IMVK) || defined(IMVK_CONSUMER_COPY)
#include <imvk/copy/Engine.hpp>
#endif
#if defined(IMVK_CONSUMER_IMVK) || defined(IMVK_CONSUMER_GRAPHICS)
#include <imvk/graphics/Engine.hpp>
#endif
#if defined(IMVK_CONSUMER_IMVK) || defined(IMVK_CONSUMER_GRAPH)
#include <imvk/graph/Types.hpp>
#endif

#include <array>
#include <ranges>

int main() {
  // std::views::enumerate requires C++23 from the imported target.
  unsigned sum = 0;
  for (auto [index, value] : std::views::enumerate(std::array{1u, 2u, 3u}))
    sum += static_cast<unsigned>(index) + value;
  if (sum != 9)
    return 1;

  auto volatile allocateQueue = &imvk::Context::allocateQueue;
  if (allocateQueue == nullptr)
    return 2;
#if defined(IMVK_CONSUMER_IMVK) || defined(IMVK_CONSUMER_COPY)
  auto volatile copy = &imvk::CopyEngine::copy;
  if (copy == nullptr)
    return 3;
#endif
#if defined(IMVK_CONSUMER_IMVK) || defined(IMVK_CONSUMER_GRAPHICS)
  auto volatile constructSemaphore = &imvk::SSemaphoreImpl::constructOne;
  if (constructSemaphore == nullptr)
    return 4;
#endif
#if defined(IMVK_CONSUMER_IMVK) || defined(IMVK_CONSUMER_GRAPH)
  imvk::graph::FormatConstraintInfo format;
  using Constraint = imvk::graph::FormatConstraintInfo;
  format.addChannelConstraint(Constraint::Channel::R, 8,
                              Constraint::NumericFormat::UNORM);
  if (!format.isCompatible(VK_FORMAT_R8G8B8A8_UNORM) ||
      format.isCompatible(VK_FORMAT_R32_SFLOAT))
    return 5;
#endif
  return 0;
}
