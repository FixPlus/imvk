#include "imvk/graph/detail/ImageView.hpp"
#include <cstdint>
#include <gtest/gtest.h>

namespace imvk::graph {
namespace {
VKAPI_ATTR VkResult VKAPI_CALL failCreation(VkDevice,
                                            const VkImageViewCreateInfo *,
                                            const VkAllocationCallbacks *,
                                            VkImageView *) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}
VKAPI_ATTR VkResult VKAPI_CALL succeedCreation(VkDevice,
                                               const VkImageViewCreateInfo *,
                                               const VkAllocationCallbacks *,
                                               VkImageView *view) {
  *view = reinterpret_cast<VkImageView>(uintptr_t{1});
  return VK_SUCCESS;
}
TEST(ImageViews, FailedVulkanCreationThrowsInsteadOfReturningNullHandle) {
  VkImageViewCreateInfo info{};
  EXPECT_THROW(detail::checkedCreateImageView(VK_NULL_HANDLE, info, nullptr,
                                              failCreation),
               vkw::VulkanError);
  EXPECT_EQ(detail::checkedCreateImageView(VK_NULL_HANDLE, info, nullptr,
                                           succeedCreation),
            reinterpret_cast<VkImageView>(uintptr_t{1}));
}
} // namespace
} // namespace imvk::graph
