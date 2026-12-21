#pragma once
#include <vkw/HostAllocator.hpp>
#include <vkw/Vulkan.hpp>

namespace imvk::graph::detail {
// Injectable Vulkan call boundary; ownership is transferred only after success.
inline VkImageView
checkedCreateImageView(VkDevice device, const VkImageViewCreateInfo &info,
                       const VkAllocationCallbacks *allocator,
                       PFN_vkCreateImageView create) {
  VkImageView view = VK_NULL_HANDLE;
  using vkw::postError;
  using vkw::VulkanError;
  VK_CHECK_RESULT(create(device, &info, allocator, &view));
  return view;
}
} // namespace imvk::graph::detail

