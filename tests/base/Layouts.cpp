#include "imvk/base/detail/Layouts.hpp"
#include <gtest/gtest.h>
#include <vector>
#include <vulkan/vulkan.h>
namespace imvk::detail {
TEST(Layouts, FragmentBindingMergePreservesArraysAndCombinesStageVisibility) {
  std::vector<VkDescriptorSetLayoutBinding> bindings;
  mergeBinding(bindings, VkDescriptorSetLayoutBinding{
                             3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4,
                             VK_SHADER_STAGE_VERTEX_BIT, nullptr});
  mergeBinding(bindings, VkDescriptorSetLayoutBinding{
                             3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4,
                             VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
  ASSERT_EQ(bindings.size(), 1);
  EXPECT_EQ(bindings[0].descriptorCount, 4);
  EXPECT_EQ(bindings[0].stageFlags,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
  EXPECT_THROW(
      mergeBinding(bindings, (VkDescriptorSetLayoutBinding{
                                 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2,
                                 VK_SHADER_STAGE_FRAGMENT_BIT, nullptr})),
      std::invalid_argument);
}
} // namespace imvk::detail
