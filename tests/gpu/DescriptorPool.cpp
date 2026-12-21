#include "Fixture.hpp"
#include "imvk/base/DescriptorSet.hpp"
#include <barrier>
#include <thread>
#include <vector>

namespace imvk::test {
TEST_F(VulkanTest, DescriptorPoolsConcurrentLastSetDestruction) {
  DescriptorPoolImpl pools{state->device,
                           vkw::DescriptorSetLayout{state->device}, 2};
  constexpr int threads = 8;
  std::barrier rendezvous{threads};
  std::vector<std::jthread> workers;
  for (int i = 0; i < threads; ++i)
    workers.emplace_back([&] {
      for (int iteration = 0; iteration < 100; ++iteration) {
        std::vector<DescriptorPoolImpl::SetHandle> sets;
        for (int n = 0; n < 4; ++n)
          sets.push_back(pools.createSet());
        rendezvous.arrive_and_wait();
        sets.clear();
        rendezvous.arrive_and_wait();
      }
    });
  workers.clear();
  EXPECT_EQ(pools.poolCount(), 1);
}
} // namespace imvk::test
