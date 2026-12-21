
#include "imvk/base/DescriptorSet.hpp"
#include "imvk/base/EngineBase.hpp"

#include <boost/container/flat_map.hpp>

namespace imvk {

DescriptorPoolImpl::DescriptorPoolImpl(vkw::Device &device,
                                       vkw::DescriptorSetLayout &&layout,
                                       uint32_t setsPerPool)
    : m_settings([&]() {
        PoolSettings ret{};
        if (setsPerPool == 0)
          throw std::invalid_argument(
              "descriptor setsPerPool must be positive");
        ret.setsPerPool = setsPerPool;
        boost::container::small_flat_map<VkDescriptorType, size_t, 4> counts;
        for (auto &&binding : layout.bindings()) {
          counts.try_emplace(binding.descriptorType, 0u).first->second +=
              setsPerPool * binding.descriptorCount;
        }
        std::ranges::transform(counts, std::back_inserter(ret.sizes),
                               [&setsPerPool](auto &&pair) {
                                 VkDescriptorPoolSize ret{};
                                 ret.type = pair.first;
                                 ret.descriptorCount = pair.second;
                                 return ret;
                               });
        return ret;
      }()),
      m_device(device), m_layout(std::move(layout)) {}

DescriptorPoolImpl::SetHandle DescriptorPoolImpl::createSet() {
  std::lock_guard lock(poolsMutex);
  for (auto &pool : pools) {
    if (pool.currentSetsCount() < m_settings.setsPerPool)
      return {new vkw::DescriptorSet(pool, m_layout), SetDeleter(*this, &pool)};
  }
  pools.emplace_front(m_device.get(), m_settings.setsPerPool,
                      std::span<const VkDescriptorPoolSize>(m_settings.sizes),
                      VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);
  m_poolCount.fetch_add(1u);
  auto &pool = pools.front();
  return {new vkw::DescriptorSet(pool, m_layout), SetDeleter(*this, &pool)};
}
void DescriptorPoolImpl::destroySet(vkw::DescriptorSet *set, void *ctx) {
  // The list lock protects both the record lifetime and Vulkan's external
  // synchronization requirement for allocation/free on a descriptor pool.
  // Retire the detached pool only after releasing the list lock.
  PoolList retired;
  {
    std::lock_guard lock(poolsMutex);
    auto *pool = static_cast<vkw::DescriptorPool *>(ctx);
    delete set;
    if (pool->currentSetsCount() != 0u || pools.size() == 1)
      return;
    auto found =
        std::ranges::find_if(pools, [pool](auto &p) { return &p == pool; });
    assert(found != pools.end());
    retired.splice(retired.end(), pools, found);
    m_poolCount.fetch_sub(1u);
  }
}
const vkw::DescriptorSetLayout &DescriptorPoolImpl::layout() {
  return m_layout;
}

void DescriptorSetImpl::writeDescriptors(vkw::DescriptorSet &set,
                                         FrameID frame) {
  for (auto &&[index, binding] : m_bindings | std::views::enumerate) {
    auto &&[fn, num] = binding;
    std::invoke(fn, frame, set, getUseRaw(index + 1), num);
  }
}
void DescriptorSetImpl::writeDescriptors(FrameID frame) {
  auto &set = get(frame);
  writeDescriptors(*set, frame);
}

DescriptorSetImpl::DescriptorSetImpl(FramedEngine &engine, DescriptorPool pool,
                                     std::span<const Descriptor> bindings)
    : FONode<DescriptorPool::SetHandle, fon_type::swap, DescriptorSetImpl>(
          engine, FOUses(std::move(pool))
                      .addUses(bindings | std::views::transform(
                                              [](auto &&p) -> decltype(auto) {
                                                return std::get<0>(p);
                                              }))) {
  std::ranges::transform(
      bindings, std::back_inserter(m_bindings), [](auto &&tpl) {
        return std::make_pair(std::get<1>(tpl), std::get<2>(tpl));
      });
}

DescriptorPool::SetHandle DescriptorSetImpl::constructNew(FramedEngine &engine,
                                                          FrameID id) {
  auto ret = getUse<DescriptorPool>(0).createSet();
  writeDescriptors(*ret, id);
  return ret;
}

} // namespace imvk