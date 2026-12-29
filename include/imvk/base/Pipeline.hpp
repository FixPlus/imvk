#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>

#include <concepts>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include "imvk/base/DescriptorSet.hpp"
#include "imvk/base/Object.hpp"
#include "imvk/base/Utils.hpp"
#include "imvk/base/detail/Layouts.hpp"

#include "vkw/Pipeline.hpp"
#include "vkw/SPIRVModule.hpp"

#include "boost/container/flat_map.hpp"
#include "boost/container/small_vector.hpp"

#include <array>
#include <numeric>
#include <string_view>
#include <variant>

namespace imvk {

class ShaderFragmentImpl
    : public FONode<vkw::SPIRVModule, fon_type::mut, ShaderFragmentImpl> {
public:
  ShaderFragmentImpl(FramedEngine &engine, auto &&module)
      : FONode<vkw::SPIRVModule, fon_type::mut, ShaderFragmentImpl>(
            engine, std::forward<decltype(module)>(module)) {}
};

class ShaderFragment : public FONodeView<ShaderFragmentImpl> {
public:
  ShaderFragment(auto &&...args)
      : FONodeView<ShaderFragmentImpl>(std::forward<decltype(args)>(args)...) {}
};

class Stage {
public:
  struct Description {
    boost::container::small_vector<ShaderFragment, 2> shaders;
    std::optional<VkShaderStageFlagBits> stage;
    struct Set {
      unsigned num;
      VkShaderStageFlags usedByStages;
      unsigned setsPerPool;
    };
    struct ExternalSet {
      unsigned num;
      vkw::DescriptorSetLayout layout;
      unsigned setsPerPool;
    };
    boost::container::small_vector<std::variant<Set, ExternalSet>, 2> sets;
    // Explicitly omit known linkage-only fragments from layout inference. They
    // still participate in linking. Supply their layouts through reflected
    // fragments or ExternalSet; reflection errors in shaders always propagate.
    boost::container::small_vector<ShaderFragment, 2> unreflectedShaders;
  };

  Stage(FramedEngine &engine, Description &&description);
  Stage(FramedEngine &engine);

  virtual ~Stage() = default;
  FramedEngine &engine() const { return m_engine; }

  VkShaderStageFlagBits stage() const { return m_stage; }
  auto getPushConstants() const {
    return std::span<const VkPushConstantRange>{m_pushConstants};
  }

  bool hasShader() const { return m_module.has_value(); }
  auto &getShader() const { return *m_module; }

  bool hasSet(unsigned binding) const { return m_setIds.contains(binding); }
  unsigned getSetId(unsigned binding) const { return m_setIds.at(binding); }
  auto sets() {
    return std::ranges::subrange{m_setIds.begin(), m_setIds.end()};
  }

protected:
  friend class StageLayoutImpl;
  FramedEngine &m_engine;
  std::optional<vkw::SPIRVModule> m_module;
  boost::container::small_vector<VkPushConstantRange, 3> m_pushConstants;
  boost::container::small_flat_map<unsigned, unsigned, 2> m_setIds;
  VkShaderStageFlagBits m_stage{};
  FOUses pools;
  // Moved into the engine-thread stage node, not retained in collector
  // payloads.
  FOUses pipelineInputs;
};

class StageLayoutImpl
    : public FONode<std::unique_ptr<Stage>, fon_type::mut, StageLayoutImpl> {
public:
  StageLayoutImpl(FramedEngine &engine, std::unique_ptr<Stage> &&description)
      : FONode<std::unique_ptr<Stage>, fon_type::mut, StageLayoutImpl>(
            engine, std::move(description), std::move(description->pools)),
        m_pipelineInputs(std::move(get()->pipelineInputs)) {}
  const FOUses &pipelineUses() const { return m_pipelineInputs; }

private:
  // Lifetime ownership without an invalidation edge through this mut node.
  FOUses m_pipelineInputs;
};

template <std::derived_from<Stage> T>
class StageLayout : public FONodeView<StageLayoutImpl> {
public:
  StageLayout(FramedEngine &en, auto &&...args)
      : FONodeView<StageLayoutImpl>(
            en,
            std::make_unique<T>(en, std::forward<decltype(args)>(args)...)) {}

  StageLayout(StageLayout::BaseNode *ptr) : FONodeView<StageLayoutImpl>(ptr) {}
  const T &get() const { return static_cast<const T &>(*(*this)->get()); }

  FOUses pipelineUses() const {
    return static_cast<const StageLayoutImpl &>(**this).pipelineUses();
  }

  bool hasSet(unsigned binding) const {
    auto &obj = **this;
    return obj.get()->hasSet(binding);
  }
  unsigned getSetId(unsigned binding) const {
    auto &obj = **this;
    return obj.get()->getSetId(binding);
  }
  DescriptorPool getSet(unsigned binding) const {
    auto &obj = **this;
    return obj.template getUse<DescriptorPool>(obj.get()->getSetId(binding));
  }

  auto sets() const {
    auto &obj = **this;
    return obj.get()->sets() | std::views::transform([&obj](auto &&p) {
             return std::tuple<unsigned, DescriptorPool>(
                 p.first, obj.template getUse<DescriptorPool>(p.second));
           });
  }
};

class StageSetImpl final : public FONode<char, fon_type::swap, StageSetImpl> {
public:
  StageSetImpl(FramedEngine &engine, auto &&stage, auto &&sets)
      : FONode<char, fon_type::swap, StageSetImpl>(engine, [&]() {
          assert(std::ranges::size(stage.sets()) == std::ranges::size(sets) &&
                 "stage set created with wrong number of sets");
          FOUses uses(std::forward<decltype(stage)>(stage));
          uses.addUses(std::forward<decltype(sets)>(sets));
          return uses;
        }()) {}
  StageSetImpl(FramedEngine &engine, auto &&stage)
      : FONode<char, fon_type::swap, StageSetImpl>(engine, [&]() {
          assert(std::ranges::size(stage.sets()) == 0 &&
                 "stage set created with wrong number of sets");
          return FOUses(std::forward<decltype(stage)>(stage));
        }()) {}
  char constructNew(FramedEngine &engine, FrameID frame) { return 0; }
  void onUseAction(const Frame &frame, char &obj) {
    // no action required.
  }
};

template <std::derived_from<Stage> T>
class StageSet : public FONodeView<StageSetImpl> {
public:
  StageSet(auto &&...args)
      : FONodeView<StageSetImpl>(std::forward<decltype(args)>(args)...) {}
  StageLayout<T> stage() const {
    return FONodeView<StageSetImpl>::operator->()
        ->template getUse<StageLayout<T>>(0);
  }

  DescriptorSet getSet(unsigned num) const {
    assert(stage().hasSet(num));
    return FONodeView<StageSetImpl>::operator->()
        ->template getUse<DescriptorSet>(stage().getSetId(num) + 1);
  }

  auto sets() const {
    auto st = stage();
    auto &obj = **this;
    return st.sets() | std::views::elements<0> |
           std::views::transform([st, &obj](auto &&p) mutable {
             return std::make_tuple(
                 p, obj.template getUse<DescriptorSet>(st.getSetId(p) + 1));
           });
  }
};

template <std::derived_from<Stage> T> class StageSetBuilder final {
public:
  StageSetBuilder(FramedEngine &engine, const StageLayout<T> &stage)
      : m_engine(engine), m_stage(stage) {
    for (auto &&[setn, _] : stage.sets()) {
      m_setBuilders.insert({setn, std::nullopt});
    }
  };
  DescriptorSetBuilder &addDescriptorSet(unsigned binding) {
    assert(m_setBuilders.contains(binding));
    auto &optSet = m_setBuilders.at(binding);

    if (!optSet) {
      optSet.emplace(m_engine.get(), m_stage.getSet(binding));
    }
    return *optSet;
  }
  operator StageSet<T>() && {
    boost::container::small_vector<DescriptorSet, 2u> sets;
    for (auto &&setBuilder : m_setBuilders | std::views::elements<1>) {
      assert(setBuilder);
      sets.emplace_back(*std::move(setBuilder));
    }
    return StageSet<T>(m_engine.get(), m_stage, sets);
  }

private:
  std::reference_wrapper<FramedEngine> m_engine;
  StageLayout<T> m_stage;
  boost::container::small_flat_map<unsigned,
                                   std::optional<DescriptorSetBuilder>, 2u>
      m_setBuilders;
};

template <typename PipelineTraits>
class PipelineLayoutImpl final
    : public FONode<vkw::PipelineLayout, fon_type::mut,
                    PipelineLayoutImpl<PipelineTraits>> {
private:
  using StageTy = PipelineTraits::StageTy;
  vkw::PipelineLayout init(FramedEngine &engine,
                           VkPipelineLayoutCreateFlags flags, auto &&stages) {
    boost::container::small_vector<
        std::pair<unsigned,
                  std::reference_wrapper<const vkw::DescriptorSetLayout>>,
        4>
        descriptorLayouts;
    boost::container::small_vector<VkPushConstantRange, 4> pushConstants;
    for (StageLayout<StageTy> &stage : stages) {
      std::ranges::transform(
          stage.sets(), std::back_inserter(descriptorLayouts), [](auto &&set) {
            return std::make_pair(
                std::get<0>(set),
                std::ref(std::get<1>(set).descriptorLayout()));
          });
      std::ranges::copy(stage.get().getPushConstants(),
                        std::back_inserter(pushConstants));
    }
    std::ranges::sort(descriptorLayouts, [](auto &&a, auto &&b) {
      return std::get<0>(a) < std::get<0>(b);
    });

    for (size_t i = 1; i < descriptorLayouts.size();) {
      auto &previous = descriptorLayouts[i - 1];
      auto &current = descriptorLayouts[i];
      if (previous.first != current.first) {
        ++i;
        continue;
      }
      if (previous.second.get().flags() != current.second.get().flags() ||
          !std::ranges::equal(previous.second.get().bindings(),
                              current.second.get().bindings(),
                              [](const auto &a, const auto &b) {
                                return detail::sameBinding(a, b);
                              }))
        throw std::invalid_argument(
            "conflicting descriptor set layouts across stages");
      descriptorLayouts.erase(descriptorLayouts.begin() + i);
    }
    boost::container::small_vector<
        std::reference_wrapper<const vkw::DescriptorSetLayout>, 4>
        descriptorLayoutsRaw;
    unsigned expectedSetNum = 0;
    for (auto &&[setNum, set] : descriptorLayouts) {
      if (setNum >= engine.context()
                        .device()
                        .physicalDevice()
                        .properties()
                        .limits.maxBoundDescriptorSets)
        throw std::out_of_range(
            "descriptor set number exceeds maxBoundDescriptorSets");
      while (expectedSetNum < setNum) {
        ++expectedSetNum;
        descriptorLayoutsRaw.emplace_back(engine.dummyDescriptorSetLayout());
      }
      descriptorLayoutsRaw.emplace_back(set.get());
      expectedSetNum = setNum + 1;
    }

    return vkw::PipelineLayout(engine.context().device(), descriptorLayoutsRaw,
                               pushConstants, flags);
  }

public:
  PipelineLayoutImpl(FramedEngine &engine, VkPipelineLayoutCreateFlags flags,
                     std::ranges::range auto &&stages)
      : FONode<vkw::PipelineLayout, fon_type::mut, PipelineLayoutImpl>{
            engine, init(engine, flags, stages), FOUses{stages}} {}
  PipelineLayoutImpl(FramedEngine &engine, VkPipelineLayoutCreateFlags flags,
                     auto &&...stages)
      : FONode<vkw::PipelineLayout, fon_type::mut, PipelineLayoutImpl>{
            engine,
            init(engine, flags,
                 std::array<StageLayout<StageTy>, sizeof...(stages)>{
                     StageLayout<StageTy>{&*stages}...}),
            FOUses{stages...}} {}
};
template <typename PipelineTraits>
class PipelineLayout : public FONodeView<PipelineLayoutImpl<PipelineTraits>> {
public:
  PipelineLayout(auto &&...args)
      : FONodeView<PipelineLayoutImpl<PipelineTraits>>(
            std::forward<decltype(args)>(args)...) {}
  using StageTy = PipelineTraits::StageTy;
  auto stages() const {
    return (*this)->uses() | std::views::transform([](auto &&stage) {
             return StageLayout<StageTy>{
                 static_cast<typename StageLayout<StageTy>::BaseNode *>(
                     &stage)};
           });
  }
};

template <typename PipelineTraits>
class PipelineImpl final
    : public FONode<typename PipelineTraits::HandleTy, fon_type::cow,
                    PipelineImpl<PipelineTraits>> {
public:
  PipelineImpl(FramedEngine &engine, PipelineLayout<PipelineTraits> layout)
      : FONode<typename PipelineTraits::HandleTy, fon_type::cow, PipelineImpl>(
            engine, [&] {
              FOUses uses{layout};
              for (auto stage : layout.stages())
                uses = uses | stage.pipelineUses();
              return uses;
            }()) {}
  typename PipelineTraits::HandleTy constructNew(FramedEngine &engine) {
    auto layout = this->template getUse<PipelineLayout<PipelineTraits>>(0);
    return PipelineTraits::create(engine, layout);
  }
};

template <typename PipelineTraits>
class Pipeline : public FONodeView<PipelineImpl<PipelineTraits>> {
public:
  Pipeline(auto &&...args)
      : FONodeView<PipelineImpl<PipelineTraits>>(
            std::forward<decltype(args)>(args)...) {}
  PipelineLayout<PipelineTraits> layout() const {
    return (*this)->template getUse<PipelineLayout<PipelineTraits>>(0);
  }
};

template <typename Stage1, typename... Stages> class PipelinePool {
private:
  using PipelineTraits = typename Stage1::PipelineTraits;
  constexpr static auto StageCount = sizeof...(Stages) + 1;
  using StageTy = PipelineTraits::StageTy;
  using PipelineKey = std::array<const StageTy *, StageCount>;
  using PipelineTy = Pipeline<PipelineTraits>;
  using PipelineLayoutTy = PipelineLayout<PipelineTraits>;

public:
  PipelinePool(FramedEngine &engine, size_t cacheSize,
               VkPipelineLayoutCreateFlags flags = 0)
      : m_engine(engine), m_pipelineCache(cacheSize), m_flags(flags) {}
  template <typename Arg, typename... Args>
  PipelineTy get(Arg &&arg, Args &&...args)
    requires(std::is_convertible_v<Args, StageLayout<Stages>> && ... &&
             std::is_convertible_v<Arg, StageLayout<Stage1>>)
  {

    PipelineKey key{&arg.get(), &args.get()...};
    PipelineTy &ret = m_pipelineCache.get(key, nullptr);
    if (!ret) {
      PipelineLayoutTy layout(m_engine, m_flags,
                              std::forward<decltype(arg)>(arg),
                              std::forward<decltype(args)>(args)...);
      ret = PipelineTy(m_engine, std::move(layout));
    }
    return ret;
  }

private:
  struct PipelineKeyHash {
    size_t operator()(const PipelineKey &key) const {
      auto ptrHash = std::hash<const StageTy *>{};
      return std::accumulate(
          key.begin(), key.end(), 0ull,
          [&](auto acc, auto &ptr) { return acc ^ ptrHash(ptr); });
    }
  };
  FramedEngine &m_engine;
  Cache<PipelineKey, Pipeline<PipelineTraits>, CachePolicy::LRU,
        PipelineKeyHash>
      m_pipelineCache;
  VkPipelineLayoutCreateFlags m_flags;
};

} // namespace imvk
