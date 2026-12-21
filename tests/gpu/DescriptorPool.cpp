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

#include "imvk/copy/Engine.hpp"
namespace imvk::test {
class TestEngine : public FramedEngine {
public:
  TestEngine(Context &context) : FramedEngine(context, {.transfer = true}, 3) {}
  void postSubmit(const Frame &) override {}
};
TEST_F(VulkanTest, LatestSubmittedFrameCancellationAndFlush) {
  TestEngine engine{state->context};
  FrameID latest = 0;
  for (int i = 0; i < 10; ++i) {
    engine.submitFrame(
        [&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
          latest = frame.ordinal();
          EXPECT_THROW(engine.waitTill(latest), std::runtime_error);
          return vkw::SubmitInfo{};
        });
    EXPECT_NO_THROW(engine.waitTill(latest));
  }
  EXPECT_THROW(engine.submitFrame(
                   [&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
                     latest = frame.ordinal();
                     throw std::runtime_error("cancel recording");
                   }),
               std::runtime_error);
  EXPECT_NO_THROW(engine.waitTill(latest));
  engine.submitFrame([&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
    latest = frame.ordinal();
    return std::nullopt;
  });
  engine.flush();
  EXPECT_NO_THROW(engine.waitTill(latest));
}
TEST_F(VulkanTest, SubmissionFutureOutlivesCopyEngineAndDroppedExchangeIsSafe) {
  std::future<void> future;
  {
    CopyEngine engine{state->context, {}};
    future = engine.oneTimeSubmit([](auto &) {});
  }
  EXPECT_NO_THROW(future.get());
  TestEngine engine{state->context};
  struct Leaf : FONode<int, fon_type::cow, Leaf> {
    Leaf(FramedEngine &engine) : FONode(engine, 1) {}
    int constructNew(FramedEngine &) { return 1; }
  };
  auto node = engine.createNode<Leaf>();
  engine.submitFrame([&](const Frame &frame) -> std::optional<vkw::SubmitInfo> {
    node->use(frame);
    return vkw::SubmitInfo{};
  });
  { auto discarded = node->exchange(2); }
  EXPECT_EQ(node->get(), 2);
  node.reset();
  engine.flush();
}
} // namespace imvk::test
