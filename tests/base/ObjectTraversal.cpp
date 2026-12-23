#include "../Test.hpp"

#include "imvk/base/Object.hpp"
#include <unordered_map>
#include <vector>

namespace imvk {
namespace {
struct Node final : FONodeBase {
  explicit Node(FOUses &&uses = {}) : FONodeBase(std::move(uses)) {}
  void onUse(const Frame &) override {}
  bool isUsed(const Frame &) const override { return false; }
  void markUsed(const Frame &) override {}
};
struct Reconstructible final : FOReconstructible {
  explicit Reconstructible(FOUses &&uses = {})
      : FOReconstructible(true, std::move(uses)) {}
  unsigned constructions = 0, destructions = 0;
  void onConstruct() override { ++constructions; }
  void onDestruct(bool) override { ++destructions; }
  void onUse(const Frame &) override {}
  bool isUsed(const Frame &) const override { return false; }
  void markUsed(const Frame &) override {}
};
TEST(ObjectTraversal, RepeatedInvalidationDestroysEachPayloadOnce) {
  Ref<Reconstructible> first{new Reconstructible}, second{new Reconstructible};
  Ref<Reconstructible> image{new Reconstructible{FOUses{first, second}}};
  image->construct();
  EXPECT_EQ(image->constructions, 1u);
  first->destroy();
  second->destroy();
  image->destroy();
  EXPECT_EQ(image->destructions, 1u);
  image->construct();
  EXPECT_EQ(image->constructions, 2u);
  image->destroy();
  EXPECT_EQ(image->destructions, 2u);
}
TEST(ObjectTraversal, WideAndDeepDependencyGraphsSurviveStackGrowth) {
  std::vector<Ref<Node>> nodes;
  nodes.emplace_back(new Node);
  FOUses rootUses;
  for (int i = 0; i < 128; ++i) {
    nodes.emplace_back(new Node{FOUses{nodes.front()}});
    rootUses.addUse(nodes.back());
  }
  nodes.emplace_back(new Node{std::move(rootUses)});
  for (int i = 0; i < 256; ++i)
    nodes.emplace_back(new Node{FOUses{nodes.back()}});
  std::unordered_map<FONodeBase *, size_t> order;
  auto accept = [](auto &current, auto &neighbor) {
    // Both arguments must remain valid while the traversal pushes neighbors.
    EXPECT_NE(&current, &neighbor);
    return true;
  };
  nodes.front()->users_topological_traverse(false, accept, [&](auto &node) {
    EXPECT_TRUE(order.emplace(&node, order.size()).second);
  });
  ASSERT_EQ(order.size(), nodes.size());
  for (const auto &node : nodes)
    for (auto &use : node->uses())
      EXPECT_LT(order.at(&use), order.at(node.get()));
  order.clear();
  nodes.back()->uses_topological_traverse(true, accept, [&](auto &node) {
    EXPECT_TRUE(order.emplace(&node, order.size()).second);
  });
  ASSERT_EQ(order.size(), nodes.size());
  for (const auto &node : nodes)
    for (auto &use : node->uses())
      EXPECT_LT(order.at(&use), order.at(node.get()));
  while (!nodes.empty())
    nodes.pop_back();
}
} // namespace
} // namespace imvk
