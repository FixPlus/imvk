#include "GraphLayout.hpp"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <map>
#include <random>

namespace imvk::utils {
namespace {
LayoutPoint bounds(const std::vector<LayoutNode> &nodes,
                   const std::vector<LayoutPoint> &positions) {
  LayoutPoint result;
  for (size_t i = 0; i < nodes.size(); ++i) {
    result.x = std::max(result.x, positions[i].x + nodes[i].width);
    result.y = std::max(result.y, positions[i].y + nodes[i].height);
  }
  return result;
}
void checkGeometry(const std::vector<LayoutNode> &nodes,
                   const std::vector<LayoutPoint> &positions) {
  ASSERT_EQ(nodes.size(), positions.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    ASSERT_TRUE(std::isfinite(positions[i].x) && std::isfinite(positions[i].y));
    EXPECT_GE(positions[i].x, 0);
    EXPECT_GE(positions[i].y, 0);
    for (size_t j = 0; j < i; ++j)
      EXPECT_TRUE(positions[i].x + nodes[i].width <= positions[j].x ||
                  positions[j].x + nodes[j].width <= positions[i].x ||
                  positions[i].y + nodes[i].height <= positions[j].y ||
                  positions[j].y + nodes[j].height <= positions[i].y)
          << "overlapping nodes " << nodes[i].id << " and " << nodes[j].id;
  }
}
TEST(OriginalGraphLayout, SourceRetainsFixedColumnsAndMinimumRowHeight) {
  std::vector<LayoutNode> nodes{
      {1, 200, 80}, {2, 300, 160}, {3, 250, 90}, {4, 500, 220}};
  std::vector<LayoutEdge> edges{{0, 1}, {0, 2}, {1, 3}, {2, 3}};
  EXPECT_EQ(originalGraphLayout(nodes, edges, GraphLayoutView::source),
            (std::vector<LayoutPoint>{{0, 0}, {420, 0}, {420, 195}, {840, 0}}));
}
TEST(OriginalGraphLayout, CompiledRetainsMeasuredColumnsAndRowGaps) {
  std::vector<LayoutNode> nodes{
      {1, 200, 80}, {2, 300, 160}, {3, 250, 90}, {4, 500, 220}};
  std::vector<LayoutEdge> edges{{0, 1}, {0, 2}, {1, 3}, {2, 3}};
  EXPECT_EQ(originalGraphLayout(nodes, edges, GraphLayoutView::compiled),
            (std::vector<LayoutPoint>{{0, 0}, {275, 0}, {275, 215}, {650, 0}}));
}
TEST(OriginalGraphLayout, UnorderedAndCyclicDraftsRemainBounded) {
  EXPECT_TRUE(originalGraphLayout({}, {}, GraphLayoutView::source).empty());
  std::vector<LayoutNode> nodes{{1, 200, 150}, {2, 200, 150}, {3, 200, 150}};
  std::vector<LayoutEdge> edges{{1, 2}, {0, 1}};
  auto positions = originalGraphLayout(nodes, edges, GraphLayoutView::source);
  EXPECT_EQ(positions[2].x, 840);
  edges.push_back({2, 0});
  positions = originalGraphLayout(nodes, edges, GraphLayoutView::source);
  checkGeometry(nodes, positions);
  for (auto point : positions)
    EXPECT_LE(point.x, nodes.size() * 420);
}
TEST(CompactGraphLayout, EmptyAndSingleNode) {
  EXPECT_TRUE(compactGraphLayout({}, {}).empty());
  std::vector<LayoutNode> nodes{{17, 430, 250}};
  auto positions = compactGraphLayout(nodes, {});
  checkGeometry(nodes, positions);
  EXPECT_EQ(positions.front(), (LayoutPoint{}));
}
TEST(CompactGraphLayout, LongChainFoldsIntoCompactRows) {
  std::vector<LayoutNode> nodes;
  std::vector<LayoutEdge> edges;
  for (size_t i = 0; i < 24; ++i) {
    nodes.push_back({i + 1, 250.F + float(i % 3) * 50, 180});
    if (i)
      edges.push_back({i - 1, i});
  }
  auto positions = compactGraphLayout(nodes, edges);
  checkGeometry(nodes, positions);
  auto size = bounds(nodes, positions);
  EXPECT_LT(size.x, 24 * 300 / 2);
  EXPECT_GT(size.y, 3 * 180);
  EXPECT_GT(size.x / size.y, .7);
  EXPECT_LT(size.x / size.y, 3);
}
TEST(CompactGraphLayout, SharedMetadataStaysNearConsumers) {
  std::vector<LayoutNode> nodes{{1, 260, 100, true}};
  std::vector<LayoutEdge> edges;
  for (size_t i = 1; i < 12; ++i) {
    nodes.push_back({i + 1, 320, 210});
    edges.push_back({0, i});
    if (i > 1)
      edges.push_back({i - 1, i});
  }
  auto positions = compactGraphLayout(nodes, edges);
  checkGeometry(nodes, positions);
  // The shared value belongs near the median consumer, not a remote root
  // column.
  EXPECT_LT(std::abs(positions[0].x - positions[6].x) +
                std::abs(positions[0].y - positions[6].y),
            700);
}
TEST(CompactGraphLayout, DisconnectedWorkloadsDoNotBecomeATallTower) {
  std::vector<LayoutNode> nodes;
  for (size_t i = 0; i < 40; ++i)
    nodes.push_back({i + 1, 380, 220});
  auto positions = compactGraphLayout(nodes, {});
  checkGeometry(nodes, positions);
  auto size = bounds(nodes, positions);
  EXPECT_GT(size.x / size.y, .7);
  EXPECT_LT(size.x / size.y, 3);
  EXPECT_LT(size.y, 40 * 220 / 2);
}
TEST(CompactGraphLayout, LargeMetadataComponentsRemainCompact) {
  std::vector<LayoutNode> nodes;
  std::vector<LayoutEdge> edges;
  for (size_t i = 0; i < 80; ++i) {
    nodes.push_back({i + 1, 350, 200, true});
    if (i)
      edges.push_back({i - 1, i});
  }
  auto positions = compactGraphLayout(nodes, edges);
  checkGeometry(nodes, positions);
  auto size = bounds(nodes, positions);
  EXPECT_GT(size.x / size.y, .7);
  EXPECT_LT(size.x / size.y, 3);
}
TEST(CompactGraphLayout, InputAndEdgeOrderDoNotChangePlacement) {
  std::vector<LayoutNode> nodes{{1, 220, 100, true}, {2, 370, 220},
                                {3, 480, 170},       {4, 280, 300},
                                {5, 400, 200},       {6, 250, 110, true}};
  std::vector<LayoutEdge> edges{{0, 1}, {1, 2}, {1, 3}, {2, 4},
                                {3, 4}, {0, 4}, {2, 5}, {5, 4}};
  auto first = compactGraphLayout(nodes, edges);
  std::reverse(nodes.begin(), nodes.end());
  std::reverse(edges.begin(), edges.end());
  for (auto &edge : edges) {
    edge.producer = nodes.size() - 1 - edge.producer;
    edge.consumer = nodes.size() - 1 - edge.consumer;
  }
  auto second = compactGraphLayout(nodes, edges);
  std::reverse(second.begin(), second.end());
  EXPECT_EQ(first, second);
}
TEST(CompactGraphLayout, CyclesAndDisconnectedDraftsRemainFiniteAndDisjoint) {
  std::vector<LayoutNode> nodes{{1, 450, 160, true}, {2, 210, 470},
                                {3, 370, 220, true}, {4, 270, 160},
                                {5, 530, 180, true}, {6, 360, 250}};
  std::vector<LayoutEdge> edges{{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 3}, {5, 5}};
  auto positions = compactGraphLayout(nodes, edges);
  checkGeometry(nodes, positions);
  EXPECT_EQ(positions, compactGraphLayout(nodes, edges));
}
TEST(CompactGraphLayout, VariedBranchingGraphsHaveNoOverlaps) {
  std::mt19937 random(17);
  for (unsigned trial = 0; trial < 12; ++trial) {
    std::vector<LayoutNode> nodes;
    std::vector<LayoutEdge> edges;
    for (size_t i = 0; i < 80; ++i) {
      nodes.push_back({i + 1, float(200 + random() % 400),
                       float(100 + random() % 400), random() % 3 == 0});
      for (size_t j = 0; j < i; ++j)
        if (random() % 20 == 0)
          edges.push_back({j, i});
    }
    auto positions = compactGraphLayout(nodes, edges);
    checkGeometry(nodes, positions);
    EXPECT_EQ(positions, compactGraphLayout(nodes, edges));
  }
}
} // namespace
} // namespace imvk::utils
