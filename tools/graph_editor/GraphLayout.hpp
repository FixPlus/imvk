#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace imvk::utils {
enum class GraphLayoutAlgorithm { compact, original };
enum class GraphLayoutView { source, compiled };
struct LayoutPoint {
  float x = 0, y = 0;
  bool operator==(const LayoutPoint &) const = default;
};
struct LayoutNode {
  uint64_t id;
  float width, height;
  bool auxiliary = false;
};
struct LayoutEdge {
  size_t producer, consumer;
};
bool isLayoutAuxiliary(std::string_view operation);
// Original dependency columns: fixed 420px source columns, measured compiled
// columns. Node order determines the vertical order within each column.
std::vector<LayoutPoint> originalGraphLayout(std::span<const LayoutNode> nodes,
                                             std::span<const LayoutEdge> edges,
                                             GraphLayoutView view);
// Detached geometry only: indices reference nodes, results retain input order.
// Cycles and incomplete drafts are allowed; no graph operations are rewritten.
std::vector<LayoutPoint> compactGraphLayout(std::span<const LayoutNode> nodes,
                                            std::span<const LayoutEdge> edges,
                                            float aspectRatio = 1.6F);
} // namespace imvk::utils
