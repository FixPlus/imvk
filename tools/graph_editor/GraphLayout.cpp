#include "GraphLayout.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <tuple>

namespace imvk::utils {
bool isLayoutAuxiliary(std::string_view operation) {
  return operation.starts_with("arith.") ||
         operation.starts_with("imvk.image_") ||
         operation.starts_with("imvk.assume_") || operation == "imvk.format" ||
         operation == "imvk.format_explicit" ||
         operation == "imvk.make_image" || operation == "imvk.clone_image" ||
         operation == "imvk.screen_extent" || operation == "imvk.half_extent" ||
         operation == "imvk.infer_image_kind" || operation == "imvk.barrier";
}
namespace {
constexpr float gap = 35, sectionGap = 75;
struct Block {
  size_t main;
  std::vector<size_t> satellites;
  float width = 0, height = 0;
};
float dimension(float value) {
  return std::isfinite(value) && value > 0 ? value : 100;
}
} // namespace

std::vector<LayoutPoint> originalGraphLayout(std::span<const LayoutNode> nodes,
                                             std::span<const LayoutEdge> edges,
                                             GraphLayoutView view) {
  if (nodes.empty())
    return {};
  std::vector<size_t> ranks(nodes.size());
  const bool source = view == GraphLayoutView::source;
  // Keep the original source relaxation and compiled edge walk. Bound ranks
  // so even cyclic, incomplete drafts have a finite placement.
  for (size_t pass = 0; pass < (source ? nodes.size() : 1); ++pass)
    for (auto edge : edges)
      if (edge.producer < nodes.size() && edge.consumer < nodes.size())
        ranks[edge.consumer] =
            std::min(nodes.size(),
                     std::max(ranks[edge.consumer], ranks[edge.producer] + 1));
  size_t count = *std::max_element(ranks.begin(), ranks.end()) + 1;
  std::vector<float> widths(count), columns(count), lanes(count);
  for (size_t i = 0; i < nodes.size(); ++i)
    widths[ranks[i]] = std::max(widths[ranks[i]], dimension(nodes[i].width));
  for (size_t rank = 1; rank < count; ++rank)
    columns[rank] =
        source ? float(rank) * 420 : columns[rank - 1] + widths[rank - 1] + 75;
  std::vector<LayoutPoint> positions(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto rank = ranks[i];
    positions[i] = {columns[rank], lanes[rank]};
    lanes[rank] += source ? std::max(140.F, dimension(nodes[i].height)) + 35
                          : dimension(nodes[i].height) + 55;
  }
  return positions;
}

std::vector<LayoutPoint> compactGraphLayout(std::span<const LayoutNode> nodes,
                                            std::span<const LayoutEdge> edges,
                                            float aspectRatio) {
  const size_t count = nodes.size(), absent = count;
  if (!count)
    return {};
  aspectRatio =
      std::isfinite(aspectRatio) ? std::clamp(aspectRatio, .5F, 3.F) : 1.6F;
  std::vector<std::vector<size_t>> next(count), previous(count);
  for (auto edge : edges)
    if (edge.producer < count && edge.consumer < count &&
        edge.producer != edge.consumer) {
      next[edge.producer].push_back(edge.consumer);
      previous[edge.consumer].push_back(edge.producer);
    }
  auto lessID = [&](size_t a, size_t b) {
    return std::tie(nodes[a].id, a) < std::tie(nodes[b].id, b);
  };
  for (auto *lists : {&next, &previous})
    for (auto &list : *lists) {
      std::sort(list.begin(), list.end(), lessID);
      list.erase(std::unique(list.begin(), list.end()), list.end());
    }
  // Stable Kahn ordering. Break a cycle at its lowest ID solely for placement;
  // backward edges remain visible and the draft's diagnostics remain intact.
  std::vector<size_t> degree(count), order, ordinal(count), stable(count);
  std::iota(stable.begin(), stable.end(), 0);
  std::sort(stable.begin(), stable.end(), lessID);
  auto later = [&](size_t a, size_t b) { return lessID(b, a); };
  std::priority_queue<size_t, std::vector<size_t>, decltype(later)> ready(
      later);
  for (size_t i = 0; i < count; ++i) {
    degree[i] = previous[i].size();
    if (!degree[i])
      ready.push(i);
  }
  std::vector<bool> visited(count);
  size_t cursor = 0;
  while (order.size() < count) {
    if (ready.empty()) {
      while (visited[stable[cursor]])
        ++cursor;
      ready.push(stable[cursor]);
    }
    auto i = ready.top();
    ready.pop();
    if (visited[i])
      continue;
    visited[i] = true;
    ordinal[i] = order.size();
    order.push_back(i);
    for (auto target : next[i])
      if (!visited[target] && degree[target] && --degree[target] == 0)
        ready.push(target);
  }
  std::vector<size_t> owner(count, absent);
  for (auto i : order)
    if (!nodes[i].auxiliary)
      owner[i] = i;
  // Attach metadata near downstream work. Shared inputs choose the median
  // consumer in topological order instead of stretching from a global column.
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    auto i = *it;
    if (owner[i] != absent)
      continue;
    std::vector<size_t> consumers;
    for (auto target : next[i])
      if (ordinal[target] > ordinal[i] && owner[target] != absent)
        consumers.push_back(owner[target]);
    std::sort(consumers.begin(), consumers.end(),
              [&](size_t a, size_t b) { return ordinal[a] < ordinal[b]; });
    consumers.erase(std::unique(consumers.begin(), consumers.end()),
                    consumers.end());
    if (!consumers.empty())
      owner[i] = consumers[consumers.size() / 2];
  }
  // Leaf metadata stays with its producer. Isolated components get a block.
  for (auto i : order)
    if (owner[i] == absent) {
      for (auto source : previous[i])
        if (ordinal[source] < ordinal[i] && owner[source] != absent) {
          owner[i] = owner[source];
          break;
        }
      if (owner[i] == absent)
        owner[i] = i;
    }
  std::vector<Block> blocks;
  std::vector<size_t> blockIndex(count, absent);
  for (auto i : order)
    if (owner[i] == i) {
      blockIndex[i] = blocks.size();
      blocks.push_back({i});
    }
  for (auto i : order)
    if (owner[i] != i)
      blocks[blockIndex[owner[i]]].satellites.push_back(i);
  std::vector<LayoutPoint> local(count);
  float area = 0;
  for (auto &block : blocks) {
    // Balance metadata columns before the workload using measured bounds.
    // Large metadata-only components also need more than two columns.
    float totalHeight = 0, metadataWidth = 1;
    for (auto i : block.satellites) {
      totalHeight += dimension(nodes[i].height) + gap;
      metadataWidth = std::max(metadataWidth, dimension(nodes[i].width));
    }
    auto columnCount = size_t(
        std::max(1.F, std::round(std::sqrt(totalHeight / metadataWidth))));
    float limit = totalHeight / columnCount;
    float x = 0, y = 0, columnWidth = 0, height = 0;
    size_t column = 0;
    for (auto i : block.satellites) {
      if (column + 1 < columnCount && y > 0 &&
          y + dimension(nodes[i].height) > limit) {
        x += columnWidth + gap;
        y = 0;
        columnWidth = 0;
        ++column;
      }
      local[i] = {x, y};
      columnWidth = std::max(columnWidth, dimension(nodes[i].width));
      y += dimension(nodes[i].height) + gap;
      height = std::max(height, y - gap);
    }
    float mainX = block.satellites.empty() ? 0 : x + columnWidth + gap;
    block.height = std::max(height, dimension(nodes[block.main].height));
    local[block.main] = {
        mainX, (block.height - dimension(nodes[block.main].height)) / 2};
    block.width = mainX + dimension(nodes[block.main].width);
    area += (block.width + sectionGap) * (block.height + sectionGap);
  }
  const size_t n = blocks.size();
  std::vector<std::vector<size_t>> incoming(n), outgoing(n);
  std::vector<size_t> ranks(n);
  for (size_t i = 0; i < count; ++i)
    for (auto target : next[i]) {
      auto a = blockIndex[owner[i]], b = blockIndex[owner[target]];
      // Owners are in topological order. Shared constants may point backward;
      // these edges influence the packing score, not the workload ranks.
      if (a < b) {
        outgoing[a].push_back(b);
        incoming[b].push_back(a);
      }
    }
  for (size_t i = 0; i < n; ++i)
    for (auto target : outgoing[i])
      ranks[target] = std::max(ranks[target], ranks[i] + 1);
  std::vector<std::vector<size_t>> columns(
      *std::max_element(ranks.begin(), ranks.end()) + 1);
  for (size_t i = 0; i < n; ++i)
    columns[ranks[i]].push_back(i);
  std::vector<float> lane(n);
  auto sortColumn = [&](auto &column, const auto &neighbors) {
    auto center = [&](size_t i) {
      if (neighbors[i].empty())
        return lane[i];
      float sum = 0;
      for (auto neighbor : neighbors[i])
        sum += lane[neighbor];
      return sum / neighbors[i].size();
    };
    std::stable_sort(column.begin(), column.end(), [&](size_t a, size_t b) {
      auto aa = center(a), bb = center(b);
      return aa == bb ? nodes[blocks[a].main].id < nodes[blocks[b].main].id
                      : aa < bb;
    });
    for (size_t j = 0; j < column.size(); ++j)
      lane[column[j]] = float(j);
  };
  for (auto &column : columns)
    for (size_t j = 0; j < column.size(); ++j)
      lane[column[j]] = float(j);
  for (unsigned sweep = 0; sweep < 4; ++sweep) {
    for (auto &column : columns)
      sortColumn(column, incoming);
    for (auto it = columns.rbegin(); it != columns.rend(); ++it)
      sortColumn(*it, outgoing);
  }
  // Wide forks and disconnected components must not form one unbounded tower.
  // Split tall ranks into adjacent columns before choosing wrapped rows.
  float heightLimit = std::sqrt(area / aspectRatio) * .75F;
  for (const auto &block : blocks)
    heightLimit = std::max(heightLimit, block.height + sectionGap);
  std::vector<std::vector<size_t>> packedColumns;
  for (const auto &column : columns) {
    float height = 0;
    packedColumns.emplace_back();
    for (auto block : column) {
      auto added = blocks[block].height + sectionGap;
      if (!packedColumns.back().empty() && height + added > heightLimit) {
        packedColumns.emplace_back();
        height = 0;
      }
      packedColumns.back().push_back(block);
      height += added;
    }
  }
  columns = std::move(packedColumns);
  std::vector<float> widths(columns.size()), heights(columns.size());
  for (size_t c = 0; c < columns.size(); ++c)
    for (auto i : columns[c]) {
      widths[c] = std::max(widths[c], blocks[i].width);
      heights[c] += blocks[i].height + sectionGap;
    }
  std::vector<LayoutPoint> best;
  double bestScore = std::numeric_limits<double>::infinity();
  // Try a small, bounded set of row widths. Serpentine rows keep consecutive
  // sections close at a wrap instead of drawing a full-width return cable.
  for (float scale : {.65F, .85F, 1.F, 1.25F, 1.6F, 2.F, 2.5F}) {
    float targetWidth =
        std::max(*std::max_element(widths.begin(), widths.end()),
                 std::sqrt(area * aspectRatio) * scale);
    struct Row {
      size_t begin, end;
      float width, height;
    };
    std::vector<Row> rows;
    for (size_t c = 0; c < columns.size();) {
      size_t begin = c;
      float width = 0, height = 0;
      do {
        width += (c == begin ? 0 : sectionGap) + widths[c];
        height = std::max(height, heights[c]);
        ++c;
      } while (c < columns.size() &&
               width + sectionGap + widths[c] <= targetWidth);
      rows.push_back({begin, c, width, height});
    }
    float fullWidth = 0;
    for (auto row : rows)
      fullWidth = std::max(fullWidth, row.width);
    std::vector<LayoutPoint> positions(count);
    float rowY = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
      auto row = rows[r];
      float offset = 0;
      for (size_t c = row.begin; c < row.end; ++c) {
        float x = r % 2 ? fullWidth - offset - widths[c] : offset;
        float y = rowY;
        for (auto i : columns[c]) {
          auto place = [&](size_t node) {
            positions[node] = {x + local[node].x, y + local[node].y};
          };
          place(blocks[i].main);
          for (auto node : blocks[i].satellites)
            place(node);
          y += blocks[i].height + sectionGap;
        }
        offset += widths[c] + sectionGap;
      }
      rowY += row.height + sectionGap;
    }
    double length = 0;
    for (size_t i = 0; i < count; ++i)
      for (auto target : next[i])
        length += std::abs(positions[i].x + dimension(nodes[i].width) -
                           positions[target].x) +
                  std::abs(positions[i].y - positions[target].y);
    double boxArea = double(fullWidth) * rowY;
    // Fit readability depends on the limiting viewport dimension. An area-only
    // score can prefer a skinny tower with very small text after fitting.
    double fittedHeight =
        std::max(double(rowY), double(fullWidth / aspectRatio));
    double fittedArea = fittedHeight * fittedHeight * aspectRatio;
    double score =
        .35 * boxArea + .65 * fittedArea + .08 * length * std::sqrt(boxArea);
    if (score < bestScore) {
      bestScore = score;
      best = std::move(positions);
    }
  }
  return best;
}
} // namespace imvk::utils
