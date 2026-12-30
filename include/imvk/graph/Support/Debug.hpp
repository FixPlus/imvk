#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"
#include "imvk/graph/Support/Draft.hpp"
#include <cstddef>
#include <map>

namespace imvk::graph::debug {
// Detached inspection data: safe to keep after an attempted plan is destroyed.
struct Position {
  unsigned line = 0, column = 0;
};
struct Source {
  std::string text;
  std::map<uint64_t, Position> nodes;
};
uint64_t sourceNode(mlir::Location location);
Source source(mlir::ModuleOp module);
// Incomplete drafts cannot be executable IR. Missing inputs are explicit SSA
// placeholders in this generic MLIR listing, with a warning in the first line.
Source source(const ir::editor::GraphDraft &draft);

enum class NodeKind { source, allocation, barrier, transfer, generated };
enum class ValueKind {
  image,
  integer,
  extent,
  format,
  imageKind,
  other,
  readback
};
ValueKind valueKind(mlir::Type type);
// Shared source/compiled labels; result labels follow workload result bindings.
std::string pinLabel(llvm::StringRef operation, bool output, unsigned index,
                     size_t pinCount,
                     const ir::WorkloadContract *contract = nullptr);
struct Pin {
  std::string label;
  std::optional<int64_t> storage;
  ValueKind kind = ValueKind::other;
  std::string type;
  std::optional<uint32_t> layout;
  std::optional<ir::ImageAccess> scope;
};
struct Edge {
  size_t producer, consumer;
  unsigned result, operand;
};
struct Node {
  uint64_t source = 0;
  Position position;
  std::string operation, detail;
  NodeKind kind = NodeKind::source;
  bool inserted = false;
  std::vector<Pin> inputs, outputs;
};
struct Resource {
  int64_t id;
  uint64_t source;
  bool external;
  uint32_t usage;
  std::string description;
  std::optional<uint64_t> estimatedBytes;
};
struct Compilation {
  Source ir;
  std::vector<Node> nodes;
  std::vector<Edge> edges;
  std::vector<Resource> resources;
  std::map<std::string, size_t> operations;
  size_t images = 0, barriers = 0, copies = 0, blits = 0;
  uint64_t knownOwnedBytes = 0;
  size_t unknownOwnedResources = 0;
};
Compilation inspect(mlir::ModuleOp module, llvm::StringRef entry = "frame");
} // namespace imvk::graph::debug
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
