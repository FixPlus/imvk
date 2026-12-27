#include "imvk/graph/Debug.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/Transforms/Storage.hpp"
#include <charconv>
#include <limits>
#include <mlir/IR/AsmState.h>
#include <vulkan/vulkan_core.h>

namespace imvk::graph::debug {
namespace {
template <typename T> std::string printed(T value) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  value.print(stream);
  return text;
}
mlir::OpPrintingFlags flags() {
  // Generic printing gives each operation one stable, selectable line.
  return mlir::OpPrintingFlags().printGenericOpForm();
}
Position position(const mlir::AsmState::LocationMap &map, mlir::Operation *op) {
  auto found = map.find(op);
  return found == map.end()
             ? Position{}
             : Position{found->second.first, found->second.second};
}
Source print(mlir::ModuleOp module, mlir::AsmState::LocationMap &locations) {
  Source result;
  llvm::raw_string_ostream stream(result.text);
  mlir::AsmState state(module, flags(), &locations);
  module.print(stream, state);
  for (auto &[op, loc] : locations)
    if (auto id = sourceNode(op->getLoc())) {
      auto [found, inserted] =
          result.nodes.try_emplace(id, Position{loc.first, loc.second});
      if (!inserted && loc.first < found->second.line)
        found->second = {loc.first, loc.second};
    }
  return result;
}
// Conservative payload estimates for common uncompressed formats. Other
// encodings stay unknown rather than guessing compressed/planar/depth layouts.
std::optional<uint64_t> texelBytes(uint32_t format) {
  if (format >= VK_FORMAT_R8_UNORM && format <= VK_FORMAT_R8_SRGB)
    return 1;
  if (format >= VK_FORMAT_R8G8_UNORM && format <= VK_FORMAT_R8G8_SRGB)
    return 2;
  if (format >= VK_FORMAT_R8G8B8_UNORM && format <= VK_FORMAT_B8G8R8_SRGB)
    return 3;
  if (format >= VK_FORMAT_R8G8B8A8_UNORM &&
      format <= VK_FORMAT_A2B10G10R10_SINT_PACK32)
    return 4;
  if (format >= VK_FORMAT_R16_UNORM && format <= VK_FORMAT_R16_SFLOAT)
    return 2;
  if (format >= VK_FORMAT_R16G16_UNORM && format <= VK_FORMAT_R16G16_SFLOAT)
    return 4;
  if (format >= VK_FORMAT_R16G16B16_UNORM &&
      format <= VK_FORMAT_R16G16B16_SFLOAT)
    return 6;
  if (format >= VK_FORMAT_R16G16B16A16_UNORM &&
      format <= VK_FORMAT_R16G16B16A16_SFLOAT)
    return 8;
  if (format >= VK_FORMAT_R32_UINT && format <= VK_FORMAT_R32G32B32A32_SFLOAT)
    return 4 * (1 + (format - VK_FORMAT_R32_UINT) / 3);
  if (format == VK_FORMAT_D16_UNORM)
    return 2;
  if (format == VK_FORMAT_D32_SFLOAT)
    return 4;
  return std::nullopt;
}
std::optional<uint64_t> estimate(ir::ImageMetadata metadata) {
  auto extent = ir::constantExtent(metadata.extent);
  auto format = ir::constantFormat(metadata.format);
  auto layers = ir::constantUnsigned(metadata.layers);
  auto mips = ir::constantUnsigned(metadata.mips);
  if (!extent || !format || !layers || !mips || !*layers || !*mips ||
      *mips > 32)
    return std::nullopt;
  auto bytes = texelBytes(*format);
  if (!bytes)
    return std::nullopt;
  auto multiply = [](uint64_t &a, uint64_t b) {
    if (b && a > UINT64_MAX / b)
      return false;
    a *= b;
    return true;
  };
  uint64_t total = 0;
  for (uint64_t mip = 0; mip < *mips; ++mip) {
    uint64_t level = *bytes;
    for (auto dimension : *extent)
      if (!multiply(level, (std::max)(1u, dimension >> mip)))
        return std::nullopt;
    if (!multiply(level, *layers) || UINT64_MAX - total < level)
      return std::nullopt;
    total += level;
  }
  return total;
}
Pin pin(mlir::Value value) {
  Pin result{printed(value.getType()), std::nullopt};
  if (mlir::isa<ir::ImageType>(value.getType())) {
    auto storage = ir::storageId(value);
    if (mlir::succeeded(storage)) {
      result.storage = *storage;
      result.label += " [S" + std::to_string(*storage) + "]";
    }
  }
  return result;
}
} // namespace
uint64_t sourceNode(mlir::Location location) {
  uint64_t id = 0;
  location->walk([&](mlir::Location nested) {
    if (auto name = mlir::dyn_cast<mlir::NameLoc>(nested)) {
      auto text = name.getName().getValue();
      if (text.consume_front("editor.node.")) {
        uint64_t parsed = 0;
        auto result = std::from_chars(text.begin(), text.end(), parsed);
        if (result.ec == std::errc{} && result.ptr == text.end() && parsed)
          id = parsed;
      }
    }
    return id ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
  });
  return id;
}
Source source(mlir::ModuleOp module) {
  mlir::AsmState::LocationMap locations;
  return print(module, locations);
}
Source source(const ir::editor::GraphDraft &draft) {
  Source result;
  llvm::raw_string_ostream stream(result.text);
  stream << "// Incomplete draft: %missing_* marks disconnected operands.\n";
  unsigned line = 2;
  for (const auto &node : draft.nodes()) {
    result.nodes.emplace(node.id, Position{line++, 1});
    if (!node.resultTypes.empty()) {
      for (unsigned i = 0; i < node.resultTypes.size(); ++i)
        stream << (i ? ", " : "") << "%n" << node.id << "_" << i;
      stream << " = ";
    }
    stream << '"' << node.operation << "\"(";
    for (unsigned i = 0; i < node.inputs.size(); ++i) {
      stream << (i ? ", " : "");
      if (auto input = node.inputs[i])
        stream << "%n" << input->node << "_" << input->result;
      else
        stream << "%missing_" << node.id << "_" << i;
    }
    stream << ") " << node.attributes.getDictionary(draft.context()) << " : (";
    llvm::interleaveComma(node.operandTypes, stream);
    stream << ") -> (";
    llvm::interleaveComma(node.resultTypes, stream);
    stream << ") // editor.node." << node.id << '\n';
  }
  return result;
}
Compilation inspect(mlir::ModuleOp module, llvm::StringRef entryName) {
  Compilation result;
  mlir::AsmState::LocationMap locations;
  result.ir = print(module, locations);
  auto entry = module.lookupSymbol<mlir::func::FuncOp>(entryName);
  if (!entry || entry.empty())
    return result;
  llvm::DenseMap<mlir::Value, std::pair<size_t, unsigned>> values;
  for (auto &op : entry.getBody().front()) {
    Node node;
    node.source = sourceNode(op.getLoc());
    node.position = position(locations, &op);
    node.operation = op.getName().getStringRef().str();
    llvm::raw_string_ostream detail(node.detail);
    op.print(detail, flags());
    node.inserted = !op.hasAttr("imvk.editor_id");
    if (mlir::isa<ir::BarrierOp>(op)) {
      node.kind = NodeKind::barrier;
      ++result.barriers;
    } else if (mlir::isa<ir::CopyImageOp, ir::BlitImageOp>(op)) {
      node.kind = NodeKind::transfer;
      result.copies += mlir::isa<ir::CopyImageOp>(op);
      result.blits += mlir::isa<ir::BlitImageOp>(op);
    } else if (mlir::isa<ir::MakeImageOp, ir::CloneImageOp>(op))
      node.kind = NodeKind::allocation;
    else if (node.inserted)
      node.kind = NodeKind::generated;
    ++result.operations[node.operation];
    size_t index = result.nodes.size();
    for (auto [i, operand] : llvm::enumerate(op.getOperands())) {
      node.inputs.push_back(pin(operand));
      if (auto found = values.find(operand); found != values.end())
        result.edges.push_back({found->second.first, index,
                                found->second.second,
                                static_cast<unsigned>(i)});
    }
    for (auto [i, value] : llvm::enumerate(op.getResults())) {
      node.outputs.push_back(pin(value));
      result.images += mlir::isa<ir::ImageType>(value.getType());
      values.try_emplace(value, index, static_cast<unsigned>(i));
    }
    result.nodes.push_back(std::move(node));
  }
  if (entry->hasAttr("imvk.resource_plan")) {
    auto resources = ir::readResourcePlan(entry);
    if (mlir::succeeded(resources))
      for (const auto &resource : *resources) {
        auto metadata = ir::imageMetadata(resource.root);
        auto bytes = estimate(metadata);
        std::string description = "dynamic image metadata";
        if (auto extent = ir::constantExtent(metadata.extent))
          description = std::to_string((*extent)[0]) + " x " +
                        std::to_string((*extent)[1]) + " x " +
                        std::to_string((*extent)[2]);
        if (auto format = ir::constantFormat(metadata.format))
          description += " " + ir::formatName(*format).str();
        result.resources.push_back({resource.id,
                                    sourceNode(resource.root.getLoc()),
                                    resource.presented, resource.usage,
                                    std::move(description), bytes});
        if (!resource.presented) {
          if (bytes && UINT64_MAX - result.knownOwnedBytes >= *bytes)
            result.knownOwnedBytes += *bytes;
          else
            ++result.unknownOwnedResources;
        }
      }
  }
  return result;
}
} // namespace imvk::graph::debug
