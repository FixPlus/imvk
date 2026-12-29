#include "imvk/graph/Support/Draft.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/ImvkOps.hpp"
#include <algorithm>
#include <limits>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/StringSet.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace imvk::ir::editor {
namespace {
bool ordered(mlir::Operation &operation) {
  return !mlir::isMemoryEffectFree(&operation) &&
         !mlir::isa<ir::MakeImageOp, ir::CloneImageOp, ir::ResizeImageOp,
                    ir::ConvertFormatOp, ir::ConvertResizeImageOp>(operation);
}
mlir::Location debugLocation(const DraftNode &node) {
  return mlir::FusedLoc::get(
      node.location.getContext(),
      {node.location, mlir::NameLoc::get(mlir::StringAttr::get(
                          node.location.getContext(),
                          "editor.node." + std::to_string(node.id)))});
}
} // namespace
mlir::Type DraftNode::variadicInputType() const {
  if (is<mlir::func::ReturnOp>() || is<BarrierOp>())
    return ir::ImageType::get(location.getContext());
  return {};
}
EditorID GraphDraft::allocateID() {
  if (m_nextID >= static_cast<uint64_t>(INT64_MAX))
    throw std::overflow_error("editor node ID space exhausted");
  return m_nextID++;
}
DraftNode GraphDraft::describe(mlir::Operation &operation, EditorID id) const {
  return {
      id,
      operation.getName().getStringRef().str(),
      operation.getLoc(),
      mlir::NamedAttrList(operation.getAttrs()),
      {operation.getOperandTypes().begin(), operation.getOperandTypes().end()},
      {operation.getResultTypes().begin(), operation.getResultTypes().end()},
      std::vector<std::optional<DraftPin>>(operation.getNumOperands()),
      ordered(operation),
      operation.hasTrait<mlir::OpTrait::IsTerminator>()};
}
GraphDraft::GraphDraft(mlir::ModuleOp source, llvm::StringRef entry)
    : m_entry(entry.str()) {
  if (!source || mlir::failed(mlir::verify(source)))
    throw std::invalid_argument("editor requires a valid source module");
  auto function = source.lookupSymbol<mlir::func::FuncOp>(entry);
  if (!function || !function->hasAttr("imvk.entry") || function.empty() ||
      !llvm::hasSingleElement(function.getBody()) || function.getNumArguments())
    throw std::invalid_argument(
        "editor requires a single-block graph entry without arguments");
  if (function->hasAttr("imvk.plan_stage") ||
      function->hasAttr("imvk.resource_plan"))
    throw std::invalid_argument(
        "editor requires logical source, not a frozen resource plan");
  for (auto &operation : function.getBody().front())
    if (auto id = operation.getAttrOfType<mlir::IntegerAttr>("imvk.editor_id"))
      if (id.getType().isInteger(64) && id.getInt() > 0)
        m_nextID = (std::max)(m_nextID, id.getValue().getZExtValue() + 1);
  std::unordered_set<EditorID> used;
  llvm::DenseMap<mlir::Value, DraftPin> values;
  for (auto &operation : function.getBody().front()) {
    EditorID id = 0;
    if (auto stored =
            operation.getAttrOfType<mlir::IntegerAttr>("imvk.editor_id"))
      if (stored.getType().isInteger(64) && stored.getInt() > 0)
        id = stored.getValue().getZExtValue();
    if (!id || !used.insert(id).second) {
      id = allocateID();
      used.insert(id);
    }
    auto node = describe(operation, id);
    for (auto [index, operand] : llvm::enumerate(operation.getOperands())) {
      auto found = values.find(operand);
      if (found == values.end())
        throw std::invalid_argument("editor operands must follow their "
                                    "producers in the selected entry");
      node.inputs[index] = found->second;
    }
    for (auto [index, result] : llvm::enumerate(operation.getResults()))
      values.try_emplace(result, DraftPin{id, static_cast<unsigned>(index)});
    m_nodes.push_back(std::move(node));
  }
  m_template = mlir::cast<mlir::ModuleOp>(source->clone());
  auto cloned = m_template->lookupSymbol<mlir::func::FuncOp>(entry);
  cloned.getBody().dropAllReferences();
  cloned.getBody().getBlocks().clear();
}
DraftNode *GraphDraft::find(EditorID id) {
  auto found =
      llvm::find_if(m_nodes, [&](const auto &node) { return node.id == id; });
  return found == m_nodes.end() ? nullptr : &*found;
}
const DraftNode *GraphDraft::find(EditorID id) const {
  auto found =
      llvm::find_if(m_nodes, [&](const auto &node) { return node.id == id; });
  return found == m_nodes.end() ? nullptr : &*found;
}
EditorID GraphDraft::append(mlir::Operation &prototype) {
  if (prototype.getContext() != context())
    throw std::invalid_argument(
        "editor prototypes must use the draft's MLIR context");
  if (prototype.getNumRegions() ||
      prototype.hasTrait<mlir::OpTrait::IsTerminator>())
    throw std::invalid_argument(
        "editor prototypes must be regionless non-terminators");
  auto id = allocateID();
  auto insertion =
      llvm::find_if(m_nodes, [](const auto &node) { return node.terminator; });
  auto node = describe(prototype, id);
  // Only imported effects have an observable source order to preserve. New
  // effects must be placed by their connections, not by their creation order.
  node.ordered = false;
  m_nodes.insert(insertion, std::move(node));
  return id;
}
mlir::FailureOr<WorkloadContract>
GraphDraft::contract(llvm::StringRef name) const {
  auto declaration = (*m_template).lookupSymbol<ExternOp>(name);
  if (!declaration)
    return mlir::failure();
  return readContract(declaration);
}
mlir::LogicalResult GraphDraft::addDeclaration(ExternOp declaration) {
  if (!declaration || declaration.getContext() != context())
    return mlir::failure();
  auto added = readContract(declaration);
  if (mlir::failed(added))
    return mlir::failure();
  if (auto *existing = (*m_template).lookupSymbol(declaration.getSymName())) {
    auto other = mlir::dyn_cast<ExternOp>(existing);
    if (other) {
      auto current = readContract(other);
      if (mlir::succeeded(current) && *current == *added)
        return mlir::success();
    }
    return declaration.emitOpError(
               "editor symbol already has a different declaration: @")
           << declaration.getSymName();
  }
  m_template->getBody()->push_back(declaration->clone());
  return mlir::success();
}
llvm::StringRef GraphDraft::outputName(unsigned index) const {
  auto function = (*m_template).lookupSymbol<mlir::func::FuncOp>(m_entry);
  if (index >= function.getNumResults())
    return {};
  return function
      .getResultAttrOfType<mlir::StringAttr>(index, "imvk.export_name")
      .getValue();
}
bool GraphDraft::renameOutput(unsigned index, llvm::StringRef name) {
  auto function = m_template->lookupSymbol<mlir::func::FuncOp>(m_entry);
  if (index >= function.getNumResults() || name.empty())
    return false;
  for (unsigned i = 0; i < function.getNumResults(); ++i)
    if (i != index && outputName(i) == name)
      return false;
  function.setResultAttr(index, "imvk.export_name",
                         mlir::StringAttr::get(context(), name));
  return true;
}
std::optional<unsigned> GraphDraft::presentedOutput() const {
  auto function = (*m_template).lookupSymbol<mlir::func::FuncOp>(m_entry);
  for (unsigned i = 0; i < function.getNumResults(); ++i)
    if (function.getResultAttr(i, "imvk.presented"))
      return i;
  return std::nullopt;
}
bool GraphDraft::setPresentedOutput(std::optional<unsigned> index) {
  auto function = m_template->lookupSymbol<mlir::func::FuncOp>(m_entry);
  if (index && *index >= function.getNumResults())
    return false;
  for (unsigned i = 0; i < function.getNumResults(); ++i) {
    if (index && i == *index)
      function.setResultAttr(i, "imvk.presented",
                             mlir::UnitAttr::get(context()));
    else
      function.removeResultAttr(i, "imvk.presented");
  }
  return true;
}
bool GraphDraft::connect(EditorID consumer, unsigned operand,
                         DraftPin producer) {
  auto *node = find(consumer);
  auto *source = find(producer.node);
  if (!node || !source || operand > node->inputs.size() ||
      producer.result >= source->resultTypes.size())
    return false;
  bool append = operand == node->inputs.size();
  auto type = append ? node->variadicInputType() : node->operandTypes[operand];
  if (!type || type != source->resultTypes[producer.result])
    return false;
  if (append) {
    if (node->is<BarrierOp>()) {
      mlir::Builder builder(context());
      for (auto name : {"old_layouts", "new_layouts"}) {
        auto attr =
            mlir::cast<mlir::DenseI32ArrayAttr>(node->attributes.get(name));
        llvm::SmallVector<int32_t> values(attr.asArrayRef());
        // Match the preceding request, or use undefined -> general for the
        // first image of an empty barrier.
        values.push_back(values.empty() ? (name[0] == 'o' ? 0 : 1)
                                        : values.back());
        node->attributes.set(name, builder.getDenseI32ArrayAttr(values));
      }
      node->attributes.erase("source_scopes");
      node->attributes.erase("destination_scopes");
      node->operandTypes.push_back(type);
      node->resultTypes.push_back(type);
      node->inputs.push_back(producer);
      return true;
    }
    auto function = m_template->lookupSymbol<mlir::func::FuncOp>(m_entry);
    llvm::StringSet<> names;
    for (unsigned i = 0; i < function.getNumResults(); ++i)
      names.insert(
          function.getResultAttrOfType<mlir::StringAttr>(i, "imvk.export_name")
              .getValue());
    unsigned suffix = 0;
    std::string name;
    do {
      name = "output" + std::to_string(suffix++);
    } while (names.contains(name));
    mlir::Builder builder(context());
    auto attrs = builder.getDictionaryAttr({builder.getNamedAttr(
        "imvk.export_name", builder.getStringAttr(name))});
    if (mlir::failed(function.insertResult(operand, type, attrs)))
      return false;
    node->operandTypes.push_back(type);
    node->inputs.emplace_back();
  }
  node->inputs[operand] = producer;
  return true;
}
void GraphDraft::disconnect(EditorID consumer, unsigned operand) {
  auto *node = find(consumer);
  if (!node || operand >= node->inputs.size())
    return;
  if (node->variadicInputType()) {
    if (node->is<BarrierOp>()) {
      mlir::Builder builder(context());
      for (auto name : {"old_layouts", "new_layouts"}) {
        auto attr =
            mlir::cast<mlir::DenseI32ArrayAttr>(node->attributes.get(name));
        llvm::SmallVector<int32_t> values(attr.asArrayRef());
        values.erase(values.begin() + operand);
        node->attributes.set(name, builder.getDenseI32ArrayAttr(values));
      }
      node->attributes.erase("source_scopes");
      node->attributes.erase("destination_scopes");
      node->operandTypes.erase(node->operandTypes.begin() + operand);
      node->resultTypes.erase(node->resultTypes.begin() + operand);
      node->inputs.erase(node->inputs.begin() + operand);
      // Disconnect consumers of the removed result and renumber later ones.
      // Keep their ports so edits cannot recursively remove unrelated results.
      for (auto &other : m_nodes)
        for (auto &input : other.inputs)
          if (input && input->node == consumer) {
            if (input->result == operand)
              input.reset();
            else if (input->result > operand)
              --input->result;
          }
      return;
    }
    auto function = m_template->lookupSymbol<mlir::func::FuncOp>(m_entry);
    if (mlir::failed(function.eraseResult(operand)))
      return;
    node->operandTypes.erase(node->operandTypes.begin() + operand);
    node->inputs.erase(node->inputs.begin() + operand);
  } else
    node->inputs[operand].reset();
}
bool GraphDraft::erase(EditorID id) {
  auto *node = find(id);
  if (!node || node->terminator)
    return false;
  for (auto &other : m_nodes)
    for (size_t i = other.inputs.size(); i > 0; --i)
      if (other.inputs[i - 1] && other.inputs[i - 1]->node == id)
        disconnect(other.id, static_cast<unsigned>(i - 1));
  std::erase_if(m_nodes,
                [&](const auto &candidate) { return candidate.id == id; });
  return true;
}
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> GraphDraft::commit() const {
  return commit([](mlir::ModuleOp) {});
}
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
GraphDraft::commit(llvm::function_ref<void(mlir::ModuleOp)> inspect) const {
  std::unordered_map<EditorID, size_t> indices;
  for (auto [index, node] : llvm::enumerate(m_nodes))
    indices.emplace(node.id, index);
  std::vector<std::vector<size_t>> successors(m_nodes.size());
  std::vector<size_t> predecessors(m_nodes.size());
  auto edge = [&](size_t producer, size_t consumer) {
    if (!llvm::is_contained(successors[producer], consumer)) {
      successors[producer].push_back(consumer);
      ++predecessors[consumer];
    }
  };
  std::optional<size_t> previousEffect, terminator;
  for (auto [index, node] : llvm::enumerate(m_nodes)) {
    if (node.terminator) {
      if (terminator)
        return mlir::emitError(debugLocation(node),
                               "editor graph has multiple terminators"),
               mlir::failure();
      terminator = index;
    } else if (node.ordered) {
      if (previousEffect)
        edge(*previousEffect, index);
      previousEffect = index;
    }
    for (auto [operand, input] : llvm::enumerate(node.inputs)) {
      auto found = input ? indices.find(input->node) : indices.end();
      if (found == indices.end() ||
          input->result >= m_nodes[found->second].resultTypes.size())
        return mlir::emitError(debugLocation(node))
                   << "editor node " << node.id << " has disconnected operand "
                   << operand,
               mlir::failure();
      if (node.operandTypes[operand] !=
          m_nodes[found->second].resultTypes[input->result])
        return mlir::emitError(debugLocation(node))
                   << "editor node " << node.id
                   << " has an incompatible operand type at operand "
                   << operand,
               mlir::failure();
      edge(found->second, index);
    }
  }
  if (!terminator)
    return mlir::emitError((*m_template).getLoc(),
                           "editor graph has no terminator"),
           mlir::failure();
  for (size_t index = 0; index != m_nodes.size(); ++index)
    if (index != *terminator)
      edge(index, *terminator);
  std::vector<size_t> order;
  std::vector<bool> emitted(m_nodes.size());
  while (order.size() != m_nodes.size()) {
    size_t next = 0;
    while (next != m_nodes.size() && (emitted[next] || predecessors[next]))
      ++next;
    if (next == m_nodes.size()) {
      auto blocked =
          static_cast<size_t>(llvm::find(emitted, false) - emitted.begin());
      return mlir::emitError(debugLocation(m_nodes[blocked]),
                             "editor connections create a cycle or conflict "
                             "with observable operation order"),
             mlir::failure();
    }
    emitted[next] = true;
    order.push_back(next);
    for (auto successor : successors[next])
      --predecessors[successor];
  }
  mlir::OwningOpRef<mlir::ModuleOp> module(
      mlir::cast<mlir::ModuleOp>((*m_template)->clone()));
  auto function = module->lookupSymbol<mlir::func::FuncOp>(m_entry);
  auto *block = function.addEntryBlock();
  std::unordered_map<EditorID, mlir::Operation *> operations;
  mlir::Builder builder(context());
  for (auto index : order) {
    const auto &node = m_nodes[index];
    auto idLocation = mlir::NameLoc::get(
        builder.getStringAttr("editor.node." + std::to_string(node.id)));
    auto location = mlir::FusedLoc::get(context(), {node.location, idLocation});
    mlir::OperationState state(location, node.operation);
    state.addTypes(node.resultTypes);
    state.addAttributes(node.attributes);
    for (auto input : node.inputs)
      state.addOperands(operations.at(input->node)->getResult(input->result));
    auto *operation = mlir::Operation::create(state);
    operation->setAttr("imvk.editor_id", builder.getI64IntegerAttr(
                                             static_cast<int64_t>(node.id)));
    block->push_back(operation);
    operations.emplace(node.id, operation);
  }
  inspect(*module);
  if (mlir::failed(mlir::verify(*module)))
    return mlir::failure();
  return std::move(module);
}
} // namespace imvk::ir::editor

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
