#pragma once

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/Contracts.hpp"
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Operation.h>
#include <optional>
#include <string>
#include <vector>

namespace imvk::ir {
class ExternOp;
}
namespace imvk::ir::editor {
using EditorID = uint64_t;
struct DraftPin {
  EditorID node = 0;
  unsigned result = 0;
  bool operator==(const DraftPin &) const = default;
};
struct DraftNode {
  EditorID id;
  std::string operation;
  mlir::Location location;
  mlir::NamedAttrList attributes;
  std::vector<mlir::Type> operandTypes, resultTypes;
  std::vector<std::optional<DraftPin>> inputs;
  // Preserve relative source order for imported observable operations only.
  bool ordered;
  bool terminator;

  // Null for fixed arity nodes, including calls with a fixed workload contract.
  mlir::Type variadicInputType() const;

  template <typename Op> bool is() const {
    return operation == Op::getOperationName();
  }
};

// Incomplete connections live here, outside executable MLIR. The context is
// borrowed; the source operations are not retained. IDs survive commits and
// text round-trips through imvk.editor_id rather than addresses or SSA names.
class GraphDraft {
public:
  explicit GraphDraft(mlir::ModuleOp source, llvm::StringRef entry = "frame");
  llvm::ArrayRef<DraftNode> nodes() const { return m_nodes; }
  DraftNode *find(EditorID id);
  const DraftNode *find(EditorID id) const;
  EditorID append(mlir::Operation &prototype);
  mlir::LogicalResult addDeclaration(ExternOp declaration);
  mlir::FailureOr<WorkloadContract> contract(llvm::StringRef name) const;
  llvm::StringRef outputName(unsigned index) const;
  // Names must be unique and nonempty. Invalid edits leave the draft unchanged.
  bool renameOutput(unsigned index, llvm::StringRef name);
  std::optional<unsigned> presentedOutput() const;
  bool setPresentedOutput(std::optional<unsigned> index);
  // A variadic node also accepts operand == inputs.size() to append an input.
  bool connect(EditorID consumer, unsigned operand, DraftPin producer);
  // Variadic inputs are removed; fixed inputs remain as disconnected ports.
  void disconnect(EditorID consumer, unsigned operand);
  bool erase(EditorID id);
  mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> commit() const;
  // Inspect the complete attempted IR before verification, including on
  // failure.
  mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
  commit(llvm::function_ref<void(mlir::ModuleOp)> inspect) const;
  mlir::MLIRContext *context() const { return (*m_template).getContext(); }
  llvm::StringRef entryName() const { return m_entry; }

private:
  DraftNode describe(mlir::Operation &operation, EditorID id) const;
  EditorID allocateID();
  mlir::OwningOpRef<mlir::ModuleOp> m_template;
  std::string m_entry;
  std::vector<DraftNode> m_nodes;
  EditorID m_nextID = 1;
};
} // namespace imvk::ir::editor

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
