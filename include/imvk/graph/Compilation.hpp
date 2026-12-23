#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/Support/LogicalResult.h>
#include <string>

namespace imvk::graph {
struct CompileOptions {
  std::string entry = "frame";
  bool verifyEach = true;
};

// Owns a frozen clone and its selected entry. The MLIR context is borrowed and
// must outlive this object and every materialization constructed from it.
class CompiledModule {
public:
  CompiledModule(CompiledModule &&) noexcept = default;
  CompiledModule &operator=(CompiledModule &&) noexcept = default;
  CompiledModule(const CompiledModule &) = delete;
  CompiledModule &operator=(const CompiledModule &) = delete;
  // Borrowed inspection handles. Do not edit the frozen operations through
  // these MLIR handles; compile an editable source again to create a new plan.
  mlir::ModuleOp module() const { return *m_module; }
  mlir::func::FuncOp entry() const {
    return module().lookupSymbol<mlir::func::FuncOp>(m_entry);
  }

private:
  friend mlir::FailureOr<CompiledModule> compile(mlir::ModuleOp,
                                                 const CompileOptions &);
  CompiledModule(mlir::OwningOpRef<mlir::ModuleOp> module, std::string entry)
      : m_module(std::move(module)), m_entry(std::move(entry)) {}
  mlir::OwningOpRef<mlir::ModuleOp> m_module;
  std::string m_entry;
};

mlir::FailureOr<CompiledModule> compile(mlir::ModuleOp source,
                                        const CompileOptions &options = {});
} // namespace imvk::graph

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
