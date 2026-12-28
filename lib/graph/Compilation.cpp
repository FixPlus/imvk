#include "imvk/graph/Compilation.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include <mlir/IR/Verifier.h>
#include <mlir/Pass/PassManager.h>

namespace imvk::graph {
mlir::FailureOr<CompiledModule> compile(mlir::ModuleOp source,
                                        const CompileOptions &options) {
  if (!source)
    return mlir::failure();
  if (mlir::failed(mlir::verify(source)))
    return mlir::failure();
  if (options.entry.empty())
    return source.emitOpError("selected graph entry name must not be empty"),
           mlir::failure();
  auto selected = source.lookupSymbol<mlir::func::FuncOp>(options.entry);
  if (!selected || !selected->hasAttr("imvk.entry"))
    return source.emitOpError(
               "selected graph entry is missing or lacks imvk.entry: @")
               << options.entry,
           mlir::failure();
  mlir::OwningOpRef<mlir::ModuleOp> owned(
      mlir::cast<mlir::ModuleOp>(source->clone()));
  for (auto entry :
       llvm::make_early_inc_range(owned->getOps<mlir::func::FuncOp>()))
    if (entry.getSymName() != options.entry && entry->hasAttr("imvk.entry"))
      entry.erase();
  auto entry = owned->lookupSymbol<mlir::func::FuncOp>(options.entry);
  mlir::PassManager manager(source.getContext());
  manager.enableVerifier(options.verifyEach);
  if (entry->hasAttr("imvk.resource_plan") ||
      entry->hasAttr("imvk.plan_stage") ||
      entry->hasAttr("imvk.planned_version")) {
    manager.addPass(ir::createPlanImageStoragePass());
    manager.addPass(ir::createPlanImageBarriersPass());
    manager.addPass(ir::createCombineImageBarriersPass());
    manager.addPass(ir::createVerifyMaterializablePass());
  } else
    ir::buildCompilationPipeline(manager);
  if (mlir::failed(manager.run(*owned)) || mlir::failed(mlir::verify(*owned)))
    return mlir::failure();
  return CompiledModule(std::move(owned), options.entry);
}
} // namespace imvk::graph
