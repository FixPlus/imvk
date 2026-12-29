#include "imvk/graph/Runtime.hpp"
#include "Vulkan/Runtime.hpp"
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"
#include "imvk/graph/Support/Debug.hpp"
#include "imvk/graph/WorkloadRegistry.hpp"
#include <mlir/IR/Diagnostics.h>
namespace imvk::graph {
namespace {
CompiledModule compileOrThrow(mlir::ModuleOp source,
                              const CompileOptions &options) {
  if (!source)
    throw RuntimeError(RuntimeError::Code::invalidWorkflow,
                       "graph source module must not be null");
  std::string diagnostics;
  uint64_t sourceNode = 0;
  mlir::ScopedDiagnosticHandler handler(
      source.getContext(), [&](mlir::Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(diagnostics);
        diagnostic.print(stream);
        stream << '\n';
        if (!sourceNode &&
            diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error)
          sourceNode = debug::sourceNode(diagnostic.getLocation());
        return mlir::success();
      });
  auto compiled = compile(source, options);
  if (mlir::failed(compiled))
    throw RuntimeError(RuntimeError::Code::invalidWorkflow, diagnostics,
                       sourceNode);
  return std::move(*compiled);
}
} // namespace
std::unique_ptr<Runtime> materializeGraph(const RuntimeEnvironment &env,
                                          mlir::ModuleOp source,
                                          const WorkloadRegistry &registry,
                                          const CompileOptions &options) {
  return materializeGraph(env, compileOrThrow(source, options), registry);
}
std::unique_ptr<Runtime> materializeGraph(const RuntimeEnvironment &env,
                                          CompiledModule &&compiled,
                                          const WorkloadRegistry &registry) {
  return std::make_unique<vulkan_detail::Runtime>(env, std::move(compiled),
                                                  registry);
}
} // namespace imvk::graph
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
