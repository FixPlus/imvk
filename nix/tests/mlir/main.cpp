#include <Probe.hpp>
#include <llvm/Support/raw_ostream.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>

int main() {
  mlir::MLIRContext context;
  context.getOrLoadDialect<imvk::probe::ImvkProbeDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(
      "module { %0 = imvk_probe.constant 42 }", &context);
  if (!module || mlir::failed(mlir::verify(*module)))
    return 1;
  mlir::OwningOpRef<mlir::ModuleOp> clone(module->clone());
  module = nullptr;
  std::string text;
  llvm::raw_string_ostream stream(text);
  clone->print(stream);
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!parsed || mlir::failed(mlir::verify(*parsed)))
    return 2;
  unsigned diagnostics = 0;
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &) {
    ++diagnostics;
    return mlir::success();
  });
  auto invalid = mlir::parseSourceString<mlir::ModuleOp>(
      "module { %0 = imvk_probe.constant 0 }", &context);
  if (invalid || !diagnostics)
    return 3;
  llvm::outs()
      << "imvk MLIR dependency probe: parse/print/clone/verify passed\n";
}
