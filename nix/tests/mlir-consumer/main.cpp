#include <imvk/graph/IR/ImvkDialect.hpp>
#include <imvk/graph/IR/ImvkOps.hpp>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>

int main() {
  mlir::MLIRContext context;
  context.getOrLoadDialect<imvk::ir::ImvkDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(
      "module attributes {imvk.ir_version = 1 : i32} { "
      "%f = imvk.format_constant #imvk.format<37> }",
      &context);
  return module && mlir::succeeded(mlir::verify(*module)) ? 0 : 1;
}
