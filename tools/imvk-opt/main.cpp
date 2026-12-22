#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/Transforms/Passes.hpp"
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Tools/mlir-opt/MlirOptMain.h>
#include <mlir/Transforms/Passes.h>

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<imvk::ir::ImvkDialect, mlir::arith::ArithDialect,
                  mlir::func::FuncDialect>();
  mlir::registerTransformsPasses();
  imvk::ir::registerImvkPasses();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "imvk graph compiler\n", registry));
}
