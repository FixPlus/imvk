#include <imvk/graph/Compilation.hpp>
#include <imvk/graph/IR/Builders.hpp>
#include <imvk/graph/IR/ImvkDialect.hpp>
#include <imvk/graph/IR/ImvkOps.hpp>
#include <imvk/graph/Transforms/Storage.hpp>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>

int main() {
  mlir::MLIRContext context;
  imvk::ir::GraphBuilder source(context);
  auto image = source.makeImage(source.extent({16, 8, 1}), source.format(37));
  if (mlir::failed(source.setOutputs({{"color", image}})))
    return 1;
  std::string text;
  llvm::raw_string_ostream stream(text);
  source.module().print(stream);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module || mlir::failed(mlir::verify(*module)))
    return 1;
  auto compiled = imvk::graph::compile(*module);
  if (mlir::failed(compiled))
    return 1;
  auto resources = imvk::ir::readResourcePlan(compiled->entry());
  return mlir::succeeded(resources) && resources->size() == 1 &&
                 compiled->entry()
                         .getResultAttrOfType<mlir::StringAttr>(
                             0, "imvk.export_name")
                         .getValue() == "color"
             ? 0
             : 1;
}
