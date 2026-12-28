#include "imvk/graph/IR/ImvkDialect.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include <llvm/ADT/StringSet.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/DialectImplementation.h>

#include "imvk/graph/IR/ImvkDialect.cpp.inc"

namespace imvk::ir {
void ImvkDialect::initialize() {
  registerTypes();
  registerAttributes();
  addOperations<
#define GET_OP_LIST
#include "imvk/graph/IR/ImvkOps.cpp.inc"
      >();
}

mlir::Operation *ImvkDialect::materializeConstant(mlir::OpBuilder &builder,
                                                  mlir::Attribute value,
                                                  mlir::Type type,
                                                  mlir::Location location) {
  if (auto format = mlir::dyn_cast<FormatAttr>(value);
      format && mlir::isa<FormatType>(type)) {
    if (formatDescription(format.getValue()).empty())
      return builder.create<FormatExplicitOp>(location, type,
                                              formatName(format.getValue()));
    return builder.create<FormatOp>(location, type, format);
  }
  if (mlir::arith::ConstantOp::isBuildableWith(value, type))
    return builder.create<mlir::arith::ConstantOp>(
        location, type, mlir::cast<mlir::TypedAttr>(value));
  return nullptr;
}

mlir::LogicalResult
ImvkDialect::verifyOperationAttribute(mlir::Operation *operation,
                                      mlir::NamedAttribute attribute) {
  auto name = attribute.getName().getValue();
  if (name == "imvk.presented")
    return operation->emitOpError("imvk.presented belongs on an entry result");
  if (name == "imvk.ir_version") {
    auto version = mlir::dyn_cast<mlir::IntegerAttr>(attribute.getValue());
    if (!mlir::isa<mlir::ModuleOp>(operation) || !version ||
        !version.getType().isSignlessInteger(32) ||
        version.getInt() != getIRVersion())
      return operation->emitOpError(
          "requires imvk.ir_version = 2 : i32 on a module");
  } else if (name == "imvk.entry") {
    auto entry = mlir::dyn_cast<mlir::func::FuncOp>(operation);
    if (!entry || !mlir::isa<mlir::UnitAttr>(attribute.getValue()) ||
        entry.isExternal() || entry.getNumArguments() ||
        !llvm::hasSingleElement(entry.getBody()))
      return operation->emitOpError(
          "imvk.entry requires a defined single-block func with no arguments");
    llvm::StringSet<> names;
    unsigned presents = 0;
    for (unsigned i = 0; i < entry.getNumResults(); ++i) {
      auto exportName =
          entry.getResultAttrOfType<mlir::StringAttr>(i, "imvk.export_name");
      if (!mlir::isa<ImageType>(entry.getResultTypes()[i]) || !exportName ||
          exportName.getValue().empty() ||
          !names.insert(exportName.getValue()).second)
        return operation->emitOpError(
            "each entry result requires an image type and unique nonempty "
            "imvk.export_name");
      if (entry.getResultAttr(i, "imvk.presented") && ++presents > 1)
        return operation->emitOpError(
            "an entry may present at most one result");
    }
    for (auto &op : entry.getBody().front()) {
      auto *dialect = op.getDialect();
      if (op.getNumRegions() ||
          mlir::isa<mlir::func::CallOp, mlir::func::CallIndirectOp>(op) ||
          (!dialect || (dialect->getNamespace() != "imvk" &&
                        dialect->getNamespace() != "arith" &&
                        !mlir::isa<mlir::func::ReturnOp>(op))))
        return op.emitOpError(
            "unsupported entry control flow or executable operation");
    }
  }
  return mlir::success();
}

mlir::LogicalResult
ImvkDialect::verifyRegionResultAttribute(mlir::Operation *operation,
                                         unsigned region, unsigned result,
                                         mlir::NamedAttribute attribute) {
  if (attribute.getName().getValue() == "imvk.presented") {
    auto entry = mlir::dyn_cast<mlir::func::FuncOp>(operation);
    if (!entry || !entry->hasAttr("imvk.entry") || region != 0 ||
        !mlir::isa<mlir::UnitAttr>(attribute.getValue()) ||
        !mlir::isa<ImageType>(entry.getResultTypes()[result]))
      return operation->emitOpError(
          "imvk.presented requires a unit attribute on an image entry result");
    return mlir::success();
  }
  if (attribute.getName().getValue() != "imvk.export_name")
    return mlir::success();
  auto function = mlir::dyn_cast<mlir::func::FuncOp>(operation);
  auto name = mlir::dyn_cast<mlir::StringAttr>(attribute.getValue());
  if (!function || region != 0 || !name || name.getValue().empty() ||
      !mlir::isa<ImageType>(function.getResultTypes()[result]))
    return operation->emitOpError("imvk.export_name requires a nonempty string "
                                  "on an image function result");
  return mlir::success();
}
} // namespace imvk::ir
