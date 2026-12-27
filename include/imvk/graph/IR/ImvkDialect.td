#ifndef IMVK_DIALECT
#define IMVK_DIALECT
include "mlir/IR/OpBase.td"

def Imvk_Dialect : Dialect {
  let name = "imvk";
  let cppNamespace = "::imvk::ir";
  let summary = "Ordered Vulkan workload graphs and image versions";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let hasConstantMaterializer = 1;
  let hasOperationAttrVerify = 1;
  let hasRegionResultAttrVerify = 1;
  let dependentDialects = ["::mlir::arith::ArithDialect", "::mlir::func::FuncDialect"];
  let extraClassDeclaration = [{
    static constexpr unsigned getIRVersion() { return 2; }
    void registerTypes();
    void registerAttributes();
  }];
}
class Imvk_Op<string name, list<Trait> traits = []>
    : Op<Imvk_Dialect, name, traits>;
#endif
