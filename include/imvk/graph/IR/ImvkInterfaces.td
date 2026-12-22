#ifndef IMVK_INTERFACES
#define IMVK_INTERFACES
include "mlir/IR/OpBase.td"

def Imvk_ImageMetadataOpInterface : OpInterface<"ImageMetadataOpInterface"> {
  let cppNamespace = "::imvk::ir";
  let description = "Immutable metadata expressions for each image result";
  let methods = [InterfaceMethod<"Return metadata expressions, empty when unknown",
    "::imvk::ir::ImageMetadata", "getImageMetadata", (ins "unsigned":$result)>];
}
def Imvk_ImageVersionOpInterface : OpInterface<"ImageVersionOpInterface"> {
  let cppNamespace = "::imvk::ir";
  let description = "The input version updated by an image result";
  let methods = [InterfaceMethod<"Operand index, or -1 for fresh storage",
    "int64_t", "getUpdatedOperand", (ins "unsigned":$result)>];
}
#endif
