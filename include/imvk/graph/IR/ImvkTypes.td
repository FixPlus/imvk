#ifndef IMVK_TYPES
#define IMVK_TYPES
include "mlir/IR/AttrTypeBase.td"
include "imvk/graph/IR/ImvkDialect.td"

def Imvk_Image : TypeDef<Imvk_Dialect, "Image"> {
  let mnemonic = "image";
  let summary = "A logical image version with immutable metadata";
}
def Imvk_Readback : TypeDef<Imvk_Dialect, "Readback"> {
  let mnemonic = "readback";
  let summary = "An immutable image snapshot, readable by host consumers";
}

def Imvk_Format : TypeDef<Imvk_Dialect, "Format"> {
  let mnemonic = "format";
  let summary = "A runtime-capable Vulkan format value";
}
// Extent kind is a separate i32 SSA value; vector folding must not erase it.
def Imvk_Extent : Type<CPred<"::mlir::isa<::mlir::VectorType>($_self) && "
  "::mlir::cast<::mlir::VectorType>($_self).getShape() == ::llvm::ArrayRef<int64_t>({3}) && "
  "!::mlir::cast<::mlir::VectorType>($_self).isScalable() && "
  "::mlir::cast<::mlir::VectorType>($_self).getElementType().isSignlessInteger(32)">,
  "vector<3xi32>"> {
  let cppType = "::mlir::VectorType";
}
#endif
