#ifndef IMVK_OPS
#define IMVK_OPS
include "imvk/graph/IR/ImvkTypes.td"
include "imvk/graph/IR/ImvkAttrs.td"
include "imvk/graph/IR/ImvkInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/IR/SymbolInterfaces.td"

def Imvk_RuntimeResource : Resource<"::imvk::ir::RuntimeResource">;
def Imvk_CommandResource : Resource<"::imvk::ir::CommandResource">;

class Imvk_ImageOp<string mnemonic, list<Trait> traits = []> :
  Imvk_Op<mnemonic, !listconcat(traits, [
    DeclareOpInterfaceMethods<Imvk_ImageMetadataOpInterface>,
    DeclareOpInterfaceMethods<Imvk_ImageVersionOpInterface>])> {
  let results = (outs Imvk_Image:$result);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}
def Imvk_FormatOp : Imvk_Op<"format", [Pure, ConstantLike]> {
  let arguments = (ins Imvk_FormatAttr:$value);
  let results = (outs Imvk_Format:$result);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasFolder = 1;
}

def Imvk_FormatExplicitOp : Imvk_Op<"format_explicit", [Pure, ConstantLike]> {
  let arguments = (ins StrAttr:$value);
  let results = (outs Imvk_Format:$result);
  let assemblyFormat = "$value attr-dict";
  let hasVerifier = 1;
  let hasFolder = 1;
}
def Imvk_ScreenExtentOp : Imvk_Op<"screen_extent", [
    MemoryEffects<[MemRead<Imvk_RuntimeResource>, MemWrite<Imvk_RuntimeResource>]>]> {
  let results = (outs Imvk_Extent:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}
def Imvk_HalfExtentOp : Imvk_Op<"half_extent", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins Imvk_Extent:$input);
  let results = (outs Imvk_Extent:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
  let hasFolder = 1;
}
def Imvk_InferImageKindOp : Imvk_Op<"infer_image_kind", [Pure]> {
  let arguments = (ins Imvk_Extent:$extent);
  let results = (outs I32:$result);
  let assemblyFormat = "$extent attr-dict `:` type($extent)";
  let hasFolder = 1;
}
def Imvk_MakeImageOp : Imvk_ImageOp<"make_image", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Imvk_Extent:$extent, Imvk_Format:$format,
    I64:$layers, I64:$mips, I32:$kind);
  let hasVerifier = 1;
}
class Imvk_ImageQuery<string name, Type resultType> : Imvk_Op<name, [Pure]> {
  let arguments = (ins Imvk_Image:$image);
  let results = (outs resultType:$result);
  let assemblyFormat = "$image attr-dict `:` functional-type(operands, results)";
  let hasFolder = 1;
}
def Imvk_ImageExtentOp : Imvk_ImageQuery<"image_extent", Imvk_Extent>;
def Imvk_ImageKindOp : Imvk_ImageQuery<"image_kind", I32>;
def Imvk_ImageFormatOp : Imvk_ImageQuery<"image_format", Imvk_Format>;
def Imvk_ImageLayersOp : Imvk_ImageQuery<"image_layers", I64>;
def Imvk_ImageMipsOp : Imvk_ImageQuery<"image_mips", I64>;

class Imvk_ImageTransform<string mnemonic> : Imvk_ImageOp<mnemonic,
  [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]>;
def Imvk_ResizeImageOp : Imvk_ImageTransform<"resize_image"> {
  let arguments = (ins Imvk_Image:$image, Imvk_Extent:$extent, I32:$kind);
  let hasVerifier = 1;
}
def Imvk_ConvertFormatOp : Imvk_ImageTransform<"convert_format"> {
  let arguments = (ins Imvk_Image:$image, Imvk_Format:$format);
}
def Imvk_ConvertResizeImageOp : Imvk_ImageTransform<"convert_resize_image"> {
  let arguments = (ins Imvk_Image:$image, Imvk_Extent:$extent,
    Imvk_Format:$format, I32:$kind);
  let hasVerifier = 1;
}
def Imvk_CloneImageOp : Imvk_ImageOp<"clone_image", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Fresh matching storage with undefined contents; no pixel copy";
  let arguments = (ins Imvk_Image:$image);
}
def Imvk_CopyImageOp : Imvk_ImageOp<"copy_image", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Imvk_Image:$source, Imvk_Image:$destination);
  let hasVerifier = 1;
}

def Imvk_BlitImageOp : Imvk_ImageOp<"blit_image", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Planned nearest-filter blit into explicit existing storage";
  let arguments = (ins Imvk_Image:$source, Imvk_Image:$destination);
  let hasVerifier = 1;
}
def Imvk_AssumeCompatibleFormatOp : Imvk_ImageOp<"assume_compatible_format", [Pure]> {
  let arguments = (ins Imvk_Image:$image);
}
def Imvk_AssumeCompatibleExtentsOp : Imvk_ImageOp<"assume_compatible_extents", [Pure]> {
  let arguments = (ins Imvk_Image:$image);
}
def Imvk_ReadbackImageOp : Imvk_Op<"readback_image", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Imvk_Image:$image);
  let results = (outs Imvk_Readback:$result);
  let assemblyFormat = "$image attr-dict `:` functional-type(operands, results)";
}

def Imvk_BarrierOp : Imvk_Op<"barrier", [
  DeclareOpInterfaceMethods<Imvk_ImageMetadataOpInterface>,
  DeclareOpInterfaceMethods<Imvk_ImageVersionOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Batched whole-image memory dependencies and layout transitions";
  let arguments = (ins Variadic<Imvk_Image>:$images,
    DenseI32ArrayAttr:$old_layouts, DenseI32ArrayAttr:$new_layouts,
    OptionalAttr<TypedArrayAttrBase<Imvk_ImageAccessAttr, "image access scopes">>:$source_scopes,
    OptionalAttr<TypedArrayAttrBase<Imvk_ImageAccessAttr, "image access scopes">>:$destination_scopes);
  let results = (outs Variadic<Imvk_Image>:$results);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    uint32_t getOldLayout(unsigned index = 0) { return getOldLayouts()[index]; }
    uint32_t getNewLayout(unsigned index = 0) { return getNewLayouts()[index]; }
    std::optional<ImageAccessAttr> getSourceScope(unsigned index = 0) {
      auto scopes = getSourceScopesAttr();
      return scopes ? std::optional{::mlir::cast<ImageAccessAttr>(scopes[index])} : std::nullopt;
    }
    std::optional<ImageAccessAttr> getDestinationScope(unsigned index = 0) {
      auto scopes = getDestinationScopesAttr();
      return scopes ? std::optional{::mlir::cast<ImageAccessAttr>(scopes[index])} : std::nullopt;
    }
  }];
}
def Imvk_ExternOp : Imvk_Op<"extern", [Symbol, CallableOpInterface]> {
  let summary = "Bodyless named workload with a complete resource contract";
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttrOf<FunctionType>:$function_type,
    StrAttr:$kind, ArrayAttr:$bindings, DenseI32ArrayAttr:$result_bindings,
    OptionalAttr<DictArrayAttr>:$arg_attrs, OptionalAttr<DictArrayAttr>:$res_attrs);
  let assemblyFormat = "$sym_name `:` $function_type attr-dict";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ::mlir::Region *getCallableRegion() { return nullptr; }
    ::llvm::ArrayRef<::mlir::Type> getArgumentTypes() { return getFunctionType().getInputs(); }
    ::llvm::ArrayRef<::mlir::Type> getResultTypes() { return getFunctionType().getResults(); }
  }];
}
class Imvk_CallOp<string name, list<Trait> traits> : Imvk_Op<name,
  !listconcat(traits, [CallOpInterface, DeclareOpInterfaceMethods<SymbolUserOpInterface>])> {
  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$inputs,
    OptionalAttr<DictArrayAttr>:$arg_attrs, OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$callee `(` $inputs `)` attr-dict `:` functional-type($inputs, results)";
  let extraClassDeclaration = [{
    ::mlir::CallInterfaceCallable getCallableForCallee() { return getCalleeAttr(); }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callee) {
      setCalleeAttr(::mlir::cast<::mlir::FlatSymbolRefAttr>(::mlir::cast<::mlir::SymbolRefAttr>(callee)));
    }
    ::mlir::Operation::operand_range getArgOperands() { return getInputs(); }
    ::mlir::MutableOperandRange getArgOperandsMutable() { return getInputsMutable(); }
  }];
}
def Imvk_HostCallOp : Imvk_CallOp<"host_call", [
  MemoryEffects<[MemRead<Imvk_RuntimeResource>, MemWrite<Imvk_RuntimeResource>]>]>;
class Imvk_ImageCallOp<string name> : Imvk_CallOp<name, [
  DeclareOpInterfaceMethods<Imvk_ImageMetadataOpInterface>,
  DeclareOpInterfaceMethods<Imvk_ImageVersionOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]>;
def Imvk_RenderPassOp : Imvk_ImageCallOp<"render_pass">;
def Imvk_ComputePassOp : Imvk_ImageCallOp<"compute_pass">;
def Imvk_CommandCallOp : Imvk_ImageCallOp<"command_call">;
#endif
