#ifndef IMVK_ATTRS
#define IMVK_ATTRS
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "imvk/graph/IR/ImvkDialect.td"

class Imvk_Enum<string name, list<I32EnumAttrCase> cases>
    : I32EnumAttr<name, name, cases> {
  let cppNamespace = "::imvk::ir";
  let genSpecializedAttr = 0;
}
def Imvk_ImageKind : Imvk_Enum<"ImageKind", [
  I32EnumAttrCase<"oneD", 1, "one_d">,
  I32EnumAttrCase<"twoD", 2, "two_d">,
  I32EnumAttrCase<"threeD", 3, "three_d">]>;
def Imvk_ImageKindAttr : EnumAttr<Imvk_Dialect, Imvk_ImageKind, "image_kind"> {
  let assemblyFormat = "`<` $value `>`";
}
def Imvk_ViewType : Imvk_Enum<"ViewType", [
  I32EnumAttrCase<"oneD", 0, "one_d">,
  I32EnumAttrCase<"twoD", 1, "two_d">,
  I32EnumAttrCase<"threeD", 2, "three_d">,
  I32EnumAttrCase<"oneDArray", 4, "one_d_array">,
  I32EnumAttrCase<"twoDArray", 5, "two_d_array">,
  I32EnumAttrCase<"any", 7>]>;
def Imvk_ViewTypeAttr : EnumAttr<Imvk_Dialect, Imvk_ViewType, "view"> {
  let assemblyFormat = "`<` $value `>`";
}
def Imvk_ChannelPresence : Imvk_Enum<"ChannelPresence", [
  I32EnumAttrCase<"any", 0>, I32EnumAttrCase<"absent", 1>,
  I32EnumAttrCase<"present", 2>]>;
def Imvk_NumericFormat : Imvk_Enum<"NumericFormat", [
  I32EnumAttrCase<"any", 0>, I32EnumAttrCase<"unorm", 1>,
  I32EnumAttrCase<"snorm", 2>, I32EnumAttrCase<"uscaled", 3>,
  I32EnumAttrCase<"sscaled", 4>, I32EnumAttrCase<"uint", 5>,
  I32EnumAttrCase<"sint", 6>, I32EnumAttrCase<"ufloat", 7>,
  I32EnumAttrCase<"sfloat", 8>, I32EnumAttrCase<"srgb", 9>,
  I32EnumAttrCase<"sfixed5", 10>, I32EnumAttrCase<"boolean", 11>]>;
def Imvk_AttachmentRole : Imvk_Enum<"AttachmentRole", [
  I32EnumAttrCase<"color", 0>, I32EnumAttrCase<"depth", 1>,
  I32EnumAttrCase<"input", 2>]>;
def Imvk_LoadOp : Imvk_Enum<"LoadOp", [
  I32EnumAttrCase<"load", 0>, I32EnumAttrCase<"clear", 1>,
  I32EnumAttrCase<"dontCare", 2, "dont_care">]>;
def Imvk_StoreOp : Imvk_Enum<"StoreOp", [
  I32EnumAttrCase<"store", 0>, I32EnumAttrCase<"dontCare", 1, "dont_care">]>;
def Imvk_DescriptorKind : Imvk_Enum<"DescriptorKind", [
  I32EnumAttrCase<"sampledImage", 0, "sampled_image">,
  I32EnumAttrCase<"combinedSampler", 1, "combined_sampler">,
  I32EnumAttrCase<"storageImage", 2, "storage_image">]>;

class Imvk_Attr<string name, string attrMnemonic> : AttrDef<Imvk_Dialect, name> {
  let mnemonic = attrMnemonic;
}
// Stable Vulkan format numbers, independent of application pointers/handles.
// For example #imvk.format<37> is VK_FORMAT_R8G8B8A8_UNORM.
def Imvk_FormatAttr : Imvk_Attr<"Format", "format"> {
  let parameters = (ins "uint32_t":$value);
  let assemblyFormat = "`<` $value `>`";
  let genVerifyDecl = 1;
}
def Imvk_ChannelConstraintAttr : Imvk_Attr<"ChannelConstraint", "channel"> {
  let parameters = (ins EnumParameter<Imvk_ChannelPresence>:$presence,
    "int32_t":$bits, EnumParameter<Imvk_NumericFormat>:$numeric);
  let assemblyFormat = "`<` $presence `,` $bits `,` $numeric `>`";
  let genVerifyDecl = 1;
}
def Imvk_FormatConstraintAttr : Imvk_Attr<"FormatConstraint", "format_constraint"> {
  let parameters = (ins "::mlir::ArrayAttr":$channels);
  let assemblyFormat = "`<` $channels `>`";
  let genVerifyDecl = 1;
}
def Imvk_ImageAccessAttr : Imvk_Attr<"ImageAccess", "access"> {
  let parameters = (ins "uint32_t":$stages, "uint32_t":$access,
    "uint32_t":$usage, "uint32_t":$layout);
  let assemblyFormat = "`<` $stages `,` $access `,` $usage `,` $layout `>`";
}
def Imvk_AttachmentAttr : Imvk_Attr<"Attachment", "attachment"> {
  let parameters = (ins EnumParameter<Imvk_AttachmentRole>:$role,
    EnumParameter<Imvk_LoadOp>:$load, EnumParameter<Imvk_StoreOp>:$store,
    "::mlir::DenseF32ArrayAttr":$clear,
    "::imvk::ir::FormatConstraintAttr":$format,
    "::imvk::ir::ViewTypeAttr":$view,
    "::imvk::ir::ImageAccessAttr":$use,
    "::imvk::ir::ImageAccessAttr":$definition);
  let assemblyFormat = "`<` $role `,` $load `,` $store `,` $clear `,` $format `,` $view `,` $use `,` $definition `>`";
  let genVerifyDecl = 1;
}
def Imvk_DescriptorAttr : Imvk_Attr<"Descriptor", "descriptor"> {
  let parameters = (ins EnumParameter<Imvk_DescriptorKind>:$kind,
    "uint32_t":$stages, "bool":$writable,
    "::imvk::ir::FormatConstraintAttr":$format,
    "::imvk::ir::ViewTypeAttr":$view,
    "::imvk::ir::ImageAccessAttr":$use,
    "::imvk::ir::ImageAccessAttr":$definition);
  let assemblyFormat = "`<` $kind `,` $stages `,` $writable `,` $format `,` $view `,` $use `,` $definition `>`";
  let genVerifyDecl = 1;
}
def Imvk_CommandBindingAttr : Imvk_Attr<"CommandBinding", "command_binding"> {
  let parameters = (ins "bool":$writable,
    "::imvk::ir::FormatConstraintAttr":$format,
    "::imvk::ir::ViewTypeAttr":$view,
    "::imvk::ir::ImageAccessAttr":$use,
    "::imvk::ir::ImageAccessAttr":$definition);
  let assemblyFormat = "`<` $writable `,` $format `,` $view `,` $use `,` $definition `>`";
}
#endif
