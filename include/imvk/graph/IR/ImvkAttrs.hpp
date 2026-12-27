#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <cstdint>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <optional>

#include "imvk/graph/IR/ImvkEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "imvk/graph/IR/ImvkAttrs.h.inc"

namespace imvk::ir {
// The checked-in Vulkan vocabulary includes aliases. Only canonical,
// non-vendor entries have a semantic description (including angle brackets).
struct FormatInfo {
  uint32_t value;
  llvm::StringRef name;
  llvm::StringRef description;
};
llvm::ArrayRef<FormatInfo> formatRegistry();
std::optional<uint32_t> formatFromName(llvm::StringRef name);
llvm::StringRef formatName(uint32_t value);
llvm::StringRef formatDescription(uint32_t value);
bool isSupportedFormat(uint32_t format);
bool areBlitFormatsCompatible(uint32_t source, uint32_t destination);
bool isFormatCompatible(FormatConstraintAttr constraint, uint32_t format);
FormatConstraintAttr anyFormat(mlir::MLIRContext *context);
} // namespace imvk::ir
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
