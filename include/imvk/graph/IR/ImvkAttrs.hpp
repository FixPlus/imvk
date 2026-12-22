#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include <cstdint>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <optional>

#include "imvk/graph/IR/ImvkEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "imvk/graph/IR/ImvkAttrs.h.inc"

namespace imvk::ir {
bool isSupportedFormat(uint32_t format);
bool areBlitFormatsCompatible(uint32_t source, uint32_t destination);
bool isFormatCompatible(FormatConstraintAttr constraint, uint32_t format);
FormatConstraintAttr anyFormat(mlir::MLIRContext *context);
} // namespace imvk::ir
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
