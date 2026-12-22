#include "imvk/graph/IR/ImvkAttrs.hpp"
#include "imvk/graph/IR/ImvkDialect.hpp"
#include <algorithm>
#include <array>
#include <llvm/ADT/TypeSwitch.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/DialectImplementation.h>
#include <optional>
#include <string_view>
#include <vulkan/vulkan_format_traits.hpp>

#include "imvk/graph/IR/ImvkEnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "imvk/graph/IR/ImvkAttrs.cpp.inc"

namespace imvk::ir {
void ImvkDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "imvk/graph/IR/ImvkAttrs.cpp.inc"
      >();
}

bool isSupportedFormat(uint32_t value) {
  auto format = static_cast<vk::Format>(value);
  static const auto known = vk::getAllFormats();
  if (std::ranges::find(known, format) == known.end() ||
      format == vk::Format::eUndefined || vk::isCompressed(format) ||
      vk::planeCount(format) != 1 ||
      vk::blockExtent(format) != std::array<uint8_t, 3>{1, 1, 1})
    return false;
  for (uint8_t i = 0; i < vk::componentCount(format); ++i)
    if (std::string_view(vk::componentName(format, i)) == "S")
      return false;
  return true;
}

bool areBlitFormatsCompatible(uint32_t source, uint32_t destination) {
  if (!isSupportedFormat(source) || !isSupportedFormat(destination))
    return false;
  auto depth = [](uint32_t value) {
    auto format = static_cast<vk::Format>(value);
    for (uint8_t i = 0; i != vk::componentCount(format); ++i)
      if (std::string_view(vk::componentName(format, i)) == "D")
        return true;
    return false;
  };
  if (depth(source) || depth(destination))
    return source == destination;
  auto numeric = [](uint32_t value) {
    return std::string_view(
        vk::componentNumericFormat(static_cast<vk::Format>(value), 0));
  };
  for (auto category : {"UINT", "SINT"})
    if ((numeric(source) == category) != (numeric(destination) == category))
      return false;
  return true;
}

mlir::LogicalResult
FormatAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                   uint32_t value) {
  if (!isSupportedFormat(value))
    return emitError() << "format must be uncompressed single-plane color or "
                          "pure depth (stencil is unsupported)";
  return mlir::success();
}

mlir::LogicalResult ChannelConstraintAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    ChannelPresence presence, int32_t bits, NumericFormat numeric) {
  if (bits < -1)
    return emitError() << "channel bits must be -1 (unspecified), zero "
                          "(absent), or positive";
  if (presence == ChannelPresence::absent && bits > 0)
    return emitError() << "absent channel cannot require positive bits";
  if (presence == ChannelPresence::present && bits == 0)
    return emitError() << "zero-bit channel means absent";
  return mlir::success();
}

mlir::LogicalResult FormatConstraintAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    mlir::ArrayAttr channels) {
  if (!channels || channels.size() != 6 ||
      !llvm::all_of(channels, [](mlir::Attribute attr) {
        return mlir::isa<ChannelConstraintAttr>(attr);
      }))
    return emitError()
           << "requires six channel constraints in R/G/B/A/D/S order";
  return mlir::success();
}

bool isFormatCompatible(FormatConstraintAttr constraint, uint32_t value) {
  if (!isSupportedFormat(value))
    return false;
  constexpr std::array names{"R", "G", "B", "A", "D", "S"};
  constexpr std::array numericNames{"",        "UNORM", "SNORM",   "USCALED",
                                    "SSCALED", "UINT",  "SINT",    "UFLOAT",
                                    "SFLOAT",  "SRGB",  "SFIXED5", "BOOL"};
  auto format = static_cast<vk::Format>(value);
  for (auto [index, attr] : llvm::enumerate(constraint.getChannels())) {
    auto channel = mlir::cast<ChannelConstraintAttr>(attr);
    auto presence = channel.getPresence();
    auto bits = channel.getBits();
    auto numeric = channel.getNumeric();
    if (presence == ChannelPresence::any && bits == -1 &&
        numeric == NumericFormat::any)
      continue;
    std::optional<uint8_t> component;
    for (uint8_t i = 0; i < vk::componentCount(format); ++i)
      if (std::string_view(vk::componentName(format, i)) == names[index])
        component = i;
    if (presence == ChannelPresence::absent || bits == 0) {
      if (component)
        return false;
      continue;
    }
    if (!component || (bits > 0 && vk::componentBits(format, *component) !=
                                       static_cast<uint32_t>(bits)))
      return false;
    if (numeric != NumericFormat::any &&
        std::string_view(vk::componentNumericFormat(format, *component)) !=
            numericNames[static_cast<unsigned>(numeric)])
      return false;
  }
  return true;
}

FormatConstraintAttr anyFormat(mlir::MLIRContext *context) {
  auto channel = ChannelConstraintAttr::get(context, ChannelPresence::any, -1,
                                            NumericFormat::any);
  std::array<mlir::Attribute, 6> channels;
  channels.fill(channel);
  return FormatConstraintAttr::get(context,
                                   mlir::ArrayAttr::get(context, channels));
}

mlir::LogicalResult
AttachmentAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                       AttachmentRole role, LoadOp load, StoreOp store,
                       mlir::DenseF32ArrayAttr clear,
                       FormatConstraintAttr format, ViewTypeAttr view,
                       ImageAccessAttr use, ImageAccessAttr definition) {
  if (!clear || clear.size() != 4)
    return emitError()
           << "clear value requires four floats (depth uses component zero)";
  return mlir::success();
}

mlir::LogicalResult
DescriptorAttr::verify(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                       DescriptorKind kind, uint32_t stages, bool writable,
                       FormatConstraintAttr format, ViewTypeAttr view,
                       ImageAccessAttr use, ImageAccessAttr definition) {
  if (writable && kind != DescriptorKind::storageImage)
    return emitError() << "only storage-image descriptors can be writable";
  if (!stages)
    return emitError() << "descriptor requires shader stages";
  return mlir::success();
}
} // namespace imvk::ir
