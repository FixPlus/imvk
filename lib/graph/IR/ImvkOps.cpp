#include "imvk/graph/IR/ImvkOps.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/OpImplementation.h>
#include <optional>

#define GET_OP_CLASSES
#include "imvk/graph/IR/ImvkOps.cpp.inc"

namespace imvk::ir {
bool isPresentedOperand(mlir::OpOperand &operand) {
  auto returned = mlir::dyn_cast<mlir::func::ReturnOp>(operand.getOwner());
  if (!returned)
    return false;
  auto entry = mlir::dyn_cast<mlir::func::FuncOp>(returned->getParentOp());
  return entry && entry->hasAttr("imvk.entry") &&
         operand.getOperandNumber() < entry.getNumResults() &&
         entry.getResultAttrOfType<mlir::UnitAttr>(operand.getOperandNumber(),
                                                   "imvk.presented");
}
namespace {
mlir::Attribute constant(mlir::Value value) {
  mlir::Attribute result;
  if (value)
    mlir::matchPattern(value, mlir::m_Constant(&result));
  return result;
}
std::optional<uint64_t> integer(mlir::Value value) {
  if (auto attr = mlir::dyn_cast_if_present<mlir::IntegerAttr>(constant(value)))
    return attr.getValue().getZExtValue();
  return std::nullopt;
}
std::optional<std::array<uint32_t, 3>> extent(mlir::Value value) {
  auto attr =
      mlir::dyn_cast_if_present<mlir::DenseIntElementsAttr>(constant(value));
  if (!attr)
    return std::nullopt;
  std::array<uint32_t, 3> result;
  for (auto [i, component] : llvm::enumerate(attr.getValues<llvm::APInt>()))
    result[i] = static_cast<uint32_t>(component.getZExtValue());
  return result;
}
mlir::LogicalResult verifyImage(mlir::Operation *operation,
                                ImageMetadata metadata) {
  auto components = extent(metadata.extent);
  auto kind = integer(metadata.kind);
  auto layers = integer(metadata.layers), mips = integer(metadata.mips);
  for (auto count : {layers, mips})
    if (count && (!*count || *count > std::numeric_limits<uint32_t>::max()))
      return operation->emitOpError("image layer and mip counts must be "
                                    "positive uint32 values before narrowing");
  if (kind && (*kind < 1 || *kind > 3))
    return operation->emitOpError("image kind must be 1, 2, or 3");
  if (components) {
    if (std::ranges::find(*components, 0u) != components->end())
      return operation->emitOpError("image extents must be positive");
    if (kind &&
        ((*kind == 1 && ((*components)[1] != 1 || (*components)[2] != 1)) ||
         (*kind == 2 && (*components)[2] != 1)))
      return operation->emitOpError(
          "image extent is incompatible with its explicit kind");
    if (mips && *mips > std::bit_width(std::ranges::max(*components)))
      return operation->emitOpError("image mip count exceeds its extent chain");
  }
  if (kind && layers && *kind == 3 && *layers != 1)
    return operation->emitOpError("3D images require one array layer");
  return mlir::success();
}
} // namespace

mlir::OpFoldResult FormatOp::fold(FoldAdaptor) { return getValue(); }
mlir::ParseResult FormatOp::parse(mlir::OpAsmParser &parser,
                                  mlir::OperationState &result) {
  auto attribute = FormatAttr::parse(parser, {});
  if (!attribute)
    return mlir::failure();
  result.addAttribute("value", attribute);
  result.addTypes(FormatType::get(parser.getContext()));
  return parser.parseOptionalAttrDict(result.attributes);
}
void FormatOp::print(mlir::OpAsmPrinter &printer) {
  printer << " ";
  getValue().print(printer);
  printer.printOptionalAttrDict((*this)->getAttrs(), {"value"});
}
mlir::LogicalResult FormatOp::verify() {
  if (formatDescription(getValue().getValue()).empty())
    return emitOpError("vendor formats require imvk.format_explicit");
  return mlir::success();
}
mlir::LogicalResult FormatExplicitOp::verify() {
  if (!formatFromName(getValue()))
    return emitOpError("unknown Vulkan format enum name '")
           << getValue() << "'";
  return mlir::success();
}
mlir::OpFoldResult FormatExplicitOp::fold(FoldAdaptor) {
  auto value = formatFromName(getValue());
  return value ? FormatAttr::get(getContext(), *value) : mlir::Attribute{};
}
mlir::OpFoldResult HalfExtentOp::fold(FoldAdaptor adaptor) {
  auto input =
      mlir::dyn_cast_if_present<mlir::DenseIntElementsAttr>(adaptor.getInput());
  if (!input)
    return {};
  llvm::SmallVector<llvm::APInt, 3> values;
  for (auto component : input.getValues<llvm::APInt>())
    values.emplace_back(32,
                        (std::max)(uint64_t{1}, component.getZExtValue() / 2));
  return mlir::DenseIntElementsAttr::get(getType(), values);
}
mlir::OpFoldResult InferImageKindOp::fold(FoldAdaptor adaptor) {
  auto input = mlir::dyn_cast_if_present<mlir::DenseIntElementsAttr>(
      adaptor.getExtent());
  if (!input)
    return {};
  auto values = input.getValues<llvm::APInt>();
  auto kind = values[2].getZExtValue() > 1   ? 3
              : values[1].getZExtValue() > 1 ? 2
                                             : 1;
  return mlir::IntegerAttr::get(getType(), kind);
}

#define IMVK_QUERY(OP, FIELD)                                                  \
  mlir::OpFoldResult OP::fold(FoldAdaptor) {                                   \
    return imageMetadata(getImage()).FIELD;                                    \
  }
IMVK_QUERY(ImageExtentOp, extent)
IMVK_QUERY(ImageKindOp, kind)
IMVK_QUERY(ImageFormatOp, format)
IMVK_QUERY(ImageLayersOp, layers)
IMVK_QUERY(ImageMipsOp, mips)
#undef IMVK_QUERY

ImageMetadata MakeImageOp::getImageMetadata(unsigned) {
  return {getExtent(), getKind(), getFormat(), getLayers(), getMips()};
}
ImageMetadata ResizeImageOp::getImageMetadata(unsigned) {
  auto metadata = imageMetadata(getImage());
  metadata.extent = getExtent();
  metadata.kind = getKind();
  return metadata;
}
ImageMetadata ConvertFormatOp::getImageMetadata(unsigned) {
  auto metadata = imageMetadata(getImage());
  metadata.format = getFormat();
  return metadata;
}
ImageMetadata ConvertResizeImageOp::getImageMetadata(unsigned) {
  auto metadata = imageMetadata(getImage());
  metadata.extent = getExtent();
  metadata.kind = getKind();
  metadata.format = getFormat();
  return metadata;
}
ImageMetadata CopyImageOp::getImageMetadata(unsigned) {
  return imageMetadata(getDestination());
}
ImageMetadata BlitImageOp::getImageMetadata(unsigned) {
  return imageMetadata(getDestination());
}
#define IMVK_FORWARD(OP)                                                       \
  ImageMetadata OP::getImageMetadata(unsigned) {                               \
    return imageMetadata(getImage());                                          \
  }
IMVK_FORWARD(CloneImageOp)
IMVK_FORWARD(AssumeCompatibleFormatOp)
IMVK_FORWARD(AssumeCompatibleExtentsOp)
#undef IMVK_FORWARD
#define IMVK_VERSION(OP, INDEX)                                                \
  int64_t OP::getUpdatedOperand(unsigned) { return INDEX; }
IMVK_VERSION(MakeImageOp, -1)
IMVK_VERSION(ResizeImageOp, -1)
IMVK_VERSION(ConvertFormatOp, -1)
IMVK_VERSION(ConvertResizeImageOp, -1)
IMVK_VERSION(CloneImageOp, -1)
IMVK_VERSION(CopyImageOp, 1)
IMVK_VERSION(BlitImageOp, 1)
IMVK_VERSION(AssumeCompatibleFormatOp, 0)
IMVK_VERSION(AssumeCompatibleExtentsOp, 0)
#undef IMVK_VERSION

ImageMetadata BarrierOp::getImageMetadata(unsigned index) {
  return imageMetadata(getImages()[index]);
}
int64_t BarrierOp::getUpdatedOperand(unsigned index) { return index; }

mlir::LogicalResult MakeImageOp::verify() {
  return verifyImage(*this, getImageMetadata(0));
}
mlir::LogicalResult ResizeImageOp::verify() {
  return verifyImage(*this, getImageMetadata(0));
}
mlir::LogicalResult ConvertResizeImageOp::verify() {
  return verifyImage(*this, getImageMetadata(0));
}
mlir::LogicalResult CopyImageOp::verify() {
  auto source = imageMetadata(getSource()),
       destination = imageMetadata(getDestination());
  std::array sourceFields{source.extent, source.kind, source.format,
                          source.layers, source.mips};
  std::array destinationFields{destination.extent, destination.kind,
                               destination.format, destination.layers,
                               destination.mips};
  for (auto [a, b] : llvm::zip(sourceFields, destinationFields)) {
    auto left = constant(a), right = constant(b);
    if (left && right && left != right)
      return emitOpError("copy requires matching complete image metadata");
  }
  return mlir::success();
}
mlir::LogicalResult BarrierOp::verify() {
  auto count = getImages().size();
  if (getNumResults() != count || getOldLayouts().size() != count ||
      getNewLayouts().size() != count)
    return emitOpError("requires one result and layout pair per image");
  auto sources = getSourceScopesAttr(),
       destinations = getDestinationScopesAttr();
  if (static_cast<bool>(sources) != static_cast<bool>(destinations))
    return emitOpError("planned barriers require both access scopes");
  if (sources) {
    if (sources.size() != count || destinations.size() != count)
      return emitOpError("requires one access scope pair per image");
    for (unsigned i = 0; i < count; ++i)
      if (getSourceScope(i)->getLayout() != getOldLayout(i) ||
          getDestinationScope(i)->getLayout() != getNewLayout(i))
        return emitOpError(
            "barrier access scopes disagree with requested layouts");
  }
  llvm::DenseSet<mlir::Value> images;
  for (auto image : getImages())
    if (!images.insert(image).second)
      return emitOpError(
          "cannot transition the same image more than once in a batch");
  return mlir::success();
}
mlir::LogicalResult BlitImageOp::verify() {
  auto source = imageMetadata(getSource()),
       destination = imageMetadata(getDestination());
  for (auto [a, b] : {std::pair{source.layers, destination.layers},
                      std::pair{source.mips, destination.mips}}) {
    auto left = integer(a), right = integer(b);
    if (left && right && left != right)
      return emitOpError("blit requires matching layer and mip counts");
  }
  return verifyImage(*this, destination);
}
} // namespace imvk::ir
