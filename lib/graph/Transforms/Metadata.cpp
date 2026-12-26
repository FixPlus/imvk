#include "imvk/graph/Transforms/Metadata.hpp"
#include "imvk/graph/IR/ImvkOps.hpp"
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Matchers.h>

namespace imvk::ir {
mlir::Attribute constantValue(mlir::Value value) {
  if (!value)
    return {};
  mlir::Attribute result;
  if (mlir::matchPattern(value, mlir::m_Constant(&result)))
    return result;
  auto *operation = value.getDefiningOp();
  if (!operation)
    return {};
  if (auto half = mlir::dyn_cast<HalfExtentOp>(operation)) {
    auto components = constantExtent(half.getInput());
    if (!components)
      return {};
    llvm::SmallVector<llvm::APInt, 3> values;
    for (auto component : *components)
      values.emplace_back(32, (std::max)(1u, component / 2));
    return mlir::DenseIntElementsAttr::get(half.getType(), values);
  }
  if (auto infer = mlir::dyn_cast<InferImageKindOp>(operation)) {
    auto components = constantExtent(infer.getExtent());
    if (!components)
      return {};
    return mlir::IntegerAttr::get(infer.getType(), (*components)[2] > 1   ? 3
                                                   : (*components)[1] > 1 ? 2
                                                                          : 1);
  }
  mlir::Value field;
  if (auto query = mlir::dyn_cast<ImageExtentOp>(operation))
    field = imageMetadata(query.getImage()).extent;
  else if (auto query = mlir::dyn_cast<ImageKindOp>(operation))
    field = imageMetadata(query.getImage()).kind;
  else if (auto query = mlir::dyn_cast<ImageFormatOp>(operation))
    field = imageMetadata(query.getImage()).format;
  else if (auto query = mlir::dyn_cast<ImageLayersOp>(operation))
    field = imageMetadata(query.getImage()).layers;
  else if (auto query = mlir::dyn_cast<ImageMipsOp>(operation))
    field = imageMetadata(query.getImage()).mips;
  return field ? constantValue(field) : mlir::Attribute{};
}
std::optional<uint64_t> constantUnsigned(mlir::Value value) {
  return MetadataField{value, constantValue(value)}.unsignedConstant();
}
std::optional<uint64_t> MetadataField::unsignedConstant() const {
  auto attr = mlir::dyn_cast_if_present<mlir::IntegerAttr>(constant);
  if (!attr || attr.getValue().getBitWidth() > 64)
    return {};
  return attr.getValue().getZExtValue();
}
std::optional<std::array<uint32_t, 3>> constantExtent(mlir::Value value) {
  auto attr = mlir::dyn_cast_if_present<mlir::DenseIntElementsAttr>(
      constantValue(value));
  if (!attr || attr.getNumElements() != 3 ||
      !attr.getElementType().isInteger(32))
    return {};
  std::array<uint32_t, 3> result;
  for (auto [i, component] : llvm::enumerate(attr.getValues<llvm::APInt>()))
    result[i] = static_cast<uint32_t>(component.getZExtValue());
  return result;
}
std::optional<uint32_t> constantFormat(mlir::Value value) {
  return MetadataField{value, constantValue(value)}.formatConstant();
}
std::optional<uint32_t> MetadataField::formatConstant() const {
  if (auto attr = mlir::dyn_cast_if_present<FormatAttr>(constant))
    return attr.getValue();
  return {};
}
ImageMetadataAnalysis::ImageMetadataAnalysis(mlir::Operation *operation) {
  auto analyze = [](mlir::Value expression) {
    return MetadataField{expression, constantValue(expression)};
  };
  operation->walk([&](mlir::Operation *op) {
    for (auto result : op->getResults())
      if (mlir::isa<ImageType>(result.getType())) {
        auto metadata = imageMetadata(result);
        m_images.try_emplace(
            result, AnalyzedImageMetadata{
                        analyze(metadata.extent), analyze(metadata.kind),
                        analyze(metadata.format), analyze(metadata.layers),
                        analyze(metadata.mips)});
      }
  });
}
const AnalyzedImageMetadata &
ImageMetadataAnalysis::get(mlir::Value image) const {
  static const AnalyzedImageMetadata unknown;
  auto found = m_images.find(image);
  return found == m_images.end() ? unknown : found->second;
}
} // namespace imvk::ir
