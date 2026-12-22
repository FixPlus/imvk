#include "imvk/graph/IR/ImvkInterfaces.hpp"
#include "imvk/graph/IR/ImvkInterfaces.cpp.inc"

imvk::ir::ImageMetadata imvk::ir::imageMetadata(mlir::Value image) {
  auto result = mlir::dyn_cast<mlir::OpResult>(image);
  if (!result)
    return {};
  if (auto interface =
          mlir::dyn_cast<ImageMetadataOpInterface>(result.getOwner()))
    return interface.getImageMetadata(result.getResultNumber());
  return {};
}
