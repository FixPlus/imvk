#pragma once
#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"

#include "imvk/graph/IR/ImvkInterfaces.hpp"
#include <array>
#include <llvm/ADT/DenseMap.h>
#include <optional>

namespace imvk::ir {
struct MetadataField {
  enum class State { unknown, symbolic, constant };
  mlir::Value expression;
  mlir::Attribute constant;
  State state() const {
    return constant     ? State::constant
           : expression ? State::symbolic
                        : State::unknown;
  }
  std::optional<uint64_t> unsignedConstant() const;
  std::optional<uint32_t> formatConstant() const;
};
struct AnalyzedImageMetadata {
  MetadataField extent, kind, format, layers, mips;
};

// Resolves the accepted pure metadata expressions without executing runtime
// sources. Unknown metadata says nothing about whether pixels are initialized.
mlir::Attribute constantValue(mlir::Value value);
std::optional<uint64_t> constantUnsigned(mlir::Value value);
std::optional<std::array<uint32_t, 3>> constantExtent(mlir::Value value);
std::optional<uint32_t> constantFormat(mlir::Value value);

// Cached by the MLIR analysis manager. Structural rewrites invalidate it;
// passes that rewrite within one invocation must invalidate before re-querying.
class ImageMetadataAnalysis {
public:
  explicit ImageMetadataAnalysis(mlir::Operation *operation);
  const AnalyzedImageMetadata &get(mlir::Value image) const;

private:
  llvm::DenseMap<mlir::Value, AnalyzedImageMetadata> m_images;
};
} // namespace imvk::ir

#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
