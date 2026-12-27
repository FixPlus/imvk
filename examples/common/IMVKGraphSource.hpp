#pragma once

#include "imvk/graph/IR/Draft.hpp"
#include <filesystem>

namespace imvk::examples {
ir::editor::GraphDraft importGraphSource(const std::filesystem::path &path,
                                         mlir::MLIRContext &context,
                                         llvm::StringRef entry = "frame");
void exportGraphSource(const std::filesystem::path &path,
                       const ir::editor::GraphDraft &draft);
} // namespace imvk::examples
