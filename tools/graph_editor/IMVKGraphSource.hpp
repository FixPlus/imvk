#pragma once

#include "imvk/graph/Support/Draft.hpp"
#include <filesystem>
#include <stdexcept>

namespace imvk::utils {
class GraphSourceError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
ir::editor::GraphDraft importGraphSource(const std::filesystem::path &path,
                                         mlir::MLIRContext &context,
                                         llvm::StringRef entry = "frame");
void exportGraphSource(const std::filesystem::path &path,
                       const ir::editor::GraphDraft &draft);
} // namespace imvk::utils
