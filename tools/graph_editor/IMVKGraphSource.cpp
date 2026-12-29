#include "IMVKGraphSource.hpp"

#include "imvk/graph/IR/detail/MLIRHeadersBegin.inc"
#include "imvk/graph/IR/detail/MLIRHeadersEnd.inc"
#include <mlir/Parser/Parser.h>

#include <fstream>
#include <stdexcept>

namespace imvk::utils {
ir::editor::GraphDraft importGraphSource(const std::filesystem::path &path,
                                         mlir::MLIRContext &context,
                                         llvm::StringRef entry) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw GraphSourceError("Cannot open the selected MLIR file.");
  std::string contents{std::istreambuf_iterator<char>(input), {}};
  if (input.bad())
    throw GraphSourceError("Cannot read the selected MLIR file.");
  auto module = mlir::parseSourceString<mlir::ModuleOp>(contents, &context);
  if (!module)
    throw GraphSourceError("Cannot parse the selected MLIR file.");
  try {
    return ir::editor::GraphDraft(*module, entry);
  } catch (const std::invalid_argument &error) {
    // GraphDraft's own validation failures are recoverable file errors.
    throw GraphSourceError(error.what());
  }
}
void exportGraphSource(const std::filesystem::path &path,
                       const ir::editor::GraphDraft &draft) {
  // Validate before opening/truncating the destination, and include edits that
  // have not yet been applied to the running graph.
  auto module = draft.commit();
  if (mlir::failed(module))
    throw GraphSourceError(
        "Fix invalid or incomplete graph edits before exporting.");
  std::string contents;
  llvm::raw_string_ostream stream(contents);
  (*module)->print(stream);
  contents += '\n';
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output)
    throw GraphSourceError("Cannot open the selected file for writing.");
  output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  output.close();
  if (!output)
    throw GraphSourceError("Cannot save the MLIR file.");
}
} // namespace imvk::utils
