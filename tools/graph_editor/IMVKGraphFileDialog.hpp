#pragma once

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace imvk::examples {
// A portable MLIR browser; no desktop service or external dialog process
// needed.
class GraphFileDialog {
public:
  enum class Mode { importIR, exportIR };
  void open(Mode mode, const std::filesystem::path &currentFile = {});
  std::optional<std::filesystem::path> draw();
  Mode mode() const { return action; }

private:
  Mode action = Mode::importIR;
  bool visible = false, overwrite = false;
  std::filesystem::path directory;
  std::array<char, 4096> location{}, filename{};
  std::string error;
  struct Entry {
    std::filesystem::path path;
    bool directory;
  };
  std::vector<Entry> entries;
  void navigate(const std::filesystem::path &path);
  std::optional<std::filesystem::path> accept();
};
} // namespace imvk::examples
