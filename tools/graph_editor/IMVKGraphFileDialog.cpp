#include "IMVKGraphFileDialog.hpp"
#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace imvk::utils {
namespace {
std::string label(const std::filesystem::path &path) {
  auto utf8 = path.u8string();
  return {utf8.begin(), utf8.end()};
}
} // namespace
void GraphFileDialog::navigate(const std::filesystem::path &path) {
  try {
    auto next = std::filesystem::absolute(path).lexically_normal();
    std::vector<Entry> listed;
    for (const auto &entry : std::filesystem::directory_iterator(next)) {
      bool folder = entry.is_directory();
      if (folder || entry.path().extension() == ".mlir")
        listed.push_back({entry.path(), folder});
    }
    std::sort(listed.begin(), listed.end(), [](const Entry &a, const Entry &b) {
      return a.directory != b.directory ? a.directory > b.directory
                                        : a.path.filename() < b.path.filename();
    });
    directory = next;
    entries = std::move(listed);
    std::snprintf(location.data(), location.size(), "%s",
                  label(directory).c_str());
    overwrite = false;
    error.clear();
  } catch (const std::filesystem::filesystem_error &exception) {
    error = exception.what();
  }
}
void GraphFileDialog::open(Mode mode,
                           const std::filesystem::path &currentFile) {
  action = mode;
  visible = true;
  overwrite = false;
  filename.fill(0);
  auto name =
      currentFile.empty() ? "graph.mlir" : label(currentFile.filename());
  if (mode == Mode::exportIR)
    std::snprintf(filename.data(), filename.size(), "%s", name.c_str());
  std::error_code ec;
  auto start = currentFile.empty() ? std::filesystem::current_path(ec)
                                   : currentFile.parent_path();
  navigate(start);
}
std::optional<std::filesystem::path> GraphFileDialog::accept() {
  auto reject =
      [&](const char *message) -> std::optional<std::filesystem::path> {
    error = message;
    return std::nullopt;
  };
  try {
    if (!filename[0])
      return reject("Choose a file name.");
    auto path = (directory / std::filesystem::u8path(filename.data()))
                    .lexically_normal();
    if (std::filesystem::is_directory(path)) {
      navigate(path);
      filename.fill(0);
      return std::nullopt;
    }
    if (action == Mode::exportIR && !path.has_extension())
      path += ".mlir";
    if (path.extension() != ".mlir")
      return reject("Choose an .mlir file.");
    if (action == Mode::importIR && !std::filesystem::is_regular_file(path))
      return reject("The selected file does not exist.");
    if (action == Mode::exportIR && std::filesystem::exists(path) &&
        !overwrite) {
      overwrite = true;
      error = "This file exists. Click Overwrite to replace it.";
      return std::nullopt;
    }
    visible = false;
    ImGui::CloseCurrentPopup();
    return path;
  } catch (const std::filesystem::filesystem_error &exception) {
    error = exception.what();
    return std::nullopt;
  }
}
std::optional<std::filesystem::path> GraphFileDialog::draw() {
  if (!visible)
    return std::nullopt;
  const char *title = action == Mode::importIR ? "Import IR" : "Export IR";
  if (!ImGui::IsPopupOpen(title))
    ImGui::OpenPopup(title);
  auto *viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowSize(ImVec2((std::min)(680.0F, viewport->Size.x),
                                  (std::min)(480.0F, viewport->Size.y)),
                           ImGuiCond_Appearing);
  std::optional<std::filesystem::path> selected;
  if (ImGui::BeginPopupModal(title, &visible)) {
    if (ImGui::Button("Up"))
      navigate(directory.parent_path());
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputText("##Directory", location.data(), location.size(),
                         ImGuiInputTextFlags_EnterReturnsTrue))
      navigate(std::filesystem::u8path(location.data()));
    std::optional<std::filesystem::path> next;
    if (ImGui::BeginChild("Files",
                          ImVec2(0, -ImGui::GetFrameHeightWithSpacing() * 4),
                          ImGuiChildFlags_Borders)) {
      for (const auto &entry : entries) {
        auto name = label(entry.path.filename());
        auto item = entry.directory ? "[Folder] " + name : name;
        ImGui::PushID(name.c_str());
        if (ImGui::Selectable(item.c_str(), name == filename.data(),
                              ImGuiSelectableFlags_AllowDoubleClick)) {
          if (entry.directory)
            next = entry.path;
          else {
            std::snprintf(filename.data(), filename.size(), "%s", name.c_str());
            overwrite = false;
            error.clear();
            if (ImGui::IsMouseDoubleClicked(0))
              selected = accept();
          }
        }
        ImGui::PopID();
      }
    }
    ImGui::EndChild();
    if (next)
      navigate(*next);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputText("##File name", filename.data(), filename.size()))
      overwrite = false;
    ImGui::TextWrapped("%s",
                       error.empty() ? "MLIR files (*.mlir)" : error.c_str());
    if (ImGui::Button(overwrite                  ? "Overwrite"
                      : action == Mode::importIR ? "Import"
                                                 : "Save"))
      selected = accept();
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
      visible = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
  return selected;
}
} // namespace imvk::utils
