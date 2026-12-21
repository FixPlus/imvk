#include "IMVKAssets.hpp"
#include "IMVKExamplePaths.hpp"

#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace imvk::examples {
namespace {

std::filesystem::path executablePath() {
#ifdef _WIN32
  std::vector<wchar_t> path(512);
  for (;;) {
    auto length = GetModuleFileNameW(nullptr, path.data(),
                                     static_cast<DWORD>(path.size()));
    if (length == 0)
      throw std::runtime_error("GetModuleFileNameW failed resolving assets");
    if (length < path.size())
      return std::filesystem::path{std::wstring{path.data(), length}};
    if (path.size() >= 32768)
      throw std::runtime_error("Executable path exceeds Windows path limit");
    path.resize(path.size() * 2);
  }
#elif defined(__linux__)
  return std::filesystem::read_symlink("/proc/self/exe");
#else
  throw std::runtime_error("Set IMVK_ASSET_ROOT on this platform");
#endif
}

void requireFile(const std::filesystem::path &path) {
  if (!std::filesystem::is_regular_file(path))
    throw std::runtime_error("Missing packaged resource: " + path.string());
}

} // namespace

std::filesystem::path assetsDir() {
  if (const auto *overridePath = std::getenv("IMVK_ASSET_ROOT")) {
    if (*overridePath)
      return std::filesystem::absolute(overridePath).lexically_normal();
  }
  if (std::string_view{IMVK_DEVELOPMENT_ASSET_ROOT}.size())
    return std::filesystem::path{IMVK_DEVELOPMENT_ASSET_ROOT};
  return (executablePath().parent_path() / IMVK_ASSET_RELATIVE_PATH)
      .lexically_normal();
}

std::filesystem::path scenePath(std::string_view scene) {
  std::filesystem::path requested{scene};
  if (requested.extension() == ".gltf" || requested.extension() == ".glb") {
    const auto resolved = std::filesystem::absolute(requested);
    requireFile(resolved);
    return resolved;
  }
  const auto base = assetsDir() / requested / "glTF" / requested;
  for (const auto *extension : {".gltf", ".glb"}) {
    auto candidate = base;
    candidate += extension;
    if (std::filesystem::is_regular_file(candidate))
      return candidate;
  }
  throw std::runtime_error("Cannot find scene '" + std::string{scene} +
                           "' under asset root " + assetsDir().string());
}

void checkAssets() {
  const auto root = assetsDir();
  const auto texture = root / "image2.png";
  requireFile(texture);
  std::ifstream png{texture, std::ios::binary};
  std::array<unsigned char, 8> pngMagic{};
  png.read(reinterpret_cast<char *>(pngMagic.data()), pngMagic.size());
  if (!png ||
      pngMagic != std::array<unsigned char, 8>{137, 80, 78, 71, 13, 10, 26, 10})
    throw std::runtime_error("Invalid PNG resource: " + texture.string());
  const auto manifest = root / "shaders.manifest";
  requireFile(manifest);
  std::ifstream input{manifest};
  std::set<std::string> shaders;
  std::string name;
  while (std::getline(input, name)) {
    if (!name.empty() && name.back() == '\r')
      name.pop_back();
    if (name.empty())
      continue;
    if (std::filesystem::path{name}.filename() != name ||
        std::filesystem::path{name}.extension() != ".spv" ||
        !shaders.insert(name).second)
      throw std::runtime_error("Invalid shader manifest: " + manifest.string());
    const auto shader = root / "shaders" / name;
    requireFile(shader);
    std::ifstream binary{shader, std::ios::binary};
    std::array<unsigned char, 4> magic{};
    binary.read(reinterpret_cast<char *>(magic.data()), magic.size());
    if (!binary || magic != std::array<unsigned char, 4>{3, 2, 35, 7} ||
        std::filesystem::file_size(shader) < 20 ||
        std::filesystem::file_size(shader) % 4)
      throw std::runtime_error("Invalid SPIR-V resource: " + shader.string());
  }
  if (input.bad() || shaders.empty())
    throw std::runtime_error("Empty or unreadable shader manifest: " +
                             manifest.string());
  std::cout << "Asset root: " << root << "\nChecked " << shaders.size()
            << " packaged shader modules\n";
}

} // namespace imvk::examples
