#include <vkw/SPIRVModule.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

static vkw::SPIRVModule readModule(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input || input.tellg() <= 0 || input.tellg() % 4 != 0)
    throw std::runtime_error("Invalid SPIR-V file: " + path.string());
  std::vector<unsigned> words(static_cast<size_t>(input.tellg()) / 4);
  input.seekg(0);
  input.read(reinterpret_cast<char *>(words.data()), words.size() * 4);
  if (!input || words.front() != 0x07230203)
    throw std::runtime_error("Invalid SPIR-V contents: " + path.string());
  return vkw::SPIRVModule(words);
}

int main(int argc, char **argv) {
  try {
    if (argc != 4)
      throw std::runtime_error("Expected mode, shader directory, output file");
    std::string_view mode = argv[1];
    std::filesystem::path shaders = argv[2];
    std::vector<vkw::SPIRVModule> modules;
    bool vertex = mode == "vertex" || mode == "missing";
    modules.push_back(readModule(shaders / (vertex ? "general.vert.spv" : "general.frag.spv")));
    modules.push_back(readModule(shaders / (vertex ? "box.gm.vert.spv" : "textured.mt.frag.spv")));
    if (mode != "missing")
      modules.push_back(readModule(shaders / (vertex ? "identity.pr.vert.spv" : "identity.lt.frag.spv")));
    vkw::SPIRVLinkContext linker;
    std::optional<vkw::SPIRVModule> linked;
    try {
      linked.emplace(linker.link(modules));
    } catch (const vkw::SPIRVLinkError &) {
      if (mode == "missing")
        return 0;
      throw;
    }
    if (mode == "missing")
      throw std::runtime_error("Missing linkage fragment unexpectedly accepted");
    vkw::SPIRVModuleInfo info(*linked);
    if (info.entryPoints().size() != 1)
      throw std::runtime_error("Linked shader must have one entry point");
    auto entry = *info.entryPoints().begin();
    if (entry.name() != "main" || entry.stage() !=
        (vertex ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT))
      throw std::runtime_error("Incorrect reflected entry point");
    // Both combinations carry descriptors from the geometry/material fragment.
    if (info.sets().size() == 0)
      throw std::runtime_error("Linked shader lost descriptor reflection");
    std::ofstream output(argv[3], std::ios::binary);
    auto words = linked->code();
    output.write(reinterpret_cast<const char *>(words.data()), words.size_bytes());
    if (!output)
      throw std::runtime_error("Failed to write linked shader");
    std::cout << "Linked and reflected " << mode << " main with descriptors\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
