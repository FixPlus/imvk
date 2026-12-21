#pragma once

#include <filesystem>
#include <string_view>

namespace imvk::examples {

// IMVK_ASSET_ROOT overrides the executable-relative share/imvk directory.
std::filesystem::path assetsDir();
std::filesystem::path scenePath(std::string_view scene);
// Checks the installed resource manifest and SPIR-V headers without a GPU.
void checkAssets();

} // namespace imvk::examples
