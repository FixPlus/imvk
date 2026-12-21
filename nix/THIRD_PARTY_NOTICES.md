# Distribution inventory

imvk is licensed under the MIT license. The complete project license is
installed at share/licenses/imvk/LICENSE and included in the notice inventory.
Bundled dependencies retain the licenses listed below.

The SDK contains vkw (MIT), Boost headers (Boost Software License 1.0), and
Vulkan-Headers (Apache 2.0 / MIT, as identified by its upstream notices).
vkw incorporates SPIRV-Tools, SPIRV-Headers, SPIRV-Reflect and VMA; retain
their upstream licenses in the distribution notice inventory.

The example incorporates GLFW (zlib), Dear ImGui (MIT), imgui-node-editor
(MIT), GLM (MIT / Happy Bunny), tinygltf (MIT), and stb_image (MIT or public
domain). Copies of the pinned source license files accompany packaged examples.
Original default scene/texture provenance is in share/imvk/NOTICES.txt.

The build-time glslang linkage fork is not a runtime dependency. Its upstream
license files govern the compiler package.

The Windows SDK and Microsoft toolchain are build inputs and must never be
included in archives. Users install the Visual C++ x64 Redistributable and a
Vulkan-capable driver/loader separately. A license inventory is not a substitute
for the upstream license texts; CI/release review must confirm the complete
notice closure before publishing an archive.
