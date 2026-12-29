# Internal application support; these targets are not exported with the SDK.
find_package(glfw3 3.3 REQUIRED)
find_package(glm CONFIG REQUIRED)
add_subdirectory(external)

add_library(imvk_app_utils STATIC
  IMVKAssets.cpp
  IMVKBuffers.cpp
  IMVKWindow.cpp
  IMVKDevice.cpp
  IMVKModel.cpp
  IMVKShaderLoader.cpp
  IMVKPipeline.cpp
  IMVKTexture.cpp
  IMVKgui.cpp
  IMVKAssets.hpp
  IMVKBuffers.hpp
  IMVKDevice.hpp
  IMVKgui.hpp
  IMVKModel.hpp
  IMVKPipeline.hpp
  IMVKScene.hpp
  IMVKShaderLoader.hpp
  IMVKTexture.hpp
  IMVKWindow.hpp)
target_link_libraries(imvk_app_utils PUBLIC imvk_tinygltf imvk_imgui glm::glm-header-only glfw imvk)
target_include_directories(imvk_app_utils PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

set(IMVK_DEVELOPMENT_ASSET_ROOT "" CACHE PATH
    "Explicit asset root for source-tree development; empty uses executable-relative installed data")
file(RELATIVE_PATH IMVK_ASSET_RELATIVE_PATH
     "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_DATADIR}/imvk")
configure_file(IMVKExamplePaths.hpp.in IMVKExamplePaths.hpp @ONLY)

if(IMVK_BUILD_SHADERS)
  include("${PROJECT_SOURCE_DIR}/cmake/compile_shaders.cmake")
  compileShaders("${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    "${CMAKE_BINARY_DIR}/share/imvk/shaders" imvk_utils_shaders
    "${CMAKE_INSTALL_DATADIR}/imvk/shaders")
  add_dependencies(imvk_app_utils imvk_utils_shaders)
endif()
