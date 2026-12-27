
add_library(imvk_examples_lib
  STATIC
  IMVKAssets.cpp
  IMVKBuffers.cpp
  IMVKWindow.cpp
  IMVKDevice.cpp
  IMVKModel.cpp
  IMVKShaderLoader.cpp
  IMVKPipeline.cpp
  IMVKTexture.cpp
  IMVKgui.cpp)
target_sources(imvk_examples_lib PRIVATE IMVKGraphEditor.cpp)

target_link_libraries(imvk_examples_lib PUBLIC imvk_tinygltf imvk_imgui imvk_imgui_ne glm::glm-header-only glfw imvk)
set(IMVK_ENUM_HELPER_HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VK_SDK_PATH}/Include")
if(TARGET Vulkan::Headers)
  get_target_property(IMVK_VULKAN_HEADER_DIRS Vulkan::Headers INTERFACE_INCLUDE_DIRECTORIES)
  list(APPEND IMVK_ENUM_HELPER_HINTS ${IMVK_VULKAN_HEADER_DIRS})
endif()
find_path(IMVK_VULKAN_ENUM_HELPER_INCLUDE_DIR vulkan/vk_enum_string_helper.h
  HINTS ${IMVK_ENUM_HELPER_HINTS}
  DOC "Vulkan-Utility-Libraries headers used by the graph editor" REQUIRED)
add_library(imvk_graph_editor_ui STATIC IMVKGraphEditorUI.cpp IMVKGraphDebugUI.cpp
  IMVKGraphFileDialog.cpp IMVKGraphSource.cpp)
target_link_libraries(imvk_graph_editor_ui PUBLIC imvk_graph_ir imvk_imgui_ne
  PRIVATE Vulkan::Headers)
target_include_directories(imvk_graph_editor_ui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(imvk_graph_editor_ui PRIVATE "${IMVK_VULKAN_ENUM_HELPER_INCLUDE_DIR}")
target_link_libraries(imvk_examples_lib PRIVATE imvk_graph_editor_ui)
imvk_apply_developer_checks(imvk_graph_editor_ui)
if(BUILD_TESTING)
  # Exercise the pinned UI's assertions and duplicate-ID tools in Release too.
  foreach(target imvk_graph_editor_ui imvk_imgui imvk_imgui_ne)
    if(MSVC)
      target_compile_options(${target} PRIVATE /UNDEBUG)
    else()
      target_compile_options(${target} PRIVATE -UNDEBUG)
    endif()
  endforeach()
endif()
set(IMVK_DEVELOPMENT_ASSET_ROOT "" CACHE PATH
    "Explicit asset root for source-tree development; empty uses executable-relative installed data")
file(RELATIVE_PATH IMVK_ASSET_RELATIVE_PATH
     "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_DATADIR}/imvk")
configure_file(IMVKExamplePaths.hpp.in IMVKExamplePaths.hpp @ONLY)
target_include_directories(imvk_examples_lib PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(imvk_examples_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
