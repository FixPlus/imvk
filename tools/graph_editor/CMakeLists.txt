set(IMVK_ENUM_HELPER_HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VK_SDK_PATH}/Include")
if(TARGET Vulkan::Headers)
  get_target_property(IMVK_VULKAN_HEADER_DIRS Vulkan::Headers INTERFACE_INCLUDE_DIRECTORIES)
  list(APPEND IMVK_ENUM_HELPER_HINTS ${IMVK_VULKAN_HEADER_DIRS})
endif()
find_path(IMVK_VULKAN_ENUM_HELPER_INCLUDE_DIR vulkan/vk_enum_string_helper.h
  HINTS ${IMVK_ENUM_HELPER_HINTS}
  DOC "Vulkan-Utility-Libraries headers used by the graph editor" REQUIRED)

add_library(imvk_graph_editor_ui STATIC GraphLayout.cpp GraphLayout.hpp IMVKGraphEditorUI.cpp IMVKGraphDebugUI.cpp
  IMVKGraphFileDialog.cpp IMVKGraphSource.cpp
  IMVKGraphEditorUI.hpp IMVKGraphDebugUI.hpp IMVKGraphFileDialog.hpp IMVKGraphSource.hpp)
target_link_libraries(imvk_graph_editor_ui PUBLIC imvk_graph_ir imvk_imgui_ne
  PRIVATE Vulkan::Headers)
target_include_directories(imvk_graph_editor_ui PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${IMVK_VULKAN_ENUM_HELPER_INCLUDE_DIR}")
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

add_executable(graph_editor main.cpp Workshop.cpp Workshop.hpp Shadow.hpp IMVKGraphEditor.cpp IMVKGraphEditor.hpp)
target_link_libraries(graph_editor PRIVATE imvk_app_utils imvk_graph_editor_ui)
if(WIN32)
  # Direct launches must use the runtime matching the linked headers/import
  # library. An older vkwrt.dll on PATH can leave Linkage in final shaders.
  add_custom_command(TARGET graph_editor POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "$<TARGET_RUNTIME_DLLS:graph_editor>" "$<TARGET_FILE_DIR:graph_editor>"
    COMMAND_EXPAND_LISTS VERBATIM)
endif()
install(TARGETS graph_editor RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")

if(IMVK_BUILD_SHADERS)
  include("${PROJECT_SOURCE_DIR}/cmake/compile_shaders.cmake")
  compileShaders("${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    "${CMAKE_BINARY_DIR}/share/imvk/shaders" imvk_graph_editor_shaders
    "${CMAKE_INSTALL_DATADIR}/imvk/shaders"
    "${PROJECT_SOURCE_DIR}/utils/shaders")
  add_custom_target(imvk_shaders DEPENDS imvk_utils_shaders imvk_graph_editor_shaders)
  add_dependencies(graph_editor imvk_shaders)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(IMVK_TOOL_ASSET_DIR "${CMAKE_BINARY_DIR}/share/imvk")
set(IMVK_DEMO_ASSETS
  "${IMVK_TOOL_ASSET_DIR}/Default/glTF/Default.gltf"
  "${IMVK_TOOL_ASSET_DIR}/image2.png")
add_custom_command(OUTPUT ${IMVK_DEMO_ASSETS}
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_demo_assets.py"
          "${IMVK_TOOL_ASSET_DIR}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/generate_demo_assets.py"
  COMMENT "Generating default demo assets" VERBATIM)
add_custom_target(imvk_demo_assets ALL DEPENDS ${IMVK_DEMO_ASSETS})
add_dependencies(graph_editor imvk_demo_assets)
install(FILES "${IMVK_TOOL_ASSET_DIR}/image2.png"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/imvk")
install(FILES "${IMVK_TOOL_ASSET_DIR}/Default/glTF/Default.gltf"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/imvk/Default/glTF")

if(BUILD_TESTING AND IMVK_BUILD_GPU_TESTS)
  add_test(NAME imvk.gpu.editor.smoke
    COMMAND graph_editor --smoke-frames 30 --smoke-editor)
  set_tests_properties(imvk.gpu.editor.smoke PROPERTIES
    LABELS "gpu;validation;editor;display" TIMEOUT 90
    ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
    FAIL_REGULAR_EXPRESSION "\\[(ERROR|WARNING)\\]")
endif()
