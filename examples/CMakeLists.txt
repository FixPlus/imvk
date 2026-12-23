find_package(glfw3 3.3 REQUIRED)
find_package(glm CONFIG REQUIRED)

add_subdirectory(external)
add_subdirectory(common)

if(IMVK_BUILD_SHADERS)
  include(../cmake/compile_shaders.cmake)
  compileShaders("${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    "${CMAKE_BINARY_DIR}/share/imvk/shaders" imvk_shaders
    "${CMAKE_INSTALL_DATADIR}/imvk/shaders")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(IMVK_EXAMPLE_ASSET_DIR "${CMAKE_BINARY_DIR}/share/imvk")
set(IMVK_DEMO_ASSETS
  "${IMVK_EXAMPLE_ASSET_DIR}/Default/glTF/Default.gltf"
  "${IMVK_EXAMPLE_ASSET_DIR}/image2.png")
add_custom_command(OUTPUT ${IMVK_DEMO_ASSETS}
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_demo_assets.py"
          "${IMVK_EXAMPLE_ASSET_DIR}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/generate_demo_assets.py"
  COMMENT "Generating default demo assets" VERBATIM)
add_custom_target(imvk_demo_assets ALL DEPENDS ${IMVK_DEMO_ASSETS})
install(FILES "${IMVK_EXAMPLE_ASSET_DIR}/image2.png"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/imvk")
install(FILES "${IMVK_EXAMPLE_ASSET_DIR}/Default/glTF/Default.gltf"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/imvk/Default/glTF")

function(imvk_add_example NAME)
  file(GLOB_RECURSE ${NAME}_SOURCES ${NAME}/*.cpp ${NAME}/*.h ${NAME}/*.hpp)
  add_executable(${NAME} ${${NAME}_SOURCES} ${IMVK_ALL_INCLUDES})
  target_link_libraries(${NAME} PUBLIC imvk_examples_lib)
  add_dependencies(${NAME} imvk_demo_assets)
  if(IMVK_BUILD_SHADERS)
    add_dependencies(${NAME} imvk_shaders)
  endif()
  install(TARGETS ${NAME} RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endfunction(imvk_add_example)

imvk_add_example(hello_world)
if(BUILD_TESTING AND IMVK_BUILD_GPU_TESTS AND IMVK_BUILD_MLIR_COMPILER)
  add_test(NAME imvk.gpu.editor.smoke
    COMMAND hello_world --smoke-frames 18 --smoke-editor)
  set_tests_properties(imvk.gpu.editor.smoke PROPERTIES
    LABELS "gpu;validation;editor;display" TIMEOUT 90
    ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
    FAIL_REGULAR_EXPRESSION "\\[(ERROR|WARNING)\\]")
endif()
