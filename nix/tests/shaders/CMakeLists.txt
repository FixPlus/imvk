cmake_minimum_required(VERSION 3.25)
project(imvk_shader_linkage_check LANGUAGES CXX)
include(CTest)
find_package(vkw 0.0.5 CONFIG REQUIRED)
include("${IMVK_SHADER_HELPER}")
compileShaders("${IMVK_SHADER_SOURCE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}/share/imvk/shaders" imvk_shaders share/imvk/shaders)
add_executable(shader_link link.cpp)
target_compile_features(shader_link PRIVATE cxx_std_23)
target_link_libraries(shader_link PRIVATE vkw::vkwrt)
add_dependencies(shader_link imvk_shaders)
add_test(NAME shader.vertex COMMAND shader_link vertex
  "${CMAKE_CURRENT_BINARY_DIR}/share/imvk/shaders" "${CMAKE_CURRENT_BINARY_DIR}/linked.vert.spv")
add_test(NAME shader.fragment COMMAND shader_link fragment
  "${CMAKE_CURRENT_BINARY_DIR}/share/imvk/shaders" "${CMAKE_CURRENT_BINARY_DIR}/linked.frag.spv")
add_test(NAME shader.missing-fragment COMMAND shader_link missing
  "${CMAKE_CURRENT_BINARY_DIR}/share/imvk/shaders" unused.spv)
