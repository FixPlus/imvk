cmake_minimum_required(VERSION 3.25)

project(imvk VERSION 0.1.0 LANGUAGES C CXX)

if(MSVC)
  # clang-cl otherwise stamps every COFF object with the wall-clock time.
  # Apply to targets in this directory tree without replacing /EHsc defaults.
  add_compile_options(/Brepro)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/imvk")

include(cmake/DeveloperChecks.cmake)

option(BUILD_TESTING "Build imvk tests" ${PROJECT_IS_TOP_LEVEL})
include(CTest)
option(IMVK_BUILD_EXAMPLES "Build and install example applications" ${PROJECT_IS_TOP_LEVEL})
option(IMVK_BUILD_SHADERS "Compile and install the linkage-enabled example shaders"
       ${IMVK_BUILD_EXAMPLES})
if(IMVK_BUILD_SHADERS AND NOT IMVK_BUILD_EXAMPLES)
  message(FATAL_ERROR "IMVK_BUILD_SHADERS requires IMVK_BUILD_EXAMPLES")
endif()

find_package(vkw 0.0.4 REQUIRED)
if(POLICY CMP0167)
  cmake_policy(SET CMP0167 OLD)
endif()
find_package(Boost 1.91 REQUIRED)

option(IMVK_BUILD_MLIR_COMPILER "Build the MLIR compiler and tools during graph migration" OFF)
if(IMVK_BUILD_MLIR_COMPILER)
  include(cmake/MLIRDependency.cmake)
  add_subdirectory(include/imvk/graph/IR)
endif()
add_subdirectory(lib)
if(IMVK_BUILD_MLIR_COMPILER)
  add_subdirectory(tools/imvk-opt)
endif()
if(IMVK_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

option(IMVK_BUILD_BENCHMARKS "Build manual graph and Vulkan streaming measurements" OFF)
if(IMVK_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

configure_package_config_file(
  cmake/imvkConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/imvkConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/imvk")
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/imvkConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/imvkConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/imvkConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/imvk")
