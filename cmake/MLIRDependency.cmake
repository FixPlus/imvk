# The migration supports one LLVM/MLIR release and matching native generators.
# This file is also used by the standalone dependency/relocation probe.
# Source: llvmorg-21.1.8 / 2078da43e25a4623cab2d0d60decddf709aaea28.
set(IMVK_LLVM_VERSION "21.1.8")
find_package(LLVM ${IMVK_LLVM_VERSION} EXACT CONFIG REQUIRED)
find_package(MLIR CONFIG REQUIRED)
if(NOT LLVM_PACKAGE_VERSION VERSION_EQUAL IMVK_LLVM_VERSION)
  message(FATAL_ERROR "imvk requires LLVM/MLIR ${IMVK_LLVM_VERSION}, found ${LLVM_PACKAGE_VERSION}")
endif()
if(NOT LLVM_ENABLE_RTTI OR LLVM_ENABLE_EH)
  message(FATAL_ERROR "imvk requires LLVM/MLIR built with LLVM_ENABLE_RTTI=ON and LLVM_ENABLE_EH=OFF")
endif()
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Debug")
  get_target_property(mlir_configurations MLIRIR IMPORTED_CONFIGURATIONS)
  if(mlir_configurations AND NOT "DEBUG" IN_LIST mlir_configurations)
    message(FATAL_ERROR "MSVC Debug requires Debug MLIR libraries with /MDd; Release /MD libraries cannot be substituted")
  endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}" "${MLIR_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

# Installed distributions may split generators from their library prefix.
# Native shells expose those tools on PATH; explicit paths remain authoritative.
if(NOT CMAKE_CROSSCOMPILING)
  find_program(MLIR_TABLEGEN_EXE NAMES mlir-tblgen HINTS "${LLVM_TOOLS_BINARY_DIR}")
  find_program(LLVM_TABLEGEN_EXE NAMES llvm-tblgen HINTS "${LLVM_TOOLS_BINARY_DIR}")
endif()

# Cross builds must pass host tools explicitly. Never execute a target binary.
if(CMAKE_CROSSCOMPILING AND (NOT MLIR_TABLEGEN_EXE OR NOT LLVM_TABLEGEN_EXE))
  message(FATAL_ERROR "Cross MLIR builds require native MLIR_TABLEGEN_EXE and LLVM_TABLEGEN_EXE")
endif()
foreach(tool MLIR_TABLEGEN_EXE LLVM_TABLEGEN_EXE)
  if(NOT EXISTS "${${tool}}")
    message(FATAL_ERROR "${tool} must name an installed native executable")
  endif()
  execute_process(COMMAND "${${tool}}" --version
                  RESULT_VARIABLE tool_status OUTPUT_VARIABLE tool_version
                  ERROR_VARIABLE tool_error)
  string(REPLACE "." "\\." expected_version "${IMVK_LLVM_VERSION}")
  if(NOT tool_status EQUAL 0 OR NOT tool_version MATCHES "LLVM version ${expected_version}([^0-9.]|$)")
    message(FATAL_ERROR "${tool} must be runnable LLVM ${IMVK_LLVM_VERSION}: ${tool_version}${tool_error}")
  endif()
endforeach()
