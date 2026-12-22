cmake_minimum_required(VERSION 3.25)
project(imvk_mlir_probe LANGUAGES C CXX)
include(GNUInstallDirs)
include(CTest)
include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/MLIRDependency.cmake")

include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories("${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
add_definitions(${LLVM_DEFINITIONS})
set(LLVM_TARGET_DEFINITIONS Probe.td)
mlir_tablegen(ProbeDialect.h.inc -gen-dialect-decls -dialect=imvk_probe)
mlir_tablegen(ProbeDialect.cpp.inc -gen-dialect-defs -dialect=imvk_probe)
mlir_tablegen(ProbeOps.h.inc -gen-op-decls)
mlir_tablegen(ProbeOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(ImvkMLIRProbeIncGen)

add_library(imvk_mlir_probe STATIC Probe.cpp)
add_dependencies(imvk_mlir_probe ImvkMLIRProbeIncGen)
target_compile_features(imvk_mlir_probe PUBLIC cxx_std_23)
target_link_libraries(imvk_mlir_probe PUBLIC MLIRIR MLIRParser MLIRSideEffectInterfaces)
target_include_directories(imvk_mlir_probe PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/imvk-mlir-probe>")
if(MSVC)
  target_compile_options(imvk_mlir_probe PUBLIC /EHsc /GR)
endif()
add_executable(imvk-mlir-probe main.cpp)
target_link_libraries(imvk-mlir-probe PRIVATE imvk_mlir_probe)
add_executable(imvk-mlir-probe-opt opt.cpp)
target_link_libraries(imvk-mlir-probe-opt PRIVATE imvk_mlir_probe
  MLIROptLib MLIRArithDialect MLIRFuncDialect MLIRTransforms)
if(BUILD_TESTING)
  add_test(NAME imvk.mlir.dependency COMMAND imvk-mlir-probe)
  add_test(NAME imvk.mlir.opt COMMAND imvk-mlir-probe-opt
    "${CMAKE_CURRENT_SOURCE_DIR}/probe.mlir" --canonicalize
    -o "${CMAKE_CURRENT_BINARY_DIR}/probe-output.mlir")
  set_tests_properties(imvk.mlir.dependency imvk.mlir.opt PROPERTIES TIMEOUT 30)
endif()

install(TARGETS imvk_mlir_probe imvk-mlir-probe imvk-mlir-probe-opt EXPORT ImvkMLIRProbeTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(FILES Probe.hpp "${CMAKE_CURRENT_BINARY_DIR}/ProbeDialect.h.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/ProbeOps.h.inc"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/imvk-mlir-probe")
install(EXPORT ImvkMLIRProbeTargets NAMESPACE imvk::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ImvkMLIRProbe")
install(FILES ImvkMLIRProbeConfig.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/ImvkMLIRProbe")
