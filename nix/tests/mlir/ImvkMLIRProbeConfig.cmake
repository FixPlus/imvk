include(CMakeFindDependencyMacro)
find_dependency(LLVM 21.1.8 EXACT CONFIG)
find_dependency(MLIR CONFIG)
include("${CMAKE_CURRENT_LIST_DIR}/ImvkMLIRProbeTargets.cmake")
