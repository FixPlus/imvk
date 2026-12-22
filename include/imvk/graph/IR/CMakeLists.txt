include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories("${PROJECT_SOURCE_DIR}/include")
set(LLVM_TARGET_DEFINITIONS ImvkDialect.td)
mlir_tablegen(ImvkDialect.h.inc -gen-dialect-decls -dialect=imvk)
mlir_tablegen(ImvkDialect.cpp.inc -gen-dialect-defs -dialect=imvk)
set(LLVM_TARGET_DEFINITIONS ImvkTypes.td)
mlir_tablegen(ImvkTypes.h.inc -gen-typedef-decls -typedefs-dialect=imvk)
mlir_tablegen(ImvkTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=imvk)
set(LLVM_TARGET_DEFINITIONS ImvkAttrs.td)
mlir_tablegen(ImvkEnums.h.inc -gen-enum-decls)
mlir_tablegen(ImvkEnums.cpp.inc -gen-enum-defs)
mlir_tablegen(ImvkAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=imvk)
mlir_tablegen(ImvkAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=imvk)
set(LLVM_TARGET_DEFINITIONS ImvkInterfaces.td)
mlir_tablegen(ImvkInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(ImvkInterfaces.cpp.inc -gen-op-interface-defs)
set(LLVM_TARGET_DEFINITIONS ImvkOps.td)
mlir_tablegen(ImvkOps.h.inc -gen-op-decls)
mlir_tablegen(ImvkOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(ImvkIRIncGen)

install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/ImvkDialect.h.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/ImvkTypes.h.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/ImvkEnums.h.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/ImvkAttrs.h.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/ImvkInterfaces.h.inc"
  "${CMAKE_CURRENT_BINARY_DIR}/ImvkOps.h.inc"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/imvk/graph/IR")
