add_executable(imvk_mlir_ir_tests IR.cpp)
target_link_libraries(imvk_mlir_ir_tests PRIVATE imvk_graph_ir GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_ir_tests)
gtest_add_tests(TARGET imvk_mlir_ir_tests SOURCES IR.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)
foreach(name IN ITEMS frontend workloads)
  if(name STREQUAL "frontend")
    set(source Frontend.cpp)
    set(component imvk_graph_ir)
  else()
    set(source Workloads.cpp)
    set(component imvk_graph)
  endif()
  add_executable(imvk_mlir_${name}_tests ${source})
  target_link_libraries(imvk_mlir_${name}_tests PRIVATE ${component} GTest::gtest_main)
  imvk_apply_developer_checks(imvk_mlir_${name}_tests)
  gtest_add_tests(TARGET imvk_mlir_${name}_tests SOURCES ${source}
    TEST_PREFIX "imvk.mlir." TEST_LIST cases)
  set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)
endforeach()

add_executable(imvk_mlir_legacy_import_tests LegacyImport.cpp)
target_link_libraries(imvk_mlir_legacy_import_tests PRIVATE imvk_graph GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_legacy_import_tests)
gtest_add_tests(TARGET imvk_mlir_legacy_import_tests SOURCES LegacyImport.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)

add_executable(imvk_mlir_transforms_tests Transforms.cpp)
target_link_libraries(imvk_mlir_transforms_tests PRIVATE imvk_graph_ir GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_transforms_tests)
gtest_add_tests(TARGET imvk_mlir_transforms_tests SOURCES Transforms.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)

add_executable(imvk_mlir_conversion_parity_tests ConversionParity.cpp)
target_link_libraries(imvk_mlir_conversion_parity_tests PRIVATE imvk_graph GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_conversion_parity_tests)
gtest_add_tests(TARGET imvk_mlir_conversion_parity_tests SOURCES ConversionParity.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)

add_executable(imvk_mlir_storage_tests Storage.cpp)
target_link_libraries(imvk_mlir_storage_tests PRIVATE imvk_graph_ir GTest::gtest_main)
target_include_directories(imvk_mlir_storage_tests SYSTEM PRIVATE ${Vulkan_INCLUDE_DIRS})
imvk_apply_developer_checks(imvk_mlir_storage_tests)
gtest_add_tests(TARGET imvk_mlir_storage_tests SOURCES Storage.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)

add_executable(imvk_mlir_compilation_tests Compilation.cpp)
target_link_libraries(imvk_mlir_compilation_tests PRIVATE imvk_graph_ir GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_compilation_tests)
gtest_add_tests(TARGET imvk_mlir_compilation_tests SOURCES Compilation.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)

add_executable(imvk_mlir_editor_draft_tests EditorDraft.cpp)
target_link_libraries(imvk_mlir_editor_draft_tests PRIVATE imvk_graph_ir GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_editor_draft_tests)
gtest_add_tests(TARGET imvk_mlir_editor_draft_tests SOURCES EditorDraft.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir;editor" TIMEOUT 30)

add_executable(imvk_mlir_conversion_plans_tests ConversionPlans.cpp)
target_link_libraries(imvk_mlir_conversion_plans_tests PRIVATE imvk_graph_ir GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_conversion_plans_tests)
gtest_add_tests(TARGET imvk_mlir_conversion_plans_tests SOURCES ConversionPlans.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)

set(text_tests_default ON)
if(CMAKE_CROSSCOMPILING)
  set(text_tests_default OFF)
endif()
option(IMVK_BUILD_MLIR_TEXT_TESTS "Run textual tests with executable host imvk-opt and FileCheck" ${text_tests_default})
if(IMVK_BUILD_MLIR_TEXT_TESTS)
  find_program(IMVK_FILECHECK_EXECUTABLE NAMES FileCheck HINTS "${LLVM_TOOLS_BINARY_DIR}" REQUIRED)
  set(IMVK_LIT_SOURCE_DIR "" CACHE PATH "Optional offline llvm/utils/lit source directory")
  if(IMVK_LIT_SOURCE_DIR)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    if(NOT EXISTS "${IMVK_LIT_SOURCE_DIR}/lit.py")
      message(FATAL_ERROR "IMVK_LIT_SOURCE_DIR must contain lit.py")
    endif()
    set(lit_command "${Python3_EXECUTABLE}" "${IMVK_LIT_SOURCE_DIR}/lit.py")
  else()
    find_program(IMVK_LIT_EXECUTABLE NAMES llvm-lit lit REQUIRED)
    set(lit_command "${IMVK_LIT_EXECUTABLE}")
  endif()
  configure_file(lit.site.cfg.py.in lit.site.cfg.py.in @ONLY)
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/lit.site.cfg.py"
    INPUT "${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py.in")
  add_test(NAME imvk.mlir.text COMMAND ${lit_command} -v
    "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
  set_tests_properties(imvk.mlir.text PROPERTIES LABELS "cpu;mlir;text" TIMEOUT 120)
endif()
