add_executable(imvk_mlir_ir_tests IR.cpp)
target_link_libraries(imvk_mlir_ir_tests PRIVATE imvk_graph_ir GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_ir_tests)
gtest_add_tests(TARGET imvk_mlir_ir_tests SOURCES IR.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)
add_executable(imvk_mlir_format_tests Formats.cpp)
target_link_libraries(imvk_mlir_format_tests PRIVATE imvk_graph_ir GTest::gtest_main)
target_include_directories(imvk_mlir_format_tests SYSTEM PRIVATE ${Vulkan_INCLUDE_DIRS})
imvk_apply_developer_checks(imvk_mlir_format_tests)
gtest_add_tests(TARGET imvk_mlir_format_tests SOURCES Formats.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST format_cases)
set_tests_properties(${format_cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)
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

add_executable(imvk_mlir_transforms_tests Transforms.cpp)
target_link_libraries(imvk_mlir_transforms_tests PRIVATE imvk_graph_ir GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_transforms_tests)
gtest_add_tests(TARGET imvk_mlir_transforms_tests SOURCES Transforms.cpp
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

add_executable(imvk_mlir_editor_draft_tests EditorDraft.cpp Debug.cpp)
target_link_libraries(imvk_mlir_editor_draft_tests PRIVATE imvk_graph_ir GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_editor_draft_tests)
gtest_add_tests(TARGET imvk_mlir_editor_draft_tests SOURCES EditorDraft.cpp Debug.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir;editor" TIMEOUT 30)

add_executable(imvk_mlir_conversion_plans_tests ConversionPlans.cpp)
target_link_libraries(imvk_mlir_conversion_plans_tests PRIVATE imvk_graph_ir GTest::gtest_main)
imvk_apply_developer_checks(imvk_mlir_conversion_plans_tests)
gtest_add_tests(TARGET imvk_mlir_conversion_plans_tests SOURCES ConversionPlans.cpp
  TEST_PREFIX "imvk.mlir." TEST_LIST cases)
set_tests_properties(${cases} PROPERTIES LABELS "cpu;mlir" TIMEOUT 30)
