# Supply an installed GTest package, or an offline source tree (also for cross builds).
set(IMVK_GOOGLETEST_SOURCE_DIR "" CACHE PATH "Optional GoogleTest source tree")
if(IMVK_GOOGLETEST_SOURCE_DIR)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  add_subdirectory("${IMVK_GOOGLETEST_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/googletest" EXCLUDE_FROM_ALL)
else()
  find_package(GTest CONFIG REQUIRED)
endif()
include(GoogleTest)

function(add_imvk_graph_test name source)
  set(target imvk_graph_${name}_tests)
  add_executable(${target} graph/${source})
  target_link_libraries(${target} PRIVATE imvk GTest::gtest_main)
  gtest_add_tests(TARGET ${target} SOURCES graph/${source}
                  TEST_PREFIX "imvk.graph." TEST_LIST cases)
  set_tests_properties(${cases} PROPERTIES LABELS "cpu;graph" TIMEOUT 30)
endfunction()

add_imvk_graph_test(format_conversion_insertion FormatConversionInsertion.cpp)
add_imvk_graph_test(image_type_conversion_insertion
                    ImageTypeConversionInsertion.cpp)
add_imvk_graph_test(presentation Presentation.cpp)
add_imvk_graph_test(image_nodes ImageNodes.cpp)
add_imvk_graph_test(combine_image_conversions CombineImageConversions.cpp)
add_imvk_graph_test(compute_pass ComputePass.cpp)
add_imvk_graph_test(half_extents HalfExtents.cpp)

function(add_imvk_base_test name source)
  set(target imvk_base_${name}_tests)
  add_executable(${target} base/${source})
  target_link_libraries(${target} PRIVATE imvk GTest::gtest_main)
  gtest_add_tests(TARGET ${target} SOURCES base/${source}
                  TEST_PREFIX "imvk.base." TEST_LIST cases)
  set_tests_properties(${cases} PROPERTIES LABELS "cpu;base" TIMEOUT 30)
endfunction()
add_imvk_base_test(completion Completion.cpp)
add_imvk_base_test(frame_progress FrameProgress.cpp)

option(IMVK_BUILD_GPU_TESTS "Build validation-enabled Vulkan integration tests" OFF)
if(IMVK_BUILD_GPU_TESTS)
  add_executable(imvk_gpu_tests gpu/DescriptorPool.cpp)
  target_link_libraries(imvk_gpu_tests PRIVATE imvk GTest::gtest_main)
  gtest_add_tests(TARGET imvk_gpu_tests SOURCES gpu/DescriptorPool.cpp
                  TEST_PREFIX "imvk.gpu." TEST_LIST cases)
  set_tests_properties(${cases} PROPERTIES LABELS "gpu;validation" TIMEOUT 60)
endif()
