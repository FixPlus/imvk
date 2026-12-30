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

if(IMVK_BUILD_TOOLS)
  add_executable(imvk_workshop_tests examples/Workshop.cpp ../tools/graph_editor/Workshop.cpp)
  target_link_libraries(imvk_workshop_tests PRIVATE imvk_app_utils imvk_graph_editor_ui GTest::gtest_main)
  imvk_apply_developer_checks(imvk_workshop_tests)
  gtest_add_tests(TARGET imvk_workshop_tests SOURCES examples/Workshop.cpp TEST_PREFIX "imvk.example." TEST_LIST workshop_cases)
  set_tests_properties(${workshop_cases} PROPERTIES LABELS "cpu;editor;graph" TIMEOUT 60)
  add_executable(imvk_graph_editor_ui_tests examples/GraphEditorUI.cpp examples/GraphLayout.cpp)
  target_link_libraries(imvk_graph_editor_ui_tests PRIVATE imvk_graph_editor_ui GTest::gtest_main Vulkan::Headers)
  if(MSVC)
    target_compile_options(imvk_graph_editor_ui_tests PRIVATE /UNDEBUG)
  else()
    target_compile_options(imvk_graph_editor_ui_tests PRIVATE -UNDEBUG)
  endif()
  imvk_apply_developer_checks(imvk_graph_editor_ui_tests)
  gtest_add_tests(TARGET imvk_graph_editor_ui_tests SOURCES examples/GraphEditorUI.cpp examples/GraphLayout.cpp
    TEST_PREFIX "imvk.ui." TEST_LIST ui_cases)
  set_tests_properties(${ui_cases} PROPERTIES LABELS "cpu;editor;ui" TIMEOUT 60)
endif()

function(add_imvk_graph_test name source)
  set(target imvk_graph_${name}_tests)
  add_executable(${target} graph/${source})
  target_link_libraries(${target} PRIVATE imvk GTest::gtest_main)
  imvk_apply_developer_checks(${target})
  gtest_add_tests(TARGET ${target} SOURCES graph/${source}
                  TEST_PREFIX "imvk.graph." TEST_LIST cases)
  set_tests_properties(${cases} PROPERTIES LABELS "cpu;graph" TIMEOUT 30)
endfunction()

add_imvk_graph_test(blit_support BlitSupport.cpp)
add_imvk_graph_test(image_chains ImageChains.cpp)
add_imvk_graph_test(image_views ImageViews.cpp)
add_subdirectory(mlir)

function(add_imvk_base_test name source)
  set(target imvk_base_${name}_tests)
  add_executable(${target} base/${source})
  target_link_libraries(${target} PRIVATE imvk GTest::gtest_main)
  imvk_apply_developer_checks(${target})
  gtest_add_tests(TARGET ${target} SOURCES base/${source}
                  TEST_PREFIX "imvk.base." TEST_LIST cases)
  set_tests_properties(${cases} PROPERTIES LABELS "cpu;base" TIMEOUT 30)
endfunction()
add_imvk_base_test(completion Completion.cpp)
add_imvk_base_test(frame_progress FrameProgress.cpp)
add_imvk_base_test(object_traversal ObjectTraversal.cpp)
add_imvk_base_test(per_thread_storage PerThreadStorage.cpp)
add_imvk_base_test(utilities Utilities.cpp)
add_imvk_base_test(layouts Layouts.cpp)
add_imvk_base_test(component_status ComponentStatus.cpp)

option(IMVK_BUILD_GPU_TESTS "Build validation-enabled Vulkan integration tests" OFF)
if(IMVK_BUILD_GPU_TESTS)
  add_executable(imvk_gpu_tests gpu/Runtime.cpp)
  set(gpu_sources gpu/Runtime.cpp)
  target_sources(imvk_gpu_tests PRIVATE gpu/ModuleRuntime.cpp gpu/ModuleLifetimes.cpp gpu/ModuleRendering.cpp gpu/AutomaticExecution.cpp)
  list(APPEND gpu_sources gpu/ModuleRuntime.cpp gpu/ModuleLifetimes.cpp gpu/ModuleRendering.cpp gpu/AutomaticExecution.cpp)
  if(MSVC)
    target_compile_options(imvk_gpu_tests PRIVATE /bigobj)
  endif()
  target_link_libraries(imvk_gpu_tests PRIVATE imvk GTest::gtest_main)
  imvk_apply_developer_checks(imvk_gpu_tests)
  gtest_add_tests(TARGET imvk_gpu_tests SOURCES ${gpu_sources}
                  TEST_PREFIX "imvk.gpu." TEST_LIST cases)
  set_tests_properties(${cases} PROPERTIES LABELS "gpu;validation" TIMEOUT 60
    ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT")
  # Keep allocation replacement local to this executable. The ordinary Vulkan
  # integration suite must continue using the platform's allocation functions.
  add_executable(imvk_gpu_recording_allocations_tests gpu/RecordingAllocations.cpp)
  target_link_libraries(imvk_gpu_recording_allocations_tests PRIVATE imvk GTest::gtest_main)
  imvk_apply_developer_checks(imvk_gpu_recording_allocations_tests)
  gtest_add_tests(TARGET imvk_gpu_recording_allocations_tests SOURCES gpu/RecordingAllocations.cpp
    TEST_PREFIX "imvk.gpu." TEST_LIST allocation_cases)
  set_tests_properties(${allocation_cases} PROPERTIES LABELS "gpu;validation" TIMEOUT 60
    ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT")
  if(IMVK_BUILD_TOOLS)
    add_executable(imvk_bloom_tests examples/Bloom.cpp ../tools/graph_editor/Workshop.cpp)
    target_link_libraries(imvk_bloom_tests PRIVATE imvk_app_utils imvk_graph_editor_ui GTest::gtest_main)
    if(IMVK_BUILD_SHADERS)
      add_dependencies(imvk_bloom_tests imvk_shaders)
    endif()
    imvk_apply_developer_checks(imvk_bloom_tests)
    gtest_add_tests(TARGET imvk_bloom_tests SOURCES examples/Bloom.cpp
      TEST_PREFIX "imvk.gpu." TEST_LIST bloom_cases)
    set_tests_properties(${bloom_cases} PROPERTIES LABELS "gpu;validation;display;editor" TIMEOUT 60
      ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
      FAIL_REGULAR_EXPRESSION "\\[(ERROR|WARNING)\\]")
    add_executable(imvk_presentation_tests examples/Presentation.cpp)
    target_link_libraries(imvk_presentation_tests PRIVATE imvk_app_utils GTest::gtest_main)
    imvk_apply_developer_checks(imvk_presentation_tests)
    gtest_add_tests(TARGET imvk_presentation_tests SOURCES examples/Presentation.cpp
      TEST_PREFIX "imvk.presentation." TEST_LIST presentation_cases)
    set_tests_properties(${presentation_cases} PROPERTIES LABELS "gpu;validation;presentation" TIMEOUT 60
      ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT")
  endif()
endif()

set_tests_properties(
  imvk.base.PerThreadStorage.ForwardsNonDefaultAndMoveOnlyArguments
  imvk.base.PerThreadStorage.ConcurrentEntriesRemainDistinctAndThreadExitIsReclaimed
  PROPERTIES LABELS "cpu;base;concurrency")

if(IMVK_CHECK_PUBLIC_HEADERS)
  file(GLOB_RECURSE public_headers CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/include/imvk/*.hpp")
  set(header_sources)
  foreach(header IN LISTS public_headers)
    file(RELATIVE_PATH relative "${PROJECT_SOURCE_DIR}/include" "${header}")
    string(MAKE_C_IDENTIFIER "${relative}" identifier)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/header_checks/${identifier}.cpp")
    file(GENERATE OUTPUT "${source}" CONTENT "#include <${relative}>\n")
    list(APPEND header_sources "${source}")
  endforeach()
  add_library(imvk_header_checks OBJECT ${header_sources} headers/Templates.cpp)
  target_link_libraries(imvk_header_checks PRIVATE imvk)
  imvk_apply_developer_checks(imvk_header_checks)
endif()
