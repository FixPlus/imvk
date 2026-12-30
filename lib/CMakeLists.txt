function(imvk_add_component NAME)
  add_library(imvk_${NAME} STATIC ${ARGN})
  add_library(imvk::${NAME} ALIAS imvk_${NAME})
  set_target_properties(imvk_${NAME} PROPERTIES EXPORT_NAME ${NAME})
  target_compile_features(imvk_${NAME} PUBLIC cxx_std_23)
  target_include_directories(imvk_${NAME} PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
  target_link_libraries(imvk_${NAME} PUBLIC vkw::vkwrt Boost::headers)
  imvk_apply_developer_checks(imvk_${NAME})
endfunction()

set(IMVK_COMPONENTS utils base graphics copy graph)
set(imvk_header_root "${PROJECT_SOURCE_DIR}/include/imvk")

# Keep headers on their owning targets so IDE configuration providers can supply
# their C++ standard, dependency includes and defines even when opened directly.
add_library(imvk_utils STATIC utils/ImageSupport.cpp
  "${imvk_header_root}/utils/ImageSupport.hpp")
add_library(imvk::utils ALIAS imvk_utils)
set_target_properties(imvk_utils PROPERTIES EXPORT_NAME utils)
target_compile_features(imvk_utils PUBLIC cxx_std_23)
target_include_directories(imvk_utils PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(imvk_utils PUBLIC Vulkan::Headers)
imvk_apply_developer_checks(imvk_utils)

imvk_add_component(base
  base/Context.cpp base/EngineBase.cpp base/DescriptorSet.cpp
  base/Frame.cpp base/Pipeline.cpp
  "${imvk_header_root}/base/Context.hpp"
  "${imvk_header_root}/base/DescriptorSet.hpp"
  "${imvk_header_root}/base/EngineBase.hpp"
  "${imvk_header_root}/base/Frame.hpp"
  "${imvk_header_root}/base/Object.hpp"
  "${imvk_header_root}/base/Pipeline.hpp"
  "${imvk_header_root}/base/Queue.hpp"
  "${imvk_header_root}/base/Utils.hpp"
  "${imvk_header_root}/base/detail/Completion.hpp"
  "${imvk_header_root}/base/detail/FrameProgress.hpp"
  "${imvk_header_root}/base/detail/Layouts.hpp")
imvk_add_component(graphics
  graphics/Engine.cpp graphics/Pipeline.cpp graphics/Swapchain.cpp
  "${imvk_header_root}/graphics/Engine.hpp"
  "${imvk_header_root}/graphics/Pipeline.hpp"
  "${imvk_header_root}/graphics/Swapchain.hpp")
imvk_add_component(copy copy/Engine.cpp "${imvk_header_root}/copy/Engine.hpp")
imvk_add_component(graph
  graph/Runtime.cpp graph/Workloads.cpp graph/WorkloadRegistry.cpp
  graph/Vulkan/Framebuffer.cpp graph/Vulkan/Runtime.cpp graph/Vulkan/Images.cpp
  graph/Vulkan/Transfers.cpp graph/Vulkan/Descriptors.cpp graph/Vulkan/Workloads.cpp graph/Vulkan/Readbacks.cpp
  "${imvk_header_root}/graph/Runtime.hpp"
  "${imvk_header_root}/graph/RuntimeObjects.hpp"
  "${imvk_header_root}/graph/Support/Statistics.hpp"
  "${imvk_header_root}/graph/WorkloadRegistry.hpp"
  "${imvk_header_root}/graph/Workloads.hpp"
  "${imvk_header_root}/graph/detail/ImageView.hpp")

# Vulkan materialization and workload public APIs use graphics resources. Each
# component carries its own closure so consumers can link individual targets.
target_link_libraries(imvk_graphics PUBLIC imvk_base)
target_link_libraries(imvk_copy PUBLIC imvk_base)
target_link_libraries(imvk_graph PUBLIC imvk_graphics imvk_utils)

add_library(imvk_graph_ir STATIC
  graph/IR/ImvkDialect.cpp graph/IR/ImvkTypes.cpp graph/IR/ImvkAttrs.cpp graph/IR/Formats.cpp
  graph/IR/ImvkInterfaces.cpp graph/IR/ImvkOps.cpp graph/IR/Contracts.cpp
  graph/IR/WorkloadOps.cpp graph/IR/Builders.cpp graph/IR/ImvkEffects.cpp graph/Support/Draft.cpp
  graph/Compilation.cpp graph/Support/Debug.cpp
  graph/Transforms/Metadata.cpp graph/Transforms/Conversions.cpp
  graph/Transforms/StorageAccess.cpp graph/Transforms/StoragePlanning.cpp graph/Transforms/ImageState.cpp
  graph/Transforms/Barriers.cpp graph/Transforms/Execution.cpp graph/Transforms/VerifyMaterializable.cpp
  "${imvk_header_root}/graph/Compilation.hpp"
  "${imvk_header_root}/graph/Support/Debug.hpp"
  "${imvk_header_root}/graph/IR/Builders.hpp"
  "${imvk_header_root}/graph/IR/Contracts.hpp"
  "${imvk_header_root}/graph/Support/Draft.hpp"
  "${imvk_header_root}/graph/IR/ImvkAttrs.hpp"
  "${imvk_header_root}/graph/IR/ImvkDialect.hpp"
  "${imvk_header_root}/graph/IR/ImvkInterfaces.hpp"
  "${imvk_header_root}/graph/IR/ImvkOps.hpp"
  "${imvk_header_root}/graph/IR/ImvkTypes.hpp"
  "${imvk_header_root}/graph/Transforms/Metadata.hpp"
  "${imvk_header_root}/graph/Transforms/Passes.hpp"
  "${imvk_header_root}/graph/Transforms/Execution.hpp"
  "${imvk_header_root}/graph/Transforms/Storage.hpp")
add_library(imvk::graph_ir ALIAS imvk_graph_ir)
set_target_properties(imvk_graph_ir PROPERTIES EXPORT_NAME graph_ir)
target_compile_features(imvk_graph_ir PUBLIC cxx_std_23)
target_include_directories(imvk_graph_ir PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
foreach(directory IN LISTS LLVM_INCLUDE_DIRS MLIR_INCLUDE_DIRS)
  target_include_directories(imvk_graph_ir SYSTEM PUBLIC "$<BUILD_INTERFACE:${directory}>")
endforeach()
target_include_directories(imvk_graph_ir SYSTEM PRIVATE ${Vulkan_INCLUDE_DIRS})
target_link_libraries(imvk_graph_ir PUBLIC
  MLIRIR MLIRParser MLIRPass MLIRTransforms MLIRArithDialect MLIRFuncDialect
  MLIRCallInterfaces MLIRSideEffectInterfaces)
add_dependencies(imvk_graph_ir ImvkIRIncGen)
if(MSVC)
  target_compile_options(imvk_graph_ir PRIVATE /EHsc /GR /FS)
endif()
imvk_apply_developer_checks(imvk_graph_ir)
target_link_libraries(imvk_graph PUBLIC imvk_graph_ir)
list(APPEND IMVK_COMPONENTS graph_ir)

add_library(imvk INTERFACE)
add_library(imvk::imvk ALIAS imvk)
target_compile_features(imvk INTERFACE cxx_std_23)

foreach(COMPONENT ${IMVK_COMPONENTS})
  target_link_libraries(imvk INTERFACE imvk_${COMPONENT})
endforeach()

foreach(COMPONENT ${IMVK_COMPONENTS})
  install(TARGETS imvk_${COMPONENT} EXPORT imvk_${COMPONENT}Targets
          ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(EXPORT imvk_${COMPONENT}Targets NAMESPACE imvk::
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/imvk")
endforeach()
install(TARGETS imvk EXPORT imvkTargets)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/imvk"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h" PATTERN "*.td" PATTERN "*.inc")
install(EXPORT imvkTargets NAMESPACE imvk::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/imvk")
