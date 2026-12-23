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

set(IMVK_COMPONENTS base graphics copy graph)

imvk_add_component(base
  base/Context.cpp base/EngineBase.cpp base/DescriptorSet.cpp
  base/Frame.cpp base/Pipeline.cpp)
imvk_add_component(graphics
  graphics/Engine.cpp graphics/Pipeline.cpp graphics/Swapchain.cpp)
imvk_add_component(copy copy/Engine.cpp)
imvk_add_component(graph
  graph/Attributes.cpp graph/Context.cpp graph/ImageSupport.cpp
  graph/Materialization.cpp graph/Nodes.cpp graph/Passes.cpp
  graph/Types.cpp graph/Verify.cpp)

# Materialization and graph node public APIs use graphics resources. Each
# component carries its own closure so consumers can link individual targets.
target_link_libraries(imvk_graphics PUBLIC imvk_base)
target_link_libraries(imvk_copy PUBLIC imvk_base)
target_link_libraries(imvk_graph PUBLIC imvk_graphics)

if(IMVK_BUILD_MLIR_COMPILER)
  add_library(imvk_graph_ir STATIC
    graph/IR/ImvkDialect.cpp graph/IR/ImvkTypes.cpp graph/IR/ImvkAttrs.cpp
    graph/IR/ImvkInterfaces.cpp graph/IR/ImvkOps.cpp graph/IR/Contracts.cpp
    graph/IR/WorkloadOps.cpp graph/IR/Builders.cpp graph/IR/ImvkEffects.cpp graph/IR/Draft.cpp
    graph/Compilation.cpp
    graph/Transforms/Metadata.cpp graph/Transforms/Conversions.cpp
    graph/Transforms/StorageAccess.cpp graph/Transforms/StoragePlanning.cpp
    graph/Transforms/Barriers.cpp graph/Transforms/VerifyMaterializable.cpp)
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
  target_compile_definitions(imvk_graph PUBLIC IMVK_HAS_MLIR_COMPILER=1)
  target_sources(imvk_graph PRIVATE graph/Workloads.cpp graph/LegacyImport.cpp
    graph/Vulkan/Runtime.cpp graph/Vulkan/Images.cpp graph/Vulkan/Transfers.cpp
    graph/Vulkan/Descriptors.cpp graph/Vulkan/Workloads.cpp)
  list(APPEND IMVK_COMPONENTS graph_ir)
endif()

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
if(IMVK_BUILD_MLIR_COMPILER)
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/imvk"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
          FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h" PATTERN "*.td" PATTERN "*.inc")
else()
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/imvk"
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
          FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h" PATTERN "*.td" PATTERN "*.inc"
          PATTERN "IR" EXCLUDE PATTERN "Workloads.hpp" EXCLUDE
          PATTERN "Transforms" EXCLUDE
          PATTERN "Compilation.hpp" EXCLUDE
          PATTERN "LegacyImport.hpp" EXCLUDE)
endif()
install(EXPORT imvkTargets NAMESPACE imvk::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/imvk")
