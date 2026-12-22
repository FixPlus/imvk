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
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT imvkTargets NAMESPACE imvk::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/imvk")
