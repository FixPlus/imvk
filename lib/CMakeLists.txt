function(imvk_add_component NAME)
  file(GLOB_RECURSE COMPONENT_SOURCES CONFIGURE_DEPENDS
       "${NAME}/*.cpp" "${NAME}/*.h" "${NAME}/*.hpp")
  add_library(imvk_${NAME} STATIC ${COMPONENT_SOURCES})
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

foreach(COMPONENT ${IMVK_COMPONENTS})
  imvk_add_component(${COMPONENT})
endforeach()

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

install(TARGETS imvk imvk_base imvk_graphics imvk_copy imvk_graph
        EXPORT imvkTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/imvk"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT imvkTargets NAMESPACE imvk::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/imvk")
