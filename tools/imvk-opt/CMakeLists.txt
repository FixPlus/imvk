add_executable(imvk-opt main.cpp)
target_link_libraries(imvk-opt PRIVATE imvk_graph_ir MLIROptLib)
imvk_apply_developer_checks(imvk-opt)
install(TARGETS imvk-opt RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
