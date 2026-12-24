cmake_minimum_required(VERSION 3.25)
project(imvk_installed_consumer LANGUAGES C CXX)
include(CTest)
find_package(imvk 0.1 CONFIG REQUIRED)

# Deliberately do not set CMAKE_CXX_STANDARD or add include/library paths:
# installed targets must provide the language requirement and full closure.
foreach(component IN ITEMS imvk base graphics copy graph)
  if(NOT TARGET imvk::${component})
    message(FATAL_ERROR "Missing installed target imvk::${component}")
  endif()
  add_executable(consumer_${component} main.cpp)
  target_link_libraries(consumer_${component} PRIVATE imvk::${component})
  string(TOUPPER "${component}" component_upper)
  target_compile_definitions(consumer_${component} PRIVATE
    "IMVK_CONSUMER_${component_upper}=1")
  add_test(NAME consumer.${component} COMMAND consumer_${component})
endforeach()

add_executable(consumer_usage usage.cpp)
target_link_libraries(consumer_usage PRIVATE imvk::imvk)
add_test(NAME consumer.usage COMMAND consumer_usage)
set_tests_properties(consumer.usage PROPERTIES TIMEOUT 30)
