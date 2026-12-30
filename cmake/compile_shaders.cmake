# Fragments are shader libraries; stock glslang does not implement their linkage.
function(imvk_find_shader_compiler)
  set(IMVK_GLSLANG_VALIDATOR "" CACHE FILEPATH "Native linkage-enabled glslangValidator executable")
  if(NOT IMVK_GLSLANG_VALIDATOR)
    find_program(IMVK_DISCOVERED_GLSLANG NAMES glslangValidator
      HINTS "$ENV{VK_SDK_PATH}/Bin" "$ENV{VULKAN_SDK}/bin")
    if(IMVK_DISCOVERED_GLSLANG)
      set(IMVK_GLSLANG_VALIDATOR "${IMVK_DISCOVERED_GLSLANG}" CACHE FILEPATH
          "Native linkage-enabled glslangValidator executable" FORCE)
    endif()
  endif()
  if(NOT EXISTS "${IMVK_GLSLANG_VALIDATOR}")
    message(FATAL_ERROR "IMVK_BUILD_SHADERS requires the linkage-enabled glslang fork. Set IMVK_GLSLANG_VALIDATOR to its native executable, or explicitly disable IMVK_BUILD_SHADERS.")
  endif()
  # Exercise imports and an uncalled export, rather than trusting --help.
  # Executing the probe also rejects target executables during cross builds.
  set(probe_dir "${CMAKE_BINARY_DIR}/CMakeFiles/imvk-shader-probe")
  file(MAKE_DIRECTORY "${probe_dir}")
  file(WRITE "${probe_dir}/import.vert" "#version 450\nvec4 imvk_probe();\nvoid main() { gl_Position = imvk_probe(); }\n")
  file(WRITE "${probe_dir}/export.vert" "#version 450\nvec4 imvk_probe() { ivec2 i = ivec2(1, 2); vec3 v = vec3(i, 0); return vec4(v, 1.0); }\n")
  foreach(kind import export)
    file(REMOVE "${probe_dir}/${kind}.spv")
    execute_process(COMMAND "${IMVK_GLSLANG_VALIDATOR}" -V --keep-uncalled
      --allow-partial-linkage -o "${probe_dir}/${kind}.spv" "${probe_dir}/${kind}.vert"
      RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 30)
    if(NOT result EQUAL 0 OR NOT EXISTS "${probe_dir}/${kind}.spv" OR
       "${output}${error}" MATCHES "INTERNAL ERROR|ERROR:")
      message(FATAL_ERROR "Incompatible shader compiler ${IMVK_GLSLANG_VALIDATOR}: the ${kind} linkage probe failed (${result}).\n${output}\n${error}\nUse the pinned FixPlus/glslang fork.")
    endif()
    file(READ "${probe_dir}/${kind}.spv" magic LIMIT 4 HEX)
    if(NOT magic STREQUAL "03022307")
      message(FATAL_ERROR "Incompatible shader compiler: ${kind} probe did not produce SPIR-V")
    endif()
  endforeach()
  message(STATUS "imvk native linkage shader compiler: ${IMVK_GLSLANG_VALIDATOR}")
endfunction()

# Optional trailing directories supply shared shader interfaces. Multiple calls
# may contribute binaries to the same output directory and installed manifest.
function(compileShaders SHADER_DIR OUTPUT_DIR DEPENDENT_TARGET INSTALL_DIR)
  imvk_find_shader_compiler()
  cmake_path(ABSOLUTE_PATH OUTPUT_DIR BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  file(GLOB SHADERS CONFIGURE_DEPENDS RELATIVE "${SHADER_DIR}"
       "${SHADER_DIR}/*.vert" "${SHADER_DIR}/*.frag" "${SHADER_DIR}/*.comp")
  set(include_options)
  set(SHADER_DEPENDENCIES)
  foreach(include_dir IN ITEMS "${SHADER_DIR}" ${ARGN})
    list(APPEND include_options "-I${include_dir}")
    file(GLOB includes CONFIGURE_DEPENDS "${include_dir}/*.glsl")
    list(APPEND SHADER_DEPENDENCIES ${includes})
  endforeach()
  set(binaries)
  foreach(shader IN LISTS SHADERS)
    set(binary "${OUTPUT_DIR}/${shader}.spv")
    # Compute shaders are complete entry modules, unlike graphics fragments.
    # Exporting their helper functions emits Linkage, forbidden by Vulkan.
    set(linkage_options --keep-uncalled --allow-partial-linkage)
    if(shader MATCHES "\\.comp$")
      set(linkage_options)
    endif()
    add_custom_command(OUTPUT "${binary}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${OUTPUT_DIR}"
      COMMAND "${IMVK_GLSLANG_VALIDATOR}" -V ${linkage_options}
        ${include_options} -o "${binary}" "${SHADER_DIR}/${shader}"
      MAIN_DEPENDENCY "${SHADER_DIR}/${shader}"
      DEPENDS ${SHADER_DEPENDENCIES} "${IMVK_GLSLANG_VALIDATOR}"
      COMMENT "Compiling linkage shader ${shader}" VERBATIM)
    list(APPEND binaries "${binary}")
  endforeach()
  add_custom_target(${DEPENDENT_TARGET} ALL DEPENDS ${binaries})
  install(FILES ${binaries} DESTINATION "${INSTALL_DIR}")
  get_filename_component(data_dir "${OUTPUT_DIR}" DIRECTORY)
  string(MD5 manifest_id "${OUTPUT_DIR}")
  get_property(manifest_binaries GLOBAL PROPERTY "IMVK_SHADER_MANIFEST_${manifest_id}")
  if(NOT manifest_binaries)
    get_filename_component(install_data_dir "${INSTALL_DIR}" DIRECTORY)
    install(FILES "${data_dir}/shaders.manifest" DESTINATION "${install_data_dir}")
  endif()
  list(APPEND manifest_binaries ${binaries})
  list(REMOVE_DUPLICATES manifest_binaries)
  list(SORT manifest_binaries)
  set_property(GLOBAL PROPERTY "IMVK_SHADER_MANIFEST_${manifest_id}" "${manifest_binaries}")
  set(manifest "")
  foreach(binary IN LISTS manifest_binaries)
    get_filename_component(name "${binary}" NAME)
    string(APPEND manifest "${name}\n")
  endforeach()
  file(WRITE "${data_dir}/shaders.manifest" "${manifest}")
endfunction()
