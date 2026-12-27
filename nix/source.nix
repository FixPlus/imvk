{ lib, enableExamples ? false }:
lib.fileset.toSource {
  root = ../.;
  fileset = lib.fileset.unions ([
    ../CMakeLists.txt ../LICENSE ../cmake ../include ../lib ../tests ../benchmarks
    ../tools/imvk-opt ../tools/generate_format_registry.py
  ] ++ lib.optionals enableExamples [
    ../utils/CMakeLists.txt ../tools/graph_editor ../utils/shaders
    (lib.fileset.difference
      (lib.fileset.fileFilter (file: file.hasExt "h" || file.hasExt "hpp" || file.hasExt "cpp" || file.hasExt "in") ../utils)
      ../utils/external)
    ../utils/external/CMakeLists.txt
    (lib.fileset.difference
      (lib.fileset.fileFilter (file: file.hasExt "h" || file.hasExt "cpp") ../utils/external/imgui)
      (lib.fileset.unions (map lib.fileset.maybeMissing [ ../utils/external/imgui/examples ../utils/external/imgui/misc ])))
    (lib.fileset.difference
      (lib.fileset.fileFilter (file: file.hasExt "h" || file.hasExt "inl" || file.hasExt "cpp") ../utils/external/imgui-node-editor)
      (lib.fileset.unions (map lib.fileset.maybeMissing [ ../utils/external/imgui-node-editor/examples ../utils/external/imgui-node-editor/external ])))
    ../utils/external/tinygltf/tiny_gltf_v3.c
    ../utils/external/tinygltf/tiny_gltf_v3.h
    ../utils/external/tinygltf/tinygltf_json_c.h
    ../utils/external/imgui/LICENSE.txt
    ../utils/external/imgui-node-editor/LICENSE
    ../utils/external/tinygltf/LICENSE
  ]);
}
