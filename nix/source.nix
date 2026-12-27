{ lib, enableExamples ? false }:
lib.fileset.toSource {
  root = ../.;
  fileset = lib.fileset.unions ([
    ../CMakeLists.txt ../LICENSE ../cmake ../include ../lib ../tests ../benchmarks ../tools
  ] ++ lib.optionals enableExamples [
    ../examples/CMakeLists.txt ../examples/common ../examples/graph_editor
    ../examples/shaders ../examples/generate_demo_assets.py
    ../examples/external/CMakeLists.txt
    (lib.fileset.difference
      (lib.fileset.fileFilter (file: file.hasExt "h" || file.hasExt "cpp") ../examples/external/imgui)
      (lib.fileset.unions (map lib.fileset.maybeMissing [ ../examples/external/imgui/examples ../examples/external/imgui/misc ])))
    (lib.fileset.difference
      (lib.fileset.fileFilter (file: file.hasExt "h" || file.hasExt "inl" || file.hasExt "cpp") ../examples/external/imgui-node-editor)
      (lib.fileset.unions (map lib.fileset.maybeMissing [ ../examples/external/imgui-node-editor/examples ../examples/external/imgui-node-editor/external ])))
    ../examples/external/tinygltf/tiny_gltf_v3.c
    ../examples/external/tinygltf/tiny_gltf_v3.h
    ../examples/external/tinygltf/tinygltf_json_c.h
    ../examples/external/imgui/LICENSE.txt
    ../examples/external/imgui-node-editor/LICENSE
    ../examples/external/tinygltf/LICENSE
  ]);
}
