{ lib, runCommand, python3, writeText, boost191, vulkan-headers,
  vulkan-memory-allocator, vulkan-utility-libraries, spirv-tools, spirv-headers,
  glfw, glm, vkwSource, vkwVersion ? "0.0.5", enableExamples ? false }:
let
  source = name: package: patterns: {
    inherit name patterns;
    inherit (package) version;
    source = toString package.src;
    revision = package.src.rev or null;
  };
  entries = [
    { name = "imvk"; version = "0.1.0";
      source = "${../LICENSE}"; filename = "LICENSE"; }
    { name = "vkw"; version = vkwVersion; source = toString vkwSource;
      revision = "abd326e2bf37783e767713b513c90dc729f3742f"; patterns = [ "LICENSE" ]; }
    { name = "SPIRV-Reflect"; version = "vkw-pinned-submodule";
      source = "${vkwSource}/external/SPIRV-Reflect"; patterns = [ "LICENSE*" ]; }
    (source "Boost" boost191 [ "LICENSE_1_0.txt" ])
    (source "Vulkan-Headers" vulkan-headers [ "LICENSE*" ])
    (source "Vulkan-Memory-Allocator" vulkan-memory-allocator [ "LICENSE*" ])
    (source "SPIRV-Tools" spirv-tools [ "LICENSE*" "NOTICE*" ])
    (source "SPIRV-Headers" spirv-headers [ "LICENSE*" "NOTICE*" ])
  ] ++ lib.optionals enableExamples [
    (source "GLFW" glfw [ "LICENSE*" ])
    (source "GLM" glm [ "copying.txt" ])
    (source "Vulkan-Utility-Libraries" vulkan-utility-libraries [ "LICENSE*" ])
    { name = "Dear-ImGui"; version = "e0537bf72bd6da11a62b47020fd97cf5da0e3110";
      source = "${../examples/external/imgui/LICENSE.txt}"; filename = "LICENSE.txt"; }
    { name = "imgui-node-editor"; version = "dc25ac43ac42d74089acbe599727030da3730e80";
      source = "${../examples/external/imgui-node-editor/LICENSE}"; filename = "LICENSE"; }
    { name = "tinygltf"; version = "0d9ce1a9561688c6c6e7471430d15a50a0b15f1a";
      source = "${../examples/external/tinygltf/LICENSE}"; filename = "LICENSE"; }
    { name = "tinygltf-json-attributions"; version = "tinygltf-pinned-source";
      source = "${../examples/external/tinygltf/tinygltf_json_c.h}";
      filename = "tinygltf_json_c.h";
      section = "first-comment"; }
    { name = "stb_image"; version = "2.28";
      source = "${../examples/common/stb_image.h}"; filename = "stb_image.h"; section = "stb"; }
  ];
  manifest = writeText "imvk-notice-sources.json" (builtins.toJSON entries);
in runCommand "imvk-third-party-notices" {
  nativeBuildInputs = [ python3 ];
} ''
  python3 ${./scripts/collect-notices.py} ${manifest} "$out"
  cp ${./THIRD_PARTY_NOTICES.md} "$out/"
''
