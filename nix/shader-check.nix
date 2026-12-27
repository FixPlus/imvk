{ lib, stdenv, cmake, ninja, spirv-tools, glslang, glslang-linkage, vkw, src }:

stdenv.mkDerivation {
  pname = "imvk-shader-linkage-check";
  version = "0.1.0";
  inherit src;
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja spirv-tools glslang-linkage ];
  buildInputs = [ vkw ];
  dontUseCmakeConfigure = true;
  dontUseNinjaBuild = true;
  dontUseNinjaInstall = true;
  configurePhase = ''
    runHook preConfigure
    cmake -S ${./tests/shaders} -B shader-build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DIMVK_SHADER_SOURCE_DIR="$PWD/tools/graph_editor/shaders" \
      -DIMVK_UTILS_SHADER_SOURCE_DIR="$PWD/utils/shaders" \
      -DIMVK_SHADER_HELPER="$PWD/cmake/compile_shaders.cmake" \
      -DIMVK_GLSLANG_VALIDATOR=${glslang-linkage}/bin/glslangValidator
    runHook postConfigure
  '';
  buildPhase = ''
    cmake --build shader-build --parallel "$NIX_BUILD_CORES"
  '';
  doCheck = true;
  checkPhase = ''
    runHook preCheck
    ctest --test-dir shader-build --output-on-failure --no-tests=error
    spirv-val --target-env vulkan1.0 shader-build/linked.vert.spv
    spirv-val --target-env vulkan1.0 shader-build/linked.frag.spv
    spirv-val --target-env vulkan1.0 shader-build/share/imvk/shaders/channel_shuffle.comp.spv
    # Both source trees must contribute exactly once to the installed manifest.
    find shader-build/share/imvk/shaders -name '*.spv' -printf '%f\n' | sort > binaries.list
    sort shader-build/share/imvk/shaders.manifest > manifest.list
    cmp binaries.list manifest.list
    grep -Fx 'ui.gm.vert.spv' manifest.list
    grep -Fx 'box.gm.vert.spv' manifest.list
    cmake --build shader-build > unchanged.log
    if grep -q 'Compiling linkage shader' unchanged.log; then
      echo "Unchanged build recompiled shaders" >&2; exit 1
    fi
    touch utils/shaders/GeomProjInterface.h.glsl
    cmake --build shader-build > include-rebuild.log
    grep 'Compiling linkage shader general.vert' include-rebuild.log
    grep 'Compiling linkage shader box.gm.vert' include-rebuild.log
    for kind in missing incompatible; do
      compiler=/does/not/exist
      if [ "$kind" = incompatible ]; then
        compiler=${glslang}/bin/glslangValidator
      fi
      if cmake -S ${./tests/shaders} -B "negative-$kind" -G Ninja \
        -DIMVK_SHADER_SOURCE_DIR="$PWD/tools/graph_editor/shaders" \
        -DIMVK_UTILS_SHADER_SOURCE_DIR="$PWD/utils/shaders" \
        -DIMVK_SHADER_HELPER="$PWD/cmake/compile_shaders.cmake" \
        -DIMVK_GLSLANG_VALIDATOR="$compiler" > "negative-$kind.log" 2>&1; then
        echo "$kind compiler unexpectedly accepted" >&2; exit 1
      fi
      grep -E 'linkage-enabled|Incompatible shader compiler' "negative-$kind.log"
    done
    runHook postCheck
  '';
  installPhase = ''
    mkdir -p "$out"
    cp shader-build/linked.*.spv "$out/"
    cp shader-build/share/imvk/shaders.manifest "$out/"
    cp unchanged.log include-rebuild.log negative-*.log "$out/"
  '';
  meta.platforms = [ "x86_64-linux" "aarch64-linux" ];
}
