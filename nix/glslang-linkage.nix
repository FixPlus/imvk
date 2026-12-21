{ lib, stdenv, cmake, ninja, python3, spirv-tools, glslangSource }:

stdenv.mkDerivation {
  pname = "glslang-linkage";
  version = "0-310946e";
  src = glslangSource;
  # With HLSL disabled, this historical fork leaves fields uninitialized that
  # GLSL type equality still compares, breaking even built-in declarations.
  patches = [ ./patches/glslang-initialize-sampler.patch ];
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja python3 ];
  nativeCheckInputs = [ spirv-tools ];
  cmakeFlags = [
    # Historical CMake 2.8.12 project; CMake 4 requires an explicit policy floor.
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
    "-DBUILD_EXTERNAL=OFF"
    "-DENABLE_OPT=OFF"
    "-DENABLE_HLSL=OFF"
    "-DENABLE_CTEST=OFF"
    "-DBUILD_TESTING=OFF"
    "-DENABLE_GLSLANG_BINARIES=ON"
    "-DENABLE_SPVREMAPPER=OFF"
  ];
  doCheck = true;
  checkPhase = ''
    runHook preCheck
    ./StandAlone/glslangValidator -V --keep-uncalled --allow-partial-linkage \
      -o import.spv ${./tests/shaders/import.vert} > import.log 2>&1
    ./StandAlone/glslangValidator -V --keep-uncalled --allow-partial-linkage \
      -o export.spv ${./tests/shaders/export.vert} > export.log 2>&1
    cat import.log export.log
    if grep -E 'INTERNAL ERROR|ERROR:' import.log export.log; then
      echo "Shader compiler emitted errors despite successful exit" >&2; exit 1
    fi
    spirv-dis import.spv -o import.spvasm
    spirv-dis export.spv -o export.spvasm
    grep -E 'OpDecorate .*LinkageAttributes .* Import' import.spvasm
    grep -E 'OpDecorate .*LinkageAttributes .* Export' export.spvasm
    spirv-link import.spv export.spv -o linked.spv
    spirv-val --target-env vulkan1.0 linked.spv
    if spirv-link import.spv -o broken.spv; then
      echo "Missing export unexpectedly linked" >&2
      exit 1
    fi
    runHook postCheck
  '';
  meta = {
    description = "Pinned GLSL compiler with imvk partial SPIR-V linkage support";
    homepage = "https://github.com/FixPlus/glslang";
    license = lib.licenses.bsd3;
    mainProgram = "glslangValidator";
    platforms = [ "x86_64-linux" "aarch64-linux" ];
  };
}
