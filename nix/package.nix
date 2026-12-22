{ lib, stdenv, cmake, ninja, python3, makeWrapper, writeText, callPackage, vkw, vkwSource, boost191, gtest, glfw, glm, vulkan-utility-libraries, mesa, vulkan-validation-layers,
  glslang-linkage, sourceRevision ? "uncommitted-source", enableExamples ? false, buildType ? "Release", sanitizer ? "none", checkHeaders ? false, gpuTests ? false }:
let
  pname = if enableExamples then "imvk-examples" else "imvk";
  version = "0.1.0";
  notices = callPackage ./notices.nix { inherit vkwSource enableExamples; vkwVersion = vkw.version; };
in
stdenv.mkDerivation {
  inherit pname version;
  src = import ./source.nix { inherit lib enableExamples; };
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja python3 ] ++ lib.optionals enableExamples [ glslang-linkage makeWrapper ];
  propagatedBuildInputs = [ vkw boost191 ];
  buildInputs = [ gtest ] ++ lib.optionals enableExamples [ glfw glm vulkan-utility-libraries ];
  cmakeBuildType = buildType;
  cmakeFlags = [
    (lib.cmakeBool "BUILD_TESTING" true)
    (lib.cmakeBool "IMVK_BUILD_EXAMPLES" enableExamples)
    (lib.cmakeBool "IMVK_BUILD_SHADERS" enableExamples)
    "-DCMAKE_INSTALL_LIBDIR=lib"
    "-DIMVK_SANITIZER=${sanitizer}"
    (lib.cmakeBool "IMVK_CHECK_PUBLIC_HEADERS" checkHeaders)
    (lib.cmakeBool "IMVK_BUILD_GPU_TESTS" gpuTests)
  ] ++ lib.optional enableExamples "-DIMVK_GLSLANG_VALIDATOR=${glslang-linkage}/bin/glslangValidator";
  doCheck = stdenv.buildPlatform.canExecute stdenv.hostPlatform;
  postInstall = ''
    mkdir -p "$out/share/imvk/notices"
    cp -R ${notices}/. "$out/share/imvk/notices/"
    install -Dm644 ${writeText "imvk-source.json" (builtins.toJSON {
      imvk = sourceRevision;
      inherit pname version;
      system = stdenv.hostPlatform.system;
      target = stdenv.hostPlatform.config;
      cxxStandard = 23;
      vkw = "abd326e2bf37783e767713b513c90dc729f3742f";
      nixpkgs = "a349d4b3ce421fa2a68b233bf13609665ebf0884";
      configuration = buildType;
      compiler = stdenv.cc.version;
      cmake = cmake.version;
      boost = boost191.version;
    })} "$out/share/imvk/build-info/source.json"
  '';
  checkPhase = ''
    runHook preCheck
    ${lib.optionalString gpuTests ''
      export VK_DRIVER_FILES="$(find ${mesa}/share/vulkan/icd.d -name '*lvp*.json' -print -quit)"
      test -n "$VK_DRIVER_FILES"
      export VK_LAYER_PATH="${vulkan-validation-layers}/share/vulkan/explicit_layer.d"
      export MESA_SHADER_CACHE_DIR="$TMPDIR/imvk-mesa-cache"
      export XDG_RUNTIME_DIR="$TMPDIR/imvk-runtime"
      mkdir -m 700 -p "$XDG_RUNTIME_DIR"
    ''}
    ctest --output-on-failure --no-tests=error ${lib.optionalString (sanitizer == "thread") "-L concurrency"}
    runHook postCheck
  '';
  postFixup = lib.optionalString enableExamples ''
    wrapProgram "$out/bin/hello_world" --set-default IMVK_ASSET_ROOT "$out/share/imvk"
    cd "$TMPDIR"
    "$out/bin/hello_world" --check-assets
  '' + ''
    python3 ${./scripts/native-manifest.py} "$out"
  '';
  meta = {
    description = "Modular C++23 Vulkan rendering library";
    homepage = "https://github.com/FixPlus/imvk";
    license = lib.licenses.mit;
    platforms = [ "x86_64-linux" "aarch64-linux" ];
  };
}
