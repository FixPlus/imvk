{ lib, stdenv, cmake, ninja, python3, makeWrapper, writeText, writeShellScriptBin, callPackage, vkw, vkwSource, boost191, gtest, glfw, glm, vulkan-utility-libraries, mesa, vulkan-validation-layers, llvmPackages_21,
  glslang-linkage, llvmTools ? llvmPackages_21.llvm, sourceRevision ? "uncommitted-source", enableTools ? false, buildType ? "Release", sanitizer ? "none", checkHeaders ? false, gpuTests ? false }:
let
  pname = if enableTools then "imvk-tools" else "imvk";
  version = "0.1.0";
  notices = callPackage ./notices.nix { inherit vkwSource enableTools; vkwVersion = vkw.version; };
  # Keep lit in the package environment too: nix develop .#imvk-tools does not
  # inherit the default devShell's extra packages.
  nativeLit = writeShellScriptBin "llvm-lit" ''
    exec ${python3}/bin/python3 ${llvmTools.src}/llvm/utils/lit/lit.py "$@"
  '';
in
stdenv.mkDerivation {
  inherit pname version;
  src = import ./source.nix { inherit lib enableTools; };
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja python3 ] ++ lib.optionals enableTools [ glslang-linkage makeWrapper ]
    ++ [ llvmPackages_21.tblgen llvmTools nativeLit ];
  propagatedBuildInputs = [ vkw boost191 ] ++ [ llvmPackages_21.mlir llvmPackages_21.llvm ];
  buildInputs = [ gtest ] ++ lib.optionals enableTools [ glfw glm vulkan-utility-libraries ];
  cmakeBuildType = buildType;
  cmakeFlags = [
    (lib.cmakeBool "BUILD_TESTING" true)
    (lib.cmakeBool "IMVK_BUILD_TOOLS" enableTools)
    (lib.cmakeBool "IMVK_BUILD_SHADERS" enableTools)
    "-DCMAKE_INSTALL_LIBDIR=lib"
    "-DIMVK_SANITIZER=${sanitizer}"
    (lib.cmakeBool "IMVK_CHECK_PUBLIC_HEADERS" checkHeaders)
    (lib.cmakeBool "IMVK_BUILD_GPU_TESTS" gpuTests)
  ] ++ lib.optional enableTools "-DIMVK_GLSLANG_VALIDATOR=${glslang-linkage}/bin/glslangValidator"
    ++ [
      "-DLLVM_DIR=${lib.getDev llvmPackages_21.llvm}/lib/cmake/llvm"
      "-DMLIR_DIR=${lib.getDev llvmPackages_21.mlir}/lib/cmake/mlir"
      "-DMLIR_TABLEGEN_EXE=${llvmPackages_21.tblgen}/bin/mlir-tblgen"
      "-DLLVM_TABLEGEN_EXE=${llvmPackages_21.tblgen}/bin/llvm-tblgen"
      "-DIMVK_FILECHECK_EXECUTABLE=${llvmTools}/bin/FileCheck"
      "-DIMVK_LIT_SOURCE_DIR=${llvmTools.src}/llvm/utils/lit"
    ];
  doCheck = stdenv.buildPlatform.canExecute stdenv.hostPlatform;
  postInstall = ''
    mkdir -p "$out/share/imvk/notices"
    cp -R ${notices}/. "$out/share/imvk/notices/"

    install -Dm644 ${llvmPackages_21.llvm.src}/llvm/LICENSE.TXT "$out/share/imvk/notices/LLVM/LICENSE.TXT"
    install -Dm644 ${llvmPackages_21.mlir.src}/mlir/LICENSE.TXT "$out/share/imvk/notices/MLIR/LICENSE.TXT"

    install -Dm644 ${writeText "imvk-source.json" (builtins.toJSON ({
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
    } // {
      llvm = llvmPackages_21.mlir.version;
      llvmRevision = "2078da43e25a4623cab2d0d60decddf709aaea28";
      imvkIrVersion = 2;
    }))} "$out/share/imvk/build-info/source.json"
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
  postFixup = lib.optionalString enableTools ''
    wrapProgram "$out/bin/graph_editor" --set-default IMVK_ASSET_ROOT "$out/share/imvk"
    cd "$TMPDIR"
    "$out/bin/graph_editor" --check-assets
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
