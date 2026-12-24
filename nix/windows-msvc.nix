{ lib, stdenvNoCC, cmake, ninja, python3, writeText, llvmPackages, llvmPackages_21, windows, boost191, gtest,
  vulkan-headers, vulkan-utility-libraries, glm, glfw, callPackage, vkw, vkwSource, glslang-linkage,
  llvmMlirWindows, filecheckWindows,
  sourceRevision ? "uncommitted-source", enableExamples ? false, enableMLIR ? false }:
let
  version = "0.1.0";
  inherit (vkw) toolchain;
  glfwMsvc = callPackage ./glfw-windows-msvc.nix { inherit toolchain glfw; };
  notices = callPackage ./notices.nix { inherit vkwSource enableExamples; vkwVersion = vkw.version; };
  args = [
    "-DCMAKE_TOOLCHAIN_FILE=${toolchain}" "-DCMAKE_BUILD_TYPE=Release"
    "-DCMAKE_INSTALL_LIBDIR=lib" "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL"
    # Static try-compiles otherwise falsely "find" pthreads.lib. Both GLFW
    # and the MSVC STL use native Windows threads; no pthread library is needed.
    "-DCMAKE_HAVE_LIBC_PTHREAD=FALSE" "-DCMAKE_HAVE_PTHREADS_CREATE=FALSE"
    "-DCMAKE_HAVE_PTHREAD_CREATE=FALSE" "-DTHREADS_HAVE_PTHREAD_ARG=FALSE"
    "-DBoost_NO_BOOST_CMAKE=ON" "-DBoost_INCLUDE_DIR=${lib.getDev boost191}/include"
    "-DVulkanHeaders_DIR=${vulkan-headers}/share/cmake/VulkanHeaders"
    "-Dvkw_DIR=${vkw}/lib/cmake/vkw"
    "-DIMVK_GOOGLETEST_SOURCE_DIR=${gtest.src}"
    (lib.cmakeBool "IMVK_BUILD_MLIR_COMPILER" enableMLIR)
    "-DIMVK_BUILD_MLIR_TEXT_TESTS=OFF"
  ] ++ lib.optionals enableMLIR [
    "-DLLVM_DIR=${llvmMlirWindows}/lib/cmake/llvm"
    "-DMLIR_DIR=${llvmMlirWindows}/lib/cmake/mlir"
    "-DLLVM_TABLEGEN_EXE=${llvmPackages_21.tblgen}/bin/llvm-tblgen"
    "-DMLIR_TABLEGEN_EXE=${llvmPackages_21.tblgen}/bin/mlir-tblgen"
  ] ++ lib.optionals enableExamples [
    "-Dglfw3_DIR=${glfwMsvc}/lib/cmake/glfw3"
    "-Dglm_DIR=${glm}/share/glm"
    "-DIMVK_VULKAN_ENUM_HELPER_INCLUDE_DIR=${lib.getDev vulkan-utility-libraries}/include"
    "-DIMVK_GLSLANG_VALIDATOR=${glslang-linkage}/bin/glslangValidator"
  ];
in stdenvNoCC.mkDerivation {
  pname = if enableExamples then "imvk-examples-windows-msvc" else "imvk-windows-msvc";
  inherit version;
  src = import ./source.nix { inherit lib enableExamples; };
  outputs = [ "out" "tests" ];
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja python3 llvmPackages.llvm ]
    ++ lib.optional enableMLIR llvmPackages_21.tblgen
    ++ lib.optional enableExamples glslang-linkage;
  dontUseCmakeConfigure = true;
  dontUseNinjaBuild = true;
  dontUseNinjaInstall = true;
  dontFixup = true;
  configurePhase = ''
    runHook preConfigure
    unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
    cmake -S . -B build-msvc -G Ninja ${lib.escapeShellArgs args} \
      -DCMAKE_INSTALL_PREFIX="$out" -DBUILD_TESTING=ON \
      ${lib.cmakeBool "IMVK_BUILD_EXAMPLES" enableExamples} \
      ${lib.cmakeBool "IMVK_BUILD_SHADERS" enableExamples}
    runHook postConfigure
  '';
  buildPhase = ''
    runHook preBuild
    cmake --build build-msvc --parallel "$NIX_BUILD_CORES"
    runHook postBuild
  '';
  installPhase = ''
    runHook preInstall
    cmake --install build-msvc
    mkdir -p "$out/bin" "$tests/bin" "$out/share/imvk/build-info"
    cp ${vkw}/bin/vkwrt.dll "$out/bin/"
    cp ${vkw}/bin/vkwrt.dll "$tests/bin/"
    cp build-msvc/tests/*.exe "$tests/bin/"
    ${lib.optionalString enableMLIR ''
      cp build-msvc/tests/mlir/*.exe "$tests/bin/"
      cp "$out/bin/imvk-opt.exe" ${filecheckWindows}/bin/FileCheck.exe "$tests/bin/"
      mkdir -p "$tests/share/imvk/mlir-tests" "$tests/share/imvk/lit"
      cp tests/mlir/*.mlir tests/mlir/lit.cfg.py "$tests/share/imvk/mlir-tests/"
      # Ship lit's runtime only. Its own regression fixtures include fake .exe
      # files and are neither dependencies nor Windows artifacts.
      cp ${llvmPackages_21.llvm.src}/llvm/utils/lit/lit.py "$tests/share/imvk/lit/"
      cp -R ${llvmPackages_21.llvm.src}/llvm/utils/lit/lit "$tests/share/imvk/lit/"
      mkdir -p "$out/share/imvk/notices/LLVM" "$out/share/imvk/notices/MLIR"
      cp ${llvmPackages_21.llvm.src}/llvm/LICENSE.TXT "$out/share/imvk/notices/LLVM/"
      cp ${llvmPackages_21.mlir.src}/mlir/LICENSE.TXT "$out/share/imvk/notices/MLIR/"
    ''}
    python3 ${./scripts/test-bundle.py} "$tests"
    cp ${./scripts/verify-windows.ps1} "$tests/verify-windows.ps1"
    mkdir -p "$out/share/imvk/notices" "$tests/share/imvk/notices"
    cp -R ${notices}/. "$out/share/imvk/notices/"
    cp -R ${notices}/. "$tests/share/imvk/notices/"
    ${lib.optionalString enableMLIR ''
      cp -R "$out/share/imvk/notices/LLVM" "$out/share/imvk/notices/MLIR" "$tests/share/imvk/notices/"
    ''}
    mkdir -p "$tests/share/imvk/notices/GoogleTest"
    cp ${gtest.src}/LICENSE "$tests/share/imvk/notices/GoogleTest/LICENSE"
    install -Dm644 ${writeText "imvk-source.json" (builtins.toJSON {
      imvk = sourceRevision;
      vkw = "abd326e2bf37783e767713b513c90dc729f3742f";
      nixpkgs = "a349d4b3ce421fa2a68b233bf13609665ebf0884";
      llvm = llvmPackages.llvm.version;
      sdk = windows.sdk.version;
      cmake = cmake.version;
      boost = boost191.version;
      glfw = glfw.version;
      glm = glm.version;
      vulkanHeaders = vulkan-headers.version;
      vulkanUtilityHeaders = vulkan-utility-libraries.version;
      toolchain = builtins.baseNameOf toolchain;
      target = "x86_64-pc-windows-msvc";
      configuration = "Release";
      crt = "MultiThreadedDLL";
      mlir = if enableMLIR then {
        version = llvmMlirWindows.version;
        revision = "2078da43e25a4623cab2d0d60decddf709aaea28";
        imvkIrVersion = 1;
      } else null;
    })} "$out/share/imvk/build-info/source.json"
    python3 ${./scripts/inspect-pe.py} "$out" "$tests" > "$out/share/imvk/build-info/pe-coff.txt"
    ${lib.optionalString enableExamples ''
      python3 ${./scripts/inspect-pe.py} ${glfwMsvc} >> "$out/share/imvk/build-info/pe-coff.txt"
    ''}
    cp "$out/share/imvk/build-info/pe-coff.txt" "$tests/pe-coff.txt"
    mkdir -p "$tests/share/imvk/build-info"
    cp "$out/share/imvk/build-info/source.json" "$tests/share/imvk/build-info/"
    python3 ${./scripts/portable.py} "$tests" tests ${version}
    runHook postInstall
  '';
  doInstallCheck = true;
  installCheckPhase = ''
    runHook preInstallCheck
    cmake -S ${./tests/consumer} -B consumer-msvc -G Ninja \
      ${lib.escapeShellArgs args} -Dimvk_DIR="$out/lib/cmake/imvk"
    cmake --build consumer-msvc --parallel "$NIX_BUILD_CORES"
    ${lib.optionalString enableMLIR ''
      cmake -S ${./tests/mlir-consumer} -B compiler-consumer-msvc -G Ninja \
        ${lib.escapeShellArgs args} -Dimvk_DIR="$out/lib/cmake/imvk"
      cmake --build compiler-consumer-msvc --parallel "$NIX_BUILD_CORES"
      python3 ${./scripts/inspect-pe.py} compiler-consumer-msvc >> "$out/share/imvk/build-info/pe-coff.txt"
    ''}
    python3 ${./scripts/inspect-pe.py} consumer-msvc >> "$out/share/imvk/build-info/pe-coff.txt"
    runHook postInstallCheck
  '';
  passthru = {
    inherit toolchain glfwMsvc vkw notices enableMLIR llvmMlirWindows;
    cmakeArguments = lib.escapeShellArgs args;
    publicHeaders = [ (lib.getDev boost191) vulkan-headers ];
    portablePrefixes = [ (toString vkw) (toString boost191) (toString (lib.getDev boost191)) (toString vulkan-headers) ]
      ++ lib.optional enableMLIR (toString llvmMlirWindows);
    targetTriple = "x86_64-pc-windows-msvc";
    llvmVersion = llvmPackages.llvm.version;
  };
  meta = {
    description = "imvk Windows x64 Release SDK with MSVC ABI";
    license = lib.licenses.mit;
    platforms = [ "x86_64-linux" ];
  };
}
