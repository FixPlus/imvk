{ lib, stdenv, runCommand, cmake, ninja, python3, llvmPackages_21 }:
let
  llvm = llvmPackages_21;
  closure = import ./mlir-library-components.nix;
  components = closure.mlirLibraries ++ closure.llvmLibraries ++ closure.extraComponents;
  source = runCommand "imvk-llvm-mlir-source-${llvm.mlir.version}" { } ''
    mkdir -p "$out"
    cp -R ${llvm.llvm.src}/. "$out/"
    cp -R ${llvm.mlir.src}/mlir "$out/mlir"
  '';
  args = [
    "-DCMAKE_BUILD_TYPE=RelWithDebInfo" "-DCMAKE_INSTALL_LIBDIR=lib"
    "-DPython3_EXECUTABLE=${python3}/bin/python3"
    "-DLLVM_ENABLE_PROJECTS=mlir" "-DLLVM_TARGETS_TO_BUILD="
    "-DLLVM_ENABLE_RTTI=ON" "-DLLVM_ENABLE_EH=OFF"
    "-DLLVM_ENABLE_ASSERTIONS=OFF" "-DBUILD_SHARED_LIBS=OFF"
    "-DLLVM_BUILD_LLVM_DYLIB=OFF" "-DLLVM_LINK_LLVM_DYLIB=OFF"
    "-DLLVM_USE_SANITIZER=Address;Undefined"
    "-DLLVM_ENABLE_ZLIB=OFF" "-DLLVM_ENABLE_ZSTD=OFF"
    "-DLLVM_ENABLE_LIBXML2=OFF" "-DLLVM_ENABLE_LIBEDIT=OFF"
    "-DLLVM_ENABLE_LIBPFM=OFF"
    "-DLLVM_INCLUDE_TESTS=OFF" "-DLLVM_INCLUDE_BENCHMARKS=OFF"
    "-DLLVM_INCLUDE_EXAMPLES=OFF" "-DMLIR_INCLUDE_TESTS=OFF"
    "-DMLIR_ENABLE_EXECUTION_ENGINE=OFF" "-DMLIR_ENABLE_BINDINGS_PYTHON=OFF"
    "-DMLIR_INSTALL_AGGREGATE_OBJECTS=OFF"
    "-DLLVM_TABLEGEN=${llvm.tblgen}/bin/llvm-tblgen"
    "-DMLIR_TABLEGEN=${llvm.tblgen}/bin/mlir-tblgen"
    "-DMLIR_LINALG_ODS_YAML_GEN=${llvm.mlir}/bin/mlir-linalg-ods-yaml-gen"
    "-DLLVM_DISTRIBUTION_COMPONENTS=${lib.concatStringsSep ";" components}"
  ];
in
assert llvm.mlir.version == "21.1.8";
assert llvm.llvm.version == llvm.mlir.version;
stdenv.mkDerivation {
  pname = "imvk-llvm-mlir-asan-ubsan";
  version = llvm.mlir.version;
  src = source;
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja python3 llvm.tblgen ];
  dontUseCmakeConfigure = true;
  dontUseNinjaBuild = true;
  dontUseNinjaInstall = true;
  postPatch = lib.concatMapStringsSep "\n" (patchFile:
    "patch -d mlir -p1 < ${patchFile}") llvm.mlir.patches;
  configurePhase = ''
    runHook preConfigure
    cmake -S llvm -B build-sanitized -G Ninja ${lib.escapeShellArgs args} \
      -DCMAKE_INSTALL_PREFIX="$out"
    runHook postConfigure
  '';
  buildPhase = ''
    runHook preBuild
    cmake --build build-sanitized --target distribution --parallel "$NIX_BUILD_CORES"
    runHook postBuild
  '';
  installPhase = ''
    runHook preInstall
    cmake --build build-sanitized --target install-distribution
    install -Dm644 llvm/LICENSE.TXT "$out/share/licenses/llvm/LICENSE.TXT"
    install -Dm644 mlir/LICENSE.TXT "$out/share/licenses/mlir/LICENSE.TXT"
    runHook postInstall
  '';
  passthru = { inherit source components; };
  meta.license = llvm.mlir.meta.license;
}
