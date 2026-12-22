{ lib, stdenv, cmake, ninja, llvmPackages_21 }:
let
  llvm = llvmPackages_21;
in
assert llvm.mlir.version == "21.1.8";
assert llvm.llvm.version == llvm.mlir.version;
assert llvm.mlir.src.rev == "llvmorg-21.1.8";
stdenv.mkDerivation {
  pname = "imvk-mlir-dependency-probe";
  version = "0.1.0";
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [ ../cmake/MLIRDependency.cmake ./tests/mlir ];
  };
  nativeBuildInputs = [ cmake ninja llvm.tblgen ];
  buildInputs = [ llvm.mlir llvm.llvm ];
  cmakeDir = "../nix/tests/mlir";
  cmakeFlags = [
    "-DCMAKE_INSTALL_INCLUDEDIR=include"
    "-DCMAKE_INSTALL_LIBDIR=lib"
    "-DMLIR_TABLEGEN_EXE=${llvm.tblgen}/bin/mlir-tblgen"
    "-DLLVM_TABLEGEN_EXE=${llvm.tblgen}/bin/llvm-tblgen"
  ];
  doCheck = true;
  checkPhase = ''
    ctest --output-on-failure --no-tests=error
  '';
  doInstallCheck = true;
  installCheckPhase = ''
    # Build a fresh consumer after relocating the installed probe prefix.
    cp -R "$out" relocated
    cmake -S ../nix/tests/mlir/consumer -B consumer -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/relocated"
    cmake --build consumer --parallel "$NIX_BUILD_CORES"
    ctest --test-dir consumer --output-on-failure --no-tests=error
  '';
  meta.license = lib.licenses.mit;
}
