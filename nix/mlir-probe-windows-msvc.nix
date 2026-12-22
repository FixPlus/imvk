{ lib, stdenvNoCC, cmake, ninja, llvmPackages_21, llvmMlirWindows }:
stdenvNoCC.mkDerivation {
  pname = "imvk-mlir-dependency-probe-windows-msvc";
  version = "0.1.0";
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [ ../cmake/MLIRDependency.cmake ./tests/mlir ];
  };
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja llvmPackages_21.tblgen ];
  dontUseCmakeConfigure = true;
  dontUseNinjaBuild = true;
  dontUseNinjaInstall = true;
  dontFixup = true;
  configurePhase = ''
    runHook preConfigure
    unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
    cmake -S nix/tests/mlir -B build-msvc -G Ninja \
      -DCMAKE_TOOLCHAIN_FILE=${llvmMlirWindows.toolchain} \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL \
      -DCMAKE_INSTALL_PREFIX="$out" -DCMAKE_INSTALL_LIBDIR=lib \
      -DCMAKE_PREFIX_PATH=${llvmMlirWindows} \
      -DMLIR_TABLEGEN_EXE=${llvmPackages_21.tblgen}/bin/mlir-tblgen \
      -DLLVM_TABLEGEN_EXE=${llvmPackages_21.tblgen}/bin/llvm-tblgen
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
    runHook postInstall
  '';
  # Windows execution and a native MSVC consumer are separate acceptance gates.
  passthru = { inherit llvmMlirWindows; };
  meta.license = lib.licenses.mit;
}
