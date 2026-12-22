{ lib, stdenvNoCC, runCommand, writeText, cmake, ninja, python3, llvmPackages_21, toolchain }:
let
  llvm = llvmPackages_21;
  # The vkw toolchain uses static compiler probes. Once languages are enabled,
  # LLVM's feature tests must link to avoid false-positive Unix function checks.
  linkProbes = writeText "imvk-llvm-link-probes.cmake" ''
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
  '';
  # Both filtered sources originate from the same content-pinned monorepo.
  source = runCommand "imvk-llvm-mlir-source-${llvm.mlir.version}" { } ''
    mkdir -p "$out"
    cp -R ${llvm.llvm.src}/. "$out/"
    cp -R ${llvm.mlir.src}/mlir "$out/mlir"
  '';
  mlirLibraries = [
    "MLIRAnalysis" "MLIRArithDialect" "MLIRAsmParser" "MLIRBytecodeOpInterface"
    "MLIRBytecodeReader" "MLIRBytecodeWriter" "MLIRCallInterfaces"
    "MLIRCastInterfaces" "MLIRControlFlowInterfaces" "MLIRDataLayoutInterfaces"
    "MLIRDebug" "MLIRDestinationStyleOpInterface" "MLIRDialect" "MLIRFuncDialect"
    "MLIRFunctionInterfaces" "MLIRIR" "MLIRIRDL" "MLIRInferIntRangeCommon"
    "MLIRInferIntRangeInterface" "MLIRInferTypeOpInterface" "MLIRLoopLikeInterface"
    "MLIRMemorySlotInterfaces" "MLIRObservers" "MLIROptLib" "MLIRPDLDialect"
    "MLIRPDLInterpDialect" "MLIRPDLToPDLInterp" "MLIRParser" "MLIRPass"
    "MLIRPluginsLib" "MLIRPresburger" "MLIRRewrite" "MLIRRewritePDL"
    "MLIRRuntimeVerifiableOpInterface" "MLIRShapedOpInterfaces"
    "MLIRSideEffectInterfaces" "MLIRSubsetOpInterface" "MLIRSupport"
    "MLIRTransformUtils" "MLIRTransforms" "MLIRUBDialect"
    "MLIRValueBoundsOpInterface" "MLIRViewLikeInterface"
  ];
  llvmLibraries = [
    "LLVMCore" "LLVMBinaryFormat" "LLVMDemangle" "LLVMRemarks" "LLVMSupport"
    "LLVMTargetParser" "LLVMBitstreamReader"
  ];
  components = mlirLibraries ++ llvmLibraries ++ [
    "llvm-headers" "mlir-headers" "cmake-exports" "mlir-cmake-exports"
  ];
  args = [
    "-DCMAKE_TOOLCHAIN_FILE=${toolchain}" "-DCMAKE_BUILD_TYPE=Release"
    "-DCMAKE_PROJECT_LLVM_INCLUDE=${linkProbes}"
    "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL" "-DCMAKE_INSTALL_LIBDIR=lib"
    "-DPython3_EXECUTABLE=${python3}/bin/python3"
    "-DLLVM_ENABLE_PROJECTS=mlir" "-DLLVM_TARGETS_TO_BUILD="
    "-DLLVM_HOST_TRIPLE=x86_64-pc-windows-msvc"
    "-DLLVM_DEFAULT_TARGET_TRIPLE=x86_64-pc-windows-msvc"
    "-DLLVM_ENABLE_RTTI=ON" "-DLLVM_ENABLE_EH=OFF"
    # Linux-hosted clang-cl has no ml64; use LLVM's portable implementation.
    "-DLLVM_DISABLE_ASSEMBLY_FILES=ON"
    "-DLLVM_ENABLE_ASSERTIONS=OFF" "-DBUILD_SHARED_LIBS=OFF"
    "-DLLVM_BUILD_LLVM_DYLIB=OFF" "-DLLVM_LINK_LLVM_DYLIB=OFF"
    "-DLLVM_ENABLE_ZLIB=OFF" "-DLLVM_ENABLE_ZSTD=OFF"
    "-DLLVM_ENABLE_LIBXML2=OFF" "-DLLVM_ENABLE_LIBEDIT=OFF"
    "-DLLVM_ENABLE_LIBPFM=OFF" "-DLLVM_ENABLE_DIA_SDK=OFF"
    "-DLLVM_INCLUDE_TESTS=OFF" "-DLLVM_INCLUDE_BENCHMARKS=OFF"
    "-DLLVM_INCLUDE_EXAMPLES=OFF" "-DMLIR_INCLUDE_TESTS=OFF"
    "-DMLIR_ENABLE_EXECUTION_ENGINE=OFF"
    "-DMLIR_ENABLE_BINDINGS_PYTHON=OFF" "-DMLIR_INSTALL_AGGREGATE_OBJECTS=OFF"
    "-DLLVM_TABLEGEN=${llvm.tblgen}/bin/llvm-tblgen"
    "-DMLIR_TABLEGEN=${llvm.tblgen}/bin/mlir-tblgen"
    "-DMLIR_LINALG_ODS_YAML_GEN=${llvm.mlir}/bin/mlir-linalg-ods-yaml-gen"
    "-DLLVM_DISTRIBUTION_COMPONENTS=${lib.concatStringsSep ";" components}"
  ];
in
assert llvm.mlir.version == "21.1.8";
assert llvm.llvm.version == llvm.mlir.version;
assert llvm.mlir.src.rev == "llvmorg-21.1.8";
stdenvNoCC.mkDerivation {
  pname = "imvk-llvm-mlir-windows-msvc";
  version = llvm.mlir.version;
  src = source;
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja python3 llvm.tblgen ];
  dontUseCmakeConfigure = true;
  dontUseNinjaBuild = true;
  dontUseNinjaInstall = true;
  dontFixup = true;
  # Apply the same MLIR CMake/generator fixes as the locked native package.
  postPatch = lib.concatMapStringsSep "\n" (patchFile:
    "patch -d mlir -p1 < ${patchFile}") llvm.mlir.patches;
  configurePhase = ''
    runHook preConfigure
    unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
    cmake -S llvm -B build-msvc -G Ninja ${lib.escapeShellArgs args} \
      -DCMAKE_INSTALL_PREFIX="$out"
    runHook postConfigure
  '';
  buildPhase = ''
    runHook preBuild
    cmake --build build-msvc --target distribution --parallel "$NIX_BUILD_CORES"
    runHook postBuild
  '';
  installPhase = ''
    runHook preInstall
    cmake --build build-msvc --target install-distribution
    install -Dm644 llvm/LICENSE.TXT "$out/share/licenses/llvm/LICENSE.TXT"
    install -Dm644 mlir/LICENSE.TXT "$out/share/licenses/mlir/LICENSE.TXT"
    runHook postInstall
  '';
  passthru = { inherit source toolchain components; };
  meta.license = llvm.mlir.meta.license;
}
