{ lib, stdenvNoCC, cmake, ninja, writeText, llvmPackages_21, toolchain, llvmMlirWindows }:
let
  project = writeText "CMakeLists.txt" ''
    cmake_minimum_required(VERSION 3.25)
    project(imvk_windows_filecheck LANGUAGES C CXX)
    find_package(LLVM 21.1.8 EXACT CONFIG REQUIRED)
    add_executable(FileCheck
      "${llvmPackages_21.llvm.src}/llvm/utils/FileCheck/FileCheck.cpp"
      "${llvmPackages_21.llvm.src}/llvm/lib/FileCheck/FileCheck.cpp")
    target_compile_features(FileCheck PRIVATE cxx_std_17)
    target_include_directories(FileCheck SYSTEM PRIVATE ''${LLVM_INCLUDE_DIRS})
    target_link_libraries(FileCheck PRIVATE LLVMSupport)
    if(MSVC)
      target_compile_options(FileCheck PRIVATE /EHsc /GR /FS)
    endif()
    install(TARGETS FileCheck RUNTIME DESTINATION bin)
  '';
in
stdenvNoCC.mkDerivation {
  pname = "imvk-filecheck-windows-msvc";
  version = llvmPackages_21.llvm.version;
  dontUnpack = true;
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja ];
  dontUseCmakeConfigure = true;
  dontUseNinjaBuild = true;
  dontUseNinjaInstall = true;
  dontFixup = true;
  configurePhase = ''
    mkdir source
    cp ${project} source/CMakeLists.txt
    unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
    cmake -S source -B build -G Ninja \
      -DCMAKE_TOOLCHAIN_FILE=${toolchain} -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL \
      -DLLVM_DIR=${llvmMlirWindows}/lib/cmake/llvm -DCMAKE_INSTALL_PREFIX="$out"
  '';
  buildPhase = ''cmake --build build --parallel "$NIX_BUILD_CORES"'';
  installPhase = ''cmake --install build'';
  meta.license = llvmPackages_21.llvm.meta.license;
}
