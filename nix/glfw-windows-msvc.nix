{ stdenvNoCC, cmake, ninja, glfw, toolchain }:
stdenvNoCC.mkDerivation {
  pname = "glfw-windows-msvc";
  inherit (glfw) src version;
  strictDeps = true;
  nativeBuildInputs = [ cmake ninja ];
  dontUseCmakeConfigure = true;
  dontUseNinjaBuild = true;
  dontUseNinjaInstall = true;
  dontFixup = true;
  postPatch = ''
    # Keep the statically linked dependency's object headers deterministic too.
    printf '\ntarget_compile_options(glfw PRIVATE /Brepro)\n' >> src/CMakeLists.txt
  '';
  configurePhase = ''
    runHook preConfigure
    unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
    cmake -S . -B build-msvc -G Ninja \
      -DCMAKE_TOOLCHAIN_FILE=${toolchain} -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$out" -DCMAKE_INSTALL_LIBDIR=lib \
      -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL \
      -DCMAKE_HAVE_LIBC_PTHREAD=FALSE -DCMAKE_HAVE_PTHREADS_CREATE=FALSE \
      -DCMAKE_HAVE_PTHREAD_CREATE=FALSE -DTHREADS_HAVE_PTHREAD_ARG=FALSE \
      -DGLFW_BUILD_EXAMPLES=OFF -DGLFW_BUILD_TESTS=OFF -DGLFW_BUILD_DOCS=OFF \
      -DGLFW_USE_HYBRID_HPG=OFF -DUSE_MSVC_RUNTIME_LIBRARY_DLL=ON \
      -DBUILD_SHARED_LIBS=OFF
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
}
