{ runCommand, cmake, ninja, python3, llvmMlirWindows, probe }:
runCommand "imvk-mlir-dependency-probe-windows-msvc-dist" {
  nativeBuildInputs = [ cmake ninja python3 ];
} ''
  mkdir -p "$out"
  cp -RL ${llvmMlirWindows}/. "$out/"
  chmod -R u+w "$out"
  cp -RL ${probe}/. "$out/"
  chmod -R u+w "$out"
  python3 ${./scripts/mlir-relocate.py} "$out"
  cmake -S ${./tests/mlir/metadata} -B metadata -G Ninja \
    -DCMAKE_PREFIX_PATH="$out" -DIMVK_PROBE_PREFIX="$out" \
    -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF \
    -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
''
