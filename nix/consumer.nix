{ stdenv, cmake, ninja, package, baseOnly ? false, graphIROnly ? false, utilsOnly ? false }:
assert builtins.length (builtins.filter (enabled: enabled) [ baseOnly graphIROnly utilsOnly ]) <= 1;
stdenv.mkDerivation {
  pname = if baseOnly then "imvk-installed-base-consumer" else if graphIROnly then "imvk-installed-ir-consumer" else if utilsOnly then "imvk-installed-utils-consumer" else "imvk-installed-consumer";
  inherit (package) version;
  src = if baseOnly then ./tests/component-consumer else if graphIROnly then ./tests/mlir-consumer else if utilsOnly then ./tests/utils-consumer else ./tests/consumer;
  nativeBuildInputs = [ cmake ninja ];
  buildInputs = [ package ];
  doCheck = true;
  checkPhase = "ctest --output-on-failure --no-tests=error";
  installPhase = ''touch "$out"'';
}
