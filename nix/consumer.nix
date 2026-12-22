{ stdenv, cmake, ninja, package, baseOnly ? false }:
stdenv.mkDerivation {
  pname = if baseOnly then "imvk-installed-base-consumer" else "imvk-installed-consumer";
  inherit (package) version;
  src = if baseOnly then ./tests/component-consumer else ./tests/consumer;
  nativeBuildInputs = [ cmake ninja ];
  buildInputs = [ package ];
  doCheck = true;
  checkPhase = "ctest --output-on-failure --no-tests=error";
  installPhase = ''touch "$out"'';
}
