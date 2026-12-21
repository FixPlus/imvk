{ stdenv, cmake, ninja, package }:
stdenv.mkDerivation {
  pname = "imvk-installed-consumer";
  inherit (package) version;
  src = ./tests/consumer;
  nativeBuildInputs = [ cmake ninja ];
  buildInputs = [ package ];
  doCheck = true;
  checkPhase = "ctest --output-on-failure --no-tests=error";
  installPhase = ''touch "$out"'';
}
