{ lib, runCommand, stdenv, python3, cmake, ninja, zip, llvmPackages_21, package, kind }:
runCommand "${package.pname}-dist-${package.version}" {
  nativeBuildInputs = [ python3 cmake ninja zip stdenv.cc llvmPackages_21.llvm ];
  passthru = { inherit package; };
} ''
  mkdir -p stage "$out"
  ${if kind == "sdk" then ''cp -RL ${package}/. stage/'' else ''
    cp -RL ${package}/bin ${package}/share stage/
  ''}
  chmod -R u+w stage
  ${lib.optionalString (kind == "sdk") ''
    cp -RL ${package.vkw}/include/. stage/include/
    cp -RL ${package.vkw}/lib/. stage/lib/
    mkdir -p stage/share/imvk/consumer
    cp ${./tests/consumer}/* stage/share/imvk/consumer/
    ${lib.optionalString package.enableMLIR ''
      cp -RL ${package.llvmMlirWindows}/. stage/
      python3 ${./scripts/mlir-relocate.py} stage
      mkdir -p stage/share/imvk/compiler-consumer
      cp ${./tests/mlir-consumer}/* stage/share/imvk/compiler-consumer/
    ''}
    ${lib.concatMapStringsSep "\n" (headers: ''
      cp -RL ${headers}/include/. stage/include/
      if [ -d ${headers}/share/cmake ]; then
        mkdir -p stage/share/cmake; cp -RL ${headers}/share/cmake/. stage/share/cmake/
      fi
    '') package.publicHeaders}
    # Boost's dev output also has configs for Linux compiled libraries. Only
    # the two header-only configs belong in this Windows development closure.
    for config in ${builtins.head package.publicHeaders}/lib/cmake/Boost-* ${builtins.head package.publicHeaders}/lib/cmake/boost_headers-*; do
      cp -RL "$config" stage/lib/cmake/
    done
  ''}
  mkdir -p stage/share/imvk/notices
  cp -RL ${package.notices}/. stage/share/imvk/notices/
  # Dependency copies retain the store's read-only modes too. Relocation edits
  # every imported config, including Boost configs copied after the first chmod.
  chmod -R u+w stage
  # Include the copied dependency closure, not just imvk's own archives.
  python3 ${./scripts/inspect-pe.py} stage > stage/share/imvk/build-info/pe-coff.txt
  python3 ${./scripts/portable.py} stage ${kind} ${package.version} \
    ${lib.escapeShellArgs (lib.concatMap (prefix: [ "--prefix" prefix ]) ([ (toString package) ] ++ package.portablePrefixes))}
  mv stage imvk-${kind}
  find imvk-${kind} -type d -exec chmod 755 {} +
  find imvk-${kind} -type f -exec chmod 644 {} +
  export TZ=UTC
  find imvk-${kind} -exec touch -h -t 198001010000 {} +
  find imvk-${kind} -type f | LC_ALL=C sort | zip -q -X "$out/imvk-${kind}-windows-x64.zip" -@
  cp imvk-${kind}/manifest.json "$out/manifest.json"
  # Exercise extraction and moved metadata without relying on stage paths.
  python3 ${./scripts/portable.py} --verify-archive "$out/imvk-${kind}-windows-x64.zip"
''
