{ runCommand, python3, git, launcher, packagedLauncher }:

runCommand "imvk-graph-editor-launcher-check" {
  nativeBuildInputs = [ python3 git ];
} ''
  python3 ${./graph-editor-launcher.py} \
    ${launcher}/bin/graph-editor ${packagedLauncher}/bin/graph-editor
  touch "$out"
''
