#!/usr/bin/env bash
set -euo pipefail
for file in nix/*.nix flake.nix; do
  nix-instantiate --parse "$file" >/dev/null
done
python3 -m py_compile nix/scripts/*.py
