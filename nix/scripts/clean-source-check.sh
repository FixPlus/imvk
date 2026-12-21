#!/usr/bin/env bash
# Create a disposable committed source for testing uncommitted migration work.
# This never commits or stages changes in the user's repository.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
destination="$root/build/clean-source-$(date +%s)"
mkdir -p "$root/build/nix-logs"
git clone --no-hardlinks --no-checkout "$root" "$destination"
git -C "$destination" checkout --detach HEAD
rsync -a --exclude=.git --exclude=/build\* --exclude=/assets \
  --exclude=/.idea --exclude=/.vscode \
  --exclude=/examples/external/imgui \
  --exclude=/examples/external/imgui-node-editor \
  --exclude=/examples/external/tinygltf \
  "$root/" "$destination/"
git -C "$destination" submodule update --init --recursive
git -C "$destination" add .
git -C "$destination" -c user.name='Migration validation' \
  -c user.email='validation@localhost' commit -m 'Disposable migration validation snapshot'
printf '%s\n' "$destination" > "$root/build/nix-logs/clean-source-location.txt"
nix flake check "git+file://$destination?submodules=1" --all-systems --no-build
nix build "git+file://$destination?submodules=1#imvk" \
  "git+file://$destination?submodules=1#imvk-examples" --no-link -L
