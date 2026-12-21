#!/usr/bin/env bash
# Run inside an existing Nix environment, with locked clean sources.
set -euo pipefail
nix_options=()
if [ "${1:-}" = --impure ]; then
  nix_options+=(--impure)
  shift
fi
if [ "$#" -eq 0 ]; then
  echo "Usage: $0 [--impure] FLAKE-OUTPUT [FLAKE-OUTPUT ...]" >&2
  exit 2
fi
for output in "$@"; do
  first=$(nix build "${nix_options[@]}" "$output" --no-link --print-out-paths)
  before=$(nix hash path "$first")
  # --rebuild asks the daemon to rebuild; a cache hit is not evidence.
  nix build "${nix_options[@]}" "$output" --no-link --rebuild -L
  after=$(nix hash path "$first")
  printf '%s\t%s\t%s\n' "$output" "$before" "$after"
  test "$before" = "$after"
done
