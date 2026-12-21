#!/usr/bin/env bash
# Explicit, temporary executable-builder setup. Run as root only after opting in.
# Build QEMU from the lock's Nixpkgs: legacyPackages.x86_64-linux.pkgsStatic.qemu-user.
set -euo pipefail
handler=/proc/sys/fs/binfmt_misc/imvk-aarch64
case "${1:-}" in
  register)
    interpreter=$(realpath "${2:?Pass the pinned static qemu-aarch64 executable}")
    case "$interpreter" in
      /nix/store/*/bin/qemu-aarch64) ;;
      *) echo "Expected a pinned Nix-store qemu-aarch64 executable" >&2; exit 2 ;;
    esac
    test -x "$interpreter"
    test ! -e "$handler"
    # Match 64-bit little-endian AArch64 ET_EXEC and ET_DYN ELF files. F keeps
    # the static interpreter open across Nix chroots; no setuid/credential flag.
    # binfmt_misc requires textual \\xNN escapes, not embedded NUL bytes.
    # Keep the magic in a %s argument so printf cannot interpret its escapes.
    trap 'if [ -e "$handler" ]; then printf "%s\n" -1 > "$handler"; fi' ERR
    printf '%s%s%s\n' \
      ':imvk-aarch64:M::\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02\x00\xb7\x00:\xff\xff\xff\xff\xff\xff\xff\x00\xff\xff\xff\xff\xff\xff\xff\xff\xfe\xff\xff\xff:' \
      "$interpreter" ':F' > /proc/sys/fs/binfmt_misc/register
    contents=$(< "$handler")
    [[ "$contents" == *'magic 7f454c460201010000000000000000000200b700'* ]]
    cat "$handler"
    ;;
  remove)
    if [ -e "$handler" ]; then printf '%s\n' -1 > "$handler"; fi
    test ! -e "$handler"
    ;;
  *) echo "Usage: $0 register /nix/store/.../bin/qemu-aarch64 | remove" >&2; exit 2 ;;
esac
