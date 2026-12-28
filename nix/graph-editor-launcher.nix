{ lib, writeShellScriptBin, git, nixVulkan, editor ? null }:

writeShellScriptBin "graph-editor" ''
  set -euo pipefail
  ${if editor != null then ''
    editor=${lib.escapeShellArg "${editor}/bin/graph_editor"}
  '' else ''
    editor="''${IMVK_GRAPH_EDITOR_BIN:-}"
    if [[ -z "$editor" ]]; then
      if ! root="$(${git}/bin/git rev-parse --show-toplevel 2>/dev/null)"; then
        echo 'graph-editor: run from the checkout or set IMVK_GRAPH_EDITOR_BIN to the local executable.' >&2
        exit 1
      fi
      editor="$root/.plan/build/tools-debug/tools/graph_editor/graph_editor"
    fi
  ''}
  if [[ ! -x "$editor" ]]; then
    printf 'graph-editor: executable not found: %s\n' "$editor" >&2
    ${lib.optionalString (editor == null) ''
      echo 'Build with cmake --preset tools-debug && cmake --build --preset tools-debug, or set IMVK_GRAPH_EDITOR_BIN.' >&2
    ''}
    exit 127
  fi

  ${lib.optionalString (editor == null) ''
    # CMake puts development data at the build root, while the executable is
    # under tools/graph_editor. Preserve explicit runtime asset overrides.
    if [[ -z "''${IMVK_ASSET_ROOT:-}" ]]; then
      assets="''${editor%/*}/../../share/imvk"
      if [[ -d "$assets" ]]; then
        export IMVK_ASSET_ROOT="$assets"
      fi
    fi
  ''}

  wrapper="''${IMVK_VULKAN_WRAPPER:-auto}"
  if [[ "$wrapper" == auto ]]; then
    if [[ -e /etc/NIXOS ]]; then
      wrapper=native
    else
      wrapper=mesa
    fi
  fi
  case "$wrapper" in
    native) exec "$editor" "$@" ;;
    mesa) exec ${nixVulkan}/bin/nixVulkanIntel "$editor" "$@" ;;
    *) exec "$wrapper" "$editor" "$@" ;;
  esac
''
