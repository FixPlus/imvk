"""Inventory a finished Nix-store SDK/tools package after stripping and wrapping."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
metadata = json.loads((root / "share/imvk/build-info/source.json").read_text())
destination = root / "share/imvk/manifest.json"
files = sorted((p for p in root.rglob("*") if p.is_file() and p != destination),
               key=lambda p: p.relative_to(root).as_posix())
propagated = root / "nix-support/propagated-build-inputs"
manifest = {
    "project": "imvk", "kind": metadata["pname"],
    "version": metadata["version"], "target": metadata["target"],
    "configuration": metadata["configuration"], "build": metadata,
    "nix_dependencies": propagated.read_text().split() if propagated.exists() else [],
    "external_requirements": (["Vulkan 1.3 driver", "GLFW-compatible display"]
                              if metadata["pname"] == "imvk-tools" else []),
    "sha256": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in files},
}
destination.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print(f"Recorded {len(files)} installed files for {metadata['target']}")
