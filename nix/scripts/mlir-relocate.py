"""Validate the self-contained Windows MLIR dependency-probe prefix."""
import argparse
from pathlib import Path
import re
import stat

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("prefix", type=Path)
args = parser.parse_args()
root = args.prefix.resolve()

# LLVM 21 retains the build-tree lit default when LLVM_INSTALL_UTILS is OFF.
# This distribution contains libraries and probe tools; lit is a host input.
config = root / "lib/cmake/llvm/LLVMConfig.cmake"
text = config.read_text()
text, count = re.subn(r'^set\(LLVM_DEFAULT_EXTERNAL_LIT "[^"\n]*"\)$',
                      'set(LLVM_DEFAULT_EXTERNAL_LIT "")', text, flags=re.M)
if count != 1:
    raise SystemExit("Expected exactly one LLVM_DEFAULT_EXTERNAL_LIT setting")
config.chmod(config.stat().st_mode | stat.S_IWUSR)
config.write_text(text)

for path in root.rglob("*"):
    if path.is_symlink():
        raise SystemExit(f"Nonportable symlink: {path}")
    if path.suffix == ".cmake":
        text = path.read_text()
        # Ignore comments (including upstream documentation URLs).
        active = "\n".join(line for line in text.splitlines()
                           if not line.lstrip().startswith("#"))
        if "/nix/store/" in active or re.search(r'[";=]/build/', active):
            raise SystemExit(f"Nonportable CMake metadata: {path}")
