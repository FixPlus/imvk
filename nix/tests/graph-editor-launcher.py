"""Exercise launcher boundaries without a GPU, including the packaged assets."""

import json
import os
from pathlib import Path
import subprocess
import sys

launcher, packaged_launcher = sys.argv[1:]
scratch = Path.cwd() / ".plan"
checkout = scratch / "checkout with spaces"
checkout.mkdir(parents=True)
subprocess.run(["git", "init", "-q", str(checkout)], check=True)
subdir = checkout / "subdirectory"
subdir.mkdir()
editor = checkout / ".plan/build/tools-debug/tools/graph_editor/graph_editor"
editor.parent.mkdir(parents=True)
assets = editor.parents[2] / "share/imvk"
assets.mkdir(parents=True)
editor.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
keys = ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "LD_LIBRARY_PATH", "VK_LAYER_PATH", "IMVK_TEST_WRAPPED", "IMVK_ASSET_ROOT")
print(json.dumps({"args": sys.argv[1:], "env": {key: os.environ.get(key) for key in keys}}))
sys.exit(42 if "--fail" in sys.argv else 0)
''')
editor.chmod(0o755)
env = dict(os.environ)
for key in ("IMVK_GRAPH_EDITOR_BIN", "IMVK_VULKAN_WRAPPER", "IMVK_ASSET_ROOT", "VK_ICD_FILENAMES",
            "VK_DRIVER_FILES", "LD_LIBRARY_PATH", "VK_LAYER_PATH", "IMVK_TEST_WRAPPED"):
    env.pop(key, None)
args = ["--scene", "scene with spaces/model.gltf", "", "--literal=$HOME"]


def run(extra, cwd=subdir, arguments=args):
    result = subprocess.run([launcher, *arguments], cwd=cwd,
                            env=env | extra, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["args"] == arguments, output
    return output["env"]


# Resolve the checkout from a subdirectory; preserve explicit driver settings.
settings = {key: "sentinel" for key in ("VK_DRIVER_FILES", "LD_LIBRARY_PATH", "VK_LAYER_PATH", "IMVK_ASSET_ROOT")}
native = run(settings | {"IMVK_VULKAN_WRAPPER": "native"})
assert all(native[key] == value for key, value in settings.items()), native

# A binary override works outside Git, including paths and arguments with spaces.
local = run({"IMVK_VULKAN_WRAPPER": "native", "IMVK_GRAPH_EDITOR_BIN": str(editor)}, cwd=scratch)
assert Path(local["IMVK_ASSET_ROOT"]).resolve() == assets, local
mesa = run({"IMVK_VULKAN_WRAPPER": "mesa"})
assert mesa["VK_ICD_FILENAMES"] and mesa["VK_LAYER_PATH"], mesa
assert mesa["LD_LIBRARY_PATH"], mesa
automatic = run({})
assert automatic == (run({"IMVK_VULKAN_WRAPPER": "native"})
                     if Path("/etc/NIXOS").exists() else mesa), automatic

wrapper = scratch / "custom wrapper"
wrapper.write_text(f"#!{sys.executable}\n" + '''
import os, sys
os.environ["IMVK_TEST_WRAPPED"] = "yes"
os.execv(sys.argv[1], sys.argv[1:])
''')
wrapper.chmod(0o755)
assert run({"IMVK_VULKAN_WRAPPER": str(wrapper)})["IMVK_TEST_WRAPPED"] == "yes"
failed = subprocess.run([launcher, "--fail"], cwd=subdir,
                        env=env | {"IMVK_VULKAN_WRAPPER": str(wrapper)}, capture_output=True)
assert failed.returncode == 42, failed
missing = subprocess.run([launcher], cwd=scratch, text=True, capture_output=True,
                         env=env | {"IMVK_GRAPH_EDITOR_BIN": str(scratch / "missing")})
assert missing.returncode == 127 and "tools-debug" in missing.stderr, missing

# The real packaged launcher ignores the development executable override and
# finds installed assets even when run outside the source/build directory.
subprocess.run([packaged_launcher, "--check-assets"], cwd=scratch, check=True,
               env=env | {"IMVK_VULKAN_WRAPPER": "native", "IMVK_GRAPH_EDITOR_BIN": "/missing"})
print("Launcher paths, arguments, driver selection, exit status, and packaged assets passed.")
