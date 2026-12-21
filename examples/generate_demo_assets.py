"""Generate the default scene and texture in a build directory using stdlib."""

import argparse
import base64
import json
from pathlib import Path
import struct
import zlib


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="Build-tree asset output directory")
root = parser.parse_args().output
scene_dir = root / "Default" / "glTF"
scene_dir.mkdir(parents=True, exist_ok=True)
positions = [(-4, 0, 0), (4, 0, 0), (4, 8, 0), (-4, 8, 0)]
uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
indices = [0, 1, 2, 0, 2, 3]
data = b"".join(struct.pack("<3f", *position) for position in positions)
data += b"".join(struct.pack("<2f", *uv) for uv in uvs)
data += struct.pack("<6H", *indices)
model = {
    "asset": {"version": "2.0", "generator": "imvk generate_demo_assets.py"},
    "scene": 0,
    "scenes": [{"nodes": [0]}],
    "nodes": [{"mesh": 0}],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                                 "indices": 2, "material": 0}]}],
    "materials": [{"name": "Blue", "doubleSided": True,
                   "pbrMetallicRoughness": {"baseColorFactor": [0.15, 0.5, 0.9, 1],
                                            "metallicFactor": 0,
                                            "roughnessFactor": 0.7}}],
    "buffers": [{"byteLength": len(data), "uri":
                 "data:application/octet-stream;base64," +
                 base64.b64encode(data).decode("ascii")}],
    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48, "target": 34962},
                    {"buffer": 0, "byteOffset": 48, "byteLength": 32, "target": 34962},
                    {"buffer": 0, "byteOffset": 80, "byteLength": 12, "target": 34963}],
    "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                   "min": [-4, 0, 0], "max": [4, 8, 0]},
                  {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
                  {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}],
}
(scene_dir / "Default.gltf").write_bytes((json.dumps(model, indent=2) + "\n").encode("utf-8"))


def chunk(kind, payload):
    return (struct.pack(">I", len(payload)) + kind + payload +
            struct.pack(">I", zlib.crc32(kind + payload)))


rows = b""
for y in range(8):
    rows += b"\x00"  # PNG filter: none
    for x in range(8):
        rows += bytes((240, 160, 40, 255) if (x // 2 + y // 2) % 2 else
                      (30, 100, 210, 255))
png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">2I5B", 8, 8, 8, 6, 0, 0, 0))
png += chunk(b"IDAT", zlib.compress(rows, level=9))
png += chunk(b"IEND", b"")
(root / "image2.png").write_bytes(png)
