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
# A small self-contained gallery with varied silhouettes and PBR materials.
import math
meshes, nodes, materials = [], [], []
chunks, views, accessors = [], [], []
def accessor(values, fmt, kind, component, target):
    offset = sum(map(len, chunks))
    padding = (-offset) % 4
    chunks.append(bytes(padding))
    offset += padding
    payload = b"".join(struct.pack(fmt, *v) for v in values)
    views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(payload), "target": target})
    chunks.append(payload)
    record = {"bufferView": len(views)-1, "componentType": component, "count": len(values), "type": kind}
    if kind == "VEC3":
        record.update(min=[min(v[i] for v in values) for i in range(3)], max=[max(v[i] for v in values) for i in range(3)])
    accessors.append(record)
    return len(accessors)-1

def mesh(name, positions, uvs, indices, color, metallic=.0, roughness=.5, emission=0):
    material = len(materials)
    materials.append({"name": name, "doubleSided": True,
        "emissiveFactor": [emission]*3,
        "pbrMetallicRoughness": {"baseColorFactor": [*color, 1], "metallicFactor": metallic, "roughnessFactor": roughness}})
    position = accessor(positions, "<3f", "VEC3", 5126, 34962)
    uv = accessor(uvs, "<2f", "VEC2", 5126, 34962)
    index = accessor([(i,) for i in indices], "<I", "SCALAR", 5125, 34963)
    meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": position, "TEXCOORD_0": uv}, "indices": index, "material": material}]})
    nodes.append({"name": name, "mesh": len(meshes)-1})

def box(name, center, size, color, **material):
    p, uv, ids = [], [], []
    corners = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
    for face in [(0,3,2,1),(4,5,6,7),(0,4,7,3),(1,2,6,5),(0,1,5,4),(3,7,6,2)]:
        base=len(p)
        p.extend([tuple(center[i]+corners[c][i]*size[i]/2 for i in range(3)) for c in face])
        uv.extend([(0,0),(1,0),(1,1),(0,1)])
        ids.extend([base,base+1,base+2,base,base+2,base+3])
    mesh(name,p,uv,ids,color,**material)

def parametric(name, center, radius, color, ring=False, **material):
    p,uv,ids=[],[],[]
    for y in range(25):
        v=y/24
        for x in range(49):
            u=x/48
            a=u*2*math.pi
            b=v*(2*math.pi if ring else math.pi)
            if ring:
                point=((radius+.22*math.cos(b))*math.cos(a),(radius+.22*math.cos(b))*math.sin(a),.22*math.sin(b))
            else:
                point=(radius*math.sin(b)*math.cos(a),radius*math.cos(b),radius*math.sin(b)*math.sin(a))
            p.append(tuple(center[i]+point[i] for i in range(3)))
            uv.append((u,v))
    for y in range(24):
        for x in range(48):
            i=y*49+x
            ids.extend([i,i+49,i+1,i+1,i+49,i+50])
    mesh(name,p,uv,ids,color,**material)

box("Obsidian floor",(0,-.3,0),(20,.5,16),(.025,.04,.07),metallic=.6,roughness=.3)
box("Display frame",(0,2.75,1.8),(6.4,3.9,.25),(.025,.035,.06),metallic=.8)
for i in range(5):
    x=(i-2)*2.5
    box("Plinth",(x,.3,-1),(1.8,.6,1.8),(.08,.1,.15),metallic=.4)
    parametric("Material sphere",(x,1.45,-1),.85,(.1+.18*i,.65-.1*i,.9-.13*i),metallic=i/4,roughness=.12+.15*i)
parametric("Neon ring",(-5,3.5,0),1.6,(.1,.8,1),ring=True,metallic=.8,roughness=.15,emission=1)
for i in range(4):
    # Separate the columns by 4 cm: no overlapping coplanar side faces.
    box("Warm steps",(4.5+i*1.04,.4+i*.4,-3),(1,.8+i*.8,1.5),(.9,.18+.12*i,.06),metallic=.7,roughness=.2)
    box("Light strip",(0,.01,-4+i*2.7),(15,.03,.04),(.1,.8,1),emission=1)
data=b"".join(chunks)
model={"asset":{"version":"2.0","generator":"imvk Neon Workshop"},"scene":0,
    "scenes":[{"nodes":list(range(len(nodes)))}],"nodes":nodes,"meshes":meshes,"materials":materials,
    "buffers":[{"byteLength":len(data),"uri":"data:application/octet-stream;base64,"+base64.b64encode(data).decode("ascii")}],
    "bufferViews":views,"accessors":accessors}
(scene_dir / "Default.gltf").write_bytes((json.dumps(model, indent=2)+"\n").encode("utf-8"))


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
