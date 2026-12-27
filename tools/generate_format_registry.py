#!/usr/bin/env python3
"""Generate the offline imvk format vocabulary from a Vulkan vk.xml registry.

Run with the Vulkan-Headers v1.4.363 registry to reproduce FormatRegistry.inc.
Builds use the checked-in table and do not need Python or the XML registry.
"""

import argparse
import hashlib
import pathlib
import re
import xml.etree.ElementTree as ET


def generate(path):
    data = path.read_bytes()
    root = ET.fromstring(data)
    formats = {f.get("name"): f for f in root.findall("formats/format")}
    enums = {}
    for enum in root.findall("enums[@name='VkFormat']/enum"):
        enums[enum.get("name")] = enum.attrib
    for extension in root.findall("extensions/extension"):
        if extension.get("supported") == "disabled":
            continue
        for enum in extension.findall("require/enum[@extends='VkFormat']"):
            enums[enum.get("name")] = {"extnumber": extension.get("number"), **enum.attrib}
    for feature in root.findall("feature"):
        for enum in feature.findall("require/enum[@extends='VkFormat']"):
            enums[enum.get("name")] = enum.attrib

    def value(name):
        enum = enums[name]
        if "alias" in enum:
            return value(enum["alias"])
        if "value" in enum:
            return int(enum["value"], 0)
        assert enum.get("dir") != "-"
        return 1000000000 + (int(enum["extnumber"]) - 1) * 1000 + int(enum["offset"])

    def spec(channels, options):
        suffix = " | " + ", ".join(f"{k} = {v}" for k, v in sorted(options.items())) if options else ""
        return "<" + ", ".join(channels) + suffix + ">"

    def numeric(component):
        interpretation = component.get("numericFormat").lower()
        # SRGB applies its nonlinear encoding only to RGB. Some registry entries
        # (notably 3D ASTC) tag alpha SRGB as well; its channel meaning is UNORM.
        if component.get("name") == "A" and interpretation == "srgb":
            return "unorm"
        return interpretation

    def describe(name):
        if name == "VK_FORMAT_UNDEFINED":
            return "<undefined>"
        # Vendor encodings deliberately use the explicit-name operation.
        suffix = name.rsplit("_", 1)[-1]
        if suffix in tags and suffix not in {"KHR", "EXT"}:
            return ""
        f = formats[name]
        components = list(f.findall("component"))
        options = {}
        if f.get("compressed"):
            if name.startswith("VK_FORMAT_ASTC_"):
                scheme = "astc"
                options["block"] = "[" + f.get("blockExtent").replace(",", ", ") + "]"
            else:
                scheme = name.removeprefix("VK_FORMAT_").split("_UNORM")[0].split("_SNORM")[0].split("_SRGB")[0].split("_UFLOAT")[0].split("_SFLOAT")[0].lower()
                scheme = scheme.replace("etc2_r8g8b8a1", "etc2_rgba1").replace("etc2_r8g8b8a8", "etc2_rgba8").replace("etc2_r8g8b8", "etc2_rgb").replace("eac_r11g11", "eac_rg11")
            options["compression"] = scheme
            return spec([c.get("name").lower() + ": " + numeric(c) for c in components], options)

        def fields(spelling, selected, chroma):
            result = []
            index = 0
            for channel, bits in re.findall(r"([RGBADSXE])(\d+)", spelling):
                if channel in ("X", "E"):
                    result.append(f"{channel.lower()}: {'pad' if channel == 'X' else 'exponent'}{bits}")
                    continue
                component = selected[index]
                index += 1
                assert channel == component.get("name") and bits == component.get("bits"), name
                label = {"G": "y", "B": "cb", "R": "cr"}[channel] if chroma else channel.lower()
                result.append(f"{label}: {numeric(component)}{bits}")
            assert index == len(selected), name
            return result

        planes = f.findall("plane")
        spelling = name.removeprefix("VK_FORMAT_")
        if planes:
            groups = spelling.split("_")[:len(planes)]
            result = []
            for group, plane in zip(groups, planes):
                selected = [c for c in components if c.get("planeIndex") == plane.get("index")]
                plane_options = {}
                compatible = formats[plane.get("compatible")]
                if compatible.get("packed"):
                    plane_options["pack"] = compatible.get("packed")
                divisors = [plane.get("widthDivisor"), plane.get("heightDivisor")]
                if divisors != ["1", "1"]:
                    plane_options["subsample"] = "[" + ", ".join(divisors) + "]"
                result.append("plane" + spec(fields(group, selected, True), plane_options))
            return spec(result, {})
        if f.get("packed"):
            options["pack"] = f.get("packed")
        if f.get("blockExtent", "1,1,1") != "1,1,1":
            options["block"] = "[" + f.get("blockExtent").replace(",", ", ") + "]"
        chroma = bool(f.get("chroma")) and not any(c.get("name") == "A" for c in components)
        return spec(fields(spelling, components, chroma), options)

    tags = {tag.get("name") for tag in root.findall("tags/tag")}
    patch = next("".join(t.itertext()).rsplit(None, 1)[-1] for t in root.findall("types/type")
                 if t.findtext("name") == "VK_HEADER_VERSION" and t.get("api") != "vulkansc")
    complete = next("".join(t.itertext()) for t in root.findall("types/type")
                    if t.findtext("name") == "VK_HEADER_VERSION_COMPLETE" and t.get("api") != "vulkansc")
    major, minor = re.search(r"\(0,\s*(\d+),\s*(\d+),", complete).groups()
    lines = ["// Generated by tools/generate_format_registry.py; do not edit.",
             f"// Vulkan-Headers v{major}.{minor}.{patch} vk.xml; SPDX-License-Identifier: MIT",
             "// " + re.search(r"Copyright[^\n]+", root.findtext("comment")).group(),
             "// Registry SHA-256: " + hashlib.sha256(data).hexdigest()]
    descriptions = {}
    for name in ["VK_FORMAT_UNDEFINED", *formats]:
        description = describe(name)
        number = value(name)
        if description:
            assert description not in descriptions, (name, descriptions.get(description))
            descriptions[description] = name
        lines.append(f'IMVK_FORMAT({number}, "{name}", "{description}")')
    for name, enum in enums.items():
        if "alias" in enum:
            lines.append(f'IMVK_FORMAT_ALIAS({value(name)}, "{name}")')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1] / "lib/graph/IR/FormatRegistry.inc")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = generate(args.registry)
    if args.check:
        if args.output.read_text(encoding="utf-8") != result:
            raise SystemExit("format registry is stale")
    else:
        args.output.write_text(result, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
