"""Inspect every PE/COFF member and reject foreign ABIs or non-/MD runtimes."""
from pathlib import Path
import re
import struct
import subprocess
import sys


def require_amd64(data, label):
    if len(data) < 8:
        raise SystemExit(f"Truncated COFF object: {label}")
    # Both bigobj and short import records put Machine after their signature.
    offset = 6 if data[:4] == b"\x00\x00\xff\xff" else 0
    machine = struct.unpack_from("<H", data, offset)[0]
    if machine != 0x8664:
        raise SystemExit(f"Expected AMD64 COFF, got machine 0x{machine:04x}: {label}")


def inspect_binary(path, require_zero_timestamps=False):
    data = path.read_bytes()
    if data.startswith(b"!<arch>\n"):
        offset, members = 8, 0
        while offset < len(data):
            header = data[offset:offset + 60]
            if len(header) != 60 or header[58:60] != b"`\n":
                raise SystemExit(f"Malformed COFF archive: {path}")
            size = int(header[48:58].decode("ascii").strip())
            name = header[:16].decode("ascii").strip()
            body = data[offset + 60:offset + 60 + size]
            if len(body) != size:
                raise SystemExit(f"Truncated archive member: {path}({name})")
            if name not in {"/", "//"}:
                require_amd64(body, f"{path}({name})")
                timestamp_offset = 8 if body[:4] == b"\x00\x00\xff\xff" else 4
                if require_zero_timestamps and struct.unpack_from("<I", body, timestamp_offset)[0] != 0:
                    raise SystemExit(f"Non-reproducible COFF object timestamp: {path}({name})")
                members += 1
            offset += 60 + size + size % 2
        if not members:
            raise SystemExit(f"Archive has no COFF members: {path}")
    elif data.startswith(b"MZ"):
        if len(data) < 64:
            raise SystemExit(f"Truncated PE: {path}")
        offset = struct.unpack_from("<I", data, 0x3c)[0]
        if data[offset:offset + 4] != b"PE\x00\x00":
            raise SystemExit(f"Missing PE signature: {path}")
        require_amd64(data[offset + 4:], path)
    else:
        raise SystemExit(f"Expected PE or COFF archive: {path}")


def main():
    count = 0
    for root in map(Path, sys.argv[1:]):
        root = root.resolve()
        for file in sorted(root.rglob("*")):
            if not file.is_file():
                continue
            if file.suffix.lower() == ".a" or re.search(r"\.so(?:\.|$)", file.name):
                raise SystemExit(f"Unexpected Linux/GNU library: {file}")
            with file.open("rb") as stream:
                if stream.read(4) == b"\x7fELF":
                    raise SystemExit(f"Unexpected ELF file: {file}")
            if file.suffix.lower() not in {".lib", ".exe", ".dll"}:
                continue
            static_dependency = file.suffix.lower() == ".lib" and (
                file.name.startswith("imvk_") or file.name == "glfw3.lib")
            inspect_binary(file, require_zero_timestamps=static_dependency)
            relative = file.relative_to(root)
            data = subprocess.check_output(
                ["llvm-readobj", "--file-headers", "--coff-imports", "--coff-directives", str(relative)],
                cwd=root, text=True,
            )
            print(relative.as_posix(), data)
            lower = data.lower()
            for forbidden in ("libstdc++", "libgcc", "libwinpthread", "msvcrtd", "msvcprtd",
                              "ucrtbased", "vcruntime140d", "msvcp140d", "libcmt", "libcpmt",
                              "_iterator_debug_level=2", "runtimelibrary=mtd_", "runtimelibrary=mt_"):
                if forbidden in lower:
                    raise SystemExit(f"Unexpected runtime {forbidden}: {file}")
            # Import libraries contain no object CRT directives. The static
            # imvk and GLFW dependencies must carry real Release /MD flags.
            if (file.name.startswith("imvk_") or file.name == "glfw3.lib") and file.suffix.lower() == ".lib":
                if "msvcrt" not in lower and "runtimelibrary=md_dynamicrelease" not in lower:
                    raise SystemExit(f"No Release /MD directive in {file}")
            count += 1
    if not count:
        raise SystemExit("No PE/COFF artifacts were inspected")


if __name__ == "__main__":
    main()
