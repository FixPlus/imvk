"""Relocate a known SDK closure, check imports, and hash portable release files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile


def files(root):
    return sorted((p for p in root.rglob("*") if p.is_file() and p != root / "manifest.json"),
                  key=lambda p: p.relative_to(root).as_posix())


def verify_cmake(root):
    # Compiler-enabled configuration satisfies LLVM's C/Threads probes. This
    # checks imported paths only; actual MSVC-ABI cross/native linking is a
    # separate installed-consumer gate.
    source = r'''
cmake_minimum_required(VERSION 3.25)
project(portable_sdk_metadata LANGUAGES C CXX)
set(CMAKE_SYSTEM_NAME Windows)
find_package(imvk 0.1 CONFIG REQUIRED)
foreach(target imvk::imvk imvk::utils imvk::base imvk::graphics imvk::copy imvk::graph vkw::vkwrt Boost::headers Vulkan::Headers)
  if(NOT TARGET ${target})
    message(FATAL_ERROR "Missing target ${target}")
  endif()
endforeach()
if(TARGET imvk::graph_ir)
  foreach(target MLIRIR MLIRParser MLIRPass MLIRFuncDialect MLIRArithDialect LLVMSupport)
    if(NOT TARGET ${target})
      message(FATAL_ERROR "Missing compiler dependency ${target}")
    endif()
  endforeach()
endif()
get_property(imported_targets DIRECTORY PROPERTY IMPORTED_TARGETS)
list(LENGTH imported_targets imported_count)
foreach(target IN LISTS imported_targets)
  get_target_property(configurations ${target} IMPORTED_CONFIGURATIONS)
  set(properties INTERFACE_INCLUDE_DIRECTORIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
      INTERFACE_LINK_DIRECTORIES INTERFACE_LINK_LIBRARIES IMPORTED_LOCATION IMPORTED_IMPLIB)
  foreach(configuration IN LISTS configurations)
    string(TOUPPER "${configuration}" configuration)
    list(APPEND properties IMPORTED_LOCATION_${configuration} IMPORTED_IMPLIB_${configuration}
        IMPORTED_LINK_INTERFACE_LIBRARIES_${configuration})
  endforeach()
  foreach(property IN LISTS properties)
    get_target_property(paths ${target} ${property})
    if(paths)
      foreach(path IN LISTS paths)
        if(IS_ABSOLUTE "${path}")
          cmake_path(IS_PREFIX CMAKE_PREFIX_PATH "${path}" NORMALIZE inside_sdk)
          if(NOT inside_sdk OR NOT EXISTS "${path}")
            message(FATAL_ERROR "Missing or external ${target} ${property}: ${path}")
          endif()
        elseif(path MATCHES "/nix/store/")
          message(FATAL_ERROR "Nonportable ${target} ${property}: ${path}")
        elseif(path MATCHES "^[A-Za-z0-9_]+::[A-Za-z0-9_:]+$" AND NOT TARGET "${path}")
          message(FATAL_ERROR "Unresolved dependency ${target} ${property}: ${path}")
        endif()
      endforeach()
    endif()
  endforeach()
endforeach()
message(STATUS "Verified ${imported_count} imported targets and their exported paths")
'''
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "source"
        src.mkdir()
        (src / "CMakeLists.txt").write_text(source)
        subprocess.run(["cmake", "-S", str(src), "-B", str(Path(tmp) / "build"), "-G", "Ninja",
                        f"-DCMAKE_PREFIX_PATH={root.resolve()}",
                        "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF",
                        "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF"], check=True)


def verify(root):
    if any(p.is_symlink() for p in root.rglob("*")):
        raise SystemExit("Archive contains symlinks")
    manifest = json.loads((root / "manifest.json").read_text())
    actual = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files(root)}
    if manifest["sha256"] != actual:
        raise SystemExit("Archive manifest does not match extracted files")
    for path in root.rglob("*.cmake"):
        text = path.read_text()
        active = "\n".join(line for line in text.splitlines()
                           if not line.lstrip().startswith("#"))
        # Upstream helper comments contain documentation URLs such as
        # learn.microsoft.com/.../cpp/build/reference. They are not paths.
        if "/nix/store/" in active or re.search(
                r"(?<![A-Za-z0-9_./-])/(?:build|tmp/nix-build-[^/]+)/", active):
            raise SystemExit(f"Nonportable CMake metadata: {path}")
    if manifest["kind"] == "sdk":
        verify_cmake(root)


def relocate(root, prefixes):
    for path in root.rglob("*.cmake"):
        text = path.read_text()
        depth = len(path.parent.relative_to(root).parts)
        relative = "/".join([".."] * depth) or "."
        # Only prefixes whose actual development closure was copied may move.
        # An unknown store dependency is an error, never a hidden missing file.
        for prefix in sorted(set(prefixes), key=len, reverse=True):
            text = text.replace(prefix, "${_IMVK_PORTABLE_PREFIX}")
        if path.name == "boost_headers-config.cmake":
            # Nix's split Boost output computes includes via ../<hash>-dev.
            # It is one prefix in this archive; retain upstream target logic.
            text = re.sub(r'get_filename_component\(_BOOST_INCLUDEDIR[^\n]*',
                          'set(_BOOST_INCLUDEDIR "${_IMVK_PORTABLE_PREFIX}/include")', text)
        path.write_text(f'get_filename_component(_IMVK_PORTABLE_PREFIX "${{CMAKE_CURRENT_LIST_DIR}}/{relative}" ABSOLUTE)\n' + text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?")
    parser.add_argument("kind", nargs="?", choices=["sdk", "tools", "tests"])
    parser.add_argument("version", nargs="?")
    parser.add_argument("--prefix", action="append", default=[])
    parser.add_argument("--verify-archive")
    args = parser.parse_args()
    if args.verify_archive:
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(args.verify_archive) as archive:
                for item in archive.infolist():
                    path = Path(item.filename)
                    if path.is_absolute() or ".." in path.parts or (item.external_attr >> 16) & 0o170000 == 0o120000:
                        raise SystemExit(f"Unsafe archive member: {item.filename}")
                archive.extractall(tmp)
            roots = list(Path(tmp).iterdir())
            if len(roots) != 1 or not roots[0].is_dir():
                raise SystemExit("Expected one archive root directory")
            verify(roots[0])
        return
    if not all((args.root, args.kind, args.version)):
        parser.error("root, kind and version are required")
    root = Path(args.root)
    relocate(root, args.prefix)
    metadata = root / "share/imvk/build-info/source.json"
    build = json.loads(metadata.read_text()) if metadata.is_file() else {}
    manifest = {
        "project": "imvk", "version": args.version, "kind": args.kind,
        "target": "x86_64-pc-windows-msvc", "configuration": "Release", "crt": "/MD",
        "build": build,
        "sources": {
            "imvk": build.get("imvk", "uncommitted-source"),
            "vkw": "abd326e2bf37783e767713b513c90dc729f3742f",
            "nixpkgs": "a349d4b3ce421fa2a68b233bf13609665ebf0884",
            "glslang": "310946e383036c510170fa18f11e69b5a78178de",
        },
        "external_requirements": ["Windows x64", "Visual C++ 2015-2022 Redistributable x64 (/MD)"]
            + (["Vulkan 1.3 driver and loader", "Interactive desktop"] if args.kind == "tools" else []),
        "sha256": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in files(root)},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    verify(root)


if __name__ == "__main__":
    main()
