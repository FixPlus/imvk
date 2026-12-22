#!/usr/bin/env python3
"""Pinned first-party C++ formatting; use --write for local repair."""
import argparse
import pathlib
import subprocess

p = argparse.ArgumentParser()
p.add_argument("--formatter", default="clang-format")
p.add_argument("--write", action="store_true")
a = p.parse_args()
version = subprocess.check_output([a.formatter, "--version"], text=True)
if "version 19.1.7" not in version:
    raise SystemExit("Formatting requires clang-format 19.1.7; got " + version.strip())
root = pathlib.Path(__file__).resolve().parents[2]
files = sorted(p for directory in ("include", "lib", "tests", "benchmarks", "tools")
               for p in (root / directory).rglob("*") if p.suffix in (".hpp", ".cpp", ".h"))
subprocess.run([a.formatter, *(["-i"] if a.write else ["--dry-run", "--Werror"]),
                *map(str, files)], check=True)
