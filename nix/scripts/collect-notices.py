"""Copy full notices from locked source trees/archives, without unpacking code."""
import fnmatch
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile


def selected(name, patterns):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def contents(entry):
    source = Path(entry["source"])
    if source.is_dir():
        found = set()
        for pattern in entry["patterns"]:
            for path in source.glob(pattern):
                found.update(p for p in ([path] if path.is_file() else path.rglob("*")) if p.is_file())
        return [(p.relative_to(source).as_posix(), p.read_bytes()) for p in sorted(found)]
    if tarfile.is_tarfile(source):
        # Stream to the requested notice rather than decompressing/indexing an
        # entire Boost source archive. This also keeps emulated builders usable.
        with tarfile.open(source, mode="r|*") as archive:
            found = []
            archive_root = None
            exact = set(entry["patterns"])
            stop_after_matches = not any(any(c in p for c in "*?[") for p in exact)
            for index, member in enumerate(archive):
                parts = PurePosixPath(member.name).parts
                if index == 0 and (member.isdir() or len(parts) > 1):
                    archive_root = parts[0]
                if not member.isfile():
                    continue
                name = str(PurePosixPath(*(parts[1:] if archive_root == parts[0] else parts)))
                if selected(name, entry["patterns"]):
                    found.append((name, archive.extractfile(member).read()))
                    exact.discard(name)
                    if stop_after_matches and not exact:
                        break
            return found
    text = source.read_text()
    if entry.get("section") == "stb":
        start = text.rfind("ALTERNATIVE A - MIT License")
        if start < 0:
            raise SystemExit(f"Missing embedded stb license: {source}")
        text = text[start:]
    elif entry.get("section") == "first-comment":
        start = text.find("/*")
        end = text.find("*/", start)
        if start < 0 or end < 0:
            raise SystemExit(f"Missing embedded attribution: {source}")
        text = text[start:end + 2] + "\n"
    return [(entry.get("filename", source.name), text.encode())]


def main():
    entries = json.loads(Path(sys.argv[1]).read_text())
    root = Path(sys.argv[2])
    inventory = []
    for entry in entries:
        output = root / entry["name"]
        matches = contents(entry)
        if not matches:
            raise SystemExit(f"No source license matched for {entry['name']}: {entry['patterns']}")
        hashes = {}
        for name, data in matches:
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise SystemExit(f"Unsafe source license name: {name}")
            path = output / str(relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        inventory.append({"name": entry["name"], "version": entry["version"],
                          "revision": entry.get("revision"), "files": hashes})
    root.mkdir(parents=True, exist_ok=True)
    (root / "sources.json").write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
