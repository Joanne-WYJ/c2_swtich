"""Verify the original frozen ZIP, the inherited source hashes, and release files."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from run_experiment import SOURCE_SHA256, digest, read, write


def archive_entries(archive_path, source_tree=None):
    if digest(archive_path) != SOURCE_SHA256:
        raise ValueError("Original ZIP SHA-256 mismatch")
    with zipfile.ZipFile(archive_path) as zf:
        if (bad := zf.testzip()) is not None:
            raise ValueError(f"ZIP CRC mismatch: {bad}")
        archived = {entry.filename: hashlib.sha256(zf.read(entry)).hexdigest()
                    for entry in zf.infolist() if not entry.is_dir()}
        inherited = json.loads(zf.read("audit1019.json"))["hashes"]
        bad_legacy = [name for name, expected in inherited.items() if archived.get(name) != expected]
        if bad_legacy:
            raise ValueError(f"Legacy source fingerprints differ: {bad_legacy}")
        if source_tree:
            expanded = {path.relative_to(source_tree).as_posix(): digest(path)
                        for path in source_tree.rglob("*") if path.is_file()}
            mismatches = [name for name in sorted(archived.keys() | expanded.keys())
                          if archived.get(name) != expanded.get(name)]
            if mismatches:
                raise ValueError(f"Expanded tree differs from the source ZIP: {mismatches}")
    return dict(archive_sha256=SOURCE_SHA256, files=len(archived),
                python_files=sum(name.endswith(".py") for name in archived),
                inherited_fingerprints=len(inherited), changed_inherited=bad_legacy,
                expanded_tree_checked=source_tree is not None, sha256=archived)


def verify_list(root, manifest):
    hashes = read(manifest)["sha256"]
    bad = []
    for rel, expected in hashes.items():
        path = root / rel
        if not path.is_file() or digest(path) != expected:
            bad.append(rel)
    if bad:
        raise ValueError(f"Release files missing or different: {bad}")
    return len(hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--tree", type=Path)
    parser.add_argument("--manifest", type=Path, help="Also check release files relative to the manifest")
    parser.add_argument("--write-source-manifest", type=Path)
    args = parser.parse_args()
    result = archive_entries(args.frozen, args.tree)
    if args.write_source_manifest:
        write(args.write_source_manifest, result)
    print(json.dumps({key: value for key, value in result.items() if key != "sha256"}))
    if args.manifest:
        files = verify_list(args.manifest.parent, args.manifest)
        print(f"Verified {files} release files.")


if __name__ == "__main__":
    main()
