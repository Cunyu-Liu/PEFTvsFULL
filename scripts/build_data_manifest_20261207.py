#!/usr/bin/env python3
"""Build deterministic SHA-256 manifests for the four core RNA task datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path

TASK_PATHS = {
    "modification": "beacon_raw/modification",
    "mrl": "beacon_raw/mean-ribosome-loading",
    "secondary-structure": "beacon_raw/secondary-structure",
    "crispr-off-target": "beacon_raw/crispr-off-target",
}
FAMILY_FILES = {
    "modification": "family_splits/modification.parquet",
    "mrl": "family_splits/mrl.parquet",
    "secondary-structure": "family_splits/secondary-structure.parquet",
    "crispr-off-target": "family_splits/crispr-off-target.parquet",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_tree(root: Path) -> dict:
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        files.append({
            "path": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    canonical = "".join(
        f"{row['path']}\0{row['bytes']}\0{row['sha256']}\n" for row in files
    ).encode()
    return {
        "root": str(root),
        "file_count": len(files),
        "total_bytes": sum(row["bytes"] for row in files),
        "tree_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    tasks = {}
    for task, relative in TASK_PATHS.items():
        root = data_root / relative
        if not root.is_dir():
            raise FileNotFoundError(root)
        tasks[task] = {"random": manifest_tree(root)}
        family = data_root / FAMILY_FILES[task]
        if not family.is_file():
            raise FileNotFoundError(family)
        tasks[task]["family"] = {
            "root": str(family),
            "file_count": 1,
            "total_bytes": family.stat().st_size,
            "tree_sha256": sha256_file(family),
            "files": [{
                "path": family.name,
                "bytes": family.stat().st_size,
                "sha256": sha256_file(family),
            }],
        }
    payload = {
        "schema": "rra_data_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "data_root": str(data_root),
        "tasks": tasks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.output)
    print(json.dumps({
        "output": str(args.output),
        "tasks": {
            task: {
                "random_tree_sha256": value["random"]["tree_sha256"],
                "random_files": value["random"]["file_count"],
                "family_sha256": value["family"]["tree_sha256"],
            }
            for task, value in tasks.items()
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
