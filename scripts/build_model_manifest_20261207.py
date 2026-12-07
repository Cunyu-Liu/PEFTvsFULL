#!/usr/bin/env python3
"""Build SHA-256 and license manifest for core RNA-LM checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path

MODELS = [
    ("RNA-Sc-30M", "/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/weights/RNA-Sc-30M_s17/ckpt_nt1900121822_step202784.pt", "user-controlled derived research asset"),
    ("RNA-Sc-100M", "/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/weights/RNA-Sc-100M_s17/ckpt_nt1900122218_step202784.pt", "user-controlled derived research asset"),
    ("RNA-Sc-300M", "/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/weights/RNA-Sc-300M_s17/ckpt_nt1900122218_step202784.pt", "user-controlled derived research asset"),
    ("RiNALMo-micro", "/root/hf_home/models/multimolecule--rinalmo-micro/snapshots/main/model.safetensors", "AGPL-3.0 (multimolecule port); upstream weights CC-BY-4.0"),
    ("RiNALMo-mega", "/root/hf_home/models/multimolecule--rinalmo-mega/snapshots/main/model.safetensors", "AGPL-3.0 (multimolecule port); upstream weights CC-BY-4.0"),
    ("RiNALMo-650M", "/root/hf_home/models/multimolecule--rinalmo-giga/snapshots/main/model.safetensors", "AGPL-3.0 (multimolecule port); upstream weights CC-BY-4.0"),
    ("RNA-FM", "/root/hf_home/models/multimolecule--rnafm/snapshots/main/model.safetensors", "AGPL-3.0 (multimolecule port); public release review required"),
    ("ERNIE-RNA", "/root/hf_home/models/multimolecule--ernierna/snapshots/main/model.safetensors", "AGPL-3.0 (multimolecule port); public release review required"),
    ("SpliceBERT", "/root/hf_home/models/multimolecule--splicebert/snapshots/main/model.safetensors", "AGPL-3.0 (multimolecule port); upstream BSD-3-Clause"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = []
    for model_id, raw_path, license_note in MODELS:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        resolved = path.resolve()
        models.append({
            "model_id": model_id,
            "path": str(path),
            "resolved_path": str(resolved),
            "bytes": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
            "license_note": license_note,
        })
    payload = {
        "schema": "rra_model_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "models": models,
        "release_blockers": "See asset_license_audit_20261207.md; no public weight release until cleared.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.output)
    print(json.dumps({
        "output": str(args.output),
        "models": {row["model_id"]: {"bytes": row["bytes"], "sha256": row["sha256"]} for row in models},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
