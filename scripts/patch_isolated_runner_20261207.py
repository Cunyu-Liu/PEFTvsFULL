#!/usr/bin/env python3
"""Apply the isolated-runner patches required by the 2026-12-07 protocol."""
from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if old not in text:
        raise RuntimeError(f"expected patch target not found in {path}: {old[:80]!r}")
    if text.count(old) != 1:
        raise RuntimeError(f"patch target is not unique in {path}: {old[:80]!r}")
    path.write_text(text.replace(old, new, 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("code_root", type=Path)
    args = ap.parse_args()
    root = args.code_root.resolve()
    ledger = root / "rnafteval" / "ledger.py"
    ssp = root / "rnafteval" / "finetune_ssp.py"

    replace_once(
        ledger,
        'ROOT = "/root/rna-ft-eval"\nARTIFACT_ROOT = os.environ.get(\n'
        '    "RNAFT_ARTIFACT_ROOT", os.path.join(ROOT, "artifacts"))\n'
        'LEDGER = os.path.join(ROOT, "ledger.jsonl")\n'
        'LOCK = os.path.join(ROOT, "ledger.lock")',
        'ROOT = os.environ.get("RNAFT_ROOT", "/root/rna-ft-eval")\n'
        'ARTIFACT_ROOT = os.environ.get(\n'
        '    "RNAFT_ARTIFACT_ROOT", os.path.join(ROOT, "artifacts"))\n'
        'LEDGER = os.environ.get("RNAFT_LEDGER_PATH", os.path.join(ROOT, "ledger.jsonl"))\n'
        'LOCK = os.environ.get("RNAFT_LEDGER_LOCK", LEDGER + ".lock")',
    )
    replace_once(
        ssp,
        '    legacy = ("_smoke" if args.smoke else "") + lr_tag + rank_tag + "_pairalign"\n'
        '    if not getattr(args, "converge", False):\n'
        '        return legacy',
        '    legacy = ("_smoke" if args.smoke else "") + lr_tag + rank_tag + "_pairalign"\n'
        '    if not getattr(args, "converge", False):\n'
        '        return legacy + args.out_suffix',
    )
    replace_once(
        ssp,
        '    return legacy + n_tag + nt_tag + vp.protocol_tag(args)',
        '    return legacy + n_tag + nt_tag + vp.protocol_tag(args) + args.out_suffix',
    )
    replace_once(
        ssp,
        '    ap.add_argument("--rank", type=int, default=8,\n'
        '                    help="LoRA/DoRA rank (E2 sweep; default 8)")\n'
        '    vp.add_convergence_args(ap)',
        '    ap.add_argument("--rank", type=int, default=8,\n'
        '                    help="LoRA/DoRA rank (E2 sweep; default 8)")\n'
        '    ap.add_argument("--out-suffix", default="",\n'
        '                    help="project/run isolation suffix")\n'
        '    vp.add_convergence_args(ap)',
    )
    print(f"patched isolated runner: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
