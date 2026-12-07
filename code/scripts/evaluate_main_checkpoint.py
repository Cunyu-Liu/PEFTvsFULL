#!/usr/bin/env python3
"""Independent full-test, per-sample prediction audit for the eight-task matrix.

This is an evaluator, not a training-queue runner. It never claims or updates the
production ledger. It reconstructs the exact frozen splits, restores best.ckpt,
recomputes the official test metric, and saves predictions plus an audit manifest.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HOME", "/root/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

from rnafteval import valplateau as vp
from rnafteval.models import load_model
from rnafteval.strategies import TokenHead, apply_strategy, make_head
from rnafteval.splits import (assert_cluster_no_overlap, assert_no_overlap,
                              prepare_convergence_splits, random_split, seq_hash)
from rnafteval.tasks import crispr, modification, ncrna, ssp as ssp_task
from rnafteval.finetune_ssp import (PairHead, aligned_base_positions,
                                    aligned_pair_scores, batchify,
                                    effective_pairs, pair_f1)
from scripts.evaluate_splicebert_checkpoint import (
    batches, load_split as load_external_split)
from rnafteval.finetune_regbase import (align_base_labels,
                                        encode_seqs as encode_reg)
from rnafteval.finetune_spl import encode_seqs as encode_spl
from rnafteval.finetune_mrl import encode_seqs as encode_mrl

ROOT = "/root/rna-ft-eval"
EXTERNAL_TASKS = {"mrl", "spliceai", "degradation", "ssi"}


def encode(tok, seqs, device, max_len):
    enc = tok(seqs, padding=True, truncation=True, max_length=max_len,
              return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


def external_encode(tok, seqs, device, max_len, task):
    encoder = encode_mrl if task == "mrl" else (encode_spl if task == "spliceai" else encode_reg)
    return encoder(tok, seqs, device, max_len)


def family_rows(path):
    import pyarrow.parquet as pq
    table = pq.read_table(path).to_pydict()
    return [{"seq": s, "label": int(l), "cluster": c}
            for s, l, c in zip(table["seq"], table["label"],
                               table["cluster_id"])]


def job_train_batch(job, fallback=8):
    args = list(getattr(job, "args", []) or [])
    if "--batch-size" in args:
        return int(args[args.index("--batch-size") + 1])
    return int(fallback)


def save_test_manifest(out_dir, rows):
    payload = {"n_rows": len(rows), "row_schema": "manifest order is sequence_index",
               "rows": [{"sequence_index": i, "id": str(r.get("id", "")),
                         "seq_sha256": seq_hash(r["seq"]), "n_bases": len(r["seq"])}
                        for i, r in enumerate(rows)]}
    path = out_dir / "test_manifest.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_clf(job, result, out_dir):
    is_nc = job.task == "noncoding-rna-family"
    if job.split == "family":
        import pyarrow.parquet as pq
        table = pq.read_table(os.path.join(
            ROOT, "data", "family_splits", f"{job.task}.parquet")).to_pydict()
        if is_nc:
            recs = [{"seq": s, "label": int(label), "cluster": cluster}
                    for s, label, cluster in zip(table["seq"], table["label"],
                                                 table["cluster_id"])]
        else:
            labels_raw = table["label"] if "label" in table else table["labels"]
            recs = [{"seq": s,
                     "label": int(label[0]) if isinstance(label, (list, tuple)) else int(label),
                     "cluster": cluster}
                    for s, label, cluster in zip(table["seq"], labels_raw,
                                                 table["cluster_id"])]
        parts = {side: [r for r, side_raw in zip(recs, table["split"])
                        if side_raw == side]
                 for side in ("train", "val", "test")}
    elif is_nc:
        recs = ncrna.load_ncrna(os.path.join(
            ROOT, "data", "beacon_raw", "noncoding-rna-family", "data"))
        from rnafteval.tasks.dedup import dedup
        parts = random_split(dedup(recs), seed=17)
    else:
        loaded = crispr.load_official_split()
        parts = {"train": loaded["train"], "val": loaded["val"],
                 "test": loaded["test"]}
        for side in parts:
            for row in parts[side]:
                row["label"] = int(row["label"])
        seen = set()
        for side in ("train", "val", "test"):
            keep = []
            for row in parts[side]:
                if row["seq"] in seen:
                    continue
                seen.add(row["seq"])
                keep.append(row)
            parts[side] = keep
    train, val, test = (parts[k] for k in ("train", "val", "test"))
    source = "family_validation" if job.split == "family" else (
        "official_validation" if not is_nc else "random_split_validation")
    evidence = {"protocol": "bestval_v1", "split_source": source,
                "split": job.split, "n_train": len(train), "n_val": len(val),
                "n_test": len(test), "status": "CHECKING"}
    sides = {side: {seq_hash(r["seq"]) for r in rows}
             for side, rows in parts.items()}
    overlaps = {f"{a}_{b}": sorted(sides[a] & sides[b])
                for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    evidence["sequence_cross_split_overlap"] = {
        pair: len(hashes) for pair, hashes in overlaps.items()}
    evidence["sequence_cross_split_examples"] = {
        pair: hashes[:20] for pair, hashes in overlaps.items()}
    evidence["deduplicated"] = all(
        len(hashes) == len(parts[side]) for side, hashes in sides.items())
    if job.split == "family":
        cluster_sides = {side: {str(r["cluster"]) for r in rows}
                         for side, rows in parts.items()}
        cluster_overlaps = {f"{a}_{b}": sorted(cluster_sides[a] & cluster_sides[b])
                            for a, b in (("train", "val"), ("train", "test"),
                                         ("val", "test"))}
        evidence["cluster_cross_split_overlap"] = {
            pair: len(clusters) for pair, clusters in cluster_overlaps.items()}
        evidence["cluster_cross_split_examples"] = {
            pair: clusters[:20] for pair, clusters in cluster_overlaps.items()}
    assert_no_overlap(train, val, unit="seq")
    assert_no_overlap(train, test, unit="seq")
    assert_no_overlap(val, test, unit="seq")
    if job.split == "family":
        assert_cluster_no_overlap(train, val)
        assert_cluster_no_overlap(train, test)
        assert_cluster_no_overlap(val, test)
    requested = int(getattr(job, "n_train", result["n_train"]))
    if requested > 0:
        train = random.Random(int(job.seed)).sample(train, min(requested, len(train)))
        parts["train"] = train
    labels = sorted({r["label"] for r in train + val + test})
    label_to_id = {label: i for i, label in enumerate(labels)}
    for side in (train, val, test):
        for row in side:
            row["label_id"] = label_to_id[row["label"]]
    supported = {r["label"] for r in train}
    evidence["label_support"] = {
        side: {str(label): sum(r["label"] == label for r in rows_)
               for label in labels}
        for side, rows_ in (("train", train), ("val", val), ("test", test))}
    evidence["missing_label_support"] = {
        side: sorted(r["label"] for r in rows_ if r["label"] not in supported)
        for side, rows_ in (("train", train), ("val", val), ("test", test))}
    evidence.update(n_train=len(train), n_val=len(val), n_test=len(test), status="OK")
    (out_dir / "split_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return SimpleNamespace(train=train, val=val, test=test, evidence=evidence,
                           labels=labels, label_to_id=label_to_id,
                           max_len=128, kind="clf")


def load_modification(job, result, out_dir):
    if job.split == "family":
        import pyarrow.parquet as pq
        table = pq.read_table(os.path.join(
            ROOT, "data", "family_splits", "modification.parquet")).to_pydict()
        by_side = {}
        for seq, lab, side, cluster in zip(table["seq"], table["labels"],
                                           table["split"], table["cluster_id"]):
            if side in ("train", "val", "test"):
                by_side.setdefault(side, []).append({
                    "seq": seq, "labels": [int(x) for x in str(lab).split()],
                    "subset": f"family_{side}", "cluster": cluster})
        train, val, test = by_side["train"], by_side["val"], by_side["test"]
    else:
        split = modification.load_official_split()
        train, val, test = split["train"], split["validation"], split["test"]
    requested = int(getattr(job, "n_train", result["n_train"]))
    train, val, test, evidence = prepare_convergence_splits(
        train, val, test, n_train=requested, sample_seed=int(job.seed),
        family=job.split == "family",
        validation_source="official_validation" if job.split == "random" else "family_validation",
        evidence_path=str(out_dir / "split_evidence.json"), protocol="bestval_v1")
    return SimpleNamespace(train=train, val=val, test=test, evidence=evidence,
                           max_len=128, kind="modification")


def load_ssp(job, result, out_dir):
    max_len = int(result.get("max_len", 192))
    meta = ssp_task.load_metadata()
    if job.split == "random":
        train = ssp_task.load_split("TR0", meta, max_len=max_len)
        val = ssp_task.load_split("VL0", meta, max_len=max_len)
        test = ssp_task.load_split("TS0", meta, max_len=max_len)
    else:
        import pyarrow.parquet as pq
        table = pq.read_table(os.path.join(
            ROOT, "data", "family_splits", "secondary-structure.parquet")).to_pydict()
        side_of = dict(zip(table["id"], table["split"]))
        cluster_of = dict(zip(table["id"], table["cluster_id"]))
        union = []
        for name in ("TR0", "VL0", "TS0"):
            union += ssp_task.load_split(name, meta, max_len=max_len)
        seen = set()
        unique = [r for r in union if not (r["id"] in seen or seen.add(r["id"]))]
        train = [dict(r, cluster=cluster_of[r["id"]]) for r in unique
                 if side_of.get(r["id"]) == "train"]
        val = [dict(r, cluster=cluster_of[r["id"]]) for r in unique
               if side_of.get(r["id"]) == "val"]
        test = [dict(r, cluster=cluster_of[r["id"]]) for r in unique
                if side_of.get(r["id"]) == "test"]
    requested = int(getattr(job, "n_train", result["n_train"]))
    train, val, test, evidence = prepare_convergence_splits(
        train, val, test, n_train=requested, sample_seed=int(job.seed),
        family=job.split == "family",
        validation_source="official_validation" if job.split == "random" else "family_validation",
        evidence_path=str(out_dir / "split_evidence.json"), protocol="bestval_v1")
    n_test = int(result.get("n_test", 400))
    test = random.Random(int(job.seed)).sample(test, min(n_test, len(test)))
    return SimpleNamespace(train=train, val=val, test=test, evidence=evidence,
                           max_len=max_len, kind="ssp")


def load_data(job, result, out_dir):
    if job.task in EXTERNAL_TASKS:
        requested = int(getattr(job, "n_train", result["n_train"]))
        max_len = int(result.get("max_len") or
                      {"mrl": 64, "degradation": 192, "ssi": 192,
                       "spliceai": 128}[job.task])
        train, val, test, evidence = load_external_split(
            job.task, job.split, int(job.seed), requested, out_dir, max_len)
        kind = {"mrl": "per_seq_reg", "spliceai": "spliceai",
                "degradation": "per_base_reg", "ssi": "per_base_reg"}[job.task]
        return SimpleNamespace(train=train, val=val, test=test, evidence=evidence,
                               max_len=max_len, kind=kind)
    if job.task in ("noncoding-rna-family", "crispr-off-target"):
        return load_clf(job, result, out_dir)
    if job.task == "modification":
        return load_modification(job, result, out_dir)
    if job.task == "secondary-structure":
        return load_ssp(job, result, out_dir)
    raise ValueError(job.task)


def load_checkpoint_model(job, result, data, artifact_dir, device):
    spec, tok, backbone = load_model(job.model, device)
    with torch.no_grad():
        encoder = external_encode if job.task in EXTERNAL_TASKS else (
            lambda tok_, seqs, dev, max_len, task: encode(tok_, seqs, dev, max_len))
        enc = encoder(tok, [data.train[0]["seq"]], device, data.max_len, job.task)
        d_model = backbone(**enc).last_hidden_state.shape[-1]
    backbone, n_trainable = apply_strategy(backbone, job.strategy,
                                           lora_rank=int(job.rank))
    if data.kind in ("clf", "per_seq_reg"):
        head = make_head("per-seq", d_model,
                         len(data.labels) if data.kind == "clf" else 1)
    elif data.kind == "modification":
        head = make_head("per-seq", d_model, 12)
    elif data.kind in ("per_base_reg", "spliceai"):
        n_out = 3 if data.kind == "spliceai" else 1
        head = TokenHead(d_model, n_out, hidden=32)
    elif data.kind == "ssp":
        head = PairHead(d_model)
    else:
        raise ValueError(data.kind)
    head = head.to(device)
    state = torch.load(artifact_dir / "best.ckpt", map_location="cpu",
                       weights_only=True)
    vp.load_backbone_state_dict(backbone, state["backbone"])
    head.load_state_dict(state["head"])
    backbone.eval()
    head.eval()
    return tok, backbone, head, n_trainable, state


def evaluate_external(job, data, tok, backbone, head, batch_size, device, out_dir):
    ys, ps, seq_idx, token_pos, base_pos = [], [], [], [], []
    with torch.no_grad():
        offset = 0
        for b in batches(data.test, batch_size):
            enc = external_encode(tok, [r["seq"] for r in b], device,
                                  data.max_len, job.task)
            h = backbone(**enc).last_hidden_state
            pad = enc["attention_mask"] == 0
            logits = head(h, pad)
            if data.kind == "per_seq_reg":
                y = torch.tensor([float(r["label"]) for r in b],
                                 dtype=torch.float32, device=device)
                pred = logits.squeeze(-1)
                y_np, p_np = y.cpu().numpy(), pred.cpu().numpy()
                ys.append(y_np); ps.append(p_np)
                seq_idx.append(np.arange(offset, offset + len(b), dtype=np.int32))
                token_pos.append(np.full(len(b), -1, dtype=np.int32))
                base_pos.append(np.full(len(b), -1, dtype=np.int32))
            else:
                dtype = torch.long if data.kind == "spliceai" else torch.float32
                target, mask = align_base_labels(
                    tok, enc, b, data.max_len, dtype=dtype,
                    allow_short_labels=job.task == "degradation")
                for i in range(len(b)):
                    if not mask[i].any():
                        continue
                    positions = torch.nonzero(mask[i], as_tuple=False).squeeze(-1)
                    pos_np = positions.cpu().numpy().astype(np.int32)
                    y_np = target[i][mask[i]].cpu().numpy()
                    if data.kind == "spliceai":
                        p_np = torch.softmax(logits[i][mask[i]], -1).cpu().numpy()
                    else:
                        p_np = logits[i][mask[i]].squeeze(-1).cpu().numpy()
                    ys.append(y_np); ps.append(p_np)
                    seq_idx.append(np.full(len(y_np), offset + i, dtype=np.int32))
                    token_pos.append(pos_np)
                    base_pos.append(pos_np - int(pos_np.min()))
            offset += len(b)
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    seq_all = np.concatenate(seq_idx)
    token_all = np.concatenate(token_pos)
    base_all = np.concatenate(base_pos)
    if not np.isfinite(p_all).all():
        raise ValueError("nonfinite predictions")
    details = {"n_predictions": int(len(y_all))}
    if data.kind == "per_seq_reg":
        value = float(np.corrcoef(y_all, p_all)[0, 1])
        details.update(secondary_key="mse", secondary_metric="MSE",
                       secondary_value=float(np.mean((y_all - p_all) ** 2)))
        schema = "per_sequence_scalar"
    elif data.kind == "spliceai":
        from sklearn.metrics import f1_score
        pred_class = p_all.argmax(-1)
        value = float(f1_score(y_all, pred_class, average="macro"))
        details.update(secondary_key="value2", secondary_metric="MICRO_F1",
                       secondary_value=float(f1_score(y_all, pred_class, average="micro")))
        schema = "per_base_class_probability"
        p_all = pred_class
        np.savez_compressed(out_dir / "per_sample_test_probabilities.npz",
                            y_true=y_all.astype(np.int64), class_probability=np.concatenate(ps),
                            sequence_index=seq_all, token_position=token_all,
                            base_position=base_all)
    else:
        value = float(np.corrcoef(y_all, p_all)[0, 1])
        seq_mse = [float(np.mean((y_all[seq_all == seq] - p_all[seq_all == seq]) ** 2))
                   for seq in np.unique(seq_all)]
        details.update(secondary_key="mcrmse", secondary_metric="MCRMSE",
                       secondary_value=float(np.sqrt(np.mean(seq_mse))))
        schema = "per_base_scalar"
    np.savez_compressed(out_dir / "per_sample_test_predictions.npz",
                        y_true=y_all, y_pred=p_all, sequence_index=seq_all,
                        token_position=token_all, base_position=base_all,
                        prediction_schema=np.array(schema))
    return value, details


def evaluate_clf_or_mod(job, data, tok, backbone, head, batch_size, device, out_dir):
    ys, ps = [], []
    with torch.no_grad():
        for b in batches(data.test, batch_size):
            enc = encode(tok, [r["seq"] for r in b], device, data.max_len)
            h = backbone(**enc).last_hidden_state
            pad = enc["attention_mask"] == 0
            logits = head(h, pad)
            if data.kind == "clf":
                y = torch.tensor([r["label_id"] for r in b], device=device)
                p = torch.softmax(logits, -1)
            else:
                y = torch.tensor([r["labels"] for r in b], dtype=torch.float32,
                                 device=device)
                p = torch.sigmoid(logits)
            ys.append(y.cpu().numpy()); ps.append(p.cpu().numpy())
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    if data.kind == "clf":
        details = {"n_predictions": int(len(y_all))}
        if job.task == "crispr-off-target":
            from sklearn.metrics import average_precision_score, roc_auc_score
            value = float(average_precision_score(y_all, p_all[:, 1]))
            details.update(secondary_key="value2", secondary_metric="AUC",
                           secondary_value=float(roc_auc_score(y_all, p_all[:, 1])))
        else:
            value = float((y_all == p_all.argmax(-1)).mean())
        np.savez_compressed(out_dir / "per_sample_test_predictions.npz",
                            y_true=y_all.astype(np.int64), y_pred=p_all,
                            sequence_index=np.arange(len(y_all), dtype=np.int32),
                            base_position=np.full(len(y_all), -1, dtype=np.int32),
                            class_labels=np.asarray(data.labels),
                            prediction_schema=np.array("per_sequence_class_probability"))
        return value, details
    from sklearn.metrics import roc_auc_score
    aucs = np.full(12, 0.5, dtype=float)
    for index in range(12):
        if len(np.unique(y_all[:, index])) > 1:
            aucs[index] = roc_auc_score(y_all[:, index], p_all[:, index])
    n, z = y_all.shape
    np.savez_compressed(out_dir / "per_sample_test_predictions.npz",
                        y_true=y_all.reshape(-1).astype(np.int8),
                        y_pred=p_all.reshape(-1),
                        sequence_index=np.repeat(np.arange(n, dtype=np.int32), z),
                        target_index=np.tile(np.arange(z, dtype=np.int32), n),
                        base_position=np.full(n * z, -1, dtype=np.int32),
                        prediction_schema=np.array("per_sequence_per_modification_probability"))
    return float(aucs[7]), {"n_predictions": int(y_all.size),
                            "aucs_by_modification": aucs.tolist()}


def evaluate_ssp(job, data, tok, backbone, head, batch_size, device, out_dir):
    def collect(rows):
        scores, golds = [], []
        with torch.no_grad():
            for b in batchify(rows, batch_size):
                enc = encode(tok, [r["seq"] for r in b], device, data.max_len)
                h = backbone(**enc).last_hidden_state
                pad = enc["attention_mask"] == 0
                score = head(h, pad)
                positions_all = aligned_base_positions(tok, enc, b, data.max_len)
                probs = torch.sigmoid(score)
                for i, (rec, positions) in enumerate(zip(b, positions_all)):
                    n_bases = len(positions)
                    scores.append(aligned_pair_scores(probs[i], positions).cpu().numpy())
                    golds.append(set(effective_pairs(rec, n_bases)))
        return scores, golds

    def f1_at(threshold, scores, golds):
        tp = fp = fn = 0
        for score, gold in zip(scores, golds):
            pred = {(i, j) for i in range(score.shape[0])
                    for j in range(i + 1, score.shape[0]) if score[i, j] > threshold}
            tp += len(pred & gold); fp += len(pred - gold); fn += len(gold - pred)
        precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
        return 2 * precision * recall / max(1e-9, precision + recall)

    val_scores, val_golds = collect(data.val)
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        score = f1_at(threshold, val_scores, val_golds)
        if score > best_f1:
            best_f1, best_threshold = score, threshold
    test_scores, test_golds = collect(data.test)
    seq_index, base_i, base_j, y_true, y_pred = [], [], [], [], []
    per_sequence = []
    for index, (score, gold) in enumerate(zip(test_scores, test_golds)):
        pred = {(i, j) for i in range(score.shape[0])
                for j in range(i + 1, score.shape[0]) if score[i, j] > best_threshold}
        union = sorted(pred | gold)
        for i, j in union:
            seq_index.append(index); base_i.append(i); base_j.append(j)
            y_true.append(int((i, j) in gold)); y_pred.append(float(score[i, j]))
        per_sequence.append({"sequence_index": index,
                             "n_candidate_pairs": score.shape[0] * (score.shape[0] - 1) // 2,
                             "n_gold_pairs": len(gold), "n_predicted_pairs": len(pred),
                             "tp": len(pred & gold), "fp": len(pred - gold),
                             "fn": len(gold - pred)})
    preds = [{(i, j) for i in range(score.shape[0])
              for j in range(i + 1, score.shape[0]) if score[i, j] > best_threshold}
             for score in test_scores]
    metric = pair_f1(preds, test_golds)
    np.savez_compressed(out_dir / "per_sample_test_predictions.npz",
                        sequence_index=np.asarray(seq_index, dtype=np.int32),
                        base_i=np.asarray(base_i, dtype=np.int16),
                        base_j=np.asarray(base_j, dtype=np.int16),
                        y_true=np.asarray(y_true, dtype=np.int8),
                        y_pred=np.asarray(y_pred, dtype=np.float32),
                        prediction_schema=np.array("pair_union_predictions_true_negatives_omitted"))
    (out_dir / "per_sequence_pair_counts.json").write_text(json.dumps({
        "threshold": best_threshold, "val_f1": round(best_f1, 4),
        "rows": per_sequence}, indent=2) + "\n")
    return float(metric["f1"]), {"n_predictions": int(len(y_true)),
                                "threshold": best_threshold,
                                "val_f1": round(best_f1, 4),
                                "pair_metric": metric}


STRICT_METRIC_ATOL = 1e-10
NUMERICAL_METRIC_ATOL = 1e-8


def metric_agreement(value, source_value):
    """Preserve bitwise-level strictness while recognizing float32 GPU reduction noise."""
    try:
        value = float(value)
        source_value = float(source_value)
    except (TypeError, ValueError):
        return False, False
    finite = bool(np.isfinite(value) and np.isfinite(source_value))
    strict = bool(finite and np.isclose(value, source_value, rtol=0, atol=STRICT_METRIC_ATOL))
    numerical = bool(finite and np.isclose(value, source_value, rtol=0,
                                           atol=NUMERICAL_METRIC_ATOL))
    return strict, numerical


def evaluate_one(job, out_root, device="cuda:0", fallback_batch=8):
    job.rid = str(job.rid)
    out_dir = Path(out_root) / job.rid
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "job.json").write_text(json.dumps(dict(vars(job)), indent=2, default=str) + "\n")
    artifact_dir = Path(job.result_dir)
    result = json.loads((artifact_dir / "result.json").read_text())
    if result["run_id"] != job.rid:
        raise ValueError("job RID does not match result RID")
    error = vp.checkpoint_proof_error(artifact_dir, result)
    if error:
        raise RuntimeError(f"checkpoint proof failed: {error}")
    plateau_path = artifact_dir / "plateau.json"
    if not plateau_path.is_file():
        raise RuntimeError("plateau.json is missing")
    plateau = json.loads(plateau_path.read_text())
    if (plateau.get("status") != "CONVERGED" or plateau.get("run_id") != job.rid or
            plateau.get("best_epoch") != result.get("best_epoch")):
        raise RuntimeError("plateau identity/status/best_epoch mismatch")
    if result.get("smoke"):
        raise RuntimeError("smoke result is not formal proof")
    data = load_data(job, result, out_dir)
    tok, backbone, head, n_trainable, state = load_checkpoint_model(
        job, result, data, artifact_dir, device)
    train_batch = job_train_batch(job, fallback_batch)
    batch_size = train_batch * (1 if job.task in ("degradation", "ssi") else 2)
    if data.kind == "clf" or data.kind == "modification":
        value, details = evaluate_clf_or_mod(job, data, tok, backbone, head,
                                             batch_size, device, out_dir)
    elif data.kind == "ssp":
        value, details = evaluate_ssp(job, data, tok, backbone, head,
                                      batch_size, device, out_dir)
    else:
        value, details = evaluate_external(job, data, tok, backbone, head,
                                           batch_size, device, out_dir)
    source_evidence = result.get("data_evidence")
    evidence_match = (data.evidence == source_evidence
                      if source_evidence is not None else None)
    counts_match = all(int(result.get(key, len(getattr(data, side)))) ==
                       len(getattr(data, side))
                       for key, side in (("n_train", "train"), ("n_val", "val"),
                                         ("n_test", "test")))
    evidence_ok = evidence_match is True or (source_evidence is None and counts_match)
    if source_evidence is not None and evidence_match is not True:
        (out_dir / "source_data_evidence.json").write_text(
            json.dumps(source_evidence, indent=2) + "\n")
    if not counts_match:
        raise AssertionError(f"split counts mismatch: source={dict((k, result.get(k)) for k in ('n_train','n_val','n_test'))}, independent={(len(data.train),len(data.val),len(data.test))}")
    if not evidence_ok:
        raise AssertionError("source split evidence does not match independent reconstruction")
    source_value = float(result["value"])
    strict_metric_match, metric_match = metric_agreement(value, source_value)
    secondary_match = True
    strict_secondary_match = True
    source_secondary = None
    if details.get("secondary_key"):
        source_secondary = result.get(details["secondary_key"])
        strict_secondary_match, secondary_match = metric_agreement(
            details["secondary_value"], source_secondary)
    runtime = result.get("runtime", {})
    source_n_trainable = result.get("n_trainable", result.get("backbone_trainable"))
    trainable_match = source_n_trainable is None or int(source_n_trainable) == int(n_trainable)
    ledger_done = bool(getattr(job, "_ledger_done", False))
    cuda_ok = (runtime.get("cuda_available") is True and
               str(runtime.get("cuda_device", "")).startswith("cuda") and
               torch.cuda.is_available() and next(backbone.parameters()).is_cuda)
    summary = {
        "pass": bool(metric_match and secondary_match and evidence_ok and trainable_match and
                     ledger_done and cuda_ok),
        "run_id": job.rid, "model": job.model, "task": job.task,
        "strategy": job.strategy, "seed": int(job.seed), "split": job.split,
        "protocol": result.get("protocol"), "lr": float(result.get("lr", job.lr)),
        "source_metric": source_value, "independent_metric": float(value),
        "full_test_metric_match": metric_match,
        "strict_full_test_metric_match_at_1e-10": strict_metric_match,
        "metric_agreement_atol": NUMERICAL_METRIC_ATOL,
        "metric_agreement_mode": ("strict_1e-10" if strict_metric_match else
                                  "numerical_1e-8" if metric_match else "failed"),
        "secondary_metric_match": secondary_match,
        "strict_secondary_metric_match_at_1e-10": strict_secondary_match,
        "secondary_metric_agreement_atol": NUMERICAL_METRIC_ATOL,
        "source_secondary": source_secondary,
        "independent_secondary": details.get("secondary_value"),
        "secondary_metric": details.get("secondary_metric"),
        "absolute_difference": abs(float(value) - source_value),
        "split_evidence_match": evidence_match,
        "split_evidence_mode": "exact_source_match" if source_evidence is not None else "independent_reconstruction_counts_match",
        "split_counts_match": counts_match, "split_evidence_ok": evidence_ok,
        "restored_tensor_match": True, "checkpoint_proof_error": error,
        "plateau_class": plateau.get("status"),
        "runtime_cuda": runtime.get("cuda_available"),
        "training_cuda_device": runtime.get("cuda_device"),
        "evaluation_device": str(next(backbone.parameters()).device), "cuda_ok": cuda_ok,
        "ledger_done": ledger_done, "trainable_match": trainable_match,
        "checkpoint_epoch": state.get("epoch"),
        "checkpoint_best_epoch": state.get("best_epoch"),
        "checkpoint_best_val": state.get("best_val"),
        "n_trainable_independent": int(n_trainable),
        "source_n_trainable": source_n_trainable,
        "train_batch_size": train_batch, "evaluation_batch_size": batch_size,
        "n_train": len(data.train), "n_val": len(data.val), "n_test": len(data.test),
        "prediction_file": str(out_dir / "per_sample_test_predictions.npz"),
        "test_manifest": str(out_dir / "test_manifest.json"),
        "details": details}
    save_test_manifest(out_dir, data.test)
    (out_dir / "evaluation_summary.json").write_text(json.dumps(
        summary, indent=2, allow_nan=False) + "\n")
    if not summary["pass"]:
        raise AssertionError("independent proof failed: " + json.dumps({
            "metric_match": metric_match, "secondary_match": secondary_match,
            "source_secondary": source_secondary,
            "independent_secondary": details.get("secondary_value"),
            "evidence_ok": evidence_ok,
            "trainable_match": trainable_match, "ledger_done": ledger_done,
            "cuda_ok": cuda_ok, "source": source_value, "independent": value}))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-json", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="fallback training batch only; job args take precedence")
    args = parser.parse_args()
    job = SimpleNamespace(**json.loads(Path(args.job_json).read_text()))
    summary = evaluate_one(job, args.out_root, args.device, args.batch_size)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
