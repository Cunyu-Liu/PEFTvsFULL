#!/usr/bin/env python3
"""Independent SpliceBERT full-test checkpoint evaluation with per-sample predictions."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from rnafteval import valplateau as vp
from rnafteval.models import load_model
from rnafteval.splits import prepare_convergence_splits, seeded_sample, split_train_validation
from rnafteval.strategies import apply_strategy, make_head, TokenHead
from rnafteval.tasks import mrl as mrl_task, degradation as deg_task, ssi as ssi_task, spliceai as spl_task
from rnafteval.finetune_mrl import batches, encode_seqs as encode_mrl
from rnafteval.finetune_regbase import encode_seqs as encode_reg, align_base_labels
from rnafteval.finetune_spl import encode_seqs as encode_spl


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family_rows(task, path):
    import pyarrow.parquet as pq
    table = pq.read_table(path).to_pydict()
    rows = []
    for seq, label, cluster, part in zip(table["seq"], table["labels"], table["cluster_id"], table["split"]):
        if task == "spliceai":
            label = [int(x) for x in label]
        else:
            label = np.asarray(label, dtype=np.float32)
        rows.append({"seq": seq, "labels": label, "cluster": cluster, "part": part})
    return rows


def reconstructed_evidence(task, split_name, seed, n_train, train, val, test, max_len):
    return {
        "protocol": "bestval_v1", "task": task, "split": split_name, "seed": seed,
        "source": "independent_runner_semantics_reconstruction",
        "holdout_seed": 17, "requested_n_train": n_train,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "output_rows": {"train": len(train), "val": len(val), "test": len(test)},
        "max_len": max_len, "status": "OK",
        "sequence_sha256": {
            "train": hashlib.sha256("\n".join(r["seq"] for r in train).encode()).hexdigest(),
            "val": hashlib.sha256("\n".join(r["seq"] for r in val).encode()).hexdigest(),
            "test": hashlib.sha256("\n".join(r["seq"] for r in test).encode()).hexdigest(),
        },
    }


def load_split(task, split_name, seed, n_train, out_dir, max_len):
    if task == "mrl":
        if split_name == "family":
            import pyarrow.parquet as pq
            table = pq.read_table("/root/rna-ft-eval/data/family_splits/mrl.parquet").to_pydict()
            records = [{"seq": s, "label": float(label), "cluster": cluster}
                       for s, label, cluster in zip(table["seq"], table["label"], table["cluster_id"])]
            train = [row for row, part in zip(records, table["split"]) if part == "train"]
            test = [row for row, part in zip(records, table["split"]) if part == "test"]
            val = [row for row, part in zip(records, table["split"]) if part == "val"] or None
        else:
            data = mrl_task.load_official_split("/root/rna-ft-eval/data/beacon_raw/mean-ribosome-loading/data")
            train, test, val = data["train"], data["test"], data.get("validation")
        return prepare_convergence_splits(
            train, val, test, n_train=n_train, sample_seed=seed, family=split_name == "family",
            validation_source="family_validation" if split_name == "family" else "official_validation",
            evidence_path=str(out_dir / "split_evidence.json"), protocol="bestval_v1")

    if task in ("degradation", "ssi"):
        if split_name == "family":
            rows = family_rows(task, f"/root/rna-ft-eval/data/family_splits/{task}.parquet")
            train = [{k: v for k, v in r.items() if k != "part"} for r in rows if r["part"] == "train"]
            test = [{k: v for k, v in r.items() if k != "part"} for r in rows if r["part"] == "test"]
        else:
            loader = deg_task.load_official_split if task == "degradation" else ssi_task.load_official_split
            data = loader()
            train, test = data["train"], data["test"]
        if task == "ssi" and split_name == "random":
            raw_train, raw_test = train, test
            ignored_validation = len(data["validation"])
            train, val = ssi_task.split_train_validation_by_sequence(train, seed=17)
        else:
            train, val = split_train_validation(train, seed=17)
        rows_before = len(train)
        train = seeded_sample(train, n_train, seed)
        if task == "ssi" and split_name == "random":
            evidence = {
                "protocol": "bestval_v1", "task": task, "split": split_name, "seed": seed,
                "holdout_seed": 17, "validation_source": "train_holdout",
                "validation_grouping": ssi_task.RANDOM_GROUPING,
                "same_sequence_records_preserved": True,
                "ignored_source_validation_rows": ignored_validation,
                "input_rows": {"train": len(raw_train), "test": len(raw_test), "validation_ignored": ignored_validation},
                "input_same_sequence_rows": {"train": ssi_task.same_sequence_record_counts(raw_train),
                                              "test": ssi_task.same_sequence_record_counts(raw_test)},
                "canonical_n_train": 0, "requested_n_train": n_train, "max_len": max_len,
                "train_sampling": {"method": "seeded_sample", "n_train": n_train, "seed": seed,
                                   "rows_before": rows_before, "rows_after": len(train)},
                "n_train": len(train), "n_val": len(val), "n_test": len(test),
                "output_rows": {"train": len(train), "val": len(val), "test": len(test)}, "status": "OK",
            }
        else:
            evidence = reconstructed_evidence(task, split_name, seed, n_train, train, val, test, max_len)
        return train, val, test, evidence

    if task == "spliceai":
        if split_name == "family":
            rows = family_rows(task, "/root/rna-ft-eval/data/family_splits/spliceai.parquet")
            train = [{k: v for k, v in r.items() if k != "part"} for r in rows if r["part"] == "train"]
            test = [{k: v for k, v in r.items() if k != "part"} for r in rows if r["part"] == "test"]
        else:
            from rnafteval.tasks.dedup import dedup
            data = spl_task.load_official_split()
            train = dedup(data["train"])
            official_val = dedup(data["validation"])
            test = dedup(data["test"])
            seen_train = {r["seq"] for r in train}
            official_val = [r for r in official_val if r["seq"] not in seen_train]
            seen_train.update(r["seq"] for r in official_val)
            test = [r for r in test if r["seq"] not in seen_train]
        train, val = split_train_validation(train, seed=17)
        if n_train > 0:
            train = random.Random(seed).sample(train, min(n_train, len(train)))
        return train, val, test, reconstructed_evidence(task, split_name, seed, n_train, train, val, test, max_len)
    raise ValueError(task)


def restore(backbone, head, artifact, result):
    error = vp.checkpoint_proof_error(artifact, result)
    if error:
        raise ValueError(error)
    plateau = json.loads((artifact / "plateau.json").read_text())
    if plateau["run_id"] != result["run_id"] or plateau["status"] != "CONVERGED":
        raise ValueError("convergence identity/status mismatch")
    state = torch.load(artifact / "best.ckpt", map_location="cuda", weights_only=True)
    if state["best_epoch"] != plateau["best_epoch"]:
        raise ValueError("checkpoint epoch mismatch")
    vp.load_backbone_state_dict(backbone, state["backbone"])
    head.load_state_dict(state["head"])
    for name, current in (("backbone", vp.backbone_state_dict(backbone)), ("head", head.state_dict())):
        if current.keys() != state[name].keys():
            raise ValueError(name + " tensor keys differ")
        for key in current:
            if not torch.equal(current[key].detach().cpu(), state[name][key].detach().cpu()):
                raise ValueError(name + " restored tensor differs: " + key)
    return plateau


def pearson(y, p):
    value = float(np.corrcoef(y, p)[0, 1])
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite PCC")
    return value


def evaluate_one(job, output_root, device=0, batch_size=16):
    artifact = Path(job.result_dir)
    result = json.loads(job.result_path.read_text())
    rid = job.rid
    if result["run_id"] != rid or result["model"] != "SpliceBERT" or result["protocol"] != "bestval_v1":
        raise ValueError("RID/model/protocol mismatch")
    if result.get("smoke"):
        raise ValueError("smoke result is not formal evidence")
    out_dir = output_root / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.cuda.set_device(device)
    torch.manual_seed(job.seed)
    random.seed(job.seed)
    max_len = int(result.get("max_len") or {"mrl": 64, "degradation": 192, "ssi": 192, "spliceai": 128}[job.task])
    job_args = list(getattr(job, "args", []) or [])
    if "--batch-size" in job_args:
        train_batch = int(job_args[job_args.index("--batch-size") + 1])
        batch_size = train_batch * (1 if job.task in ("degradation", "ssi") else 2)
    requested_n_train = int(getattr(job, "n_train", result["n_train"]))
    train, val, test, evidence = load_split(job.task, job.split, job.seed, requested_n_train, out_dir, max_len)
    source_evidence = result.get("data_evidence")
    if source_evidence is not None and evidence != source_evidence:
        raise ValueError("split evidence differs from source")
    if (len(train), len(val), len(test)) != (result["n_train"], result["n_val"], result["n_test"]):
        raise ValueError("reconstructed train/validation/test counts differ from source")
    evidence_path = out_dir / "independent_split_evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    del train, val
    spec, tokenizer, backbone = load_model("SpliceBERT", f"cuda:{device}")
    encoder = encode_mrl if job.task == "mrl" else encode_spl if job.task == "spliceai" else encode_reg
    with torch.no_grad():
        probe = encoder(tokenizer, [test[0]["seq"]], f"cuda:{device}", max_len)
        width = backbone(**probe).last_hidden_state.shape[-1]
    backbone, trainable = apply_strategy(backbone, job.strategy, lora_rank=job.rank)
    head = make_head("per-seq", width, 1).to(f"cuda:{device}") if job.task == "mrl" else TokenHead(width, 3 if job.task == "spliceai" else 1, hidden=32).to(f"cuda:{device}")
    plateau = restore(backbone, head, artifact, result)
    backbone.eval()
    head.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    y_values, p_values, sequence_ids, base_ids, token_ids = [], [], [], [], []
    with torch.no_grad():
        offset = 0
        for batch in batches(test, batch_size):
            enc = encoder(tokenizer, [row["seq"] for row in batch], f"cuda:{device}", max_len)
            pad = enc["attention_mask"] == 0
            hidden = backbone(**enc).last_hidden_state
            logits = head(hidden, pad)
            if job.task == "mrl":
                target = torch.tensor([row["label"] for row in batch], dtype=torch.float32, device=device)
                pred = logits.squeeze(-1)
                y, p = target.cpu().numpy(), pred.cpu().numpy()
                y_values.append(y); p_values.append(p)
                sequence_ids.append(np.arange(offset, offset + len(batch), dtype=np.int64))
                base_ids.append(np.full(len(batch), -1, dtype=np.int64))
                token_ids.append(np.full(len(batch), -1, dtype=np.int64))
            else:
                dtype = torch.long if job.task == "spliceai" else torch.float32
                target, mask = align_base_labels(tokenizer, enc, batch, max_len, dtype=dtype,
                                                 allow_short_labels=job.task == "degradation")
                for i in range(len(batch)):
                    if not mask[i].any():
                        continue
                    positions = torch.nonzero(mask[i], as_tuple=False).squeeze(-1).cpu().numpy().astype(np.int64)
                    y = target[i][mask[i]].cpu().numpy()
                    pred = logits[i][mask[i]].argmax(-1) if job.task == "spliceai" else logits[i][mask[i]].squeeze(-1)
                    p = pred.cpu().numpy()
                    y_values.append(y); p_values.append(p)
                    sequence_ids.append(np.full(len(y), offset + i, dtype=np.int64))
                    base_ids.append(positions - int(positions.min()))
                    token_ids.append(positions)
            offset += len(batch)
    y_all, p_all = np.concatenate(y_values), np.concatenate(p_values)
    seq_all, base_all, token_all = np.concatenate(sequence_ids), np.concatenate(base_ids), np.concatenate(token_ids)
    if not np.isfinite(p_all).all():
        raise ValueError("nonfinite predictions")
    revalidated = {}
    if job.task == "mrl":
        value = pearson(y_all, p_all)
        revalidated["mse"] = float(np.mean((y_all - p_all) ** 2))
        secondary_match = math.isclose(revalidated["mse"], result["mse"], rel_tol=2e-5, abs_tol=2e-7)
    elif job.task == "spliceai":
        from sklearn.metrics import f1_score
        value = float(f1_score(y_all, p_all, average="macro"))
        revalidated["micro_f1"] = float(f1_score(y_all, p_all, average="micro"))
        secondary_match = math.isclose(revalidated["micro_f1"], result["value2"], rel_tol=2e-5, abs_tol=2e-7)
    else:
        value = pearson(y_all, p_all)
        seq_mse = []
        for seq_id in np.unique(seq_all):
            take = seq_all == seq_id
            seq_mse.append(float(np.mean((y_all[take] - p_all[take]) ** 2)))
        revalidated["mcrmse"] = float(np.sqrt(np.mean(seq_mse)))
        secondary_match = math.isclose(revalidated["mcrmse"], result["mcrmse"], rel_tol=2e-5, abs_tol=2e-7)
    metric_match = math.isclose(value, result["value"], rel_tol=2e-5, abs_tol=2e-7)
    predictions = out_dir / f"{rid}_predictions.npz"
    np.savez_compressed(predictions, y_true=y_all, y_pred=p_all, sequence_index=seq_all,
                        base_position=base_all, token_position=token_all)
    summary = {
        "run_id": rid, "model": "SpliceBERT", "task": job.task, "strategy": job.strategy,
        "seed": job.seed, "split": job.split, "protocol": "bestval_v1", "lr": job.lr,
        "n_train": result["n_train"], "n_test": len(test), "n_prediction_units": len(y_all),
        "prediction_unit": "sequence" if job.task == "mrl" else "base within sequence; sequence_index retained",
        "source_value": result["value"], "revalidated_value": value,
        "source_secondary": result.get("mse", result.get("value2", result.get("mcrmse"))),
        "revalidated_secondary": revalidated, "secondary_match": secondary_match,
        "full_test_metric_match": metric_match and secondary_match,
        "split_evidence_match": True, "source_data_evidence_present": source_evidence is not None,
        "independent_split_evidence": str(evidence_path), "restored_tensor_match": True,
        "best_epoch": plateau["best_epoch"], "plateau_status": plateau["status"],
        "source_checkpoint_sha256": sha(artifact / "best.ckpt"),
        "cuda_available": True, "cuda_device": f"cuda:{device}",
        "cuda_device_name": torch.cuda.get_device_name(device), "cuda_runtime": torch.version.cuda,
        "max_len": max_len, "evaluation_batch_size": batch_size,
        "evaluation_peak_mem_mb": torch.cuda.max_memory_allocated(device) / 1024**2,
        "peak_scope": "checkpoint_evaluation_only_not_training_peak", "wall_sec": time.time() - started,
        "y_true_mean": float(y_all.mean()), "y_true_std": float(y_all.std()),
        "y_pred_mean": float(p_all.mean()), "y_pred_std": float(p_all.std()),
        "predictions": str(predictions), "predictions_sha256": sha(predictions),
    }
    destination = out_dir / f"{rid}_evaluation.json"
    destination.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not summary["full_test_metric_match"]:
        raise ValueError("revalidated full-test metric differs; evidence preserved at " + str(destination))
    return destination


def valid(path, rid):
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (data.get("run_id") == rid and data.get("full_test_metric_match") is True and
            data.get("split_evidence_match") is True and data.get("restored_tensor_match") is True and
            data.get("plateau_status") == "CONVERGED" and data.get("cuda_available") is True and
            Path(data.get("predictions", "")).is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--reference-result", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not str(args.output_root).startswith("/teams/HoulabData_1788502323/liucunyu/"):
        raise ValueError("prediction artifacts must remain on teams")
    assert torch.cuda.is_available(), "CUDA_UNAVAILABLE_ABORT"
    result = json.loads(args.reference_result.read_text())
    class Job: pass
    job = Job()
    for key, value in (("rid", result["run_id"]), ("task", result["task"]), ("split", result["split"]),
                       ("seed", result["seed"]), ("strategy", result["strategy"]), ("rank", result.get("rank", 8)),
                       ("result_dir", str(args.artifact_dir)), ("result_path", args.reference_result),
                       ("n_train", result["n_train"])):
        setattr(job, key, value)
    destination = evaluate_one(job, args.output_root, args.device, args.batch_size)
    print(json.dumps({"pass": True, "evaluation": str(destination)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
