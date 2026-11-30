"""Frozen, resumable test evaluation of completed Sinz Optuna trials.

The GPU array runs checkpoint inference only; each worker then invokes the
existing CPU paper-protocol scorer.  No Optuna ask/tell, training or test-set
hyperparameter selection is performed here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


VERSION = "v1"
METRICS_FILE = "protocol_scores_v1"


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluation_dir(trial_dir: Path, run_id: str):
    return trial_dir / "runs" / run_id / "evaluation_recheck"


def _finished(evaluation: Path):
    return all((evaluation / name).is_file() and (evaluation / name).stat().st_size > 0
               for name in ("predictions.npz", METRICS_FILE + ".npz",
                            METRICS_FILE + ".json"))


def select_trials(root: Path):
    """Select only completed, checkpointed, not-yet-scored trials."""
    selected, completed, already_scored, failed = [], 0, 0, 0
    trial_dirs = sorted((root / "trials").glob("trial-*"),
                        key=lambda p: int(p.name.split("-")[-1]))
    for trial_dir in trial_dirs:
        result_path = trial_dir / "result.json"
        if not result_path.is_file():
            raise ValueError(f"Missing result: {result_path} (collect/finish training first)")
        result = _read(result_path)
        status = result.get("status")
        if status != "completed":
            if status != "failed" and status != "pruned":
                raise ValueError(f"Unfinished trial: {trial_dir} ({status})")
            failed += 1
            continue
        completed += 1
        n = int(trial_dir.name.split("-")[-1])
        if int(result.get("trial_number", n)) != n:
            raise ValueError(f"Result trial number mismatch: {result_path}")
        run_id = result["run_id"]
        run_dir = trial_dir / "runs" / run_id
        checkpoint = run_dir / "checkpoints" / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Completed trial lacks best checkpoint: {checkpoint}")
        if _finished(_evaluation_dir(trial_dir, run_id)):
            already_scored += 1
            continue
        selected.append(dict(
            index=len(selected) + 1, trial=n, run_id=run_id,
            trial_dir=str(trial_dir), result_sha256=_sha(result_path),
            validation_correlation=float(result["objective"]),
        ))
    return selected, dict(completed=completed, already_scored=already_scored,
                          failed=failed, pending=len(selected))


def prepare(root: Path):
    root = root.resolve()
    manifest = root / "test_evaluation" / VERSION / "manifest.json"
    if manifest.exists():
        raise FileExistsError(f"Frozen manifest exists: {manifest}. Use status/submit.")
    if not (root / "experiment.json").is_file():
        raise FileNotFoundError(f"Not an Optuna experiment: {root}")
    records, totals = select_trials(root)
    if not records:
        print("All completed trials already scored; nothing to submit.")
        return
    manifest.parent.mkdir(parents=True, exist_ok=True)
    value = dict(schema=1, version=VERSION, study=str(root), records=records,
                 initial=totals, array_job_id=None)
    with manifest.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.write("\n")
    print(f"Prepared {len(records)} remaining tests: {manifest}")
    print(f"Completed={totals['completed']} already scored={totals['already_scored']} "
          f"failed={totals['failed']}")


def _manifest(root: Path):
    path = root.resolve() / "test_evaluation" / VERSION / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"First run prepare: {path}")
    value = _read(path)
    if Path(value["study"]).resolve() != root.resolve():
        raise ValueError("Manifest belongs to another Optuna study")
    return path, value


def submit(root: Path, concurrency: int, execute: bool):
    path, manifest = _manifest(root)
    if manifest["array_job_id"]:
        raise RuntimeError(f"Already submitted: {manifest['array_job_id']}")
    if not 1 <= concurrency <= 50:
        raise ValueError("Concurrency must be 1..50")
    n = len(manifest["records"])
    if not n:
        print("No trials to submit")
        return
    script = Path(__file__).resolve().parents[1] / "jobs" / "sinz_optuna_test_eval.pbs"
    command = ["qsub", "-J", f"1-{n}%{min(n, concurrency)}", "-v",
               f"SINZ_TEST_MANIFEST={path}", str(script)]
    if not execute:
        print("DRY RUN:", " ".join(command))
        return
    try:
        result = subprocess.run(command, text=True, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        print(exc.stderr, file=sys.stderr, end="")
        print(exc.stdout, file=sys.stderr, end="")
        raise
    job_id = result.stdout.strip()
    if not job_id:
        raise RuntimeError("qsub returned no PBS job ID")
    manifest["array_job_id"] = job_id
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Scheduled {n} evaluations (max {min(n, concurrency)} parallel): {job_id}")


def verify_record(manifest_path: Path, index: int):
    manifest = _read(manifest_path)
    records = [r for r in manifest["records"] if r["index"] == index]
    if len(records) != 1:
        raise ValueError(f"Unexpected PBS index {index}")
    record = records[0]
    trial_dir = Path(record["trial_dir"]).resolve()
    if trial_dir.parent != Path(manifest["study"]).resolve() / "trials":
        raise ValueError("Trial path outside frozen study")
    result_path = trial_dir / "result.json"
    if _sha(result_path) != record["result_sha256"]:
        raise ValueError("Trial result changed since test manifest creation")
    if _read(result_path).get("status") != "completed":
        raise ValueError("Trial no longer completed")
    return record


def _field(obj, *parts):
    for name in parts:
        if obj is None:
            return None
        obj = obj.get(name)
    return obj


def summary(root: Path, output: Path | None = None):
    """One deterministic comparison table, ordered by Optuna trial number."""
    rows = []
    for trial_dir in sorted((root / "trials").glob("trial-*"),
                            key=lambda p: int(p.name.split("-")[-1])):
        path = trial_dir / "result.json"
        if not path.exists():
            continue
        result = _read(path)
        if result.get("status") != "completed":
            continue
        run_id = result["run_id"]
        evaluation = _evaluation_dir(trial_dir, run_id)
        metrics_file = evaluation / "metrics.json"
        protocols_file = evaluation / (METRICS_FILE + ".json")
        metrics = _read(metrics_file) if metrics_file.exists() else {}
        scores = _read(protocols_file) if protocols_file.exists() else {}
        rows.append(dict(
            trial=int(trial_dir.name.split("-")[-1]),
            run_id=run_id,
            val_corr=float(result["objective"]),
            test_corr=_field(metrics, "corr_to_average", "mean"),
            test_corr_median=_field(metrics, "corr_to_average", "median"),
            cadena_corr=_field(scores, "cadena2024_tracked", "cc_avg_mean"),
            cadena_feve=_field(scores, "cadena2024_tracked", "feve_mean"),
            cadena_n=_field(scores, "cadena2024_tracked", "n_neurons"),
            bbscore=_field(scores, "bbscore_zwm", "ceiled_median"),
            bbscore_n=_field(scores, "bbscore_zwm", "n_neurons"),
            bbscore_clipped=_field(scores, "bbscore_zwm", "n_clipped_ceiling"),
            scored=bool(scores and metrics and _finished(evaluation)),
        ))
    headings = list(rows[0]) if rows else []
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headings)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {output}")
    n = sum(row["scored"] for row in rows)
    print(f"Scored {n}/{len(rows)} completed Sinz Optuna trials")
    for row in sorted(rows, key=lambda x: x["val_corr"], reverse=True):
        def fmt(v):
            return "-" if v is None else f"{v:.4f}"
        print(f"trial {row['trial']:02d}: val={fmt(row['val_corr'])} "
              f"test={fmt(row['test_corr'])} FEVE={fmt(row['cadena_feve'])} "
              f"BBScore={fmt(row['bbscore'])} {'OK' if row['scored'] else 'pending'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "submit", "status", "summary"):
        p = commands.add_parser(name)
        p.add_argument("--root", required=True, type=Path)
        if name == "submit":
            p.add_argument("--concurrency", type=int, default=5)
            p.add_argument("--execute", action="store_true")
        if name == "summary":
            p.add_argument("--output", type=Path)
    check = commands.add_parser("verify-record")
    check.add_argument("--manifest", required=True, type=Path)
    check.add_argument("--index", required=True, type=int)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.root)
    elif args.command == "submit":
        submit(args.root, args.concurrency, args.execute)
    elif args.command == "verify-record":
        record = verify_record(args.manifest, args.index)
        print(record["trial_dir"])
        print(record["run_id"])
    elif args.command == "summary":
        summary(args.root, args.output)
    else:
        path, manifest = _manifest(args.root)
        print("Array:", manifest["array_job_id"])
        print("Frozen tasks:", len(manifest["records"]))
        summary(args.root)


if __name__ == "__main__":
    main()
