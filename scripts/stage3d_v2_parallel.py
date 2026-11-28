#!/usr/bin/env python
"""Stage 3D V2 PARALLEL comparison — manual CLI (separately versioned).

This script is a NEW execution path. It does not modify or replace the frozen
serial runner/audit/report/config. It reuses the same unchanged selection and
classifier logic and parallelizes only independent keys across processes.

The user runs every phase. This script never launches background jobs.

Subcommands:
  prepare   --config PATH --run-id RUN_ID
  preflight --run-id RUN_ID
  smoke     --run-id RUN_ID [--workers N]
  evaluate  --run-id RUN_ID --authorize-full-evaluation [--workers N] [--resume]
  classify  --run-id RUN_ID --authorize-classification [--workers N] [--resume]
  status    --run-id RUN_ID
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PROJECT = Path(__file__).resolve().parents[1]
_OUT_ENV = os.environ.get("RESEARCH_OUTPUT_ROOT", "")
if not _OUT_ENV or not Path(_OUT_ENV).is_absolute():
    # Fail lazily at command time where possible; keep import-safe for tests.
    OUT_ROOT = Path(_OUT_ENV) / "ossfs-dd-reproduction" / "stage3d_v2_parallel"
else:
    OUT_ROOT = Path(_OUT_ENV) / "ossfs-dd-reproduction" / "stage3d_v2_parallel"
V1_ROOT = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", "")) / "ossfs-dd-reproduction" / "stage3d" / "20261102T042840Z"

SCIENTIFIC_METHOD_VERSION = "batch_score_shared_v2"
PARALLEL_EXECUTION_MODEL = "process_pool_spawn_parent_atomic_publish"
ALLOWED_WORKERS = (1, 2, 4)


def utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_once(path: Path, payload: dict) -> None:
    if path.exists():
        raise SystemExit(f"REFUSING to overwrite: {path}")
    atomic_write_json(path, payload)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def run_id_dir(run_id: str) -> Path:
    return OUT_ROOT / f"comparison_{run_id}"


def load_frozen(run_id: str) -> dict:
    fp = run_id_dir(run_id) / "FROZEN_PROTOCOL.yaml"
    if not fp.exists():
        raise SystemExit("FROZEN_PROTOCOL.yaml missing; run prepare first")
    return yaml.safe_load(fp.read_text(encoding="utf-8"))


def expected_selection_keys(config: dict) -> set[str]:
    keys = set()
    for arm_name, arm in config["experiment"]["arms"].items():
        for ds in arm["datasets"]:
            for s in arm["seeds"]:
                for f in arm["folds"]:
                    keys.add(f"{ds}_seed{s}_fold{f}__{arm_name}")
    return keys


def expected_classifier_keys(sel_keys: set[str], classifiers: list[str]) -> set[str]:
    return {f"{k}__{c}" for k in sel_keys for c in classifiers}


def validate_workers(n: int) -> int:
    n = int(n)
    if n not in ALLOWED_WORKERS:
        raise SystemExit(f"workers must be one of {ALLOWED_WORKERS}; got {n}")
    return n


def _worker_init(blas_threads: int = 1) -> None:
    # Set before heavy numeric imports in worker process.
    v = str(int(blas_threads))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[k] = v


_DATASET_CACHE: dict[str, tuple[Any, Any, Any]] = {}


def _load_dataset_cached(dataset: str):
    if dataset in _DATASET_CACHE:
        return _DATASET_CACHE[dataset]
    from ossfs_dd.runner import load_dataset

    X, y, _ = load_dataset(dataset)
    if hasattr(X, "tocsr"):
        X = X.toarray()
    import numpy as np

    X = np.asarray(X)
    y = np.asarray(y)
    _DATASET_CACHE[dataset] = (X, y, None)
    return _DATASET_CACHE[dataset]


def run_one_selection(payload: dict) -> dict:
    """Pure per-key selection. Top-level for ProcessPoolExecutor pickling."""
    import hashlib
    import json
    import time

    import numpy as np

    from ossfs_dd_data.workspace import splits_dir, stream_orders_dir
    from ossfs_dd_stage3d.scheduler import batch_size_for_p, make_schedule
    from ossfs_dd_stage3d.selector import make_continuous_batch_v2, make_discrete_batch_v2

    key = payload["key"]
    d = payload["dataset"]
    s = payload["seed"]
    f = payload["fold"]
    a = payload["arm"]
    metric = payload["metric"]
    run_id = payload["run_id"]
    workers = payload["workers"]
    try:
        X, y, _ = _load_dataset_cached(d)
        split = json.loads((splits_dir(d) / f"seed_{s}.json").read_text(encoding="utf-8"))
        tr = np.asarray(split["folds"][f]["train"], dtype=np.int64)
        order = np.asarray(json.loads(
            (stream_orders_dir(d) / f"seed_{s}.json").read_text(encoding="utf-8")
        )["arrival_order"], dtype=np.int64)
        sched = make_schedule(order, d, s, f)
        flat = sched["flattened_order"]
        B = batch_size_for_p(int(X.shape[1]))
        Xtr = X[tr]
        labels = y[tr]
        use_ev = (a == "C4_V2")
        is_cont = metric in ("standard_fisherz_effect_only", "standard_fisherz_normalized_p")
        bs, _, _ = (make_continuous_batch_v2(labels, use_evidence=use_ev)
                    if is_cont else make_discrete_batch_v2(labels))
        j = 0
        t0 = time.perf_counter()
        while j < len(flat):
            chunk = [int(x) for x in flat[j:j + B]]
            cols = [Xtr[:, x].copy() for x in chunk]
            bs.consume_batch(chunk, cols)
            j += B
        bs.finalize_stream()
        elapsed = time.perf_counter() - t0
        sel_ids = [int(v) for v in bs.candidates.feature_ids()]
        rec = {
            "schema": "ossfs-dd-reproduction/stage3d_v2/selection/1.0",
            "run_id": run_id,
            "key": key,
            "dataset": d, "seed": s, "fold": f, "arm": a,
            "method_version": SCIENTIFIC_METHOD_VERSION,
            "execution_model": PARALLEL_EXECUTION_MODEL,
            "execution_workers": int(workers),
            "n_features_total": int(X.shape[1]),
            "n_selected": len(sel_ids),
            "selected_feature_ids": sel_ids,
            "n_batches": int(bs.state.n_batches),
            "pool_flushes": int(bs.state.pool_flushes),
            "finalized": bool(getattr(bs, "_finalized", False)),
            "selection_seconds": round(elapsed, 6),
            "split_train_sha256": hashlib.sha256(tr.tobytes()).hexdigest(),
            "schedule_hash": sched["hashes"]["flattened_order_sha256"],
        }
        return {"ok": True, "key": key, "record": rec}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "key": key, "error": f"{type(exc).__name__}: {exc}"}


def run_one_classification(payload: dict) -> dict:
    """Pure per-key classifier fit. Top-level for ProcessPoolExecutor pickling."""
    import hashlib
    import json
    import time
    import warnings as _w

    import numpy as np
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    from ossfs_dd_data.workspace import splits_dir

    key = payload.get("key") or payload.get("record_id")
    try:
        sel_rec = payload["selection_record"]
        clf_name = payload["classifier"]
        d, s, f = sel_rec["dataset"], sel_rec["seed"], sel_rec["fold"]
        sel_ids = list(sel_rec.get("selected_feature_ids") or [])
        X, y, _ = _load_dataset_cached(d)
        split = json.loads((splits_dir(d) / f"seed_{s}.json").read_text(encoding="utf-8"))
        tr = np.asarray(split["folds"][f]["train"], dtype=np.int64)
        te = np.asarray(split["folds"][f]["test"], dtype=np.int64)
        ytr, yte = y[tr], y[te]

        def build(clf: str):
            if clf == "knn":
                return KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="minkowski", p=2)
            if clf == "svm":
                return SVC(kernel="linear", C=1.0, tol=0.001, max_iter=2000000)
            if clf == "cart":
                return DecisionTreeClassifier(criterion="gini", splitter="best", random_state=11)
            raise ValueError(clf)  # noqa: TRY301

        def subset_hash(ids: list[int]) -> str:
            return hashlib.sha256(json.dumps([int(x) for x in ids]).encode()).hexdigest()

        if not sel_ids:
            rec = {
                "record_id": key, "classifier": clf_name, "status": "EMPTY_SELECTION",
                "dataset": d, "seed": s, "fold": f, "arm": sel_rec.get("arm"),
                "method_version": SCIENTIFIC_METHOD_VERSION,
                "execution_model": PARALLEL_EXECUTION_MODEL,
                "execution_workers": int(payload["workers"]),
                "accuracy": None, "balanced_accuracy": None, "n_test": len(te),
                "n_correct": None, "n_selected": 0,
                "split_train_sha256": sel_rec.get("split_train_sha256"),
                "schedule_hash": sel_rec.get("schedule_hash"),
            }
            return {"ok": True, "key": key, "record": rec}

        Xtr = X[tr][:, sel_ids]
        Xte = X[te][:, sel_ids]
        est = build(clf_name)
        t0 = time.perf_counter()
        try:
            with _w.catch_warnings(record=True) as caught:
                _w.simplefilter("always")
                est.fit(Xtr, ytr)
            yhat = est.predict(Xte)
            n_test = len(yte)
            n_correct = int(np.sum(yhat == yte))
            early = [str(w.message) for w in caught
                     if "Convergence" in str(w.message) or "terminated early" in str(w.message)]
            n_iter_vec = None
            if clf_name == "svm":
                ni = getattr(est, "n_iter_", None)
                n_iter_vec = [int(v) for v in np.ravel(ni)] if ni is not None else None
            rec = {
                "record_id": key, "classifier": clf_name, "status": "COMPLETED",
                "dataset": d, "seed": s, "fold": f, "arm": sel_rec.get("arm"),
                "method_version": SCIENTIFIC_METHOD_VERSION,
                "execution_model": PARALLEL_EXECUTION_MODEL,
                "execution_workers": int(payload["workers"]),
                "accuracy": n_correct / n_test if n_test else None,
                "balanced_accuracy": float(balanced_accuracy_score(yte, yhat)),
                "n_correct": n_correct, "n_test": n_test, "n_selected": len(sel_ids),
                "converged": not bool(early),
                "early_termination_warnings": early,
                "n_iter_vector": n_iter_vec,
                "estimator_params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                     for k, v in sorted(est.get_params(deep=False).items())},
                "fit_seconds": round(time.perf_counter() - t0, 6),
                "subset_ids_sha256": subset_hash(sel_ids),
                "split_train_sha256": sel_rec.get("split_train_sha256"),
                "schedule_hash": sel_rec.get("schedule_hash"),
            }
        except Exception as exc:  # noqa: BLE001
            rec = {
                "record_id": key, "classifier": clf_name, "status": "FIT_ERROR",
                "dataset": d, "seed": s, "fold": f, "arm": sel_rec.get("arm"),
                "method_version": SCIENTIFIC_METHOD_VERSION,
                "execution_model": PARALLEL_EXECUTION_MODEL,
                "execution_workers": int(payload["workers"]),
                "accuracy": None, "balanced_accuracy": None,
                "n_test": len(te), "n_correct": None, "n_selected": len(sel_ids),
                "converged": None, "error": f"{type(exc).__name__}: {exc}",
                "subset_ids_sha256": subset_hash(sel_ids),
                "split_train_sha256": sel_rec.get("split_train_sha256"),
                "schedule_hash": sel_rec.get("schedule_hash"),
            }
        return {"ok": True, "key": key, "record": rec}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "key": key, "error": f"{type(exc).__name__}: {exc}"}


# ================================================================ prepare

def cmd_prepare(args) -> int:
    cfg_path = Path(args.config)
    config_text = cfg_path.read_text(encoding="utf-8")
    config = yaml.safe_load(config_text)
    run_dir = run_id_dir(args.run_id)
    if run_dir.exists():
        raise SystemExit(f"REFUSING to overwrite existing run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_sha = sha256_file(cfg_path)
    (run_dir / "SOURCE_CONFIG.yaml").write_text(config_text, encoding="utf-8")

    frozen = dict(config)
    frozen["frozen_utc"] = utcnow()
    frozen["run_id"] = args.run_id
    frozen["config_sha256"] = cfg_sha
    frozen["source_config_sha256"] = cfg_sha
    frozen["declared_as_preregistration"] = False
    (run_dir / "FROZEN_PROTOCOL.yaml").write_text(
        yaml.safe_dump(frozen, sort_keys=False, allow_unicode=True), encoding="utf-8")

    from ossfs_dd_data.workspace import manifest_path, processed_dir, resolve
    datasets = {}
    for ds in frozen["authorization"]["datasets"]:
        man = json.loads(manifest_path(ds).read_text(encoding="utf-8"))
        schema = json.loads((processed_dir(ds) / "schema.json").read_text(encoding="utf-8"))
        disk = sha256_file(resolve(schema["X"]["path"]))
        ok = (man["stage1_verdict"]["status"] == "EXACT_VERIFIED" and disk == schema["X"]["sha256"])
        datasets[ds] = {"status": man["stage1_verdict"]["status"], "sha256_ok": ok}
        if not ok:
            raise SystemExit(f"{ds}: provenance failed")

    sel_keys = sorted(expected_selection_keys(frozen))
    clf_keys = sorted(expected_classifier_keys(set(sel_keys), frozen["experiment"]["classifiers"]))

    closure_files = [
        "src/ossfs_dd_stage3d/batch_selector_v2.py",
        "src/ossfs_dd_stage3d/batch_selector.py",
        "src/ossfs_dd_stage3d/selector.py",
        "src/ossfs_dd_stage3d/scheduler.py",
        "src/ossfs_dd_stage3d/standard_fisherz.py",
        "src/ossfs_dd/moments.py",
        "src/ossfs_dd/pools.py",
        "src/ossfs_dd/decisions.py",
        "scripts/stage3d_v2_parallel.py",
        "scripts/stage3d_v2_parallel_audit.py",
        "scripts/stage3d_v2_parallel_report.py",
        "configs/stage3d_v2_parallel_v1.yaml",
    ]
    closure = {}
    for f in closure_files:
        p = PROJECT / f
        if p.exists() and p.is_file():
            closure[f] = sha256_file(p)

    # V1 comparator inventory (exact required-key coverage derived from V2 grid)
    v1_raw = V1_ROOT / "raw_records"
    v1_clf_dir = V1_ROOT / "classifiers"
    v1_sel = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(v1_raw.glob("*.json"))] if v1_raw.exists() else []
    v1_clf = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(v1_clf_dir.glob("*.json"))] if v1_clf_dir.exists() else []
    v1_sel_by_key = {}
    v1_sel_dupes = []
    for r in v1_sel:
        if not isinstance(r, dict):
            continue
        arm = r.get("arm")
        if arm in ("D2", "C2", "C4"):
            k = f"{r.get('dataset')}_seed{r.get('seed')}_fold{r.get('fold')}__{arm}"
            if k in v1_sel_by_key:
                v1_sel_dupes.append(k)
            else:
                v1_sel_by_key[k] = r
    v1_batch_keys = set(v1_sel_by_key.keys())
    v1_batch_clf_keys = set()
    v1_clf_dupes = []
    seen_v1_clf = set()
    for c in v1_clf:
        if not isinstance(c, dict):
            continue
        rid = c.get("record_id", "")
        if "__" not in rid:
            continue
        sel_part, _ = rid.rsplit("__", 1)
        if "__" not in sel_part:
            continue
        _, arm = sel_part.rsplit("__", 1)
        if arm not in ("D2", "C2", "C4"):
            continue
        if rid in seen_v1_clf:
            v1_clf_dupes.append(rid)
        else:
            seen_v1_clf.add(rid)
            v1_batch_clf_keys.add(rid)

    _v2_to_v1_arm = {"D2_V2": "D2", "D2_V2_pilot": "D2", "C2_V2": "C2", "C4_V2": "C4"}
    expected_v1_sel = set()
    for k in sel_keys:
        head, arm = k.rsplit("__", 1)
        v1_arm = _v2_to_v1_arm.get(arm)
        if v1_arm is not None:
            expected_v1_sel.add(f"{head}__{v1_arm}")
    expected_v1_clf = {f"{k}__{c}" for k in expected_v1_sel for c in frozen["experiment"]["classifiers"]}
    missing_v1_sel = sorted(expected_v1_sel - v1_batch_keys)
    missing_v1_clf = sorted(expected_v1_clf - v1_batch_clf_keys)
    control_ok = (not missing_v1_sel and not missing_v1_clf and not v1_sel_dupes and not v1_clf_dupes
                  and v1_batch_keys == expected_v1_sel and v1_batch_clf_keys == expected_v1_clf)

    write_once(run_dir / "closure_hashes.json", closure)
    write_once(run_dir / "comparison_key_manifest.json", {
        "n_selection_keys": len(sel_keys), "n_classifier_keys": len(clf_keys),
        "selection_keys": sel_keys, "classifier_keys": clf_keys,
    })
    write_once(run_dir / "control_source_inventory.json", {
        "v1_run_id": "20261102T042840Z",
        "v1_n_selections": len(v1_sel), "v1_n_classifiers": len(v1_clf),
        "v1_batch_arm_selection_keys": sorted(v1_batch_keys),
        "v1_batch_arm_classifier_keys": sorted(v1_batch_clf_keys),
        "expected_v1_selection_keys": sorted(expected_v1_sel),
        "expected_v1_classifier_keys": sorted(expected_v1_clf),
        "missing_v1_selection_keys": missing_v1_sel,
        "missing_v1_classifier_keys": missing_v1_clf,
        "duplicate_v1_selection_keys": sorted(set(v1_sel_dupes)),
        "duplicate_v1_classifier_keys": sorted(set(v1_clf_dupes)),
        "control_evidence_status": ("AVAILABLE" if control_ok else "CONTROL_EVIDENCE_BLOCKED"),
    })
    write_once(run_dir / "PREFLIGHT.json", {
        "status": "PENDING", "run_id": args.run_id,
        "config_sha256": cfg_sha, "frozen_utc": frozen["frozen_utc"],
        "closure": closure, "datasets": datasets,
        "execution_model": PARALLEL_EXECUTION_MODEL,
        "allowed_workers": list(ALLOWED_WORKERS),
    })
    write_once(run_dir / "dataset_provenance.json", datasets)
    print(f"  prepare: run_dir={run_dir}")
    print(f"  config sha256={cfg_sha[:16]}")
    print(f"  expected selections={len(sel_keys)} classifiers={len(clf_keys)}")
    print(f"  V1 evidence: {'AVAILABLE' if control_ok else 'CONTROL_EVIDENCE_BLOCKED'}")
    print("  NEXT: run pytest/lint manually, then preflight")
    return 0


# =============================================================== preflight

def cmd_preflight(args) -> int:
    run_dir = run_id_dir(args.run_id)
    frozen = load_frozen(args.run_id)
    blockers = []
    for name in ("pytest", "ruff"):
        log = run_dir / f"{name}_preflight.log"
        ext = run_dir / f"{name}_preflight.exit"
        if not log.exists() or not ext.exists():
            blockers.append(f"{name}: log or exit file missing")
            continue
        rc = int(ext.read_text(encoding="utf-8").strip())
        if rc != 0:
            blockers.append(f"{name}: exit code {rc} != 0")
    inv = json.loads((run_dir / "control_source_inventory.json").read_text(encoding="utf-8"))
    if inv.get("control_evidence_status") != "AVAILABLE":
        blockers.append("V1 comparator evidence is CONTROL_EVIDENCE_BLOCKED")
    else:
        if set(inv.get("v1_batch_arm_selection_keys", [])) != set(inv.get("expected_v1_selection_keys", [])):
            blockers.append("V1 selection key set does not exactly match required V2->V1 mapping")
        if set(inv.get("v1_batch_arm_classifier_keys", [])) != set(inv.get("expected_v1_classifier_keys", [])):
            blockers.append("V1 classifier key set does not exactly match required V2->V1 mapping")
    prov = json.loads((run_dir / "dataset_provenance.json").read_text(encoding="utf-8"))
    for ds, d in prov.items():
        if not d.get("sha256_ok"):
            blockers.append(f"{ds}: provenance hash failed")
    if frozen.get("declared_as_preregistration"):
        blockers.append("config falsely claims preregistration")

    if blockers:
        write_once(run_dir / "PREFLIGHT_BLOCKED.json", {"status": "BLOCKED", "blockers": blockers, "utc": utcnow()})
        print(f"  preflight BLOCKED ({len(blockers)} blockers):")
        for b in blockers:
            print(f"    - {b}")
        return 1
    write_once(run_dir / "PREFLIGHT_PASS.json", {
        "status": "PASS", "run_id": args.run_id, "utc": utcnow(),
        "config_sha256": frozen.get("config_sha256"), "blockers": [],
    })
    print("  preflight PASS")
    return 0


# ================================================================== smoke

SMOKE_CASES = [
    {"key": "MADELON_seed11_fold0__D2_V2_pilot", "dataset": "MADELON", "seed": 11, "fold": 0, "arm": "D2_V2_pilot", "metric": "discrete_information"},
    {"key": "ARCENE_seed11_fold0__D2_V2", "dataset": "ARCENE", "seed": 11, "fold": 0, "arm": "D2_V2", "metric": "discrete_information"},
    {"key": "SRBCT_seed11_fold0__C2_V2", "dataset": "SRBCT", "seed": 11, "fold": 0, "arm": "C2_V2", "metric": "standard_fisherz_effect_only"},
    {"key": "SRBCT_seed11_fold0__C4_V2", "dataset": "SRBCT", "seed": 11, "fold": 0, "arm": "C4_V2", "metric": "standard_fisherz_normalized_p"},
]

COMPARE_FIELDS = ["selected_feature_ids", "n_selected", "n_batches", "pool_flushes",
                  "finalized", "split_train_sha256", "schedule_hash", "n_features_total"]


def _run_smoke_process_pool(cases: list[dict], workers: int, run_id: str, out_dir: Path) -> dict:
    """Run smoke cases through real ProcessPoolExecutor spawn workers."""
    import shutil
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payloads = [{**c, "run_id": run_id, "workers": workers} for c in cases]
    failures: list[dict] = []
    done = 0
    t0 = time.perf_counter()
    ctx = __import__("multiprocessing").get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=(1,)) as ex:
        futs = {ex.submit(run_one_selection, p): p["key"] for p in payloads}
        for fut in as_completed(futs):
            key = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "key": key, "error": f"{type(exc).__name__}: {exc}"}
            done += _handle_result(res, out_dir, "key", failures)
    elapsed = time.perf_counter() - t0
    records = {}
    for p in out_dir.glob("*.json"):
        rec = json.loads(p.read_text(encoding="utf-8"))
        records[rec.get("key", p.stem)] = rec
    return {
        "workers": workers, "elapsed_seconds": round(elapsed, 6),
        "done": done, "failures": failures, "records": records,
    }


def cmd_smoke(args) -> int:
    run_dir = run_id_dir(args.run_id)
    pp = run_dir / "PREFLIGHT_PASS.json"
    if not pp.exists():
        raise SystemExit("PREFLIGHT_PASS.json missing")
    workers = validate_workers(args.workers)
    smoke_dir = run_dir / "smoke"
    smoke_dir.mkdir(exist_ok=True)

    # Real multiprocessing smoke: run the same bounded cases through spawn
    # ProcessPoolExecutor with workers=1 (process) and workers=N, compare
    # non-timing fields. Uses temporary smoke subdirs; does not touch selection_records.
    r1 = _run_smoke_process_pool(SMOKE_CASES, 1, args.run_id, smoke_dir / "parity_w1")
    rN = _run_smoke_process_pool(SMOKE_CASES, workers, args.run_id, smoke_dir / f"parity_w{workers}")

    blockers = []
    results = {}
    for case in SMOKE_CASES:
        k = case["key"]
        rec1 = r1["records"].get(k)
        recN = rN["records"].get(k)
        if rec1 is None:
            blockers.append(f"{k}: missing 1-worker record")
            continue
        if recN is None:
            blockers.append(f"{k}: missing {workers}-worker record")
            continue
        mismatches = {fld: {"w1": rec1.get(fld), f"w{workers}": recN.get(fld)}
                      for fld in COMPARE_FIELDS if rec1.get(fld) != recN.get(fld)}
        if mismatches:
            blockers.append(f"{k}: parity mismatch {list(mismatches.keys())}")
        results[k] = {
            "n_selected": rec1.get("n_selected"),
            "finalized": rec1.get("finalized"),
            "parity_ok": not mismatches,
            "mismatch_fields": list(mismatches.keys()),
        }
    if r1["failures"]:
        blockers.append(f"worker=1 failures: {r1['failures'][:3]}")
    if rN["failures"]:
        blockers.append(f"worker={workers} failures: {rN['failures'][:3]}")

    # Real multiprocessing classifier smoke: use same record format as main run.
    clf_smoke = {"status": "SKIPPED"}
    sel_smoke_key = "MADELON_seed11_fold0__D2_V2_pilot"
    sel_smoke_rec = r1["records"].get(sel_smoke_key)
    if sel_smoke_rec and not blockers:
        clf_key = f"{sel_smoke_key}__knn"
        clf_payload_base = {
            "key": clf_key, "record_id": clf_key, "classifier": "knn",
            "selection_record": sel_smoke_rec, "run_id": args.run_id,
        }
        clf_w1_dir = smoke_dir / "clf_parity_w1"
        clf_wN_dir = smoke_dir / f"clf_parity_w{workers}"
        import shutil
        for d in (clf_w1_dir, clf_wN_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        def _run_clf_smoke(w: int, out_dir: Path):
            payloads = [{**clf_payload_base, "workers": w}]
            failures = []
            done = 0
            ctx = __import__("multiprocessing").get_context("spawn")
            with ProcessPoolExecutor(max_workers=w, mp_context=ctx, initializer=_worker_init, initargs=(1,)) as ex:
                futs = {ex.submit(run_one_classification, p): p["record_id"] for p in payloads}
                for fut in as_completed(futs):
                    k = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        res = {"ok": False, "key": k, "error": f"{type(exc).__name__}: {exc}"}
                    done += _handle_result(res, out_dir, "record_id", failures)
            recs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in out_dir.glob("*.json")}
            return {"done": done, "failures": failures, "records": recs}
        c1 = _run_clf_smoke(1, clf_w1_dir)
        cN = _run_clf_smoke(workers, clf_wN_dir)
        rec1 = c1["records"].get(clf_key)
        recN = cN["records"].get(clf_key)
        clf_compare = ["record_id", "classifier", "status", "dataset", "seed", "fold", "arm",
                       "method_version", "accuracy", "balanced_accuracy", "n_correct", "n_test",
                       "n_selected", "subset_ids_sha256", "split_train_sha256", "schedule_hash",
                       "estimator_params"]
        clf_mm = {}
        if rec1 is None or recN is None:
            blockers.append(f"classifier smoke missing record: {clf_key}")
        else:
            clf_mm = {f: {"w1": rec1.get(f), f"w{workers}": recN.get(f)}
                      for f in clf_compare if rec1.get(f) != recN.get(f)}
            if clf_mm:
                blockers.append(f"classifier smoke parity mismatch: {list(clf_mm.keys())}")
            if rec1.get("status") != "COMPLETED":
                blockers.append(f"classifier smoke status not COMPLETED: {rec1.get('status')}")
        if c1["failures"] or cN["failures"]:
            blockers.append(f"classifier smoke failures: {c1['failures'][:2]} {cN['failures'][:2]}")
        clf_smoke = {
            "status": "PASS" if not any("classifier smoke" in str(b) for b in blockers) else "BLOCKED",
            "key": clf_key, "parity_ok": not clf_mm and rec1 is not None and recN is not None,
            "mismatch_fields": list(clf_mm.keys()),
        }
    elif not sel_smoke_rec:
        blockers.append("classifier smoke skipped: missing MADELON selection smoke record")

    payload_out = {
        "status": "PASS" if not blockers else "BLOCKED",
        "run_id": args.run_id, "utc": utcnow(),
        "workers_compared": [1, workers],
        "real_multiprocessing": True,
        "timings_seconds": {"w1": r1["elapsed_seconds"], f"w{workers}": rN["elapsed_seconds"]},
        "results": results,
        "classifier_smoke": clf_smoke,
        "blockers": blockers,
        "note": "Real spawn ProcessPoolExecutor smoke on bounded selection+classifier cases; compares non-timing fields only. Not a full benchmark.",
    }
    if blockers:
        write_once(run_dir / "SMOKE_BLOCKED.json", payload_out)
        print(f"  smoke BLOCKED: {blockers}")
        return 1
    write_once(run_dir / "SMOKE_PASS.json", payload_out)
    print(f"  smoke PASS: {json.dumps(results)}")
    return 0


# =============================================================== parity / benchmark

def _default_parity_cases() -> list[dict]:
    return list(SMOKE_CASES)


def cmd_parity(args) -> int:
    """Measured parity diagnostics on bounded selection keys (user-run only)."""
    run_dir = run_id_dir(args.run_id)
    if not (run_dir / "PREFLIGHT_PASS.json").exists():
        raise SystemExit("PREFLIGHT_PASS.json missing")
    ref_w = validate_workers(args.reference_workers)
    tgt_w = validate_workers(args.workers)
    cases = _default_parity_cases()
    diag_dir = run_dir / "diagnostics"
    diag_dir.mkdir(exist_ok=True)

    r_ref = _run_smoke_process_pool(cases, ref_w, args.run_id, diag_dir / f"parity_ref_w{ref_w}")
    r_tgt = _run_smoke_process_pool(cases, tgt_w, args.run_id, diag_dir / f"parity_tgt_w{tgt_w}")

    mismatches_all = []
    per_key = {}
    for c in cases:
        k = c["key"]
        a = r_ref["records"].get(k)
        b = r_tgt["records"].get(k)
        if not a or not b:
            mismatches_all.append({"key": k, "error": "missing record"})
            per_key[k] = {"ok": False, "error": "missing record"}
            continue
        mm = {f: {"ref": a.get(f), "tgt": b.get(f)} for f in COMPARE_FIELDS if a.get(f) != b.get(f)}
        if mm:
            mismatches_all.append({"key": k, "mismatch_fields": list(mm.keys())})
        per_key[k] = {"ok": not mm, "mismatch_fields": list(mm.keys()), "n_selected": a.get("n_selected")}

    # Optional: compare against frozen serial V2 reference run records.
    serial_compare = {"enabled": False}
    serial_run_id = getattr(args, "serial_run_id", None)
    if serial_run_id:
        serial_dir = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", "")) / "ossfs-dd-reproduction" / "stage3d_v2" / f"comparison_{serial_run_id}" / "selection_records"
        serial_compare = {"enabled": True, "serial_run_id": serial_run_id, "serial_dir": str(serial_dir), "mismatches": []}
        for c in cases:
            k = c["key"]
            sp = serial_dir / f"{k}.json"
            cur = r_ref["records"].get(k)
            if not sp.exists():
                serial_compare["mismatches"].append({"key": k, "error": "missing serial reference record"})
                continue
            if cur is None:
                serial_compare["mismatches"].append({"key": k, "error": "missing current record"})
                continue
            try:
                srec = json.loads(sp.read_text(encoding="utf-8"))
            except Exception as err:  # noqa: BLE001
                serial_compare["mismatches"].append({"key": k, "error": f"unreadable serial record: {err}"})
                continue
            mm = {f: {"serial": srec.get(f), "current": cur.get(f)} for f in COMPARE_FIELDS if srec.get(f) != cur.get(f)}
            if mm:
                serial_compare["mismatches"].append({"key": k, "mismatch_fields": list(mm.keys())})
        if serial_compare["mismatches"]:
            mismatches_all.extend([{"key": m["key"], "serial_reference": m} for m in serial_compare["mismatches"]])

    out = {
        "status": "PASS" if not mismatches_all else "FAIL",
        "run_id": args.run_id, "utc": utcnow(),
        "reference_workers": ref_w, "target_workers": tgt_w,
        "real_multiprocessing": True,
        "n_cases": len(cases), "n_mismatches": len(mismatches_all),
        "mismatches": mismatches_all, "per_key": per_key,
        "serial_reference_compare": serial_compare,
        "timings_seconds": {f"w{ref_w}": r_ref["elapsed_seconds"], f"w{tgt_w}": r_tgt["elapsed_seconds"]},
    }
    atomic_write_json(diag_dir / "PARITY_DIAGNOSTICS.json", out)
    print(f"  parity diagnostics: {out['status']} mismatches={len(mismatches_all)}")
    return 0 if out["status"] == "PASS" else 1


def cmd_benchmark(args) -> int:
    """Measured speed diagnostics on bounded selection keys (user-run only)."""
    run_dir = run_id_dir(args.run_id)
    if not (run_dir / "PREFLIGHT_PASS.json").exists():
        raise SystemExit("PREFLIGHT_PASS.json missing")
    workers = [validate_workers(int(w)) for w in args.workers]
    cases = _default_parity_cases()
    diag_dir = run_dir / "diagnostics"
    diag_dir.mkdir(exist_ok=True)

    runs = {}
    for w in workers:
        r = _run_smoke_process_pool(cases, w, args.run_id, diag_dir / f"bench_w{w}")
        per_key_sec = {k: rec.get("selection_seconds") for k, rec in r["records"].items()}
        runs[str(w)] = {
            "workers": w,
            "wall_clock_seconds": r["elapsed_seconds"],
            "n_cases": len(cases),
            "n_failures": len(r["failures"]),
            "failures": r["failures"][:10],
            "per_key_selection_seconds": per_key_sec,
        }
    wall = {k: v["wall_clock_seconds"] for k, v in runs.items()}
    base = wall.get("1")
    speedup = {k: (base / v if base and v else None) for k, v in wall.items()}
    out = {
        "status": "MEASURED", "run_id": args.run_id, "utc": utcnow(),
        "real_multiprocessing": True,
        "cases": [c["key"] for c in cases],
        "runs": runs,
        "wall_clock_seconds": wall,
        "speedup_vs_1_worker": speedup,
        "note": "Bounded diagnostic only; not a scientific speedup claim. User must collect RSS/CPU/I/O separately.",
    }
    atomic_write_json(run_dir / "BENCHMARK.json", out)
    atomic_write_json(diag_dir / "SPEED_DIAGNOSTICS.json", out)
    print(f"  benchmark diagnostics written: {run_dir / 'BENCHMARK.json'}")
    return 0


# =============================================================== evaluate

def _validate_selection_record(existing: dict, key: str) -> None:
    if existing.get("key") != key:
        raise SystemExit(f"STALE_CACHE: {key} key mismatch")
    if existing.get("method_version") != SCIENTIFIC_METHOD_VERSION:
        raise SystemExit(f"STALE_CACHE: {key} method_version mismatch")
    if existing.get("finalized") is not True:
        raise SystemExit(f"STALE_CACHE: {key} not finalized")
    if not existing.get("split_train_sha256") or not existing.get("schedule_hash"):
        raise SystemExit(f"STALE_CACHE: {key} missing split/schedule hash")
    ids = existing.get("selected_feature_ids") or []
    if not isinstance(ids, list) or len(set(ids)) != len(ids):
        raise SystemExit(f"CORRUPT_RECORD: {key} has invalid selected IDs")
    if any((not isinstance(i, int)) or i < 0 for i in ids):
        raise SystemExit(f"CORRUPT_RECORD: {key} has out-of-range ID")


def _run_parallel(payloads: list[dict], workers: int, fn, out_dir: Path, key_field: str) -> tuple[int, list[dict]]:
    failures = []
    done = 0
    if workers == 1:
        for p in payloads:
            res = fn(p)
            done += _handle_result(res, out_dir, key_field, failures)
            if done % 25 == 0:
                print(f"  [{done}/{len(payloads)}]")
        return done, failures

    ctx = __import__("multiprocessing").get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=(1,)) as ex:
        futs = {ex.submit(fn, p): p[key_field] for p in payloads}
        for fut in as_completed(futs):
            key = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "key": key, "error": f"{type(exc).__name__}: {exc}"}
            done += _handle_result(res, out_dir, key_field, failures)
            if done % 25 == 0 or done == len(payloads):
                print(f"  [{done}/{len(payloads)}] last={key}")
    return done, failures


def _handle_result(res: dict, out_dir: Path, key_field: str, failures: list[dict]) -> int:
    key = res.get("key")
    rec_path = out_dir / f"{key}.json"
    if not res.get("ok"):
        failures.append({"key": key, "error": res.get("error")})
        return 1
    rec = res.get("record")
    if not isinstance(rec, dict) or rec.get(key_field) != key:
        failures.append({"key": key, "error": "invalid record/key mismatch"})
        return 1
    if rec_path.exists():
        failures.append({"key": key, "error": "REFUSING duplicate write; record already exists"})
        return 1
    atomic_write_json(rec_path, rec)
    return 1


def cmd_evaluate(args) -> int:
    if not args.authorize_full_evaluation:
        raise SystemExit("REFUSED: --authorize-full-evaluation is required")
    workers = validate_workers(args.workers)
    run_dir = run_id_dir(args.run_id)
    for name in ("PREFLIGHT_PASS.json", "SMOKE_PASS.json"):
        p = run_dir / name
        if not p.exists() or json.loads(p.read_text(encoding="utf-8")).get("status") != "PASS":
            raise SystemExit(f"REFUSED: {name} missing or not PASS")
    frozen = load_frozen(args.run_id)
    manifest = json.loads((run_dir / "comparison_key_manifest.json").read_text(encoding="utf-8"))
    expected_sel = manifest["selection_keys"]
    ledger_dir = run_dir / "selection_records"
    ledger_dir.mkdir(exist_ok=True)

    arm_by_key = {}
    for arm_name, arm in frozen["experiment"]["arms"].items():
        for d in arm["datasets"]:
            for s in arm["seeds"]:
                for f in arm["folds"]:
                    arm_by_key[f"{d}_seed{s}_fold{f}__{arm_name}"] = (d, s, f, arm_name, arm["metric"])

    payloads = []
    done_existing = 0
    for key in expected_sel:
        rec_path = ledger_dir / f"{key}.json"
        if rec_path.exists():
            try:
                existing = json.loads(rec_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as err:
                raise SystemExit(f"CORRUPT_RECORD: {key}") from err
            _validate_selection_record(existing, key)
            done_existing += 1
            continue
        d, s, f, a, metric = arm_by_key[key]
        payloads.append({"key": key, "dataset": d, "seed": s, "fold": f, "arm": a,
                         "metric": metric, "run_id": args.run_id, "workers": workers})

    print(f"  evaluate: existing={done_existing} pending={len(payloads)} workers={workers}")
    done, failures = _run_parallel(payloads, workers, run_one_selection, ledger_dir, "key")
    if failures:
        fail_path = run_dir / "selection_failures.json"
        atomic_write_json(fail_path, {"status": "FAILED", "failures": failures, "utc": utcnow()})
        raise SystemExit(f"FAILED: {len(failures)} selection keys failed; see {fail_path}")
    print(f"  evaluate: {done_existing + done}/{len(expected_sel)} selections completed")
    print(f"  NEXT: python scripts/stage3d_v2_parallel.py classify --run-id {args.run_id} --authorize-classification --workers {workers}")
    return 0


# =============================================================== classify

def _subset_hash(sel_ids: list[int]) -> str:
    return hashlib.sha256(json.dumps([int(x) for x in sel_ids]).encode()).hexdigest()


def _canonical_params(clf: str) -> dict:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    if clf == "knn":
        est = KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="minkowski", p=2)
    elif clf == "svm":
        est = SVC(kernel="linear", C=1.0, tol=0.001, max_iter=2000000)
    elif clf == "cart":
        est = DecisionTreeClassifier(criterion="gini", splitter="best", random_state=11)
    else:
        raise ValueError(clf)
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in sorted(est.get_params(deep=False).items())}


def _validate_existing_classifier(existing: dict, key: str, sel_rec: dict, clf_name: str, expected_params: dict) -> None:
    if existing.get("record_id") != key:
        raise SystemExit(f"STALE_CACHE: {key} record_id mismatch")
    if existing.get("classifier") != clf_name:
        raise SystemExit(f"STALE_CACHE: {key} classifier mismatch")
    status = existing.get("status")
    if status not in ("COMPLETED", "EMPTY_SELECTION", "FIT_ERROR"):
        raise SystemExit(f"STALE_CACHE: {key} invalid status")
    if existing.get("method_version") != SCIENTIFIC_METHOD_VERSION:
        raise SystemExit(f"STALE_CACHE: {key} method_version mismatch")
    for fld in ("dataset", "seed", "fold", "arm"):
        if existing.get(fld) != sel_rec.get(fld):
            raise SystemExit(f"STALE_CACHE: {key} {fld} mismatch")
    if existing.get("split_train_sha256") != sel_rec.get("split_train_sha256"):
        raise SystemExit(f"STALE_CACHE: {key} split_train_sha256 mismatch")
    if existing.get("schedule_hash") != sel_rec.get("schedule_hash"):
        raise SystemExit(f"STALE_CACHE: {key} schedule_hash mismatch")
    sel_ids = list(sel_rec.get("selected_feature_ids") or [])
    if existing.get("n_selected") != len(sel_ids):
        raise SystemExit(f"STALE_CACHE: {key} n_selected mismatch")
    if status == "EMPTY_SELECTION":
        if len(sel_ids) != 0:
            raise SystemExit(f"STALE_CACHE: {key} EMPTY_SELECTION but selection non-empty")
        return
    if existing.get("subset_ids_sha256") != _subset_hash(sel_ids):
        raise SystemExit(f"STALE_CACHE: {key} subset_ids_sha256 mismatch")
    if existing.get("estimator_params") != expected_params.get(clf_name):
        raise SystemExit(f"STALE_CACHE: {key} estimator_params mismatch")
    if status == "COMPLETED":
        for fld in ("accuracy", "balanced_accuracy", "n_correct", "n_test"):
            if fld not in existing:
                raise SystemExit(f"STALE_CACHE: {key} missing field {fld}")
    if status == "FIT_ERROR" and "error" not in existing:
        raise SystemExit(f"STALE_CACHE: {key} FIT_ERROR missing error")


def cmd_classify(args) -> int:
    if not args.authorize_classification:
        raise SystemExit("REFUSED: --authorize-classification is required")
    workers = validate_workers(args.workers)
    run_dir = run_id_dir(args.run_id)
    for name in ("PREFLIGHT_PASS.json", "SMOKE_PASS.json"):
        p = run_dir / name
        if not p.exists() or json.loads(p.read_text(encoding="utf-8")).get("status") != "PASS":
            raise SystemExit(f"REFUSED: {name} missing or not PASS")
    manifest = json.loads((run_dir / "comparison_key_manifest.json").read_text(encoding="utf-8"))
    expected_clf = manifest["classifier_keys"]
    expected_sel = set(manifest["selection_keys"])
    sel_dir = run_dir / "selection_records"
    clf_dir = run_dir / "classification_records"
    clf_dir.mkdir(exist_ok=True)

    sel_keys = {p.stem for p in sorted(sel_dir.glob("*.json"))} if sel_dir.exists() else set()
    missing = expected_sel - sel_keys
    extra = sel_keys - expected_sel
    if missing:
        raise SystemExit(f"REFUSED: {len(missing)} selection records missing, e.g. {sorted(missing)[:5]}")
    if extra:
        raise SystemExit(f"REFUSED: {len(extra)} unexpected selection records, e.g. {sorted(extra)[:5]}")

    sel_cache = {}
    for key in sorted(expected_sel):
        p = sel_dir / f"{key}.json"
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            raise SystemExit(f"CORRUPT_RECORD: {key}") from err
        _validate_selection_record(r, key)
        sel_cache[key] = r

    expected_params = {c: _canonical_params(c) for c in ("knn", "svm", "cart")}
    payloads = []
    done_existing = 0
    for key in expected_clf:
        rec_path = clf_dir / f"{key}.json"
        sel_key, clf_name = key.rsplit("__", 1)
        sel_rec = sel_cache[sel_key]
        if rec_path.exists():
            try:
                existing = json.loads(rec_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as err:
                raise SystemExit(f"CORRUPT_RECORD: {key}") from err
            _validate_existing_classifier(existing, key, sel_rec, clf_name, expected_params)
            done_existing += 1
            continue
        payloads.append({
            "key": key, "record_id": key, "classifier": clf_name,
            "selection_record": sel_rec, "workers": workers,
        })

    print(f"  classify: existing={done_existing} pending={len(payloads)} workers={workers}")
    done, failures = _run_parallel(payloads, workers, run_one_classification, clf_dir, "record_id")
    if failures:
        fail_path = run_dir / "classification_failures.json"
        atomic_write_json(fail_path, {"status": "FAILED", "failures": failures, "utc": utcnow()})
        raise SystemExit(f"FAILED: {len(failures)} classification keys failed; see {fail_path}")
    print(f"  classify: {done_existing + done}/{len(expected_clf)} classifier outcomes completed")
    print(f"  NEXT: python scripts/stage3d_v2_parallel_audit.py --run-id {args.run_id}")
    return 0


# ================================================================== status

def cmd_status(args) -> int:
    run_dir = run_id_dir(args.run_id)
    if not run_dir.exists():
        print(f"  run not found: {run_dir}")
        return 1
    manifest = json.loads((run_dir / "comparison_key_manifest.json").read_text(encoding="utf-8"))
    expected_sel = set(manifest["selection_keys"])
    expected_clf = set(manifest["classifier_keys"])
    sel_dir = run_dir / "selection_records"
    clf_dir = run_dir / "classification_records"
    done_sel = {p.stem for p in sorted(sel_dir.glob("*.json"))} if sel_dir.exists() else set()
    done_clf = {p.stem for p in sorted(clf_dir.glob("*.json"))} if clf_dir.exists() else set()
    pp = (run_dir / "PREFLIGHT_PASS.json").exists()
    sp = (run_dir / "SMOKE_PASS.json").exists()
    av = (PROJECT / "results" / "stage3d_v2_parallel" / f"audit_{args.run_id}" / "FINAL_VERDICT.json").exists()
    print(f"  run: {args.run_id}")
    print(f"  preflight: {'PASS' if pp else 'PENDING'}")
    print(f"  smoke: {'PASS' if sp else 'PENDING'}")
    print(f"  selections: {len(done_sel & expected_sel)}/{len(expected_sel)}")
    print(f"  classifiers: {len(done_clf & expected_clf)}/{len(expected_clf)}")
    print(f"  audit: {'DONE' if av else 'PENDING'}")
    return 0


# =================================================================== main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--config", required=True)
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("preflight")
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("smoke")
    p.add_argument("--run-id", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("parity")
    p.add_argument("--run-id", required=True)
    p.add_argument("--reference-workers", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--serial-run-id", default=None, help="Optional frozen serial V2 comparison run ID for reference parity")
    p.set_defaults(func=cmd_parity)

    p = sub.add_parser("benchmark")
    p.add_argument("--run-id", required=True)
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2])
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("evaluate")
    p.add_argument("--run-id", required=True)
    p.add_argument("--authorize-full-evaluation", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("classify")
    p.add_argument("--run-id", required=True)
    p.add_argument("--authorize-classification", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("status")
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_status)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
