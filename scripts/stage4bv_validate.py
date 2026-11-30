#!/usr/bin/env python
"""Stage 4B-V — predictive validation of frozen B0/B1 feature subsets.

Implementation only. OpenCode did not execute commands/tests/training.
Owner runs all commands manually. Outputs only under
$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage4bv/<run-id>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

ALLOWED_WORKERS = (1, 2, 4)
SCHEMA = "ossfs-dd-reproduction/stage4bv/1.0"
SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MODES = ("B0_raw", "B1_cardinality_q4")
CLASSIFIERS = ("knn", "svm", "cart")
SCREEN_TOL_MEAN = -0.03
SCREEN_TOL_INDIVIDUAL = -0.05


def utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def subset_ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps([int(x) for x in ids]).encode()).hexdigest()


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


def write_once(path: Path, payload: dict) -> None:
    if path.exists():
        raise SystemExit(f"REFUSING to overwrite existing evidence: {path}")
    atomic_write_json(path, payload)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def out_root() -> Path:
    root = os.environ.get("RESEARCH_OUTPUT_ROOT", "")
    if not root or not Path(root).is_absolute():
        raise SystemExit("RESEARCH_OUTPUT_ROOT must be set to an absolute path")
    return Path(root) / "ossfs-dd-reproduction" / "stage4bv"


def run_dir(run_id: str) -> Path:
    if not SAFE_RUN_ID_RE.match(run_id) or "/" in run_id or "\\" in run_id:
        raise SystemExit(f"unsafe run_id: {run_id!r}")
    rd = (out_root() / run_id).resolve()
    if out_root().resolve() not in rd.parents:
        raise SystemExit("run_id escapes stage4bv output root")
    return rd


def stage4b_dir(run_id: str) -> Path:
    root = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", ""))
    if not root.is_absolute():
        raise SystemExit("RESEARCH_OUTPUT_ROOT must be absolute")
    return root / "ossfs-dd-reproduction" / "stage4b" / run_id


def v2_dir(run_id: str) -> Path:
    root = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", ""))
    if not root.is_absolute():
        raise SystemExit("RESEARCH_OUTPUT_ROOT must be absolute")
    return root / "ossfs-dd-reproduction" / f"stage3d_v2_parallel/comparison_{run_id}"


def stage4a_dir(run_id: str) -> Path:
    root = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", ""))
    if not root.is_absolute():
        raise SystemExit("RESEARCH_OUTPUT_ROOT must be absolute")
    return root / "ossfs-dd-reproduction" / "stage4a" / run_id


def load_frozen(run_id: str) -> dict:
    p = run_dir(run_id) / "FROZEN_PROTOCOL.yaml"
    if not p.exists():
        raise SystemExit("FROZEN_PROTOCOL.yaml missing; run prepare first")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def validate_workers(n: int) -> int:
    n = int(n)
    if n not in ALLOWED_WORKERS:
        raise SystemExit(f"workers must be one of {ALLOWED_WORKERS}; got {n}")
    return n


def _worker_init(blas_threads: int = 1) -> None:
    v = str(int(blas_threads))
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = v


def case_key(ds: str, seed: int, fold: int, arm: str) -> str:
    return f"{ds}_seed{seed}_fold{fold}__{arm}"


def expected_case_keys(cfg: dict) -> list[str]:
    keys = []
    for c in cfg["workload"]["exact_cases"]:
        for s in c["seeds"]:
            for f in c["folds"]:
                keys.append(case_key(c["dataset"], int(s), int(f), c["arm"]))
    return sorted(keys)


def case_meta(cfg: dict, ck: str) -> dict:
    ds, rest = ck.split("_seed", 1)
    seed_s, rest2 = rest.split("_fold", 1)
    fold_s, arm = rest2.split("__", 1)
    seed, fold = int(seed_s), int(fold_s)
    for c in cfg["workload"]["exact_cases"]:
        if c["dataset"] == ds and c["arm"] == arm and seed in c["seeds"] and fold in c["folds"]:
            return {"dataset": ds, "seed": seed, "fold": fold, "arm": arm}
    raise KeyError(ck)


def outcome_key(ck: str, mode: str, clf: str) -> str:
    return f"{ck}__{mode}__{clf}"


def expected_outcome_keys(cfg: dict) -> list[str]:
    keys = []
    for ck in expected_case_keys(cfg):
        for mode in MODES:
            for clf in CLASSIFIERS:
                keys.append(outcome_key(ck, mode, clf))
    return sorted(keys)


def expected_pair_keys(cfg: dict) -> list[dict[str, str]]:
    pairs = []
    for ck in expected_case_keys(cfg):
        for clf in CLASSIFIERS:
            pairs.append(
                {
                    "pair_id": f"{ck}__{clf}",
                    "case_key": ck,
                    "classifier": clf,
                    "b0_key": outcome_key(ck, "B0_raw", clf),
                    "b1_key": outcome_key(ck, "B1_cardinality_q4", clf),
                }
            )
    return pairs


def _read_exit(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return -999


# ---------------------------------------------------------------------------
# generic verification


def _add_consumed(consumed: list[dict[str, Any]], kind: str, p: Path) -> None:
    if p.exists() and p.is_file():
        consumed.append({"kind": kind, "path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size})


def verify_consumed_inputs_manifest(rd: Path) -> list[str]:
    errs = []
    p = rd / "consumed_inputs_manifest.json"
    if not p.exists():
        return ["consumed_inputs_manifest.json missing"]
    try:
        man = load_json(p)
    except Exception as exc:  # noqa: BLE001
        return [f"consumed_inputs_manifest unreadable: {exc}"]
    for ent in man.get("inputs", []):
        path_s = ent.get("path")
        expected = ent.get("sha256")
        if not isinstance(path_s, str) or not isinstance(expected, str):
            errs.append(f"invalid consumed input entry: {ent}")
            continue
        fp = Path(path_s)
        if not fp.exists():
            errs.append(f"consumed input missing: {path_s}")
            continue
        if sha256_file(fp) != expected:
            errs.append(f"consumed input hash mismatch: {path_s}")
    return errs


def verify_closure_hashes(rd: Path, name: str = "closure_hashes.json") -> list[str]:
    errs = []
    p = rd / name
    if not p.exists():
        return [f"{name} missing"]
    try:
        closure = load_json(p)
    except Exception as exc:  # noqa: BLE001
        return [f"{name} unreadable: {exc}"]
    if not isinstance(closure, dict):
        return [f"{name} invalid"]
    for rel, expected in sorted(closure.items()):
        if not isinstance(rel, str) or not isinstance(expected, str):
            errs.append(f"{name} bad entry: {rel}")
            continue
        fp = (PROJECT / rel).resolve()
        try:
            fp.relative_to(PROJECT.resolve())
        except Exception:
            errs.append(f"{name} outside project: {rel}")
            continue
        if not fp.exists():
            errs.append(f"{name} missing: {rel}")
            continue
        if sha256_file(fp) != expected:
            errs.append(f"{name} hash mismatch: {rel}")
    return errs


def verify_source_closure_hashes(src_dir: Path, label: str) -> list[str]:
    errs = []
    p = src_dir / "closure_hashes.json"
    if not p.exists():
        return [f"{label} closure_hashes.json missing"]
    try:
        closure = load_json(p)
    except Exception as exc:  # noqa: BLE001
        return [f"{label} closure unreadable: {exc}"]
    if not isinstance(closure, dict):
        return [f"{label} closure invalid"]
    for rel, expected in sorted(closure.items()):
        if not isinstance(rel, str) or not isinstance(expected, str):
            errs.append(f"{label} closure bad entry: {rel}")
            continue
        fp = (PROJECT / rel).resolve()
        try:
            fp.relative_to(PROJECT.resolve())
        except Exception:
            errs.append(f"{label} closure outside project: {rel}")
            continue
        if not fp.exists():
            errs.append(f"{label} closure missing: {rel}")
            continue
        if sha256_file(fp) != expected:
            errs.append(f"{label} closure hash mismatch: {rel}")
    return errs


def verify_prepare_bindings(rd: Path) -> list[str]:
    errs = []
    p = rd / "PREPARE_BINDINGS.json"
    if not p.exists():
        return ["PREPARE_BINDINGS.json missing"]
    try:
        b = load_json(p)
    except Exception as exc:  # noqa: BLE001
        return [f"PREPARE_BINDINGS.json unreadable: {exc}"]
    for name, key in [
        ("FROZEN_PROTOCOL.yaml", "frozen_protocol_sha256"),
        ("SOURCE_CONFIG.yaml", "source_config_sha256"),
        ("expected_key_manifest.json", "expected_key_manifest_sha256"),
        ("consumed_inputs_manifest.json", "consumed_inputs_manifest_sha256"),
        ("closure_hashes.json", "closure_hashes_sha256"),
        ("source_inventory.json", "source_inventory_sha256"),
        ("classification_ledger.json", "classification_ledger_sha256"),
        ("dataset_provenance.json", "dataset_provenance_sha256"),
    ]:
        fp = rd / name
        expected = b.get(key)
        if expected is None:
            continue
        if not fp.exists():
            errs.append(f"{name} missing for binding check")
        elif not isinstance(expected, str) or sha256_file(fp) != expected:
            errs.append(f"{name} hash mismatch vs PREPARE_BINDINGS")
    if b.get("prepare_blockers"):
        errs.append(f"prepare-time blockers present: {len(b.get('prepare_blockers'))}")
    return errs


# ---------------------------------------------------------------------------
# source loading / validation helpers


def _find_record_file(base: Path, candidates: list[str]) -> Path | None:
    for c in candidates:
        p = base / c
        if p.exists():
            return p
    return None


def load_stage4b_selection(rec_dir: Path, case: str, mode: str) -> dict:
    p = rec_dir / f"{case}__{mode}.json"
    if not p.exists():
        raise FileNotFoundError(f"missing Stage 4B selection record: {p}")
    return load_json(p)


def load_v2_selection(src_dir: Path, sel_key: str) -> dict:
    p = src_dir / "selection_records" / f"{sel_key}.json"
    if not p.exists():
        raise FileNotFoundError(f"missing V2 selection record: {p}")
    return load_json(p)


def load_v2_classifier(src_dir: Path, rec_id: str) -> dict:
    p = _find_record_file(
        src_dir,
        [f"classification_records/{rec_id}.json", f"classifiers/{rec_id}.json", f"{rec_id}.json"],
    )
    if p is None:
        raise FileNotFoundError(f"missing V2 classifier record: {rec_id}")
    return load_json(p)


def validate_selected_ids(ids: Any, n_features: int, label: str) -> list[str]:
    errs = []
    if not isinstance(ids, list):
        return [f"{label}: selected_feature_ids not list"]
    seen = set()
    for i, v in enumerate(ids):
        if isinstance(v, bool) or not isinstance(v, int):
            errs.append(f"{label}: non-integer/bool id at {i}")
            continue
        if v < 0 or v >= n_features:
            errs.append(f"{label}: out-of-range id {v}")
        if v in seen:
            errs.append(f"{label}: duplicate id {v}")
        seen.add(v)
    return errs


def canonical_estimator_params(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): canonical_estimator_params(obj[k]) for k in sorted(obj)}
    if isinstance(obj, (list, tuple)):
        return [canonical_estimator_params(x) for x in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return str(obj)


def _split_hash(train_idx: np.ndarray) -> str:
    tr = np.asarray(train_idx, dtype=np.int64)
    return hashlib.sha256(tr.tobytes()).hexdigest()


def _split_hash_test(test_idx: np.ndarray) -> str:
    te = np.asarray(test_idx, dtype=np.int64)
    return hashlib.sha256(te.tobytes()).hexdigest()


def _recompute_schedule_hash(ds: str, seed: int, fold: int) -> str:
    from ossfs_dd_data.workspace import stream_orders_dir
    from ossfs_dd_stage3d.scheduler import make_schedule

    order = np.asarray(load_json(stream_orders_dir(ds) / f"seed_{seed}.json")["arrival_order"], dtype=np.int64)
    sched = make_schedule(order, ds, int(seed), int(fold))
    return str(sched["hashes"]["flattened_order_sha256"])


# ---------------------------------------------------------------------------
# Stage 4B source audit checks


def verify_stage4b_source_audit(s4b: Path, expected_cases: list[str]) -> tuple[list[str], dict]:
    errs = []
    audit_p = s4b / "STAGE4B_AUDIT.json"
    if not audit_p.exists():
        return ["Stage 4B STAGE4B_AUDIT.json missing"], {}
    try:
        audit = load_json(audit_p)
    except Exception as exc:  # noqa: BLE001
        return [f"Stage 4B audit unreadable: {exc}"], {}
    if not audit.get("technical_pass"):
        errs.append("Stage 4B technical_pass is not true")
    if audit.get("blockers"):
        errs.append(f"Stage 4B audit has blockers: {len(audit.get('blockers'))}")
    cov = audit.get("coverage", {})
    if cov.get("n_diagnostic_cases") != 8:
        errs.append(f"Stage 4B diagnostic coverage != 8: {cov.get('n_diagnostic_cases')}")
    if cov.get("n_pilot_records") != 16:
        errs.append(f"Stage 4B pilot coverage != 16: {cov.get('n_pilot_records')}")
    if cov.get("missing_diagnostic") or cov.get("extra_diagnostic"):
        errs.append("Stage 4B diagnostic missing/extra records")
    if cov.get("missing_pilot") or cov.get("extra_pilot"):
        errs.append("Stage 4B pilot missing/extra records")
    for k in [
        "parity_failures",
        "accounting_failures",
        "b1_accounting_failures",
        "provenance_failures",
        "identity_failures",
        "source_blockers",
    ]:
        if audit.get(k):
            errs.append(f"Stage 4B audit {k} present")
    # verify expected case coverage
    diag_keys = set(audit.get("expected_diagnostic_keys", []))
    pilot_keys = set(audit.get("expected_pilot_keys", []))
    for ck in expected_cases:
        if ck not in diag_keys:
            errs.append(f"Stage 4B missing expected diagnostic key: {ck}")
        if f"{ck}__B0_raw" not in pilot_keys:
            errs.append(f"Stage 4B missing B0 pilot key: {ck}")
        if f"{ck}__B1_cardinality_q4" not in pilot_keys:
            errs.append(f"Stage 4B missing B1 pilot key: {ck}")
    return errs, audit


# ---------------------------------------------------------------------------
# prepare


def _stage4b_provenance_checks(s4b: Path) -> list[str]:
    errs = []
    for name in [
        "FROZEN_PROTOCOL.yaml",
        "SOURCE_CONFIG.yaml",
        "PREPARE_BINDINGS.json",
        "closure_hashes.json",
        "consumed_inputs_manifest.json",
        "source_inventory.json",
        "sample_manifest.json",
        "PREFLIGHT_PASS.json",
    ]:
        if not (s4b / name).exists():
            errs.append(f"Stage 4B missing required file: {name}")
    errs.extend(verify_source_closure_hashes(s4b, "Stage4B"))
    # consumed inputs manifest
    errs.extend([f"Stage4B {e}" for e in verify_consumed_inputs_manifest(s4b)])
    # bindings
    bp = s4b / "PREPARE_BINDINGS.json"
    if bp.exists():
        try:
            b = load_json(bp)
            for name, key in [
                ("FROZEN_PROTOCOL.yaml", "frozen_protocol_sha256"),
                ("SOURCE_CONFIG.yaml", "source_config_sha256"),
                ("sample_manifest.json", "sample_manifest_sha256"),
                ("closure_hashes.json", "closure_hashes_sha256"),
                ("consumed_inputs_manifest.json", "consumed_inputs_manifest_sha256"),
                ("source_inventory.json", "source_inventory_sha256"),
            ]:
                fp = s4b / name
                expected = b.get(key)
                if fp.exists() and (not isinstance(expected, str) or sha256_file(fp) != expected):
                    errs.append(f"Stage4B binding mismatch: {name}")
            if b.get("prepare_blockers"):
                errs.append("Stage4B prepare_blockers present")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"Stage4B PREPARE_BINDINGS unreadable: {exc}")
    inv = s4b / "source_inventory.json"
    if inv.exists():
        try:
            inv_obj = load_json(inv)
            if inv_obj.get("blockers"):
                errs.append("Stage4B source_inventory blockers present")
            if inv_obj.get("missing_baseline_records"):
                errs.append("Stage4B source_inventory missing baseline records")
            if inv_obj.get("integrity_errors"):
                errs.append("Stage4B source_inventory integrity errors present")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"Stage4B source_inventory unreadable: {exc}")
    pf = s4b / "PREFLIGHT_PASS.json"
    if pf.exists():
        try:
            pfo = load_json(pf)
            if pfo.get("status") != "PASS":
                errs.append("Stage4B PREFLIGHT_PASS not PASS")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"Stage4B PREFLIGHT_PASS unreadable: {exc}")
    return errs


def cmd_prepare(args) -> int:
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (PROJECT / cfg_path).resolve()
    cfg_text = cfg_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)
    if cfg.get("stage") != "4bv_predictive_validation":
        raise SystemExit("config stage mismatch")

    rd = run_dir(args.run_id)
    if rd.exists():
        raise SystemExit(f"REFUSING to overwrite existing run: {rd}")
    rd.mkdir(parents=True, exist_ok=False)

    source_s4b = stage4b_dir(args.stage4b_run_id)
    source_v2 = v2_dir(args.source_run_id)
    blockers: list[str] = []
    consumed: list[dict[str, Any]] = []

    if not source_s4b.exists():
        blockers.append(f"missing Stage 4B source: {source_s4b}")
    if not source_v2.exists():
        blockers.append(f"missing V2 source: {source_v2}")

    cfg_sha = sha256_file(cfg_path)
    (rd / "SOURCE_CONFIG.yaml").write_text(cfg_text, encoding="utf-8")
    frozen = dict(cfg)
    frozen["frozen_utc"] = utcnow()
    frozen["run_id"] = args.run_id
    frozen["stage4b_run_id"] = args.stage4b_run_id
    frozen["source_run_id"] = args.source_run_id
    frozen["config_sha256"] = cfg_sha
    frozen["source_config_sha256"] = cfg_sha
    frozen["declared_as_preregistration"] = False
    frozen["exploratory_post_hoc"] = True
    frozen["nominal_outcome_keys"] = len(expected_outcome_keys(cfg))
    frozen["nominal_pairs"] = len(expected_pair_keys(cfg))
    (rd / "FROZEN_PROTOCOL.yaml").write_text(
        yaml.safe_dump(frozen, sort_keys=False), encoding="utf-8"
    )

    # source provenance checks
    blockers.extend(_stage4b_provenance_checks(source_s4b) if source_s4b.exists() else [])
    if source_v2.exists():
        blockers.extend(verify_source_closure_hashes(source_v2, "V2"))
        for name in ["FROZEN_PROTOCOL.yaml", "SOURCE_CONFIG.yaml", "comparison_key_manifest.json"]:
            if not (source_v2 / name).exists():
                blockers.append(f"V2 missing required file: {name}")
        v2_ckm = source_v2 / "comparison_key_manifest.json"
        if v2_ckm.exists():
            try:
                ckm = load_json(v2_ckm)
                if ckm.get("source_run_id") and ckm.get("source_run_id") != args.source_run_id:
                    blockers.append("V2 comparison_key_manifest source_run_id mismatch")
            except Exception as exc:  # noqa: BLE001
                blockers.append(f"V2 comparison_key_manifest unreadable: {exc}")
    else:
        blockers.append("V2 source missing; cannot verify V2 closure")

    # Stage 4A provenance via 4B/V2 references
    stage4a_run_id = None
    if source_s4b.exists() and (source_s4b / "FROZEN_PROTOCOL.yaml").exists():
        try:
            s4b_proto = yaml.safe_load((source_s4b / "FROZEN_PROTOCOL.yaml").read_text(encoding="utf-8"))
            stage4a_run_id = (s4b_proto.get("source") or {}).get("stage4a_run_id") or s4b_proto.get("stage4a_run_id")
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"Stage 4B protocol unreadable: {exc}")
    if source_v2.exists() and (source_v2 / "FROZEN_PROTOCOL.yaml").exists():
        try:
            v2_proto = yaml.safe_load((source_v2 / "FROZEN_PROTOCOL.yaml").read_text(encoding="utf-8"))
            v2_s4a = (v2_proto.get("source") or {}).get("stage4a_run_id") or v2_proto.get("stage4a_run_id")
            if stage4a_run_id and v2_s4a and stage4a_run_id != v2_s4a:
                blockers.append(f"Stage4A run_id mismatch: 4B={stage4a_run_id} V2={v2_s4a}")
            stage4a_run_id = stage4a_run_id or v2_s4a
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"V2 protocol unreadable: {exc}")
    if stage4a_run_id:
        s4a = stage4a_dir(str(stage4a_run_id))
        if not s4a.exists():
            blockers.append(f"Stage 4A referenced but missing: {s4a}")
        else:
            if not (s4a / "STAGE4A_AUDIT.json").exists():
                blockers.append("Stage 4A STAGE4A_AUDIT.json missing")
            else:
                try:
                    a4 = load_json(s4a / "STAGE4A_AUDIT.json")
                    if not a4.get("technical_pass"):
                        blockers.append("Stage 4A technical_pass not true")
                except Exception as exc:  # noqa: BLE001
                    blockers.append(f"Stage 4A audit unreadable: {exc}")
            blockers.extend(verify_source_closure_hashes(s4a, "Stage4A"))
    else:
        blockers.append("Could not determine Stage 4A run_id from Stage 4B/V2 provenance")

    # Stage 4B audit coverage/pass
    cases = expected_case_keys(cfg)
    if source_s4b.exists():
        s4b_audit_errs, s4b_audit = verify_stage4b_source_audit(source_s4b, cases)
        blockers.extend(s4b_audit_errs)
    else:
        s4b_audit = {}

    # consumed inputs from sources
    for p in [cfg_path, rd / "SOURCE_CONFIG.yaml", rd / "FROZEN_PROTOCOL.yaml"]:
        _add_consumed(consumed, "config_or_protocol", p)
    if source_s4b.exists():
        for name in [
            "STAGE4B_AUDIT.json",
            "FROZEN_PROTOCOL.yaml",
            "SOURCE_CONFIG.yaml",
            "PREPARE_BINDINGS.json",
            "closure_hashes.json",
            "consumed_inputs_manifest.json",
            "source_inventory.json",
            "sample_manifest.json",
            "pilot_ledger.json",
            "PREFLIGHT_PASS.json",
        ]:
            p = source_s4b / name
            if p.exists():
                _add_consumed(consumed, "stage4b_source", p)
    if source_v2.exists():
        for name in ["FROZEN_PROTOCOL.yaml", "SOURCE_CONFIG.yaml", "closure_hashes.json", "comparison_key_manifest.json"]:
            p = source_v2 / name
            if p.exists():
                _add_consumed(consumed, "v2_source", p)

    # build expected key manifest and selection inventory
    sel_inventory = []
    pair_manifest = expected_pair_keys(cfg)
    out_keys = expected_outcome_keys(cfg)
    s4b_sel_dir = source_s4b / "selection_records"
    v2_sel_dir = source_v2 / "selection_records"
    v2_clf_dir = source_v2 / "classification_records"

    for ck in cases:
        meta = case_meta(cfg, ck)
        for mode in MODES:
            rec_path = s4b_sel_dir / f"{ck}__{mode}.json"
            entry: dict[str, Any] = {
                "case_key": ck,
                "mode": mode,
                "selection_record_path": str(rec_path),
                "selection_record_sha256": sha256_file(rec_path) if rec_path.exists() else None,
                "blockers": [],
            }
            if not rec_path.exists():
                entry["blockers"].append("missing Stage 4B selection record")
                blockers.append(f"missing Stage 4B selection record: {ck}__{mode}")
                sel_inventory.append(entry)
                continue
            rec = load_json(rec_path)
            _add_consumed(consumed, "stage4b_selection_record", rec_path)
            ids = rec.get("selected_feature_ids")
            if rec.get("status") != "COMPLETED":
                entry["blockers"].append(f"status not COMPLETED: {rec.get('status')}")
            if rec.get("finalized") is not True:
                entry["blockers"].append("finalized not true")
            for fld in ["record_key", "selection_key", "mode", "dataset", "seed", "fold", "arm", "n_selected", "n_features_total", "n_seen", "split_train_sha256", "schedule_hash"]:
                if rec.get(fld) is None:
                    entry["blockers"].append(f"missing field {fld}")
            if rec.get("record_key") != f"{ck}__{mode}":
                entry["blockers"].append("record_key mismatch")
            if rec.get("selection_key") != ck:
                entry["blockers"].append("selection_key mismatch")
            if rec.get("mode") != mode:
                entry["blockers"].append("mode mismatch")
            for k2, v2 in [("dataset", meta["dataset"]), ("seed", meta["seed"]), ("fold", meta["fold"]), ("arm", meta["arm"])]:
                if rec.get(k2) != v2:
                    entry["blockers"].append(f"{k2} mismatch")
            nf = rec.get("n_features_total")
            if isinstance(nf, int) and nf > 0:
                entry["blockers"].extend(validate_selected_ids(ids, nf, f"{ck}__{mode}"))
            else:
                entry["blockers"].append("invalid n_features_total")
            if isinstance(ids, list) and rec.get("n_selected") != len(ids):
                entry["blockers"].append("n_selected mismatch")
            warns = rec.get("selector_warnings") or []
            scnf = rec.get("score_clamped_nonfinite", 0)
            if warns or scnf not in (0, None):
                entry["blockers"].append("selector warnings/nonfinite score clamp present")
            # B0/B1 accounting
            if mode == "B0_raw":
                if rec.get("method_version") != "batch_score_shared_v2":
                    entry["blockers"].append("B0 method_version mismatch")
                if rec.get("b1_transform_count", 0) != 0:
                    entry["blockers"].append("B0 b1_transform_count != 0")
                if rec.get("b0_parity_ok") is not True:
                    entry["blockers"].append("B0 b0_parity_ok not true")
                # V2 parity
                v2_sel_p = v2_sel_dir / f"{ck}.json"
                if v2_sel_p.exists():
                    v2r = load_json(v2_sel_p)
                    _add_consumed(consumed, "v2_selection_record", v2_sel_p)
                    v2_ids = v2r.get("selected_feature_ids")
                    if [int(x) for x in (ids or [])] != [int(x) for x in (v2_ids or [])]:
                        entry["blockers"].append("B0 ordered ids mismatch vs V2")
                    if rec.get("n_selected") != v2r.get("n_selected"):
                        entry["blockers"].append("B0 n_selected mismatch vs V2")
                    if rec.get("split_train_sha256") != v2r.get("split_train_sha256"):
                        entry["blockers"].append("split_train_sha256 mismatch vs V2")
                    if rec.get("schedule_hash") != v2r.get("schedule_hash"):
                        entry["blockers"].append("schedule_hash mismatch vs V2")
                else:
                    entry["blockers"].append("missing V2 selection record for B0 parity")
            else:
                if rec.get("method_version") != "batch_score_shared_v2_cardinality_q4_v1":
                    entry["blockers"].append("B1 method_version mismatch")
                n_seen = rec.get("n_seen")
                if n_seen != rec.get("n_features_total"):
                    entry["blockers"].append("B1 n_seen != n_features_total")
                if rec.get("b1_transform_count") != n_seen:
                    entry["blockers"].append("B1 b1_transform_count != n_seen")
            entry["selected_feature_ids"] = ids if isinstance(ids, list) else None
            entry["n_selected"] = rec.get("n_selected")
            entry["n_features_total"] = rec.get("n_features_total")
            entry["n_seen"] = rec.get("n_seen")
            entry["split_train_sha256"] = rec.get("split_train_sha256")
            entry["schedule_hash"] = rec.get("schedule_hash")
            entry["method_version"] = rec.get("method_version")
            entry["status"] = rec.get("status")
            entry["finalized"] = rec.get("finalized")
            entry["selector_warnings"] = warns
            entry["score_clamped_nonfinite"] = scnf
            if entry["blockers"]:
                blockers.extend([f"{ck}__{mode}: {b}" for b in entry["blockers"]])
            sel_inventory.append(entry)

    # pair split/schedule equality
    inv_by = {(e["case_key"], e["mode"]): e for e in sel_inventory}
    for ck in cases:
        b0 = inv_by.get((ck, "B0_raw"), {})
        b1 = inv_by.get((ck, "B1_cardinality_q4"), {})
        if b0.get("split_train_sha256") and b1.get("split_train_sha256") and b0.get("split_train_sha256") != b1.get("split_train_sha256"):
            blockers.append(f"{ck}: B0/B1 split_train_sha256 mismatch")
        if b0.get("schedule_hash") and b1.get("schedule_hash") and b0.get("schedule_hash") != b1.get("schedule_hash"):
            blockers.append(f"{ck}: B0/B1 schedule_hash mismatch")

    # source V2 classifier records for B0 KNN/CART parity
    b0_parity_manifest = []
    for ck in cases:
        meta = case_meta(cfg, ck)
        b0 = inv_by.get((ck, "B0_raw"), {})
        b0_ids = b0.get("selected_feature_ids") or []
        for clf in ["knn", "cart"]:
            rid = f"{ck}__{clf}"
            rec_p = v2_clf_dir / f"{rid}.json"
            row = {"case_key": ck, "classifier": clf, "record_id": rid, "path": str(rec_p), "blockers": []}
            if not rec_p.exists():
                row["blockers"].append("missing V2 classifier record")
            else:
                rec = load_json(rec_p)
                _add_consumed(consumed, "v2_classifier_record", rec_p)
                row["sha256"] = sha256_file(rec_p)
                row["status"] = rec.get("status")
                row["accuracy"] = rec.get("accuracy")
                row["balanced_accuracy"] = rec.get("balanced_accuracy")
                row["n_test"] = rec.get("n_test")
                row["n_correct"] = rec.get("n_correct")
                row["subset_ids_sha256"] = rec.get("subset_ids_sha256")
                row["split_train_sha256"] = rec.get("split_train_sha256")
                row["schedule_hash"] = rec.get("schedule_hash")
                row["estimator_params"] = rec.get("estimator_params")
                row["n_selected"] = rec.get("n_selected")
                if rec.get("subset_ids_sha256") and rec.get("subset_ids_sha256") != subset_ids_sha256(b0_ids):
                    row["blockers"].append("V2 classifier subset_ids_sha256 mismatch vs B0")
                if rec.get("split_train_sha256") and b0.get("split_train_sha256") and rec.get("split_train_sha256") != b0.get("split_train_sha256"):
                    row["blockers"].append("V2 classifier split_train_sha256 mismatch vs B0")
                if rec.get("schedule_hash") and b0.get("schedule_hash") and rec.get("schedule_hash") != b0.get("schedule_hash"):
                    row["blockers"].append("V2 classifier schedule_hash mismatch vs B0")
            if row["blockers"]:
                blockers.extend([f"v2_b0_parity {rid}: {b}" for b in row["blockers"]])
            b0_parity_manifest.append(row)

    # dataset provenance / split validation
    from ossfs_dd_data.workspace import manifest_path, processed_dir, resolve, splits_dir, stream_orders_dir

    ds_prov = {}
    for ds in sorted({case_meta(cfg, ck)["dataset"] for ck in cases}):
        if ds in (cfg.get("authorization") or {}).get("forbidden", []):
            blockers.append(f"forbidden dataset in workload: {ds}")
        man_p = manifest_path(ds)
        schema_p = processed_dir(ds) / "schema.json"
        if not man_p.exists() or not schema_p.exists():
            blockers.append(f"{ds}: missing manifest/schema")
            continue
        man = load_json(man_p)
        schema = load_json(schema_p)
        x_path = resolve(schema["X"]["path"])
        y_path = resolve(schema["y"]["path"])
        disk_x = sha256_file(x_path) if x_path.exists() else None
        disk_y = sha256_file(y_path) if y_path.exists() else None
        status = (man.get("stage1_verdict") or {}).get("status")
        prov_ok = status == "EXACT_VERIFIED" and disk_x == schema["X"]["sha256"] and disk_y == schema["y"]["sha256"]
        if not prov_ok:
            blockers.append(f"{ds}: dataset provenance/EXACT_VERIFIED/sha mismatch")
        ds_prov[ds] = {
            "dataset": ds,
            "manifest_status": status,
            "manifest_path": str(man_p),
            "manifest_sha256": sha256_file(man_p),
            "schema_path": str(schema_p),
            "schema_sha256": sha256_file(schema_p),
            "x_path": str(x_path),
            "x_sha256": disk_x,
            "y_path": str(y_path),
            "y_sha256": disk_y,
            "schema_x_sha256": schema["X"]["sha256"],
            "schema_y_sha256": schema["y"]["sha256"],
            "n_samples": schema.get("n_samples"),
            "n_features": schema.get("n_features"),
        }
        for pp in [man_p, schema_p, x_path, y_path]:
            if pp.exists():
                _add_consumed(consumed, "dataset_or_schema", pp)
        for seed in sorted({case_meta(cfg, ck)["seed"] for ck in cases if case_meta(cfg, ck)["dataset"] == ds}):
            sp = splits_dir(ds) / f"seed_{seed}.json"
            op = stream_orders_dir(ds) / f"seed_{seed}.json"
            if sp.exists():
                _add_consumed(consumed, "split", sp)
            else:
                blockers.append(f"{ds} seed {seed}: missing split")
            if op.exists():
                _add_consumed(consumed, "stream_order", op)
            else:
                blockers.append(f"{ds} seed {seed}: missing stream order")

    # closure
    closure_files = [
        "scripts/stage4bv_validate.py",
        "configs/stage4bv_v1.yaml",
        "tests/test_stage4bv_validate.py",
        "docs/stage4bv_manual_runbook.md",
        "src/ossfs_dd_data/workspace.py",
        "src/ossfs_dd/runner.py",
        "src/ossfs_dd_stage3d/scheduler.py",
    ]
    closure = {}
    for rel in closure_files:
        p = PROJECT / rel
        if p.exists() and p.is_file():
            closure[rel] = sha256_file(p)
            _add_consumed(consumed, "closure_file", p)
        else:
            blockers.append(f"closure file missing: {rel}")

    write_once(rd / "closure_hashes.json", closure)
    write_once(rd / "dataset_provenance.json", {"schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(), "datasets": ds_prov})
    write_once(rd / "source_inventory.json", {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "stage4b_run_id": args.stage4b_run_id, "stage4b_dir": str(source_s4b),
        "source_run_id": args.source_run_id, "v2_dir": str(source_v2),
        "stage4a_run_id": stage4a_run_id,
        "stage4b_audit_technical_pass": bool(s4b_audit.get("technical_pass")),
        "stage4b_audit_coverage": s4b_audit.get("coverage", {}),
        "selection_inventory": sel_inventory,
        "b0_v2_parity_manifest": b0_parity_manifest,
        "blockers": blockers,
    })
    write_once(rd / "expected_key_manifest.json", {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "case_keys": cases,
        "outcome_keys": out_keys,
        "pair_keys": pair_manifest,
        "nominal_outcomes": len(out_keys),
        "nominal_pairs": len(pair_manifest),
        "modes": list(MODES),
        "classifiers": list(CLASSIFIERS),
    })
    write_once(rd / "consumed_inputs_manifest.json", {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "n_inputs": len(consumed), "inputs": consumed,
    })
    write_once(rd / "classification_ledger.json", {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "status": "PENDING", "nominal_outcomes": len(out_keys),
        "expected_keys": out_keys, "completed_keys": [], "failed_keys": [],
        "empty_selection_keys": [], "nonconverged_keys": [],
    })
    pb = {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "frozen_protocol_sha256": sha256_file(rd / "FROZEN_PROTOCOL.yaml"),
        "source_config_sha256": sha256_file(rd / "SOURCE_CONFIG.yaml"),
        "expected_key_manifest_sha256": sha256_file(rd / "expected_key_manifest.json"),
        "consumed_inputs_manifest_sha256": sha256_file(rd / "consumed_inputs_manifest.json"),
        "closure_hashes_sha256": sha256_file(rd / "closure_hashes.json"),
        "source_inventory_sha256": sha256_file(rd / "source_inventory.json"),
        "classification_ledger_sha256": sha256_file(rd / "classification_ledger.json"),
        "dataset_provenance_sha256": sha256_file(rd / "dataset_provenance.json"),
        "prepare_blockers": blockers,
    }
    write_once(rd / "PREPARE_BINDINGS.json", pb)
    write_once(rd / "PREFLIGHT.json", {
        "schema": SCHEMA, "status": "PENDING", "run_id": args.run_id, "utc": utcnow(),
        "message": "Run preflight to validate bindings and source/data/closure hashes.",
    })

    print(f"STAGE4BV PREPARE {args.run_id}")
    print(f"  outcomes={len(out_keys)} pairs={len(pair_manifest)}")
    print(f"  blockers={len(blockers)}")
    for b in blockers[:50]:
        print(f"  - {b}")
    if blockers:
        print("  STATUS=BLOCKED (artifacts written; fix before preflight)")
        return 2
    print("  STATUS=PREPARED")
    return 0


# ---------------------------------------------------------------------------
# preflight


def cmd_preflight(args) -> int:
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    blockers: list[str] = []
    blockers.extend(verify_prepare_bindings(rd))
    blockers.extend(verify_consumed_inputs_manifest(rd))
    blockers.extend(verify_closure_hashes(rd))

    inv = load_json(rd / "source_inventory.json") if (rd / "source_inventory.json").exists() else {}
    blockers.extend([f"source_inventory blocker: {b}" for b in inv.get("blockers", [])])

    # recompute source closure hashes
    s4b = stage4b_dir(str(inv.get("stage4b_run_id") or cfg.get("source", {}).get("stage4b_run_id") or args.__dict__.get("stage4b_run_id", "")))
    # fall back to frozen
    s4b = stage4b_dir(str(cfg.get("stage4b_run_id") or cfg.get("source", {}).get("stage4b_run_id") or ""))
    v2 = v2_dir(str(cfg.get("source_run_id") or cfg.get("source", {}).get("v2_run_id") or ""))
    if s4b.exists():
        blockers.extend(verify_source_closure_hashes(s4b, "Stage4B"))
        s4b_audit_errs, _ = verify_stage4b_source_audit(s4b, expected_case_keys(cfg))
        blockers.extend(s4b_audit_errs)
        blockers.extend(_stage4b_provenance_checks(s4b))
    else:
        blockers.append(f"Stage 4B source missing: {s4b}")
    if v2.exists():
        blockers.extend(verify_source_closure_hashes(v2, "V2"))
    else:
        blockers.append(f"V2 source missing: {v2}")

    # Stage 4A
    stage4a_run_id = inv.get("stage4a_run_id")
    if stage4a_run_id:
        s4a = stage4a_dir(str(stage4a_run_id))
        if s4a.exists():
            blockers.extend(verify_source_closure_hashes(s4a, "Stage4A"))
            ap = s4a / "STAGE4A_AUDIT.json"
            if ap.exists():
                try:
                    a4 = load_json(ap)
                    if not a4.get("technical_pass"):
                        blockers.append("Stage 4A technical_pass not true")
                except Exception as exc:  # noqa: BLE001
                    blockers.append(f"Stage 4A audit unreadable: {exc}")
            else:
                blockers.append("Stage 4A STAGE4A_AUDIT.json missing")
        else:
            blockers.append(f"Stage 4A missing: {s4a}")

    # dataset/split/schedule provenance recomputation
    from ossfs_dd_data.workspace import manifest_path, processed_dir, resolve, splits_dir

    for ds in sorted({case_meta(cfg, ck)["dataset"] for ck in expected_case_keys(cfg)}):
        man_p = manifest_path(ds)
        schema_p = processed_dir(ds) / "schema.json"
        if not man_p.exists() or not schema_p.exists():
            blockers.append(f"{ds}: manifest/schema missing")
            continue
        try:
            man = load_json(man_p)
            schema = load_json(schema_p)
            if (man.get("stage1_verdict") or {}).get("status") != "EXACT_VERIFIED":
                blockers.append(f"{ds}: manifest not EXACT_VERIFIED")
            x_path = resolve(schema["X"]["path"])
            y_path = resolve(schema["y"]["path"])
            if sha256_file(x_path) != schema["X"]["sha256"]:
                blockers.append(f"{ds}: X sha mismatch")
            if sha256_file(y_path) != schema["y"]["sha256"]:
                blockers.append(f"{ds}: y sha mismatch")
            X_check = np.load(x_path, mmap_mode="r")
            y_check = np.load(y_path, allow_pickle=False)
            if not np.isfinite(np.asarray(X_check)).all():
                blockers.append(f"{ds}: non-finite X values")
            if np.asarray(y_check).size == 0:
                blockers.append(f"{ds}: empty y")
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"{ds}: provenance check failed: {exc}")

    # split and schedule checks against source records
    sel_inv = inv.get("selection_inventory", [])
    for ent in sel_inv:
        ck = ent.get("case_key")
        mode = ent.get("mode")
        if not ck or not mode:
            blockers.append("selection_inventory entry missing case/mode")
            continue
        meta = case_meta(cfg, ck)
        sp = splits_dir(meta["dataset"]) / f"seed_{meta['seed']}.json"
        if not sp.exists():
            blockers.append(f"missing split: {sp}")
            continue
        try:
            split = load_json(sp)
            tr = np.asarray(split["folds"][meta["fold"]]["train"], dtype=np.int64)
            te = np.asarray(split["folds"][meta["fold"]]["test"], dtype=np.int64)
            if tr.size == 0 or te.size == 0:
                blockers.append(f"{ck}: empty train/test")
            if len(set(tr.tolist())) != len(tr) or len(set(te.tolist())) != len(te):
                blockers.append(f"{ck}: duplicate split indices")
            if set(tr.tolist()) & set(te.tolist()):
                blockers.append(f"{ck}: train/test overlap")
            n = int(load_json(processed_dir(meta["dataset"]) / "schema.json")["n_samples"])
            if set(tr.tolist()) | set(te.tolist()) != set(range(n)):
                blockers.append(f"{ck}: split not complete partition")
            train_sha = _split_hash(tr)
            if ent.get("split_train_sha256") and train_sha != ent.get("split_train_sha256"):
                blockers.append(f"{ck}__{mode}: split_train_sha256 mismatch recomputed")
            sched_hash = _recompute_schedule_hash(meta["dataset"], meta["seed"], meta["fold"])
            if ent.get("schedule_hash") and sched_hash != ent.get("schedule_hash"):
                blockers.append(f"{ck}__{mode}: schedule_hash mismatch recomputed")
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"{ck} split/schedule preflight failed: {exc}")

    # expected key set
    man_p = rd / "expected_key_manifest.json"
    if man_p.exists():
        man = load_json(man_p)
        if sorted(man.get("outcome_keys", [])) != expected_outcome_keys(cfg):
            blockers.append("expected outcome key set mismatch")
        if len(man.get("pair_keys", [])) != 24:
            blockers.append("expected pair count mismatch")
    else:
        blockers.append("expected_key_manifest.json missing")

    # pytest/ruff logs and exits
    for name in ["pytest_preflight", "ruff_preflight"]:
        log = rd / f"{name}.log"
        ex = rd / f"{name}.exit"
        if not log.exists():
            blockers.append(f"missing {log.name}")
        elif log.stat().st_size == 0:
            blockers.append(f"empty {log.name}")
        if not ex.exists():
            blockers.append(f"missing {ex.name}")
        else:
            rc = _read_exit(ex)
            if rc != 0:
                blockers.append(f"{name} exit != 0: {rc}")

    # preflight no fit/classify evidence
    if (rd / "classification_records").exists() and any((rd / "classification_records").glob("*.json")):
        blockers.append("classification_records exist before preflight PASS")

    status = "PASS" if not blockers else "BLOCKED"
    payload = {
        "schema": SCHEMA,
        "stage": "4bv_predictive_validation",
        "status": status,
        "run_id": args.run_id,
        "utc": utcnow(),
        "n_blockers": len(blockers),
        "blockers": blockers,
        "checks": {
            "prepare_bindings_ok": not any("PREPARE_BINDINGS" in b or "hash mismatch vs PREPARE_BINDINGS" in b for b in blockers),
            "consumed_inputs_ok": not any("consumed input" in b.lower() for b in blockers),
            "closure_ok": not any("closure" in b.lower() for b in blockers),
            "source_audits_ok": not any("Stage 4B" in b or "Stage 4A" in b or "V2" in b for b in blockers),
            "pytest_ruff_ok": not any("pytest_preflight" in b or "ruff_preflight" in b for b in blockers),
        },
    }
    out_p = rd / ("PREFLIGHT_PASS.json" if status == "PASS" else "PREFLIGHT_BLOCKED.json")
    if out_p.exists():
        raise SystemExit(f"REFUSING to overwrite preflight artifact: {out_p}")
    atomic_write_json(out_p, payload)
    # keep PREFLIGHT.json as latest pointer
    atomic_write_json(rd / "PREFLIGHT.json", payload)
    print(f"STAGE4BV PREFLIGHT {args.run_id}: {status}")
    print(f"  blockers={len(blockers)}")
    for b in blockers[:50]:
        print(f"  - {b}")
    return 0 if status == "PASS" else 2


# ---------------------------------------------------------------------------
# classification


def _build_estimator(clf: str):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    if clf == "knn":
        est = KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="minkowski", p=2, n_jobs=1)
        return est, "none_raw_original_selected_columns"
    if clf == "svm":
        est = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel="linear",
                        C=1.0,
                        tol=0.001,
                        max_iter=2000000,
                        probability=False,
                    ),
                ),
            ]
        )
        return est, "train_only_standardization"
    if clf == "cart":
        est = DecisionTreeClassifier(criterion="gini", splitter="best", random_state=11)
        return est, "none_raw_original_selected_columns"
    raise ValueError(f"unknown classifier: {clf}")


def _estimator_param_snapshot(est: Any, clf: str) -> dict[str, Any]:
    if clf == "svm":
        scaler = est.named_steps["scaler"]
        svm = est.named_steps["svm"]
        return {
            "pipeline": canonical_estimator_params(est.get_params(deep=False)),
            "scaler": canonical_estimator_params(scaler.get_params(deep=False)),
            "svm": canonical_estimator_params(svm.get_params(deep=False)),
        }
    return canonical_estimator_params(est.get_params(deep=False))


def _confusion_and_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    raw_labels = []
    seen = set()
    for v in list(np.asarray(y_true).tolist()) + list(np.asarray(y_pred).tolist()):
        k = repr(v)
        if k not in seen:
            seen.add(k)
            raw_labels.append(v)
    raw_labels = sorted(raw_labels, key=lambda x: repr(x))
    idx = {repr(v): i for i, v in enumerate(raw_labels)}
    cm = [[0 for _ in raw_labels] for _ in raw_labels]
    yt = np.asarray(y_true).tolist()
    yp = np.asarray(y_pred).tolist()
    for t, p in zip(yt, yp, strict=False):
        cm[idx[repr(t)]][idx[repr(p)]] += 1
    n_test = len(yt)
    n_correct = sum(cm[i][i] for i in range(len(raw_labels)))
    acc = (n_correct / n_test) if n_test else None
    recalls = []
    supports = []
    for i in range(len(raw_labels)):
        support = sum(cm[i])
        supports.append(int(support))
        recalls.append((cm[i][i] / support) if support else None)
    valid_recalls = [r for r in recalls if r is not None]
    bacc = (sum(valid_recalls) / len(valid_recalls)) if valid_recalls else None
    return {
        "class_order": [repr(x) for x in raw_labels],
        "class_order_raw_json": json.dumps(raw_labels, default=str),
        "confusion_matrix": cm,
        "supports_true": supports,
        "n_test": int(n_test),
        "n_correct": int(n_correct),
        "accuracy": float(acc) if acc is not None else None,
        "balanced_accuracy": float(bacc) if bacc is not None else None,
        "per_class_recall": recalls,
    }


def run_one_classification(payload: dict) -> dict:
    import hashlib
    import json
    import time
    import warnings as _w

    import numpy as np

    key = payload["record_id"]
    try:
        sel_ids = list(payload["selected_feature_ids"])
        mode = payload["mode"]
        clf_name = payload["classifier"]
        ds = payload["dataset"]
        seed = int(payload["seed"])
        fold = int(payload["fold"])
        arm = payload["arm"]

        from ossfs_dd.runner import load_dataset
        from ossfs_dd_data.workspace import splits_dir

        X, y, _ = load_dataset(ds)
        split = json.loads((splits_dir(ds) / f"seed_{seed}.json").read_text(encoding="utf-8"))
        tr = np.asarray(split["folds"][fold]["train"], dtype=np.int64)
        te = np.asarray(split["folds"][fold]["test"], dtype=np.int64)
        train_sha = hashlib.sha256(tr.tobytes()).hexdigest()
        test_sha = hashlib.sha256(te.tobytes()).hexdigest()
        if train_sha != payload["expected_split_train_sha256"]:
            raise RuntimeError("split_train_sha256 mismatch in worker")  # noqa: TRY301
        if test_sha != payload["expected_split_test_sha256"]:
            raise RuntimeError("split_test_sha256 mismatch in worker")  # noqa: TRY301

        n_features = int(X.shape[1])
        # validate IDs before indexing
        seen_ids = set()
        for i in sel_ids:
            if isinstance(i, bool) or not isinstance(i, int):
                raise ValueError(f"invalid selected id: {i!r}")  # noqa: TRY301
            if i < 0 or i >= n_features:
                raise ValueError(f"out-of-range selected id: {i}")  # noqa: TRY301
            if i in seen_ids:
                raise ValueError(f"duplicate selected id: {i}")  # noqa: TRY301
            seen_ids.add(i)
        if len(sel_ids) != int(payload["expected_n_selected"]):
            raise RuntimeError("n_selected mismatch in worker")  # noqa: TRY301
        if subset_ids_sha256(sel_ids) != payload["expected_subset_ids_sha256"]:
            raise RuntimeError("subset_ids_sha256 mismatch in worker")  # noqa: TRY301

        rec: dict[str, Any] = {
            "schema": SCHEMA,
            "stage": "4bv_predictive_validation",
            "run_id": payload["run_id"],
            "record_id": key,
            "case_key": payload["case_key"],
            "dataset": ds,
            "seed": seed,
            "fold": fold,
            "arm": arm,
            "mode": mode,
            "classifier": clf_name,
            "source_stage4b_run_id": payload["source_stage4b_run_id"],
            "source_v2_run_id": payload["source_v2_run_id"],
            "source_selection_record_path": payload["source_selection_record_path"],
            "source_selection_record_sha256": payload["source_selection_record_sha256"],
            "selected_feature_ids": list(sel_ids),
            "n_selected": len(sel_ids),
            "subset_ids_sha256": subset_ids_sha256(sel_ids),
            "split_train_sha256": train_sha,
            "split_test_sha256": test_sha,
            "schedule_hash": payload["expected_schedule_hash"],
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "workers": int(payload["workers"]),
            "blas_threads_per_worker": int(payload.get("blas_threads_per_worker", 1)),
        }

        if len(sel_ids) == 0:
            rec.update(
                {
                    "status": "EMPTY_SELECTION",
                    "accuracy": None,
                    "balanced_accuracy": None,
                    "n_correct": None,
                    "confusion_matrix": None,
                    "class_order": None,
                    "converged": None,
                    "fit_seconds": None,
                    "predict_seconds": None,
                    "warnings": [],
                    "error": None,
                }
            )
            return {"ok": True, "key": key, "record": rec}

        Xtr = np.asarray(X[tr][:, sel_ids])
        Xte = np.asarray(X[te][:, sel_ids])
        ytr = np.asarray(y[tr])
        yte = np.asarray(y[te])
        if not np.all(np.isfinite(Xtr)):
            raise ValueError("non-finite training features")  # noqa: TRY301
        if not np.all(np.isfinite(Xte)):
            raise ValueError("non-finite test features")  # noqa: TRY301

        est, preprocessing = _build_estimator(clf_name)
        rec["preprocessing"] = preprocessing
        rec["estimator_params_before_fit"] = _estimator_param_snapshot(est, clf_name)

        captured = []
        fit_t0 = time.perf_counter()
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            est.fit(Xtr, ytr)
            fit_seconds = time.perf_counter() - fit_t0
            pred_t0 = time.perf_counter()
            yhat = est.predict(Xte)
            predict_seconds = time.perf_counter() - pred_t0
        for w in caught:
            captured.append({"category": w.category.__name__, "message": str(w.message)})

        metric = _confusion_and_metrics(yte, yhat)
        rec["fit_seconds"] = round(float(fit_seconds), 6)
        rec["predict_seconds"] = round(float(predict_seconds), 6)
        rec["warnings"] = captured
        rec["n_correct"] = metric["n_correct"]
        rec["accuracy"] = metric["accuracy"]
        rec["balanced_accuracy"] = metric["balanced_accuracy"]
        rec["confusion_matrix"] = metric["confusion_matrix"]
        rec["class_order"] = metric["class_order"]
        rec["supports_true"] = metric["supports_true"]
        rec["per_class_recall"] = metric["per_class_recall"]
        rec["status"] = "COMPLETED"
        rec["error"] = None

        # estimator details
        if clf_name == "svm":
            scaler = est.named_steps["scaler"]
            svm = est.named_steps["svm"]
            rec["scaler_params"] = canonical_estimator_params(scaler.get_params(deep=False))
            rec["scaler_n_features_in_"] = int(getattr(scaler, "n_features_in_", -1))
            rec["scaler_n_samples_seen_"] = int(getattr(scaler, "n_samples_seen_", -1))
            mean = np.asarray(getattr(scaler, "mean_", []), dtype=np.float64)
            scale = np.asarray(getattr(scaler, "scale_", []), dtype=np.float64)
            rec["scaler_mean_sha256"] = hashlib.sha256(mean.tobytes()).hexdigest() if mean.size else None
            rec["scaler_scale_sha256"] = hashlib.sha256(scale.tobytes()).hexdigest() if scale.size else None
            rec["scaler_constant_feature_count"] = int(np.sum(scale == 1.0)) if scale.size else None
            fit_status = int(getattr(svm, "fit_status_", -999))
            n_iter_raw = getattr(svm, "n_iter_", None)
            n_iter_vec = [int(v) for v in np.ravel(n_iter_raw)] if n_iter_raw is not None else None
            has_conv_warn = any(w["category"] == "ConvergenceWarning" or "Convergence" in w["message"] for w in captured)
            rec["fit_status_"] = fit_status
            rec["n_iter_vector"] = n_iter_vec
            rec["converged"] = bool(fit_status == 0 and not has_conv_warn)
            rec["svm_params_after_fit"] = canonical_estimator_params(svm.get_params(deep=False))
            if rec["scaler_n_samples_seen_"] != int(len(tr)):
                raise RuntimeError("scaler_n_samples_seen_ mismatch vs n_train")  # noqa: TRY301
            if rec["scaler_n_features_in_"] != len(sel_ids):
                raise RuntimeError("scaler_n_features_in_ mismatch vs n_selected")  # noqa: TRY301
        else:
            rec["converged"] = None
            rec["fit_status_"] = None
            rec["n_iter_vector"] = None

        rec["estimator_params_after_fit"] = _estimator_param_snapshot(est, clf_name)
        return {"ok": True, "key": key, "record": rec}
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "key": key,
            "error": f"{type(exc).__name__}: {exc}",
            "trace_hint": "worker_failure",
        }


def _load_sel_record(rd: Path, ck: str, mode: str) -> dict:
    inv = load_json(rd / "source_inventory.json")
    s4b = stage4b_dir(str(inv.get("stage4b_run_id")))
    p = s4b / "selection_records" / f"{ck}__{mode}.json"
    return load_json(p)


def _expected_record_template(rd: Path, cfg: dict, ck: str, mode: str, clf: str) -> dict:
    inv = load_json(rd / "source_inventory.json")
    s4b = stage4b_dir(str(inv.get("stage4b_run_id")))
    rec_p = s4b / "selection_records" / f"{ck}__{mode}.json"
    rec = load_json(rec_p)
    meta = case_meta(cfg, ck)
    from ossfs_dd_data.workspace import splits_dir

    sp = load_json(splits_dir(meta["dataset"]) / f"seed_{meta['seed']}.json")
    tr = np.asarray(sp["folds"][meta["fold"]]["train"], dtype=np.int64)
    te = np.asarray(sp["folds"][meta["fold"]]["test"], dtype=np.int64)
    ids = [int(x) for x in rec.get("selected_feature_ids", [])]
    return {
        "record_id": outcome_key(ck, mode, clf),
        "case_key": ck,
        "dataset": meta["dataset"],
        "seed": meta["seed"],
        "fold": meta["fold"],
        "arm": meta["arm"],
        "mode": mode,
        "classifier": clf,
        "selected_feature_ids": ids,
        "expected_n_selected": len(ids),
        "expected_subset_ids_sha256": subset_ids_sha256(ids),
        "expected_split_train_sha256": _split_hash(tr),
        "expected_split_test_sha256": _split_hash_test(te),
        "expected_schedule_hash": str(rec.get("schedule_hash")),
        "source_stage4b_run_id": str(inv.get("stage4b_run_id")),
        "source_v2_run_id": str(inv.get("source_run_id")),
        "source_selection_record_path": str(rec_p),
        "source_selection_record_sha256": sha256_file(rec_p),
        "run_id": rd.name,
    }


def _validate_existing_classification_record(rec: dict, payload: dict) -> list[str]:
    errs = []
    if rec.get("record_id") != payload["record_id"]:
        errs.append("record_id mismatch")
    if rec.get("case_key") != payload["case_key"]:
        errs.append("case_key mismatch")
    if rec.get("mode") != payload["mode"]:
        errs.append("mode mismatch")
    if rec.get("classifier") != payload["classifier"]:
        errs.append("classifier mismatch")
    if rec.get("dataset") != payload["dataset"] or rec.get("seed") != payload["seed"] or rec.get("fold") != payload["fold"] or rec.get("arm") != payload["arm"]:
        errs.append("case identity mismatch")
    if rec.get("split_train_sha256") != payload["expected_split_train_sha256"]:
        errs.append("split_train_sha256 mismatch")
    if rec.get("split_test_sha256") != payload["expected_split_test_sha256"]:
        errs.append("split_test_sha256 mismatch")
    if rec.get("schedule_hash") != payload["expected_schedule_hash"]:
        errs.append("schedule_hash mismatch")
    if rec.get("source_selection_record_sha256") != payload["source_selection_record_sha256"]:
        errs.append("source_selection_record_sha256 mismatch")
    if rec.get("subset_ids_sha256") != payload["expected_subset_ids_sha256"]:
        errs.append("subset_ids_sha256 mismatch")
    ids = rec.get("selected_feature_ids")
    if [int(x) for x in (ids or [])] != [int(x) for x in payload["selected_feature_ids"]]:
        errs.append("selected_feature_ids mismatch")
    if rec.get("n_selected") != payload["expected_n_selected"]:
        errs.append("n_selected mismatch")
    st = rec.get("status")
    if st not in ("COMPLETED", "EMPTY_SELECTION"):
        errs.append(f"invalid/resumable status: {st}")
    if st == "EMPTY_SELECTION":
        if payload["expected_n_selected"] != 0:
            errs.append("EMPTY_SELECTION but expected_n_selected!=0")
        if rec.get("accuracy") is not None or rec.get("balanced_accuracy") is not None or rec.get("n_correct") is not None:
            errs.append("EMPTY_SELECTION must not have metrics")
    if st == "COMPLETED":
        if payload["expected_n_selected"] == 0:
            errs.append("COMPLETED but empty selection")
        for fld in ["accuracy", "balanced_accuracy", "n_correct", "n_test", "confusion_matrix", "class_order"]:
            if rec.get(fld) is None:
                errs.append(f"missing {fld}")
        acc = rec.get("accuracy")
        bacc = rec.get("balanced_accuracy")
        n_correct = rec.get("n_correct")
        n_test = rec.get("n_test")
        if not isinstance(n_test, int) or n_test <= 0:
            errs.append("invalid n_test")
        if not isinstance(n_correct, int) or n_correct < 0 or (isinstance(n_test, int) and n_correct > n_test):
            errs.append("invalid n_correct")
        if isinstance(acc, (int, float)):
            if not math.isfinite(float(acc)) or not (0.0 <= float(acc) <= 1.0):
                errs.append("accuracy out of range/non-finite")
            if isinstance(n_test, int) and n_test > 0 and isinstance(n_correct, int) and abs((n_correct / n_test) - float(acc)) > 1e-9:
                errs.append("accuracy != n_correct/n_test")
        else:
            errs.append("accuracy not numeric")
        if isinstance(bacc, (int, float)):
            if not math.isfinite(float(bacc)) or not (0.0 <= float(bacc) <= 1.0):
                errs.append("balanced_accuracy out of range/non-finite")
        else:
            errs.append("balanced_accuracy not numeric")
        cm = rec.get("confusion_matrix")
        if isinstance(cm, list) and cm and isinstance(n_test, int):
            total = sum(int(x) for row in cm for x in row)
            diag = sum(int(cm[i][i]) for i in range(min(len(cm), len(cm[0]) if cm else 0)))
            if total != n_test:
                errs.append("confusion matrix sum != n_test")
            if diag != n_correct:
                errs.append("confusion matrix diagonal != n_correct")
        else:
            errs.append("invalid confusion_matrix")
        if rec.get("classifier") == "svm":
            if rec.get("fit_status_") is None or rec.get("n_iter_vector") is None:
                errs.append("SVM missing fit_status_/n_iter_vector")
            conv = rec.get("converged")
            if not isinstance(conv, bool):
                errs.append("SVM converged not bool")
    return errs


def _atomic_publish_record(out_dir: Path, key: str, rec: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{key}.json"
    if p.exists():
        raise FileExistsError(f"refusing to overwrite existing record: {p}")
    atomic_write_json(p, rec)


def cmd_classify(args) -> int:
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    workers = validate_workers(args.workers)
    pf = rd / "PREFLIGHT_PASS.json"
    if not pf.exists():
        raise SystemExit("PREFLIGHT_PASS.json missing; run preflight and ensure PASS")
    preflight = load_json(pf)
    if preflight.get("status") != "PASS":
        raise SystemExit("preflight not PASS")
    # recheck bindings/consumed inputs
    blockers = []
    blockers.extend(verify_prepare_bindings(rd))
    blockers.extend(verify_consumed_inputs_manifest(rd))
    blockers.extend(verify_closure_hashes(rd))
    inv = load_json(rd / "source_inventory.json")
    if inv.get("blockers"):
        blockers.extend([f"prepare blocker: {b}" for b in inv.get("blockers", [])])
    if blockers:
        raise SystemExit("classify blocked by binding/consumed/provenance recheck:\n" + "\n".join(blockers[:30]))

    out_dir = rd / "classification_records"
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = expected_outcome_keys(cfg)
    payloads = []
    reused = []
    for key in keys:
        parts = None
        for m in MODES:
            for c in CLASSIFIERS:
                suf = f"__{m}__{c}"
                if key.endswith(suf):
                    parts = (key[: -len(suf)], m, c)
                    break
            if parts:
                break
        if not parts:
            raise SystemExit(f"cannot parse outcome key: {key}")
        ck2, mode2, clf2 = parts
        payload = _expected_record_template(rd, cfg, ck2, mode2, clf2)
        rec_p = out_dir / f"{key}.json"
        if rec_p.exists():
            try:
                rec = load_json(rec_p)
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(f"corrupt existing record {rec_p}: {exc}") from exc
            errs = _validate_existing_classification_record(rec, payload)
            if errs:
                raise SystemExit(f"invalid existing record {rec_p}: {errs[:5]}")
            reused.append(key)
            continue
        payload["workers"] = workers
        payload["blas_threads_per_worker"] = 1
        payloads.append(payload)

    failures = []
    completed_now = []
    if payloads:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(1,)) as ex:
            futs = {ex.submit(run_one_classification, p): p["record_id"] for p in payloads}
            for fut in as_completed(futs):
                rid = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001
                    failures.append({"record_id": rid, "error": f"worker_exception: {type(exc).__name__}: {exc}"})
                    continue
                if not res.get("ok"):
                    failures.append({"record_id": rid, "error": res.get("error")})
                    continue
                rec = res["record"]
                try:
                    _atomic_publish_record(out_dir, rid, rec)
                    completed_now.append(rid)
                except Exception as exc:  # noqa: BLE001
                    failures.append({"record_id": rid, "error": f"publish_failed: {type(exc).__name__}: {exc}"})

    # ledger
    all_done = []
    empty_sel = []
    nonconv = []
    for p in sorted(out_dir.glob("*.json")):
        try:
            r = load_json(p)
        except Exception:
            continue
        if r.get("record_id") == p.stem:
            all_done.append(p.stem)
            if r.get("status") == "EMPTY_SELECTION":
                empty_sel.append(p.stem)
            if r.get("classifier") == "svm" and r.get("status") == "COMPLETED" and r.get("converged") is False:
                nonconv.append(p.stem)
    ledger = {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "status": "COMPLETED" if not failures and sorted(all_done) == sorted(keys) else "INCOMPLETE_OR_FAILED",
        "nominal_outcomes": len(keys),
        "expected_keys": keys,
        "reused_keys": sorted(reused),
        "completed_now": sorted(completed_now),
        "completed_keys": sorted(all_done),
        "failed_keys": failures,
        "empty_selection_keys": sorted(empty_sel),
        "nonconverged_svm_keys": sorted(nonconv),
        "workers": workers,
    }
    atomic_write_json(rd / "classification_ledger.json", ledger)
    # update binding hash? PREPARE_BINDINGS recorded classification_ledger sha; do not overwrite binding, audit will check.
    print(f"STAGE4BV CLASSIFY {args.run_id}")
    print(f"  expected={len(keys)} reused={len(reused)} completed_now={len(completed_now)} failed={len(failures)}")
    print(f"  empty_selection={len(empty_sel)} svm_nonconverged={len(nonconv)}")
    if failures:
        for f in failures[:20]:
            print(f"  - FAIL {f['record_id']}: {f['error']}")
        return 2
    if sorted(all_done) != sorted(keys):
        print("  STATUS=INCOMPLETE")
        return 2
    print("  STATUS=CLASSIFIED")
    return 0


# ---------------------------------------------------------------------------
# audit


def _load_all_classification_records(rd: Path) -> tuple[list[dict], list[str]]:
    recs = []
    errs = []
    d = rd / "classification_records"
    if not d.exists():
        return [], ["classification_records directory missing"]
    for p in sorted(d.glob("*.json")):
        try:
            r = load_json(p)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"unreadable record {p.name}: {exc}")
            continue
        if not isinstance(r, dict):
            errs.append(f"invalid record {p.name}: not dict")
            continue
        if r.get("record_id") != p.stem:
            errs.append(f"record_id/file mismatch: {p.name}")
        recs.append(r)
    return recs, errs


def cmd_audit(args) -> int:
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    blockers: list[str] = []
    warnings_out: list[str] = []

    blockers.extend(verify_prepare_bindings(rd))
    blockers.extend(verify_consumed_inputs_manifest(rd))
    blockers.extend(verify_closure_hashes(rd))

    inv = load_json(rd / "source_inventory.json") if (rd / "source_inventory.json").exists() else {}
    if inv.get("blockers"):
        blockers.extend([f"prepare blocker: {b}" for b in inv.get("blockers", [])])

    # preflight/pytest/ruff evidence
    pf = rd / "PREFLIGHT_PASS.json"
    if not pf.exists():
        blockers.append("PREFLIGHT_PASS.json missing")
    else:
        try:
            pfo = load_json(pf)
            if pfo.get("status") != "PASS":
                blockers.append("PREFLIGHT_PASS.json not PASS")
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"PREFLIGHT_PASS.json unreadable: {exc}")
    for name in ["pytest_preflight", "ruff_preflight"]:
        ex = rd / f"{name}.exit"
        log = rd / f"{name}.log"
        if not log.exists() or log.stat().st_size == 0:
            blockers.append(f"{name}.log missing/empty")
        rc = _read_exit(ex) if ex.exists() else None
        if rc != 0:
            blockers.append(f"{name}.exit != 0: {rc}")

    # source rechecks
    s4b = stage4b_dir(str(inv.get("stage4b_run_id") or cfg.get("stage4b_run_id") or ""))
    v2 = v2_dir(str(inv.get("source_run_id") or cfg.get("source_v2_run_id") or ""))
    if s4b.exists():
        blockers.extend(verify_source_closure_hashes(s4b, "Stage4B"))
        s4b_audit_errs, _ = verify_stage4b_source_audit(s4b, expected_case_keys(cfg))
        blockers.extend(s4b_audit_errs)
        blockers.extend(_stage4b_provenance_checks(s4b))
    else:
        blockers.append("Stage 4B source missing")
    if v2.exists():
        blockers.extend(verify_source_closure_hashes(v2, "V2"))
    else:
        blockers.append("V2 source missing")
    s4a_run = inv.get("stage4a_run_id")
    if s4a_run:
        s4a = stage4a_dir(str(s4a_run))
        if s4a.exists():
            blockers.extend(verify_source_closure_hashes(s4a, "Stage4A"))
        else:
            blockers.append("Stage 4A missing")
    else:
        blockers.append("Stage 4A run_id missing")

    expected_keys = expected_outcome_keys(cfg)
    recs, rec_errs = _load_all_classification_records(rd)
    blockers.extend(rec_errs)
    got_keys = [r.get("record_id") for r in recs]
    got_set = set(got_keys)
    exp_set = set(expected_keys)
    missing = sorted(exp_set - got_set)
    extra = sorted(got_set - exp_set)
    dup = sorted([k for k in got_set if got_keys.count(k) > 1])
    if missing:
        blockers.append(f"missing classification records: {missing}")
    if extra:
        blockers.append(f"extra classification records: {extra}")
    if dup:
        blockers.append(f"duplicate classification records: {dup}")

    # validate records
    rec_by = {}
    for r in recs:
        rid = r.get("record_id")
        if isinstance(rid, str):
            rec_by[rid] = r
    for key in expected_keys:
        r = rec_by.get(key)
        if not r:
            continue
        # parse key
        parts = None
        for m in MODES:
            for c in CLASSIFIERS:
                suf = f"__{m}__{c}"
                if key.endswith(suf):
                    parts = (key[: -len(suf)], m, c)
                    break
            if parts:
                break
        if not parts:
            blockers.append(f"{key}: cannot parse")
            continue
        ck, mode, clf = parts
        try:
            tmpl = _expected_record_template(rd, cfg, ck, mode, clf)
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"{key}: cannot build expected template: {exc}")
            continue
        errs = _validate_existing_classification_record(r, tmpl)
        if errs:
            blockers.extend([f"{key}: {e}" for e in errs])
        # param checks
        if r.get("status") == "COMPLETED":
            if clf == "knn":
                params = r.get("estimator_params_after_fit") or r.get("estimator_params_before_fit") or {}
                if params.get("n_neighbors") != 5 or params.get("n_jobs") != 1:
                    blockers.append(f"{key}: KNN params mismatch")
                if r.get("preprocessing") != "none_raw_original_selected_columns":
                    blockers.append(f"{key}: KNN preprocessing mismatch")
            elif clf == "cart":
                params = r.get("estimator_params_after_fit") or r.get("estimator_params_before_fit") or {}
                if params.get("criterion") != "gini" or params.get("splitter") != "best" or params.get("random_state") != 11:
                    blockers.append(f"{key}: CART params mismatch")
                if r.get("preprocessing") != "none_raw_original_selected_columns":
                    blockers.append(f"{key}: CART preprocessing mismatch")
            elif clf == "svm":
                if r.get("preprocessing") != "train_only_standardization":
                    blockers.append(f"{key}: SVM preprocessing mismatch")
                svm_p = (r.get("estimator_params_after_fit") or {}).get("svm") or r.get("svm_params_after_fit") or {}
                if svm_p.get("kernel") != "linear" or float(svm_p.get("C", -1)) != 1.0:
                    blockers.append(f"{key}: SVM params mismatch")
                if int(svm_p.get("max_iter", -1)) != 2000000:
                    blockers.append(f"{key}: SVM max_iter mismatch")
                if bool(svm_p.get("probability", True)) is not False:
                    blockers.append(f"{key}: SVM probability mismatch")
                fit_status = r.get("fit_status_")
                has_conv_warn = any(w.get("category") == "ConvergenceWarning" or "Convergence" in str(w.get("message", "")) for w in (r.get("warnings") or []))
                expected_conv = bool(fit_status == 0 and not has_conv_warn)
                if r.get("converged") != expected_conv:
                    blockers.append(f"{key}: convergence flag inconsistent with fit_status_/warnings")
                if r.get("scaler_n_samples_seen_") != r.get("n_train"):
                    blockers.append(f"{key}: scaler_n_samples_seen_ mismatch")
                if r.get("scaler_n_features_in_") != r.get("n_selected"):
                    blockers.append(f"{key}: scaler_n_features_in_ mismatch")

    # pair checks
    pairs = expected_pair_keys(cfg)
    pair_results = []
    for pr in pairs:
        b0 = rec_by.get(pr["b0_key"])
        b1 = rec_by.get(pr["b1_key"])
        row = {"pair_id": pr["pair_id"], "case_key": pr["case_key"], "classifier": pr["classifier"], "blockers": []}
        if not b0 or not b1:
            row["blockers"].append("missing record in pair")
        else:
            if b0.get("split_train_sha256") != b1.get("split_train_sha256"):
                row["blockers"].append("split_train_sha256 mismatch")
            if b0.get("split_test_sha256") != b1.get("split_test_sha256"):
                row["blockers"].append("split_test_sha256 mismatch")
            if b0.get("schedule_hash") != b1.get("schedule_hash"):
                row["blockers"].append("schedule_hash mismatch")
            if b0.get("source_selection_record_sha256") == b1.get("source_selection_record_sha256"):
                row["blockers"].append("B0/B1 source selection record sha identical")
            # subset identity to source
            for mode, rec in [("B0_raw", b0), ("B1_cardinality_q4", b1)]:
                try:
                    sel = _load_sel_record(rd, pr["case_key"], mode)
                    ids = [int(x) for x in sel.get("selected_feature_ids", [])]
                    if [int(x) for x in rec.get("selected_feature_ids", [])] != ids:
                        row["blockers"].append(f"{mode} selected_feature_ids mismatch source Stage4B")
                    if rec.get("subset_ids_sha256") != subset_ids_sha256(ids):
                        row["blockers"].append(f"{mode} subset_ids_sha256 mismatch source")
                except Exception as exc:  # noqa: BLE001
                    row["blockers"].append(f"{mode} source selection unreadable: {exc}")
        if row["blockers"]:
            blockers.extend([f"{pr['pair_id']}: {b}" for b in row["blockers"]])
        pair_results.append(row)

    # historical B0 KNN/CART parity
    hist_rows = []
    for ck in expected_case_keys(cfg):
        b0_sel = _load_sel_record(rd, ck, "B0_raw")
        b0_ids = [int(x) for x in b0_sel.get("selected_feature_ids", [])]
        for clf in ["knn", "cart"]:
            rid = f"{ck}__{clf}"
            new_rec = rec_by.get(outcome_key(ck, "B0_raw", clf))
            hist = {"case_key": ck, "classifier": clf, "status": "SKIPPED"}
            try:
                v2r = load_v2_classifier(v2, rid)
            except Exception as exc:  # noqa: BLE001
                hist["status"] = "MISSING_HISTORICAL"
                hist["error"] = str(exc)
                warnings_out.append(f"historical parity missing {rid}: {exc}")
                hist_rows.append(hist)
                continue
            hist["historical_record_sha256"] = sha256_file(v2 / "classification_records" / f"{rid}.json") if (v2 / "classification_records" / f"{rid}.json").exists() else None
            hist["historical_status"] = v2r.get("status")
            hist["historical_accuracy"] = v2r.get("accuracy")
            hist["historical_balanced_accuracy"] = v2r.get("balanced_accuracy")
            hist["historical_n_test"] = v2r.get("n_test")
            hist["historical_n_correct"] = v2r.get("n_correct")
            hist["historical_subset_ids_sha256"] = v2r.get("subset_ids_sha256")
            # identity checks
            identity_ok = True
            if v2r.get("subset_ids_sha256") != subset_ids_sha256(b0_ids):
                identity_ok = False
            if v2r.get("split_train_sha256") != b0_sel.get("split_train_sha256"):
                identity_ok = False
            if v2r.get("schedule_hash") != b0_sel.get("schedule_hash"):
                identity_ok = False
            hist["identity_ok"] = identity_ok
            if not identity_ok:
                hist["status"] = "IDENTITY_MISMATCH"
                warnings_out.append(f"historical parity identity mismatch {rid}")
                hist_rows.append(hist)
                continue
            if not new_rec or new_rec.get("status") != "COMPLETED" or v2r.get("status") != "COMPLETED":
                hist["status"] = "NOT_COMPARABLE"
                hist_rows.append(hist)
                continue
            mismatches = []
            for fld in ["n_test", "n_correct", "accuracy", "balanced_accuracy"]:
                nv = new_rec.get(fld)
                hv = v2r.get(fld)
                if isinstance(nv, float) or isinstance(hv, float):
                    if nv is None or hv is None or abs(float(nv) - float(hv)) > 1e-9:
                        mismatches.append(fld)
                elif nv != hv:
                    mismatches.append(fld)
            hist["mismatches"] = mismatches
            hist["status"] = "MATCH" if not mismatches else "MISMATCH"
            if mismatches:
                warnings_out.append(f"historical parity mismatch {rid}: {mismatches}")
            hist_rows.append(hist)

    # ledger consistency
    ledger_p = rd / "classification_ledger.json"
    if ledger_p.exists():
        try:
            led = load_json(ledger_p)
            lcomp = sorted(led.get("completed_keys", []))
            actual_comp = sorted([r.get("record_id") for r in recs if r.get("status") in ("COMPLETED", "EMPTY_SELECTION")])
            if lcomp != actual_comp:
                blockers.append("classification_ledger completed_keys mismatch actual records")
            lfail = led.get("failed_keys", [])
            if lfail and sorted(actual_comp) != sorted(expected_keys):
                blockers.append("classification_ledger has failures but record set incomplete")
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"classification_ledger unreadable: {exc}")
    else:
        blockers.append("classification_ledger.json missing")

    technical_pass = len(blockers) == 0 and not missing and not extra and not dup
    report = {
        "schema": SCHEMA,
        "stage": "4bv_predictive_validation",
        "run_id": args.run_id,
        "utc": utcnow(),
        "technical_pass": technical_pass,
        "n_blockers": len(blockers),
        "blockers": blockers,
        "warnings": warnings_out,
        "coverage": {
            "expected": len(expected_keys),
            "actual": len(recs),
            "missing": missing,
            "extra": extra,
            "duplicates": dup,
        },
        "pair_results": pair_results,
        "historical_b0_knn_cart_parity": hist_rows,
        "classification_record_hashes": {r.get("record_id"): sha256_file(rd / "classification_records" / f"{r.get('record_id')}.json") for r in recs if isinstance(r.get("record_id"), str) and (rd / "classification_records" / f"{r.get('record_id')}.json").exists()},
    }
    atomic_write_json(rd / "STAGE4BV_AUDIT.json", report)
    # write audit report markdown
    lines = [
        "# STAGE4BV_AUDIT_REPORT",
        "",
        f"- run_id: `{args.run_id}`",
        f"- technical_pass: `{technical_pass}`",
        f"- blockers: `{len(blockers)}`",
        f"- expected/actual: `{len(expected_keys)}` / `{len(recs)}`",
        f"- missing: `{len(missing)}` extra: `{len(extra)}` dup: `{len(dup)}`",
        "",
        "## Blockers",
    ]
    for b in blockers:
        lines.append(f"- {b}")
    if not blockers:
        lines.append("- (none)")
    lines += ["", "## Warnings"]
    for w in warnings_out:
        lines.append(f"- {w}")
    if not warnings_out:
        lines.append("- (none)")
    lines += ["", "## Historical B0 KNN/CART parity"]
    for h in hist_rows:
        lines.append(f"- {h.get('case_key')} {h.get('classifier')}: {h.get('status')} {h.get('mismatches', '')}")
    (rd / "STAGE4BV_AUDIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"STAGE4BV AUDIT {args.run_id}")
    print(f"  technical_pass={technical_pass} blockers={len(blockers)}")
    print(f"  missing={len(missing)} extra={len(extra)} dup={len(dup)}")
    return 0 if technical_pass else 2


# ---------------------------------------------------------------------------
# report


def _mean(xs: list[float]) -> float | None:
    return (sum(xs) / len(xs)) if xs else None


def _sample_sd(xs: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(var)


def cmd_report(args) -> int:
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    audit_p = rd / "STAGE4BV_AUDIT.json"
    if not audit_p.exists():
        raise SystemExit("STAGE4BV_AUDIT.json missing; run audit first")
    audit = load_json(audit_p)
    if not audit.get("technical_pass"):
        raise SystemExit("audit technical_pass is false; report refused")

    # revalidate audit binding to actual record hashes (stale PASS guard)
    rec_hashes_now = {}
    for p in sorted((rd / "classification_records").glob("*.json")):
        rec_hashes_now[p.stem] = sha256_file(p)
    audit_hashes = audit.get("classification_record_hashes", {})
    if rec_hashes_now != audit_hashes:
        raise SystemExit("STALE AUDIT: classification record hashes differ from STAGE4BV_AUDIT.json; rerun audit")

    recs, rec_errs = _load_all_classification_records(rd)
    if rec_errs:
        raise SystemExit(f"classification records unreadable: {rec_errs[:3]}")
    rec_by = {r["record_id"]: r for r in recs if isinstance(r.get("record_id"), str)}
    expected_keys = expected_outcome_keys(cfg)
    if sorted(rec_by.keys()) != sorted(expected_keys):
        raise SystemExit("classification record key set mismatch; rerun audit")

    pair_rows = []
    for pr in expected_pair_keys(cfg):
        b0 = rec_by[pr["b0_key"]]
        b1 = rec_by[pr["b1_key"]]
        row = {
            "pair_id": pr["pair_id"],
            "case_key": pr["case_key"],
            "classifier": pr["classifier"],
            "dataset": b0.get("dataset"),
            "seed": b0.get("seed"),
            "fold": b0.get("fold"),
            "arm": b0.get("arm"),
            "b0_status": b0.get("status"),
            "b1_status": b1.get("status"),
            "b0_n_selected": b0.get("n_selected"),
            "b1_n_selected": b1.get("n_selected"),
            "b0_accuracy": b0.get("accuracy"),
            "b1_accuracy": b1.get("accuracy"),
            "b0_balanced_accuracy": b0.get("balanced_accuracy"),
            "b1_balanced_accuracy": b1.get("balanced_accuracy"),
            "feature_count_reduction": (b0.get("n_selected") - b1.get("n_selected")) if isinstance(b0.get("n_selected"), int) and isinstance(b1.get("n_selected"), int) else None,
        }
        if isinstance(b0.get("n_selected"), int) and isinstance(b1.get("n_selected"), int) and b0.get("n_selected") > 0:
            row["feature_count_reduction_pct"] = (b0.get("n_selected") - b1.get("n_selected")) / b0.get("n_selected") * 100.0
        else:
            row["feature_count_reduction_pct"] = None
        # Jaccard descriptive
        s0 = set(b0.get("selected_feature_ids") or [])
        s1 = set(b1.get("selected_feature_ids") or [])
        inter = len(s0 & s1)
        union = len(s0 | s1)
        row["jaccard"] = (inter / union) if union else None
        # deltas in percentage points
        for metric in ["accuracy", "balanced_accuracy"]:
            v0 = b0.get(metric)
            v1 = b1.get(metric)
            if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
                row[f"delta_{metric}_pp"] = (float(v1) - float(v0)) * 100.0
            else:
                row[f"delta_{metric}_pp"] = None
        row["b0_converged"] = b0.get("converged")
        row["b1_converged"] = b1.get("converged")
        row["b0_warnings_n"] = len(b0.get("warnings") or [])
        row["b1_warnings_n"] = len(b1.get("warnings") or [])
        row["b0_fit_seconds"] = b0.get("fit_seconds")
        row["b1_fit_seconds"] = b1.get("fit_seconds")
        row["b0_predict_seconds"] = b0.get("predict_seconds")
        row["b1_predict_seconds"] = b1.get("predict_seconds")
        row["pair_evaluable"] = b0.get("status") == "COMPLETED" and b1.get("status") == "COMPLETED"
        pair_rows.append(row)

    # 6 dataset/classifier cells
    cell_rows = []
    for ds in ["ARCENE", "DEXTER"]:
        for clf in CLASSIFIERS:
            cell_pairs = [p for p in pair_rows if p["dataset"] == ds and p["classifier"] == clf]
            eval_pairs = [p for p in cell_pairs if p["pair_evaluable"]]
            acc_deltas = [p["delta_accuracy_pp"] for p in eval_pairs if p["delta_accuracy_pp"] is not None]
            bacc_deltas = [p["delta_balanced_accuracy_pp"] for p in eval_pairs if p["delta_balanced_accuracy_pp"] is not None]
            # convert pp to absolute for screen thresholds
            acc_deltas_abs = [d / 100.0 for d in acc_deltas]
            bacc_deltas_abs = [d / 100.0 for d in bacc_deltas]
            mean_acc = _mean(acc_deltas_abs)
            mean_bacc = _mean(bacc_deltas_abs)
            adverse_acc = sum(1 for d in acc_deltas_abs if d < SCREEN_TOL_INDIVIDUAL)
            adverse_bacc = sum(1 for d in bacc_deltas_abs if d < SCREEN_TOL_INDIVIDUAL)
            wins = sum(1 for d in acc_deltas_abs if d > 0)
            ties = sum(1 for d in acc_deltas_abs if d == 0)
            losses = sum(1 for d in acc_deltas_abs if d < 0)
            screen_acc = (mean_acc is not None and mean_acc >= SCREEN_TOL_MEAN)
            screen_bacc = (mean_bacc is not None and mean_bacc >= SCREEN_TOL_MEAN)
            cell_rows.append({
                "dataset": ds, "classifier": clf,
                "nominal_pairs": 4,
                "valid_pairs": len(eval_pairs),
                "not_evaluable_pairs": 4 - len(eval_pairs),
                "b0_mean_accuracy": _mean([float(p["b0_accuracy"]) for p in eval_pairs if isinstance(p["b0_accuracy"], (int, float))]),
                "b1_mean_accuracy": _mean([float(p["b1_accuracy"]) for p in eval_pairs if isinstance(p["b1_accuracy"], (int, float))]),
                "b0_mean_balanced_accuracy": _mean([float(p["b0_balanced_accuracy"]) for p in eval_pairs if isinstance(p["b0_balanced_accuracy"], (int, float))]),
                "b1_mean_balanced_accuracy": _mean([float(p["b1_balanced_accuracy"]) for p in eval_pairs if isinstance(p["b1_balanced_accuracy"], (int, float))]),
                "mean_delta_accuracy": mean_acc,
                "mean_delta_balanced_accuracy": mean_bacc,
                "min_delta_accuracy": min(acc_deltas_abs) if acc_deltas_abs else None,
                "max_delta_accuracy": max(acc_deltas_abs) if acc_deltas_abs else None,
                "sample_sd_delta_accuracy": _sample_sd(acc_deltas_abs),
                "min_delta_balanced_accuracy": min(bacc_deltas_abs) if bacc_deltas_abs else None,
                "max_delta_balanced_accuracy": max(bacc_deltas_abs) if bacc_deltas_abs else None,
                "sample_sd_delta_balanced_accuracy": _sample_sd(bacc_deltas_abs),
                "wins_accuracy": wins, "ties_accuracy": ties, "losses_accuracy": losses,
                "adverse_gt_5pp_accuracy": adverse_acc,
                "adverse_gt_5pp_balanced_accuracy": adverse_bacc,
                "screen_accuracy_pass": screen_acc if eval_pairs else None,
                "screen_balanced_accuracy_pass": screen_bacc if eval_pairs else None,
                "screen_evaluable": bool(eval_pairs),
                "flagged": bool(eval_pairs and ((mean_acc is not None and mean_acc < SCREEN_TOL_MEAN) or (mean_bacc is not None and mean_bacc < SCREEN_TOL_MEAN) or adverse_acc > 0 or adverse_bacc > 0)),
            })

    # feature compactness by 8 unique selection pairs
    compact_rows = []
    for ck in expected_case_keys(cfg):
        b0 = rec_by.get(outcome_key(ck, "B0_raw", "knn")) or rec_by.get(outcome_key(ck, "B0_raw", "svm")) or rec_by.get(outcome_key(ck, "B0_raw", "cart"))
        b1 = rec_by.get(outcome_key(ck, "B1_cardinality_q4", "knn")) or rec_by.get(outcome_key(ck, "B1_cardinality_q4", "svm")) or rec_by.get(outcome_key(ck, "B1_cardinality_q4", "cart"))
        if not b0 or not b1:
            continue
        n0 = b0.get("n_selected")
        n1 = b1.get("n_selected")
        s0 = set(b0.get("selected_feature_ids") or [])
        s1 = set(b1.get("selected_feature_ids") or [])
        inter = len(s0 & s1)
        union = len(s0 | s1)
        compact_rows.append({
            "case_key": ck,
            "dataset": b0.get("dataset"),
            "b0_n_selected": n0,
            "b1_n_selected": n1,
            "reduction": (n0 - n1) if isinstance(n0, int) and isinstance(n1, int) else None,
            "reduction_pct": ((n0 - n1) / n0 * 100.0) if isinstance(n0, int) and isinstance(n1, int) and n0 else None,
            "jaccard": (inter / union) if union else None,
            "b1_nonempty": isinstance(n1, int) and n1 > 0,
        })

    svm_rows = []
    for arm_mode in MODES:
        for ds in ["ARCENE", "DEXTER"]:
            keys = [k for k in expected_outcome_keys(cfg) if k.endswith(f"__{arm_mode}__svm") and f"{ds}_" in k]
            attempted = [rec_by[k] for k in keys if rec_by[k].get("status") in ("COMPLETED", "EMPTY_SELECTION")]
            converged = [r for r in attempted if r.get("converged") is True]
            svm_rows.append({
                "dataset": ds, "mode": arm_mode,
                "nominal": len(keys), "attempted": len(attempted), "converged": len(converged),
            })

    report_obj = {
        "schema": SCHEMA,
        "stage": "4bv_predictive_validation",
        "run_id": args.run_id,
        "utc": utcnow(),
        "technical_pass": True,
        "exploratory_post_hoc": True,
        "declared_as_preregistration": False,
        "nominal_outcomes": 48,
        "nominal_pairs": 24,
        "pair_rows": pair_rows,
        "cell_rows": cell_rows,
        "compactness_rows": compact_rows,
        "svm_convergence_rows": svm_rows,
        "historical_b0_knn_cart_parity": audit.get("historical_b0_knn_cart_parity", []),
        "screen_tolerances": {"mean_delta": SCREEN_TOL_MEAN, "individual_adverse": SCREEN_TOL_INDIVIDUAL},
    }
    atomic_write_json(rd / "STAGE4BV_REPORT.json", report_obj)

    lines = [
        "# STAGE4BV_REPORT",
        "",
        f"- run_id: `{args.run_id}`",
        "- technical_pass: `True` (audit revalidated; record hashes match audit)",
        "- exploratory_post_hoc: `True` — descriptive engineering screen only, not independent preregistration/confirmatory/noninferiority.",
        "- no feature selection, no discretization at classifier time, no tuning, no Stage 4C work.",
        "",
        "## Caveats",
        "- Same test partitions were used by prior stages; no independent validation claim.",
        "- No p-values or confidence intervals using an independence assumption; no pooling overlapping folds/seeds as independent observations.",
        "- Scaled SVM is a different preprocessing condition from historical raw SVM; no historical raw-SVM parity claim.",
        "- A valid EMPTY_SELECTION is terminal/unavailable, not a completed fit or zero-accuracy imputation.",
        "",
        "## Cell screen (6 dataset/classifier cells, 4 paired cases/cell)",
    ]
    for c in cell_rows:
        lines.append(
            f"- {c['dataset']}/{c['classifier']}: valid={c['valid_pairs']}/4 "
            f"mean_d_acc={c['mean_delta_accuracy']} mean_d_bacc={c['mean_delta_balanced_accuracy']} "
            f"adverse_acc={c['adverse_gt_5pp_accuracy']} adverse_bacc={c['adverse_gt_5pp_balanced_accuracy']} "
            f"flagged={c['flagged']} evaluable={c['screen_evaluable']}"
        )
    lines += ["", "## SVM convergence"]
    for s in svm_rows:
        lines.append(f"- {s['dataset']} {s['mode']}: converged {s['converged']}/{s['attempted']} (nominal {s['nominal']})")
    lines += ["", "## Feature compactness (8 unique B0/B1 pairs)"]
    for c in compact_rows:
        lines.append(f"- {c['case_key']}: B0={c['b0_n_selected']} B1={c['b1_n_selected']} reduction={c['reduction']} ({c['reduction_pct']}%) jaccard={c['jaccard']} b1_nonempty={c['b1_nonempty']}")
    lines += ["", "## Historical B0 KNN/CART parity (descriptive)"]
    for h in audit.get("historical_b0_knn_cart_parity", []):
        lines.append(f"- {h.get('case_key')} {h.get('classifier')}: {h.get('status')} {h.get('mismatches', '')}")
    lines += ["", "## Paired case rows"]
    for p in pair_rows:
        lines.append(
            f"- {p['pair_id']}: B0_acc={p['b0_accuracy']} B1_acc={p['b1_accuracy']} d_acc_pp={p['delta_accuracy_pp']} "
            f"B0_bacc={p['b0_balanced_accuracy']} B1_bacc={p['b1_balanced_accuracy']} d_bacc_pp={p['delta_balanced_accuracy_pp']} "
            f"B0_n={p['b0_n_selected']} B1_n={p['b1_n_selected']} eval={p['pair_evaluable']}"
        )
    (rd / "STAGE4BV_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"STAGE4BV REPORT {args.run_id}")
    print(f"  pairs={len(pair_rows)} cells={len(cell_rows)} compactness_rows={len(compact_rows)}")
    return 0


# ---------------------------------------------------------------------------
# CLI


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 4B-V predictive validation (manual CLI)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--run-id", required=True)
    p_prep.add_argument("--stage4b-run-id", required=True)
    p_prep.add_argument("--source-run-id", required=True)
    p_prep.add_argument("--config", required=True)

    p_pf = sub.add_parser("preflight")
    p_pf.add_argument("--run-id", required=True)

    p_cls = sub.add_parser("classify")
    p_cls.add_argument("--run-id", required=True)
    p_cls.add_argument("--workers", type=int, default=2)

    p_audit = sub.add_parser("audit")
    p_audit.add_argument("--run-id", required=True)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--run-id", required=True)

    args = ap.parse_args()
    if args.cmd == "prepare":
        return cmd_prepare(args)
    if args.cmd == "preflight":
        return cmd_preflight(args)
    if args.cmd == "classify":
        return cmd_classify(args)
    if args.cmd == "audit":
        return cmd_audit(args)
    if args.cmd == "report":
        return cmd_report(args)
    raise SystemExit(f"unknown cmd: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())

