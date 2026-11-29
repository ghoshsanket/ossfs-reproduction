#!/usr/bin/env python
"""Stage 4A — root-cause investigation (implementation only, manual CLI).

NEW bounded diagnostic stage. Does not modify frozen Stage 3D/V2/V2-parallel
artifacts. Outputs only under $RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage4a/<run-id>/.

CLI:
  prepare   --run-id ID --source-run-id ID --config configs/stage4a_v1.yaml
  preflight --run-id ID
  svm       --run-id ID --workers {1,2,4}
  trace     --run-id ID --workers {1,2,4}
  audit     --run-id ID
  report    --run-id ID

No commands/tests/training executed by OpenCode. User runs manually.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

ALLOWED_WORKERS = (1, 2, 4)
SCHEMA = "ossfs-dd-reproduction/stage4a/1.0"
SOURCE_LAYOUT = "stage3d_v2_parallel/comparison_{run_id}"


# ---------------------------------------------------------------------------
# helpers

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


def sha256_json_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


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
    return Path(root) / "ossfs-dd-reproduction" / "stage4a"


def run_dir(run_id: str) -> Path:
    return out_root() / run_id


def source_run_dir(source_run_id: str) -> Path:
    root = os.environ.get("RESEARCH_OUTPUT_ROOT", "")
    if not root or not Path(root).is_absolute():
        raise SystemExit("RESEARCH_OUTPUT_ROOT must be set to an absolute path")
    return Path(root) / "ossfs-dd-reproduction" / SOURCE_LAYOUT.format(run_id=source_run_id)


def load_frozen(run_id: str) -> dict:
    fp = run_dir(run_id) / "FROZEN_PROTOCOL.yaml"
    if not fp.exists():
        raise SystemExit("FROZEN_PROTOCOL.yaml missing; run prepare first")
    return yaml.safe_load(fp.read_text(encoding="utf-8"))


def validate_workers(n: int) -> int:
    n = int(n)
    if n not in ALLOWED_WORKERS:
        raise SystemExit(f"workers must be one of {ALLOWED_WORKERS}; got {n}")
    return n


def _worker_init(blas_threads: int = 1) -> None:
    v = str(int(blas_threads))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[k] = v


def expected_phase_a_keys(cfg: dict) -> list[str]:
    a = cfg["phase_a"]
    keys = []
    for ds in a["datasets"]:
        for seed in a["seeds"]:
            for fold in a["folds"]:
                keys.append(f"{ds}_seed{seed}_fold{fold}__{a['arm']}__{a['classifier']}")
    return sorted(keys)


def expected_phase_b_keys(cfg: dict) -> list[str]:
    keys = []
    for case in cfg["phase_b"]["cases"]:
        for seed in case["seeds"]:
            for fold in case["folds"]:
                keys.append(f"{case['dataset']}_seed{seed}_fold{fold}__{case['arm']}")
    return sorted(keys)


def _selection_key(ds: str, seed: int, fold: int, arm: str) -> str:
    return f"{ds}_seed{seed}_fold{fold}__{arm}"


def _classifier_key(ds: str, seed: int, fold: int, arm: str, clf: str) -> str:
    return f"{_selection_key(ds, seed, fold, arm)}__{clf}"


# ---------------------------------------------------------------------------
# source/baseline verification

def verify_source_run(cfg: dict, source_id: str) -> tuple[dict, list[str]]:
    blockers: list[str] = []
    src = source_run_dir(source_id)
    info: dict[str, Any] = {"source_run_id": source_id, "source_dir": str(src)}
    if not src.exists():
        return info, [f"source run dir missing: {src}"]

    required = cfg["source"].get("required_files", [])
    for rel in required:
        p = src / rel
        if not p.exists():
            blockers.append(f"source missing required path: {rel}")
    inv_path = src / "comparison_key_manifest.json"
    if inv_path.exists():
        inv = load_json(inv_path)
        info["source_n_selection_keys"] = inv.get("n_selection_keys")
        info["source_n_classifier_keys"] = inv.get("n_classifier_keys")
    else:
        blockers.append("source comparison_key_manifest.json missing")

    # closure hashes for source config - read-only check
    src_cfg = src / "SOURCE_CONFIG.yaml"
    src_frozen = src / "FROZEN_PROTOCOL.yaml"
    if src_frozen.exists():
        try:
            sf = yaml.safe_load(src_frozen.read_text(encoding="utf-8"))
            cfg_sha = sf.get("config_sha256")
            if src_cfg.exists() and isinstance(cfg_sha, str):
                actual = sha256_file(src_cfg)
                if actual != cfg_sha:
                    blockers.append("source SOURCE_CONFIG.yaml sha mismatch vs FROZEN_PROTOCOL")
                info["source_config_sha256_ok"] = actual == cfg_sha
            else:
                blockers.append("source SOURCE_CONFIG.yaml or config_sha256 missing")
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"source frozen protocol unreadable: {exc}")
    else:
        blockers.append("source FROZEN_PROTOCOL.yaml missing")

    return info, blockers


def load_source_selection(src: Path, sel_key: str) -> dict:
    p = src / "selection_records" / f"{sel_key}.json"
    if not p.exists():
        raise FileNotFoundError(f"missing selection record: {p}")
    return load_json(p)


def load_source_classifier(src: Path, rec_id: str) -> dict:
    p = src / "classification_records" / f"{rec_id}.json"
    if not p.exists():
        raise FileNotFoundError(f"missing classifier record: {p}")
    return load_json(p)


def verify_baseline_record_integrity(sel_rec: dict, clf_rec: dict, ds: str, seed: int, fold: int, arm: str) -> list[str]:
    errs: list[str] = []
    sel_key = _selection_key(ds, seed, fold, arm)
    if sel_rec.get("key") != sel_key:
        errs.append(f"{sel_key}: selection key mismatch")
    if sel_rec.get("dataset") != ds or sel_rec.get("seed") != seed or sel_rec.get("fold") != fold or sel_rec.get("arm") != arm:
        errs.append(f"{sel_key}: selection identity mismatch")
    ids = sel_rec.get("selected_feature_ids")
    if not isinstance(ids, list):
        errs.append(f"{sel_key}: selected_feature_ids not list")
        ids = []
    if len(set(ids)) != len(ids):
        errs.append(f"{sel_key}: duplicate selected IDs")
    if any((not isinstance(i, int)) or i < 0 for i in ids):
        errs.append(f"{sel_key}: invalid selected ID")
    if sel_rec.get("n_selected") != len(ids):
        errs.append(f"{sel_key}: n_selected mismatch")
    if sel_rec.get("finalized") is not True:
        errs.append(f"{sel_key}: finalized not true")
    if not isinstance(sel_rec.get("method_version"), str):
        errs.append(f"{sel_key}: missing method_version")
    rid = _classifier_key(ds, seed, fold, arm, "svm")
    if clf_rec.get("record_id") != rid:
        errs.append(f"{rid}: classifier record_id mismatch")
    if clf_rec.get("status") != "COMPLETED":
        errs.append(f"{rid}: baseline status not COMPLETED (got {clf_rec.get('status')})")
    if clf_rec.get("n_selected") != len(ids):
        errs.append(f"{rid}: classifier n_selected mismatch")
    if clf_rec.get("split_train_sha256") != sel_rec.get("split_train_sha256"):
        errs.append(f"{rid}: split_train_sha256 mismatch")
    if clf_rec.get("schedule_hash") != sel_rec.get("schedule_hash"):
        errs.append(f"{rid}: schedule_hash mismatch")
    expected_subset = subset_ids_sha256(ids)
    if clf_rec.get("subset_ids_sha256") != expected_subset:
        errs.append(f"{rid}: subset_ids_sha256 mismatch")
    return errs


def verify_consumed_inputs_manifest(rd: Path) -> list[str]:
    errs: list[str] = []
    p = rd / "consumed_inputs_manifest.json"
    if not p.exists():
        return ["consumed_inputs_manifest.json missing"]
    try:
        man = load_json(p)
    except Exception as exc:  # noqa: BLE001
        return [f"consumed_inputs_manifest unreadable: {exc}"]
    inputs = man.get("inputs", [])
    if not isinstance(inputs, list):
        return ["consumed_inputs_manifest.inputs not list"]
    for ent in inputs:
        if not isinstance(ent, dict):
            errs.append("consumed input entry not dict")
            continue
        path_s = ent.get("path")
        expected = ent.get("sha256")
        if not isinstance(path_s, str) or not isinstance(expected, str):
            errs.append(f"invalid consumed input entry: {ent}")
            continue
        fp = Path(path_s)
        if not fp.exists():
            errs.append(f"consumed input missing: {path_s}")
            continue
        actual = sha256_file(fp)
        if actual != expected:
            errs.append(f"consumed input hash mismatch: {path_s}")
    return errs


def verify_stage4a_closure_hashes(rd: Path) -> list[str]:
    errs: list[str] = []
    p = rd / "closure_hashes.json"
    if not p.exists():
        return ["closure_hashes.json missing"]
    try:
        closure = load_json(p)
    except Exception as exc:  # noqa: BLE001
        return [f"closure_hashes unreadable: {exc}"]
    if not isinstance(closure, dict) or not closure:
        return ["closure_hashes empty/invalid"]
    for rel, expected in sorted(closure.items()):
        if not isinstance(rel, str) or not isinstance(expected, str):
            errs.append(f"closure bad entry: {rel}")
            continue
        fp = (PROJECT / rel).resolve()
        try:
            fp.relative_to(PROJECT.resolve())
        except Exception:
            errs.append(f"closure outside project: {rel}")
            continue
        if not fp.exists():
            errs.append(f"closure missing: {rel}")
            continue
        actual = sha256_file(fp)
        if actual != expected:
            errs.append(f"closure hash mismatch: {rel}")
    return errs


def verify_source_closure_hashes(src_dir: Path) -> list[str]:
    errs: list[str] = []
    p = src_dir / "closure_hashes.json"
    if not p.exists():
        return ["source closure_hashes.json missing"]
    try:
        closure = load_json(p)
    except Exception as exc:  # noqa: BLE001
        return [f"source closure_hashes unreadable: {exc}"]
    if not isinstance(closure, dict):
        return ["source closure_hashes invalid"]
    # Recompute for entries that resolve under PROJECT; report missing/unresolvable as errors.
    for rel, expected in sorted(closure.items()):
        if not isinstance(rel, str) or not isinstance(expected, str):
            errs.append(f"source closure bad entry: {rel}")
            continue
        fp = (PROJECT / rel).resolve()
        try:
            fp.relative_to(PROJECT.resolve())
        except Exception:
            errs.append(f"source closure outside project: {rel}")
            continue
        if not fp.exists():
            errs.append(f"source closure missing: {rel}")
            continue
        actual = sha256_file(fp)
        if actual != expected:
            errs.append(f"source closure hash mismatch: {rel}")
    return errs


# ---------------------------------------------------------------------------
# prepare

def cmd_prepare(args) -> int:
    cfg_path = Path(args.config)
    cfg_text = cfg_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)
    rd = run_dir(args.run_id)
    if rd.exists():
        raise SystemExit(f"REFUSING to overwrite existing run dir: {rd}")
    rd.mkdir(parents=True, exist_ok=False)

    frozen = dict(cfg)
    frozen["frozen_utc"] = utcnow()
    frozen["run_id"] = args.run_id
    frozen["source_run_id"] = args.source_run_id
    frozen["config_sha256"] = sha256_file(cfg_path)
    frozen["declared_as_preregistration"] = False
    frozen["exploratory_post_hoc"] = True

    (rd / "SOURCE_CONFIG.yaml").write_text(cfg_text, encoding="utf-8")
    (rd / "FROZEN_PROTOCOL.yaml").write_text(
        yaml.safe_dump(frozen, sort_keys=False, allow_unicode=True), encoding="utf-8")

    src, src_blockers = verify_source_run(cfg, args.source_run_id)
    src_dir = source_run_dir(args.source_run_id)

    # consumed input manifest
    consumed: list[dict[str, Any]] = []
    def _add_consumed(kind: str, p: Path) -> None:
        if p.exists() and p.is_file():
            consumed.append({"kind": kind, "path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size})

    _add_consumed("config", cfg_path)
    for n in ("FROZEN_PROTOCOL.yaml", "SOURCE_CONFIG.yaml", "closure_hashes.json", "comparison_key_manifest.json"):
        _add_consumed("source_meta", src_dir / n)

    phase_a_keys = expected_phase_a_keys(frozen)
    phase_b_keys = expected_phase_b_keys(frozen)

    # verify baseline records exist and hash them
    missing_baseline = []
    integrity_errors = []
    for rid in phase_a_keys:
        ds, rest = rid.split("_seed", 1)
        seed_s, rest2 = rest.split("_fold", 1)
        fold_s, rest3 = rest2.split("__", 1)
        arm, clf = rest3.rsplit("__", 1)
        seed, fold = int(seed_s), int(fold_s)
        sel_key = _selection_key(ds, seed, fold, arm)
        try:
            sel_rec = load_source_selection(src_dir, sel_key)
            clf_rec = load_source_classifier(src_dir, rid)
        except Exception as exc:  # noqa: BLE001
            missing_baseline.append(f"{rid}: {exc}")
            continue
        _add_consumed("source_selection", src_dir / "selection_records" / f"{sel_key}.json")
        _add_consumed("source_classifier", src_dir / "classification_records" / f"{rid}.json")
        integrity_errors.extend(verify_baseline_record_integrity(sel_rec, clf_rec, ds, seed, fold, arm))

    for sel_key in phase_b_keys:
        ds, rest = sel_key.split("_seed", 1)
        seed_s, rest2 = rest.split("_fold", 1)
        fold_s, arm = rest2.split("__", 1)
        try:
            sel_rec = load_source_selection(src_dir, sel_key)
        except Exception as exc:  # noqa: BLE001
            missing_baseline.append(f"{sel_key}: {exc}")
            continue
        _add_consumed("source_selection", src_dir / "selection_records" / f"{sel_key}.json")
        ids = sel_rec.get("selected_feature_ids", [])
        errs = []
        if sel_rec.get("key") != sel_key:
            errs.append("key mismatch")
        if not isinstance(ids, list) or len(set(ids)) != len(ids):
            errs.append("ids invalid/dup")
        if sel_rec.get("n_selected") != len(ids):
            errs.append("n_selected mismatch")
        if sel_rec.get("finalized") is not True:
            errs.append("not finalized")
        if sel_rec.get("subset_ids_sha256", subset_ids_sha256(ids if isinstance(ids, list) else [])) != subset_ids_sha256(ids if isinstance(ids, list) else []):
            errs.append("subset hash mismatch")
        if errs:
            integrity_errors.extend([f"{sel_key}: {e}" for e in errs])

    # dataset/split/order provenance
    from ossfs_dd_data.workspace import (
        manifest_path,
        processed_dir,
        resolve,
        splits_dir,
        stream_orders_dir,
    )
    prov = {}
    all_ds = sorted(set(cfg["phase_a"]["datasets"] + [c["dataset"] for c in cfg["phase_b"]["cases"]]))
    for ds in all_ds:
        if ds in cfg["authorization"].get("forbidden", []):
            integrity_errors.append(f"forbidden dataset in workload: {ds}")
        man = load_json(manifest_path(ds))
        schema = load_json(processed_dir(ds) / "schema.json")
        disk = sha256_file(resolve(schema["X"]["path"]))
        ok = man.get("stage1_verdict", {}).get("status") == "EXACT_VERIFIED" and disk == schema["X"]["sha256"]
        prov[ds] = {"manifest_status": man.get("stage1_verdict", {}).get("status"), "sha256_ok": ok}
        if not ok:
            integrity_errors.append(f"{ds}: provenance failed")
        _add_consumed("manifest", manifest_path(ds))
        _add_consumed("schema", processed_dir(ds) / "schema.json")
        for seed in sorted(set(cfg["phase_a"]["seeds"] + [s for c in cfg["phase_b"]["cases"] for s in c["seeds"]])):
            sp = splits_dir(ds) / f"seed_{seed}.json"
            op = stream_orders_dir(ds) / f"seed_{seed}.json"
            if sp.exists():
                _add_consumed("split", sp)
            if op.exists():
                _add_consumed("stream_order", op)

    closure_files = [
        "scripts/stage4a_investigate.py",
        "configs/stage4a_v1.yaml",
        "tests/test_stage4a_investigate.py",
        "docs/stage4a_manual_runbook.md",
        "src/ossfs_dd_stage3d/batch_selector.py",
        "src/ossfs_dd_stage3d/batch_selector_v2.py",
        "src/ossfs_dd_stage3d/selector.py",
        "src/ossfs_dd_stage3d/scheduler.py",
        "src/ossfs_dd_stage3d/standard_fisherz.py",
        "src/ossfs_dd/moments.py",
        "src/ossfs_dd/pools.py",
        "src/ossfs_dd/decisions.py",
    ]
    closure = {}
    for f in closure_files:
        p = PROJECT / f
        if p.exists() and p.is_file():
            closure[f] = sha256_file(p)
            _add_consumed("closure_file", p)

    write_once(rd / "closure_hashes.json", closure)
    write_once(rd / "consumed_inputs_manifest.json", {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "n_inputs": len(consumed), "inputs": consumed,
    })
    write_once(rd / "source_inventory.json", {
        "schema": SCHEMA, "run_id": args.run_id, "source_run_id": args.source_run_id,
        "source_dir": str(src_dir), "source_checks": src, "source_blockers": src_blockers,
        "missing_baseline_records": missing_baseline,
        "integrity_errors": integrity_errors,
    })
    write_once(rd / "dataset_provenance.json", prov)
    write_once(rd / "phase_a_ledger.json", {
        "schema": SCHEMA, "phase": "A", "run_id": args.run_id, "utc": utcnow(),
        "status": "PENDING", "nominal_fits": len(phase_a_keys),
        "expected_keys": phase_a_keys, "completed_keys": [], "failed_keys": [],
    })
    write_once(rd / "phase_b_ledger.json", {
        "schema": SCHEMA, "phase": "B", "run_id": args.run_id, "utc": utcnow(),
        "status": "PENDING", "nominal_replays": len(phase_b_keys),
        "expected_keys": phase_b_keys, "completed_keys": [], "failed_keys": [],
    })
    write_once(rd / "PREFLIGHT.json", {
        "schema": SCHEMA, "status": "PENDING", "run_id": args.run_id, "utc": utcnow(),
        "source_run_id": args.source_run_id, "config_sha256": frozen["config_sha256"],
        "source_blockers": src_blockers, "missing_baseline_records": missing_baseline,
        "integrity_errors": integrity_errors,
    })
    print(f"  prepare: {rd}")
    print(f"  phase_a nominal={len(phase_a_keys)} phase_b nominal={len(phase_b_keys)}")
    print(f"  source_blockers={len(src_blockers)} missing_baseline={len(missing_baseline)} integrity_errors={len(integrity_errors)}")
    print("  NEXT: run pytest/ruff manually, capture logs/exits, then preflight")
    return 0


# ---------------------------------------------------------------------------
# preflight

def _read_exit(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return -999


def cmd_preflight(args) -> int:
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    blockers: list[str] = []

    # manual test/lint evidence
    for name in ("pytest", "ruff"):
        log = rd / f"{name}_preflight.log"
        exf = rd / f"{name}_preflight.exit"
        rc = _read_exit(exf)
        if not log.exists() or rc is None:
            blockers.append(f"{name}: missing log or exit file")
        elif rc != 0:
            blockers.append(f"{name}: exit {rc}")

    # source inventory from prepare
    inv_path = rd / "source_inventory.json"
    if not inv_path.exists():
        blockers.append("source_inventory.json missing; run prepare")
    else:
        inv = load_json(inv_path)
        blockers.extend([f"source: {b}" for b in inv.get("source_blockers", [])])
        if inv.get("missing_baseline_records"):
            blockers.append(f"missing baseline records: {len(inv['missing_baseline_records'])}")
        if inv.get("integrity_errors"):
            blockers.append(f"baseline integrity errors: {len(inv['integrity_errors'])}")

    prov_path = rd / "dataset_provenance.json"
    if prov_path.exists():
        prov = load_json(prov_path)
        for ds, d in prov.items():
            if not d.get("sha256_ok"):
                blockers.append(f"{ds}: provenance not ok")
            if d.get("manifest_status") != "EXACT_VERIFIED":
                blockers.append(f"{ds}: manifest not EXACT_VERIFIED")
    else:
        blockers.append("dataset_provenance.json missing")

    # verify required keys present in source
    src_id = cfg.get("source_run_id")
    src_dir = source_run_dir(src_id)
    for rid in expected_phase_a_keys(cfg):
        if not (src_dir / "classification_records" / f"{rid}.json").exists():
            blockers.append(f"missing source classifier record: {rid}")
        sel_key = rid.rsplit("__", 1)[0]
        if not (src_dir / "selection_records" / f"{sel_key}.json").exists():
            blockers.append(f"missing source selection record: {sel_key}")
    for sel_key in expected_phase_b_keys(cfg):
        if not (src_dir / "selection_records" / f"{sel_key}.json").exists():
            blockers.append(f"missing source selection record: {sel_key}")

    # split disjointness/count checks for phase A/B referenced splits
    try:
        from ossfs_dd_data.workspace import splits_dir
        seen = set()
        for rid in expected_phase_a_keys(cfg) + [f"{k}__svm" for k in expected_phase_b_keys(cfg)]:
            ds, rest = rid.split("_seed", 1)
            seed_s, rest2 = rest.split("_fold", 1)
            fold_s = rest2.split("__", 1)[0]
            seed, fold = int(seed_s), int(fold_s)
            key = (ds, seed, fold)
            if key in seen:
                continue
            seen.add(key)
            sp = splits_dir(ds) / f"seed_{seed}.json"
            if not sp.exists():
                blockers.append(f"missing split: {sp}")
                continue
            split = load_json(sp)
            folds = split.get("folds") or []
            if fold >= len(folds):
                blockers.append(f"{ds} seed{seed}: fold {fold} missing")
                continue
            tr = folds[fold].get("train", [])
            te = folds[fold].get("test", [])
            if not tr or not te:
                blockers.append(f"{ds} seed{seed} fold{fold}: empty train/test")
            if set(tr).intersection(te):
                blockers.append(f"{ds} seed{seed} fold{fold}: train/test overlap")
    except Exception as exc:  # noqa: BLE001
        blockers.append(f"split verification error: {exc}")

    if cfg.get("declared_as_preregistration"):
        blockers.append("config falsely declares preregistration")

    # Recompute hashes rather than relying only on prepare-time claims.
    blockers.extend(verify_consumed_inputs_manifest(rd))
    blockers.extend(verify_stage4a_closure_hashes(rd))
    blockers.extend(verify_source_closure_hashes(src_dir))

    payload = {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "status": "PASS" if not blockers else "BLOCKED",
        "blockers": blockers,
        "phase_a_nominal": len(expected_phase_a_keys(cfg)),
        "phase_b_nominal": len(expected_phase_b_keys(cfg)),
    }
    if blockers:
        write_once(rd / "PREFLIGHT_BLOCKED.json", payload)
        print(f"  preflight BLOCKED: {len(blockers)}")
        for b in blockers[:50]:
            print(f"    - {b}")
        return 1
    write_once(rd / "PREFLIGHT_PASS.json", payload)
    print("  preflight PASS")
    return 0


# ---------------------------------------------------------------------------
# Phase A worker

def _canonical_estimator_params(est) -> dict:
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in sorted(est.get_params(deep=False).items())}


def run_one_phase_a(payload: dict) -> dict:
    import warnings as _w

    import numpy as np
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    from ossfs_dd.runner import load_dataset
    from ossfs_dd_data.workspace import splits_dir

    rid = payload["record_id"]
    try:
        sel_rec = payload["selection_record"]
        clf_baseline = payload["baseline_classifier_record"]
        ds, seed, fold = sel_rec["dataset"], int(sel_rec["seed"]), int(sel_rec["fold"])
        arm = sel_rec["arm"]
        ids = [int(x) for x in sel_rec.get("selected_feature_ids") or []]
        X, y, _ = load_dataset(ds)
        if hasattr(X, "tocsr"):
            X = X.toarray()
        X = np.asarray(X)
        y = np.asarray(y)
        split = load_json(splits_dir(ds) / f"seed_{seed}.json")
        tr = np.asarray(split["folds"][fold]["train"], dtype=np.int64)
        te = np.asarray(split["folds"][fold]["test"], dtype=np.int64)
        train_sha = sha256_bytes(tr.tobytes())
        test_sha = sha256_bytes(te.tobytes())
        if set(tr.tolist()).intersection(te.tolist()):
            raise RuntimeError("train/test overlap")  # noqa: TRY301
        if train_sha != sel_rec.get("split_train_sha256"):
            raise RuntimeError("split_train_sha256 mismatch vs baseline selection")  # noqa: TRY301

        out = {
            "schema": SCHEMA, "phase": "A", "record_id": rid,
            "dataset": ds, "seed": seed, "fold": fold, "arm": arm, "classifier": "svm",
            "source_run_id": payload["source_run_id"],
            "selection_key": sel_rec.get("key"),
            "baseline_classifier_record_id": clf_baseline.get("record_id"),
            "selected_feature_ids": ids,
            "n_selected": len(ids),
            "subset_ids_sha256": subset_ids_sha256(ids),
            "split_train_sha256": train_sha,
            "split_test_sha256": test_sha,
            "schedule_hash": sel_rec.get("schedule_hash"),
            "baseline": {
                "status": clf_baseline.get("status"),
                "accuracy": clf_baseline.get("accuracy"),
                "balanced_accuracy": clf_baseline.get("balanced_accuracy"),
                "n_correct": clf_baseline.get("n_correct"),
                "n_test": clf_baseline.get("n_test"),
                "converged": clf_baseline.get("converged"),
                "early_termination_warnings": clf_baseline.get("early_termination_warnings"),
                "n_iter_vector": clf_baseline.get("n_iter_vector"),
                "fit_seconds": clf_baseline.get("fit_seconds"),
            },
        }

        if not ids:
            out.update({
                "status": "EMPTY_SELECTION", "accuracy": None, "balanced_accuracy": None,
                "n_correct": None, "n_test": int(len(te)), "converged": None,
                "error": "empty selection; no scaled SVM fit performed",
            })
            return {"ok": True, "key": rid, "record": out}

        Xtr = X[tr][:, ids]
        Xte = X[te][:, ids]
        ytr, yte = y[tr], y[te]

        # diagnostics from training matrix only
        with np.errstate(all="ignore"):
            col_std = np.std(Xtr, axis=0)
            col_mean = np.mean(Xtr, axis=0)
        constant_cols = int(np.sum(~np.isfinite(col_std) | (col_std == 0)))
        finite_std = col_std[np.isfinite(col_std) & (col_std > 0)]
        out["train_diagnostics"] = {
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "constant_or_zero_std_columns": constant_cols,
            "train_std_min": float(np.min(finite_std)) if finite_std.size else None,
            "train_std_max": float(np.max(finite_std)) if finite_std.size else None,
            "train_std_median": float(np.median(finite_std)) if finite_std.size else None,
            "train_mean_hash": sha256_bytes(np.asarray(col_mean, dtype=np.float64).tobytes()),
            "train_std_hash": sha256_bytes(np.asarray(col_std, dtype=np.float64).tobytes()),
        }

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="linear", C=1.0, tol=0.001, max_iter=2000000, probability=False)),
        ])
        t0 = time.perf_counter()
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            pipe.fit(Xtr, ytr)
        fit_seconds = time.perf_counter() - t0
        yhat = pipe.predict(Xte)
        n_test = int(len(yte))
        n_correct = int(np.sum(yhat == yte))
        acc = (n_correct / n_test) if n_test else None
        bacc = float(balanced_accuracy_score(yte, yhat)) if n_test else None
        svm = pipe.named_steps["svm"]
        scaler = pipe.named_steps["scaler"]
        warns = [str(w.message) for w in caught]
        early = [w for w in warns if "Convergence" in w or "terminated early" in w.lower()]
        ni = getattr(svm, "n_iter_", None)
        n_iter_vec = [int(v) for v in np.ravel(ni)] if ni is not None else None
        converged = not bool(early)
        out.update({
            "status": "COMPLETED",
            "accuracy": acc,
            "balanced_accuracy": bacc,
            "n_correct": n_correct,
            "n_test": n_test,
            "fit_seconds": round(fit_seconds, 6),
            "converged": converged,
            "early_termination_warnings": early,
            "all_warnings": warns,
            "n_iter_vector": n_iter_vec,
            "estimator_params": {
                "scaler": _canonical_estimator_params(scaler),
                "svm": _canonical_estimator_params(svm),
            },
            "scaler_diagnostics": {
                "scale_hash": sha256_bytes(np.asarray(getattr(scaler, "scale_", []), dtype=np.float64).tobytes()),
                "mean_hash": sha256_bytes(np.asarray(getattr(scaler, "mean_", []), dtype=np.float64).tobytes()),
                "n_features_in": int(getattr(scaler, "n_features_in_", len(ids))),
            },
            "paired_delta": {
                "accuracy_delta": (acc - clf_baseline["accuracy"]) if (acc is not None and isinstance(clf_baseline.get("accuracy"), (int, float))) else None,
                "balanced_accuracy_delta": (bacc - clf_baseline["balanced_accuracy"]) if (bacc is not None and isinstance(clf_baseline.get("balanced_accuracy"), (int, float))) else None,
                "converged_delta": (int(converged) - int(bool(clf_baseline.get("converged")))) if isinstance(clf_baseline.get("converged"), bool) else None,
            },
        })
        return {"ok": True, "key": rid, "record": out}
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False, "key": rid,
            "error": f"{type(exc).__name__}: {exc}",
            "record": {
                "schema": SCHEMA, "phase": "A", "record_id": rid, "status": "FIT_ERROR",
                "source_run_id": payload.get("source_run_id"),
                "error": f"{type(exc).__name__}: {exc}",
                "accuracy": None, "balanced_accuracy": None, "n_correct": None,
            },
        }


# ---------------------------------------------------------------------------
# Phase A command

def _load_phase_ledger(rd: Path, phase: str) -> dict:
    p = rd / f"phase_{phase.lower()}_ledger.json"
    if not p.exists():
        raise SystemExit(f"missing phase {phase} ledger: {p}")
    return load_json(p)


def _save_phase_ledger(rd: Path, phase: str, payload: dict) -> None:
    atomic_write_json(rd / f"phase_{phase.lower()}_ledger.json", payload)


def _handle_result(res: dict, out_dir: Path, key_field: str, failures: list) -> int:
    key = res.get("key") or (res.get("record") or {}).get(key_field)
    rec = res.get("record")
    if not res.get("ok") or not isinstance(rec, dict):
        failures.append({"key": key, "error": res.get("error", "unknown")})
        if isinstance(rec, dict):
            atomic_write_json(out_dir / f"{key}.json", rec)
        return 0
    atomic_write_json(out_dir / f"{key}.json", rec)
    return 1


def cmd_svm(args) -> int:
    workers = validate_workers(args.workers)
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    if not (rd / "PREFLIGHT_PASS.json").exists():
        raise SystemExit("PREFLIGHT_PASS.json missing; run preflight first")
    src_dir = source_run_dir(cfg["source_run_id"])
    out_dir = rd / "phase_a_records"
    out_dir.mkdir(exist_ok=True)
    ledger = _load_phase_ledger(rd, "A")

    expected = expected_phase_a_keys(cfg)
    # resume-safe: refuse corrupted existing records; keep valid completed
    todo = []
    for rid in expected:
        rp = out_dir / f"{rid}.json"
        if rp.exists():
            try:
                rec = load_json(rp)
                if rec.get("record_id") != rid or rec.get("phase") != "A":
                    raise SystemExit(f"STALE/CORRUPT phase A record: {rp}")  # noqa: TRY301
                if rec.get("status") not in {"COMPLETED", "EMPTY_SELECTION", "FIT_ERROR"}:
                    raise SystemExit(f"invalid phase A status in {rp}")  # noqa: TRY301
                continue  # already present
            except SystemExit:
                raise
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(f"CORRUPT_RECORD: {rp}: {exc}") from exc
        # build payload
        ds, rest = rid.split("_seed", 1)
        seed_s, rest2 = rest.split("_fold", 1)
        fold_s, rest3 = rest2.split("__", 1)
        arm, _clf = rest3.rsplit("__", 1)
        seed, fold = int(seed_s), int(fold_s)
        sel_key = _selection_key(ds, seed, fold, arm)
        sel_rec = load_source_selection(src_dir, sel_key)
        base_rec = load_source_classifier(src_dir, rid)
        # baseline integrity guard before fitting
        errs = verify_baseline_record_integrity(sel_rec, base_rec, ds, seed, fold, arm)
        if errs:
            raise SystemExit(f"BASELINE_INTEGRITY_FAIL for {rid}: {errs[:3]}")
        todo.append({
            "record_id": rid,
            "selection_record": sel_rec,
            "baseline_classifier_record": base_rec,
            "source_run_id": cfg["source_run_id"],
        })

    ledger["status"] = "RUNNING"
    ledger["started_utc"] = ledger.get("started_utc") or utcnow()
    ledger["workers"] = workers
    _save_phase_ledger(rd, "A", ledger)

    failures: list[dict] = []
    done = 0
    ctx = __import__("multiprocessing").get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=(1,)) as ex:
        futs = {ex.submit(run_one_phase_a, p): p["record_id"] for p in todo}
        for fut in as_completed(futs):
            rid = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "key": rid, "error": f"{type(exc).__name__}: {exc}"}
            done += _handle_result(res, out_dir, "record_id", failures)
            if done % 10 == 0:
                print(f"  phase_a progress {done}/{len(todo)} (+existing)")

    # refresh ledger
    completed = sorted(p.stem for p in out_dir.glob("*.json"))
    ledger["completed_keys"] = completed
    ledger["failed_keys"] = failures
    ledger["status"] = "COMPLETED" if not failures and len(completed) == len(expected) else "PARTIAL_OR_FAILED"
    ledger["finished_utc"] = utcnow()
    _save_phase_ledger(rd, "A", ledger)
    if failures:
        atomic_write_json(rd / "phase_a_failures.json", {"run_id": args.run_id, "utc": utcnow(), "failures": failures})
        print(f"  phase_a FAILURES: {len(failures)}")
        return 1
    print(f"  phase_a completed: {len(completed)}/{len(expected)}")
    return 0


# ---------------------------------------------------------------------------
# Phase B trace instrumentation (read-only reuse of frozen classes)

def _encode_values_for_mi(values):
    import numpy as np
    arr = np.asarray(values)
    if arr.ndim == 1:
        _, inv = np.unique(arr, return_inverse=True)
    elif arr.ndim == 2:
        _, inv = np.unique(arr, axis=0, return_inverse=True)
    else:
        raise ValueError(f"unsupported ndim for MI encoding: {arr.ndim}")
    return np.asarray(inv).reshape(-1)


def _mi_bits_from_arrays(a, b):
    # Raw MI in bits via contingency; small-table reference for diagnostics.
    # 1D: unique scalar values. 2D: unique rows. Never flatten paired-feature
    # matrices into individual observations.
    import numpy as np
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    n_a = a_arr.shape[0] if a_arr.ndim >= 1 else 1
    n_b = b_arr.shape[0] if b_arr.ndim >= 1 else 1
    if n_a != n_b:
        raise ValueError(f"unequal sample counts: {n_a} vs {n_b}")
    ai = _encode_values_for_mi(a_arr)
    bi = _encode_values_for_mi(b_arr)
    n = int(ai.size)
    if n == 0:
        return 0.0
    joint = np.zeros((int(ai.max()) + 1, int(bi.max()) + 1), dtype=np.float64)
    for i in range(n):
        joint[int(ai[i]), int(bi[i])] += 1.0
    joint /= n
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(joint > 0, joint / (pa * pb + 1e-300), 1.0)
        mi = np.sum(np.where(joint > 0, joint * np.log2(ratio), 0.0))
    return float(max(mi, 0.0))


def _h_bits(arr):
    import numpy as np
    x = np.asarray(arr).ravel()
    _, inv = np.unique(x, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _su_bits(a, b):
    mi = _mi_bits_from_arrays(a, b)
    ha = _h_bits(a)
    hb = _h_bits(b)
    den = ha + hb
    if den <= 0:
        return 0.0
    return float(2.0 * mi / den)


class InstrumentedBatchSelectorV2:
    """Diagnostic wrapper around frozen BatchSelectorV2 behavior.

    Uses composition + subclassing of logic? No - to preserve exact semantics we
    instantiate the real BatchSelectorV2 and delegate, while capturing per-call
    diagnostics via monkey-free hooks by subclassing in this new file.
    """

    def __init__(self, labels, metric="discrete_information", use_evidence=False):
        from ossfs_dd_stage3d.selector import make_continuous_batch_v2, make_discrete_batch_v2
        is_cont = metric in ("standard_fisherz_effect_only", "standard_fisherz_normalized_p")
        self.bs, self._score_fn, self._joint_fn = (
            make_continuous_batch_v2(labels, use_evidence=use_evidence)
            if is_cont else make_discrete_batch_v2(labels)
        )
        self.labels = labels
        self.metric = metric
        self.events: list[dict[str, Any]] = []
        self.pair_diag: list[dict[str, Any]] = []
        self.pair_counts = {"redundancy": 0, "promotion": 0}
        self.pair_diag_errors = {"redundancy": 0, "promotion": 0}
        self.directional_decision_disagreements = {"redundancy": 0, "promotion": 0}
        self.pair_sample_limit_per_type = 2000
        self.pair_sampled = {"redundancy": 0, "promotion": 0}
        self.score_trajectory: list[dict[str, Any]] = []
        self._wrap()

    def _wrap(self):
        bs = self.bs
        orig_redundancy = bs._redundancy_pass
        orig_flush = bs._flush_pool
        orig_consume = bs.consume_batch
        orig_finalize = bs.finalize_stream
        inst = self

        def wrapped_redundancy(new, beta):
            import numpy as np
            if len(bs.candidates) <= 1:
                return []
            existing = [c for c in bs.candidates if c.feature_id != new.feature_id]
            to_remove = []
            drop_new = False
            for c in existing:
                bs.state.joint_evaluations += 1
                joint, _ = bs.joint_fn(c.vector, new.vector, bs.labels, c.score)
                redundant, _ = bs.is_redundant_fn(joint, beta)
                inst.pair_counts["redundancy"] += 1
                if inst.pair_sampled["redundancy"] < inst.pair_sample_limit_per_type:
                    inst.pair_sampled["redundancy"] += 1
                    try:
                        j_xz = joint
                        j_zx = bs.joint_fn(new.vector, c.vector, bs.labels, new.score)[0]
                        mi_xz_y = _mi_bits_from_arrays(np.column_stack([c.vector, new.vector]), bs.labels)
                        mi_zx_y = _mi_bits_from_arrays(np.column_stack([new.vector, c.vector]), bs.labels)
                        su_xy = _su_bits(c.vector, bs.labels)
                        su_zy = _su_bits(new.vector, bs.labels)
                        red_xz, _ = bs.is_redundant_fn(j_xz, beta)
                        red_zx, _ = bs.is_redundant_fn(j_zx, beta)
                        disagree = bool(red_xz) != bool(red_zx)
                        if disagree:
                            inst.directional_decision_disagreements["redundancy"] += 1
                        inst.pair_diag.append({
                            "type": "redundancy", "existing_fid": int(c.feature_id), "new_fid": int(new.feature_id),
                            "beta": float(beta), "legacy_J_existing_new": float(j_xz), "legacy_J_new_existing": float(j_zx),
                            "raw_I_xz_y_bits": float(mi_xz_y), "raw_I_zx_y_bits": float(mi_zx_y),
                            "su_x_y": float(su_xy), "su_z_y": float(su_zy),
                            "redundant_decision": bool(redundant),
                            "redundant_opposite_orientation": bool(red_zx),
                            "directional_decision_disagreement": disagree,
                            "diag_valid": True,
                        })
                    except Exception as exc:  # noqa: BLE001
                        inst.pair_diag_errors["redundancy"] += 1
                        inst.pair_diag.append({
                            "type": "redundancy", "existing_fid": int(c.feature_id), "new_fid": int(new.feature_id),
                            "beta": float(beta), "diag_valid": False, "error": f"{type(exc).__name__}: {exc}",
                        })
                if not redundant:
                    continue
                if new.score < c.score:
                    drop_new = True
                    break
                to_remove.append(c.feature_id)
            applied = []
            if drop_new:
                if bs.candidates.remove(new.feature_id):
                    applied.append(new.feature_id)
            else:
                for fid in to_remove:
                    if bs.candidates.remove(fid):
                        applied.append(fid)
            bs.state.redundancy_removals += len(applied)
            return applied

        def wrapped_flush(trigger, beta):
            import numpy as np
            pool = list(bs.pool)
            n = len(pool)
            promoted_positions = []
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = pool[i], pool[j]
                    bs.state.joint_evaluations += 1
                    joint, _ = bs.joint_fn(a.vector, b.vector, bs.labels, a.score)
                    ok, _ = bs.promotes_pair_fn(joint, beta)
                    inst.pair_counts["promotion"] += 1
                    if inst.pair_sampled["promotion"] < inst.pair_sample_limit_per_type:
                        inst.pair_sampled["promotion"] += 1
                        try:
                            j_ab = joint
                            j_ba = bs.joint_fn(b.vector, a.vector, bs.labels, b.score)[0]
                            mi_ab_y = _mi_bits_from_arrays(np.column_stack([a.vector, b.vector]), bs.labels)
                            mi_ba_y = _mi_bits_from_arrays(np.column_stack([b.vector, a.vector]), bs.labels)
                            prom_ab, _ = bs.promotes_pair_fn(j_ab, beta)
                            prom_ba, _ = bs.promotes_pair_fn(j_ba, beta)
                            disagree = bool(prom_ab) != bool(prom_ba)
                            if disagree:
                                inst.directional_decision_disagreements["promotion"] += 1
                            inst.pair_diag.append({
                                "type": "promotion", "a_fid": int(a.feature_id), "b_fid": int(b.feature_id),
                                "beta": float(beta), "legacy_J_a_b": float(j_ab), "legacy_J_b_a": float(j_ba),
                                "raw_I_ab_y_bits": float(mi_ab_y), "raw_I_ba_y_bits": float(mi_ba_y),
                                "promotes_decision": bool(ok),
                                "promotes_opposite_orientation": bool(prom_ba),
                                "directional_decision_disagreement": disagree,
                                "diag_valid": True,
                            })
                        except Exception as exc:  # noqa: BLE001
                            inst.pair_diag_errors["promotion"] += 1
                            inst.pair_diag.append({
                                "type": "promotion", "a_fid": int(a.feature_id), "b_fid": int(b.feature_id),
                                "beta": float(beta), "diag_valid": False, "error": f"{type(exc).__name__}: {exc}",
                            })
                    if ok:
                        promoted_positions.extend([a.arrival_position, b.arrival_position])
                        break
            unique = sorted(set(promoted_positions))
            added = 0
            for pos in unique:
                for c in pool:
                    if c.arrival_position == pos:
                        bs.candidates.add(c)
                        added += 1
                        break
            bs.state.promoted_from_pool += added
            bs.state.peak_candidates = max(bs.state.peak_candidates, len(bs.candidates))
            bs.pool.clear()
            bs.state.pool_flushes += 1
            bs.state.events.append({
                "kind": "pool_flush", "trigger": trigger, "pool_size": n,
                "promoted_positions": unique, "added": added,
            })
            inst.events.append({
                "kind": "pool_flush", "trigger": trigger, "pool_size": n,
                "promoted_positions": unique, "added": added, "beta": float(beta),
            })

        def wrapped_consume(feature_ids, columns):
            # copy of V2 logic with instrumentation hooks; preserves semantics
            import math

            import numpy as np

            from ossfs_dd.pools import Candidate as _Cand
            from ossfs_dd_stage3d.batch_selector import _safe_score
            if bs._finalized:
                raise RuntimeError("consume_batch called after finalize_stream; v2 pool is closed")
            if len(feature_ids) != len(columns):
                raise ValueError("feature_ids and columns must have equal length")
            if not feature_ids:
                return
            bs.state.n_batches += 1
            batch_n = bs.state.n_batches
            batch = sorted(zip(feature_ids, columns, strict=True), key=lambda z: int(z[0]))
            ids_sorted = [int(fid) for fid, _ in batch]
            cols_sorted = [np.asarray(c) for _, c in batch]
            batch_scores = []
            for fid, col in zip(ids_sorted, cols_sorted, strict=True):
                try:
                    sc = float(bs.score_fn(col, bs.labels))
                except Exception as exc:  # noqa: BLE001
                    bs.warnings.append(f"score failed for feature {fid}: {exc}")
                    sc = float("nan")
                if math.isnan(sc):
                    bs.state.score_clamped_nonfinite += 1
                bs.scores.append(sc)
                batch_scores.append((fid, col, sc))
            for _fid, _col, sc in batch_scores:
                mean, std = bs.moments.update(sc)
                bs.moments.mean = mean
            alpha = bs.moments.mean + bs.k1 * bs.moments.std
            beta = bs.moments.mean + bs.k2 * bs.moments.std
            bs.last_alpha, bs.last_beta = alpha, beta
            if alpha > 1.0:
                bs.state.alpha_exceeds_one += 1
            if beta > 1.0:
                bs.state.beta_exceeds_one += 1
            if bs.moments.degenerate:
                bs.state.degenerate_sigma_events += 1
            inst.score_trajectory.append({
                "batch": batch_n, "alpha": float(alpha), "beta": float(beta),
                "mu": float(bs.moments.mean), "sigma": float(bs.moments.std),
                "n_seen_after": int(bs.state.arrival_count + len(batch_scores)),
            })
            order = sorted(range(len(batch_scores)), key=lambda i: (-_safe_score(batch_scores[i][2]), batch_scores[i][0]))
            for i in order:
                fid, col, sc = batch_scores[i]
                bs._arrival_counter += 1
                pos = bs._arrival_counter
                bs.state.arrival_count += 1
                base_evt = {"batch": batch_n, "arrival_position": pos, "feature_id": int(fid), "score": float(sc) if math.isfinite(sc) else sc,
                            "alpha": float(alpha), "beta": float(beta), "sigma": float(bs.moments.std),
                            "pool_size_before": len(bs.pool), "candidate_size_before": len(bs.candidates)}
                if not math.isfinite(sc):
                    bs.state.immediate_rejects += 1
                    evt = {**base_evt, "decision": "reject", "region": "non-finite score"}
                    bs.state.events.append(evt)
                    inst.events.append(evt)
                    continue
                if sc <= alpha:
                    bs.state.immediate_rejects += 1
                    evt = {**base_evt, "decision": "reject", "region": "score <= alpha"}
                    bs.state.events.append(evt)
                    inst.events.append(evt)
                    continue
                if sc >= beta:
                    bs.state.direct_accepts += 1
                    bs.candidates.add(_Cand(fid, pos, sc, col))
                    bs.state.peak_candidates = max(bs.state.peak_candidates, len(bs.candidates))
                    removed = wrapped_redundancy(bs.candidates.items[-1], beta)
                    evt = {**base_evt, "decision": "accept", "region": "score >= beta", "removed": [int(x) for x in removed],
                           "origin": "direct_accept"}
                    bs.state.events.append(evt)
                    inst.events.append(evt)
                    continue
                bs.state.deferred += 1
                bs.pool.add(_Cand(fid, pos, sc, col))
                bs.state.peak_pool = max(bs.state.peak_pool, len(bs.pool))
                evt = {**base_evt, "decision": "delay", "region": "alpha < score < beta", "pool_size_now": len(bs.pool)}
                bs.state.events.append(evt)
                inst.events.append(evt)
                if len(bs.pool) >= bs.pool_size:
                    wrapped_flush("capacity", beta)
            bs.state.final_candidates = len(bs.candidates)
            bs.state.pending_pool_at_end = len(bs.pool)
            bs.state.duplicate_final_ids = bs.candidates.duplicates()

        def wrapped_finalize():
            if bs._finalized:
                return
            bs._finalized = True
            if len(bs.pool):
                beta = bs.last_beta if bs.last_beta is not None else 0.0
                wrapped_flush("stream_end", beta)
            bs.state.final_candidates = len(bs.candidates)
            bs.state.pending_pool_at_end = len(bs.pool)
            bs.state.duplicate_final_ids = bs.candidates.duplicates()

        bs.consume_batch = wrapped_consume
        bs.finalize_stream = wrapped_finalize
        self._orig_redundancy = orig_redundancy
        self._orig_flush = orig_flush
        self._orig_consume = orig_consume
        self._orig_finalize = orig_finalize


def _trace_accounting(events: list[dict], state: dict, final_ids: list[int]) -> dict:
    # Accounting over actual executed events
    n_seen = 0
    rejects = direct_accepts = deferred = 0
    nonfinite_rejects = 0
    for e in events:
        if e.get("kind") == "pool_flush":
            continue
        n_seen += 1
        d = e.get("decision")
        if d == "reject":
            rejects += 1
            if e.get("region") == "non-finite score":
                nonfinite_rejects += 1
        elif d == "accept":
            direct_accepts += 1
        elif d == "delay":
            deferred += 1
    promoted = int(state.get("promoted_from_pool", 0))
    removals = int(state.get("redundancy_removals", 0))
    final_count = len(final_ids)
    expected_final = direct_accepts + promoted - removals
    return {
        "n_seen_events": n_seen,
        "rejects": rejects,
        "direct_accepts": direct_accepts,
        "deferred": deferred,
        "nonfinite_rejects": nonfinite_rejects,
        "promoted_from_pool": promoted,
        "redundancy_removals_applied": removals,
        "final_count": final_count,
        "expected_final_direct_plus_promoted_minus_removed": expected_final,
        "accounting_seen_ok": n_seen == (rejects + direct_accepts + deferred),
        "accounting_final_ok": final_count == expected_final,
        "no_duplicate_final_ids": len(final_ids) == len(set(final_ids)),
    }


def run_one_phase_b(payload: dict) -> dict:
    import numpy as np

    from ossfs_dd.runner import load_dataset
    from ossfs_dd_data.workspace import splits_dir, stream_orders_dir
    from ossfs_dd_stage3d.scheduler import batch_size_for_p, make_schedule

    sel_key = payload["selection_key"]
    try:
        ds = payload["dataset"]
        seed = int(payload["seed"])
        fold = int(payload["fold"])
        arm = payload["arm"]
        metric = payload["metric"]
        source_run_id = payload["source_run_id"]
        baseline_sel = payload["baseline_selection_record"]
        X, y, _ = load_dataset(ds)
        if hasattr(X, "tocsr"):
            X = X.toarray()
        X = np.asarray(X)
        y = np.asarray(y)
        split = load_json(splits_dir(ds) / f"seed_{seed}.json")
        tr = np.asarray(split["folds"][fold]["train"], dtype=np.int64)
        train_sha = sha256_bytes(tr.tobytes())
        if train_sha != baseline_sel.get("split_train_sha256"):
            raise RuntimeError("split_train_sha256 mismatch vs baseline")  # noqa: TRY301
        order = np.asarray(load_json(stream_orders_dir(ds) / f"seed_{seed}.json")["arrival_order"], dtype=np.int64)
        sched = make_schedule(order, ds, seed, fold)
        sched_hash = sched["hashes"]["flattened_order_sha256"]
        if sched_hash != baseline_sel.get("schedule_hash"):
            raise RuntimeError("schedule_hash mismatch vs baseline")  # noqa: TRY301

        B = batch_size_for_p(int(X.shape[1]))
        flat = sched["flattened_order"]
        Xtr = X[tr]
        ytr = y[tr]
        use_ev = (arm == "C4_V2")
        inst = InstrumentedBatchSelectorV2(ytr, metric=metric, use_evidence=use_ev)

        t0 = time.perf_counter()
        j = 0
        while j < len(flat):
            chunk = [int(x) for x in flat[j:j + B]]
            cols = [Xtr[:, x].copy() for x in chunk]
            inst.bs.consume_batch(chunk, cols)
            j += B
        inst.bs.finalize_stream()
        elapsed = time.perf_counter() - t0

        bs = inst.bs
        final_ids = [int(v) for v in bs.candidates.feature_ids()]
        acc = _trace_accounting(inst.events, {
            "promoted_from_pool": bs.state.promoted_from_pool,
            "redundancy_removals": bs.state.redundancy_removals,
        }, final_ids)

        parity = {
            "final_ids_equal": final_ids == [int(x) for x in baseline_sel.get("selected_feature_ids", [])],
            "n_selected_equal": len(final_ids) == int(baseline_sel.get("n_selected", -1)),
            "n_batches_equal": int(bs.state.n_batches) == int(baseline_sel.get("n_batches", -2)),
            "pool_flushes_equal": int(bs.state.pool_flushes) == int(baseline_sel.get("pool_flushes", -2)),
            "finalized_equal": bool(getattr(bs, "_finalized", False)) is bool(baseline_sel.get("finalized")),
            "split_train_sha256_equal": train_sha == baseline_sel.get("split_train_sha256"),
            "schedule_hash_equal": sched_hash == baseline_sel.get("schedule_hash"),
        }
        parity_ok = all(parity.values())

        # cardinality / score diagnostics from training columns only (no raw values exported)
        uniq_counts = []
        for fid in [int(x) for x in flat[:min(len(flat), 2000)]]:  # bounded sample for diagnostics
            col = Xtr[:, fid]
            uniq_counts.append(int(np.unique(col).size))
        uniq_arr = np.asarray(uniq_counts, dtype=np.float64) if uniq_counts else np.asarray([0.0])
        scores_arr = np.asarray([s for s in bs.scores if math.isfinite(s)], dtype=np.float64)
        card_diag = {
            "sample_n": int(uniq_arr.size),
            "unique_n_mean": float(np.mean(uniq_arr)),
            "unique_n_median": float(np.median(uniq_arr)),
            "unique_n_max": float(np.max(uniq_arr)),
            "singleton_proportion": float(np.mean(uniq_arr <= 1)) if uniq_arr.size else None,
        }
        score_diag = {
            "n_scores": int(len(bs.scores)),
            "finite_n": int(scores_arr.size),
            "min": float(np.min(scores_arr)) if scores_arr.size else None,
            "max": float(np.max(scores_arr)) if scores_arr.size else None,
            "mean": float(np.mean(scores_arr)) if scores_arr.size else None,
            "median": float(np.median(scores_arr)) if scores_arr.size else None,
        }

        pair_diag_error_total = int(sum(inst.pair_diag_errors.values()))
        rec = {
            "schema": SCHEMA, "phase": "B", "selection_key": sel_key,
            "dataset": ds, "seed": seed, "fold": fold, "arm": arm, "metric": metric,
            "source_run_id": source_run_id,
            "status": "COMPLETED" if parity_ok else "PARITY_MISMATCH",
            "parity_ok": parity_ok,
            "parity_checks": parity,
            "accounting": acc,
            "trace_interpretable": bool(parity_ok and acc["accounting_seen_ok"] and acc["accounting_final_ok"] and acc["no_duplicate_final_ids"]),
            "n_selected": len(final_ids),
            "n_batches": int(bs.state.n_batches),
            "pool_flushes": int(bs.state.pool_flushes),
            "finalized": bool(getattr(bs, "_finalized", False)),
            "split_train_sha256": train_sha,
            "schedule_hash": sched_hash,
            "baseline_n_selected": baseline_sel.get("n_selected"),
            "actual_promotion_count": int(bs.state.promoted_from_pool),
            "actual_redundancy_removal_count": int(bs.state.redundancy_removals),
            "pair_counts": inst.pair_counts,
            "pair_diag_errors": inst.pair_diag_errors,
            "pair_diag_error_total": pair_diag_error_total,
            "directional_decision_disagreements": inst.directional_decision_disagreements,
            "pair_diagnostics_interpretable": pair_diag_error_total == 0,
            "pair_sample_limit_per_type": inst.pair_sample_limit_per_type,
            "pair_diagnostics_sampled": inst.pair_diag[:4000],
            "score_trajectory": inst.score_trajectory[:5000],
            "cardinality_diagnostics": card_diag,
            "score_diagnostics": score_diag,
            "replay_seconds": round(elapsed, 6),
            "final_selected_feature_ids": final_ids,
        }
        return {"ok": True, "key": sel_key, "record": rec}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "key": sel_key, "error": f"{type(exc).__name__}: {exc}",
                "record": {"schema": SCHEMA, "phase": "B", "selection_key": sel_key, "status": "TRACE_ERROR", "error": f"{type(exc).__name__}: {exc}"}}


def cmd_trace(args) -> int:
    workers = validate_workers(args.workers)
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    if not (rd / "PREFLIGHT_PASS.json").exists():
        raise SystemExit("PREFLIGHT_PASS.json missing; run preflight first")
    src_dir = source_run_dir(cfg["source_run_id"])
    out_dir = rd / "phase_b_records"
    out_dir.mkdir(exist_ok=True)
    ledger = _load_phase_ledger(rd, "B")

    expected = expected_phase_b_keys(cfg)
    # optional extreme diagnostics not default
    if getattr(args, "include_extreme_diagnostics", False):
        for c in cfg.get("phase_b", {}).get("optional_extreme_case_diagnostics", {}).get("cases", []):
            expected.append(_selection_key(c["dataset"], c["seed"], c["fold"], c["arm"]))
        expected = sorted(set(expected))

    todo = []
    for sel_key in expected:
        rp = out_dir / f"{sel_key}.json"
        if rp.exists():
            try:
                rec = load_json(rp)
                if rec.get("selection_key") != sel_key or rec.get("phase") != "B":
                    raise SystemExit(f"STALE/CORRUPT phase B record: {rp}")  # noqa: TRY301
                continue
            except SystemExit:
                raise
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(f"CORRUPT_RECORD: {rp}: {exc}") from exc
        # parse key
        ds, rest = sel_key.split("_seed", 1)
        seed_s, rest2 = rest.split("_fold", 1)
        fold_s, arm = rest2.split("__", 1)
        seed, fold = int(seed_s), int(fold_s)
        # metric lookup
        metric = None
        for case in cfg["phase_b"]["cases"]:
            if case["dataset"] == ds and case["arm"] == arm and seed in case["seeds"] and fold in case["folds"]:
                metric = case["metric"]
                break
        if metric is None:
            for c in cfg.get("phase_b", {}).get("optional_extreme_case_diagnostics", {}).get("cases", []):
                if c["dataset"] == ds and c["arm"] == arm and int(c["seed"]) == seed and int(c["fold"]) == fold:
                    metric = c["metric"]
        if metric is None:
            raise SystemExit(f"no metric config for {sel_key}")
        base_sel = load_source_selection(src_dir, sel_key)
        todo.append({
            "selection_key": sel_key, "dataset": ds, "seed": seed, "fold": fold, "arm": arm,
            "metric": metric, "source_run_id": cfg["source_run_id"],
            "baseline_selection_record": base_sel,
        })

    ledger["status"] = "RUNNING"
    ledger["started_utc"] = ledger.get("started_utc") or utcnow()
    ledger["workers"] = workers
    _save_phase_ledger(rd, "B", ledger)

    failures = []
    done = 0
    ctx = __import__("multiprocessing").get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=(1,)) as ex:
        futs = {ex.submit(run_one_phase_b, p): p["selection_key"] for p in todo}
        for fut in as_completed(futs):
            k = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "key": k, "error": f"{type(exc).__name__}: {exc}"}
            done += _handle_result(res, out_dir, "selection_key", failures)

    completed = sorted(p.stem for p in out_dir.glob("*.json"))
    ledger["completed_keys"] = completed
    ledger["failed_keys"] = failures
    ledger["status"] = "COMPLETED" if not failures and all(k in completed for k in expected) else "PARTIAL_OR_FAILED"
    ledger["finished_utc"] = utcnow()
    _save_phase_ledger(rd, "B", ledger)
    if failures:
        atomic_write_json(rd / "phase_b_failures.json", {"run_id": args.run_id, "utc": utcnow(), "failures": failures})
        print(f"  phase_b FAILURES: {len(failures)}")
        return 1
    print(f"  phase_b completed: {len(completed)}")
    return 0


# ---------------------------------------------------------------------------
# Synthetic oracle checks (no real data/model training)

def run_synthetic_oracles() -> dict:
    import numpy as np

    from ossfs_dd.decisions import is_redundant, promotes_pair
    from ossfs_dd.metrics import conditional_mutual_information, symmetrical_uncertainty

    results = []
    def ok(name, cond, detail=""):
        results.append({"name": name, "ok": bool(cond), "detail": detail})

    # 1) legacy asymmetry historical reference: x=[0,0,1,1], z=[0,1,0,1], y=x
    x = np.array([0, 0, 1, 1])
    z = np.array([0, 1, 0, 1])
    y = x.copy()
    su_xy = float(symmetrical_uncertainty(x, y))
    mi_x_y_z = float(conditional_mutual_information(x, y, z).value)
    legacy_j_xz = su_xy + mi_x_y_z  # historical legacy formula in codebase
    su_zy = float(symmetrical_uncertainty(z, y))
    mi_z_y_x = float(conditional_mutual_information(z, y, x).value)
    legacy_j_zx = su_zy + mi_z_y_x
    raw_joint = _mi_bits_from_arrays(np.column_stack([x, z]), y)
    ok("legacy_asymmetry_xz_high", legacy_j_xz > 1.5, f"J(x,z)={legacy_j_xz}")
    ok("legacy_asymmetry_zx_low", legacy_j_zx < 0.5, f"J(z,x)={legacy_j_zx}")
    ok("raw_joint_mi_symmetric_1bit", abs(raw_joint - 1.0) < 1e-6, f"I((x,z);y)={raw_joint}")

    # 2) duplicate x=z=y
    xd = np.array([0, 1, 0, 1])
    yd = xd.copy()
    ok("duplicate_su_one", abs(float(symmetrical_uncertainty(xd, yd)) - 1.0) < 1e-6)

    # 3) independent noise
    rng = np.random.default_rng(0)
    xn = rng.integers(0, 2, size=200)
    yn = rng.integers(0, 2, size=200)
    ok("independent_noise_low_su", float(symmetrical_uncertainty(xn, yn)) < 0.1)

    # 4) XOR: marginal MI 0, joint MI 1 bit
    xx = np.array([0, 0, 1, 1])
    zx = np.array([0, 1, 0, 1])
    yx = np.array([0, 1, 1, 0])
    ok("xor_marginal_near_zero", abs(_mi_bits_from_arrays(xx, yx)) < 1e-6)
    ok("xor_joint_one_bit", abs(_mi_bits_from_arrays(np.column_stack([xx, zx]), yx) - 1.0) < 1e-6)

    # 5) constant feature
    const = np.zeros(10, dtype=int)
    yb = np.array([0, 1] * 5)
    try:
        su_c = float(symmetrical_uncertainty(const, yb))
        ok("constant_feature_finite", math.isfinite(su_c))
    except Exception as exc:  # noqa: BLE001
        ok("constant_feature_finite", False, f"{exc}")

    # 6) unique ID with shuffled balanced label (empirical MI high)
    uid = np.arange(20)
    yl = np.array([0, 1] * 10)
    rng.shuffle(yl)
    mi_uid = _mi_bits_from_arrays(uid, yl)
    ok("unique_id_empirical_mi_equals_hy", abs(mi_uid - _h_bits(yl)) < 1e-6, f"mi={mi_uid}")

    # 7) 3-class labels
    y3 = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    x3 = np.array([0, 1, 2, 0, 1, 2, 1, 0, 2])
    su3 = float(symmetrical_uncertainty(x3, y3))
    ok("three_class_su_finite", math.isfinite(su3) and 0.0 <= su3 <= 1.0)

    # 8) chain rule J=R(x)+G(z|x)=R(z)+G(x|z) in raw MI bits / H(y) normalized form
    hy = _h_bits(y)
    if hy > 0:
        r_x = _mi_bits_from_arrays(x, y) / hy
        g_z_given_x = _mi_bits_from_arrays(np.column_stack([x, z]), y) / hy - r_x
        r_z = _mi_bits_from_arrays(z, y) / hy
        g_x_given_z = _mi_bits_from_arrays(np.column_stack([z, x]), y) / hy - r_z
        ok("chain_rule_raw_normalized", abs((r_x + g_z_given_x) - (r_z + g_x_given_z)) < 1e-6)

    # 9) bounded joint cannot exceed 1; original 2*beta may exceed 1
    ok("beta_can_exceed_one", 2.0 * 0.8 > 1.0)
    ok("joint_nmi_bound", abs(_mi_bits_from_arrays(np.column_stack([x, z]), y) / max(_h_bits(y), 1e-12)) <= 1.0 + 1e-9)

    # 10) tiny pool promotion accounting oracle
    # simulate decision function behavior
    # frozen MATLAB-compatible promotion is strictly joint > 2*beta
    ok("promotes_pair_strict_above", promotes_pair(2.1, 1.0, mode="matlab_compatible_v1")[0] is True)
    ok("promotes_pair_strict_equal_false", promotes_pair(2.0, 1.0, mode="matlab_compatible_v1")[0] is False)
    ok("is_redundant_true", is_redundant(0.5, 1.0, mode="matlab_compatible_v1")[0] is True)

    all_ok = all(r["ok"] for r in results)
    return {"all_ok": all_ok, "n_checks": len(results), "n_pass": sum(r["ok"] for r in results), "results": results}


# ---------------------------------------------------------------------------
# audit

def cmd_audit(args) -> int:
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    src_dir = source_run_dir(cfg["source_run_id"])
    blockers = []
    warnings = []

    # A coverage
    a_expected = expected_phase_a_keys(cfg)
    a_dir = rd / "phase_a_records"
    a_recs = {p.stem: load_json(p) for p in sorted(a_dir.glob("*.json"))} if a_dir.exists() else {}
    missing_a = sorted(set(a_expected) - set(a_recs.keys()))
    extra_a = sorted(set(a_recs.keys()) - set(a_expected))
    if missing_a:
        blockers.append(f"phase_a missing {len(missing_a)}")
    if extra_a:
        blockers.append(f"phase_a extra {len(extra_a)}")

    # B coverage
    b_expected = expected_phase_b_keys(cfg)
    b_dir = rd / "phase_b_records"
    b_recs = {p.stem: load_json(p) for p in sorted(b_dir.glob("*.json"))} if b_dir.exists() else {}
    missing_b = sorted(set(b_expected) - set(b_recs.keys()))
    extra_b = sorted(set(b_recs.keys()) - set(b_expected))
    if missing_b:
        blockers.append(f"phase_b missing {len(missing_b)}")
    if extra_b:
        blockers.append(f"phase_b extra {len(extra_b)}")

    # baseline linkage/hash checks for A
    for rid, rec in a_recs.items():
        if rec.get("record_id") != rid:
            blockers.append(f"{rid}: record_id mismatch")
        if rec.get("status") not in {"COMPLETED", "EMPTY_SELECTION", "FIT_ERROR"}:
            blockers.append(f"{rid}: invalid status")
        if rec.get("status") == "COMPLETED":
            acc = rec.get("accuracy")
            if not isinstance(acc, (int, float)) or not (0.0 <= float(acc) <= 1.0):
                blockers.append(f"{rid}: invalid accuracy")
            if not isinstance(rec.get("balanced_accuracy"), (int, float)):
                blockers.append(f"{rid}: invalid balanced_accuracy")
            if rec.get("n_correct") is None or rec.get("n_test") is None:
                blockers.append(f"{rid}: missing counts")
        if rec.get("status") == "FIT_ERROR" and (rec.get("accuracy") is not None):
            blockers.append(f"{rid}: fabricated accuracy on FIT_ERROR")
        # baseline hash linkage
        sel_key = rid.rsplit("__", 1)[0]
        try:
            src_sel = load_source_selection(src_dir, sel_key)
            if rec.get("split_train_sha256") != src_sel.get("split_train_sha256"):
                blockers.append(f"{rid}: split_train_sha256 mismatch")
            if rec.get("schedule_hash") != src_sel.get("schedule_hash"):
                blockers.append(f"{rid}: schedule_hash mismatch")
            if rec.get("subset_ids_sha256") != subset_ids_sha256(src_sel.get("selected_feature_ids", [])):
                blockers.append(f"{rid}: subset_ids_sha256 mismatch")
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"{rid}: baseline linkage check error: {exc}")

    # B parity and accounting
    parity_failures = []
    accounting_failures = []
    for k, rec in b_recs.items():
        p = rec.get("parity_checks") or {}
        if not rec.get("parity_ok") or not all(p.values()):
            parity_failures.append(k)
        acc = rec.get("accounting") or {}
        if not (acc.get("accounting_seen_ok") and acc.get("accounting_final_ok") and acc.get("no_duplicate_final_ids")):
            accounting_failures.append(k)
        if rec.get("trace_interpretable") and not rec.get("parity_ok"):
            blockers.append(f"{k}: trace_interpretable true despite parity failure")
    if parity_failures:
        blockers.append(f"phase_b parity failures: {len(parity_failures)}")
    if accounting_failures:
        blockers.append(f"phase_b accounting failures: {len(accounting_failures)}")

    # Recompute hashes rather than relying only on prepare-time claims.
    blockers.extend(verify_consumed_inputs_manifest(rd))
    blockers.extend(verify_stage4a_closure_hashes(rd))
    blockers.extend(verify_source_closure_hashes(src_dir))

    # synthetic oracles
    oracles = run_synthetic_oracles()
    if not oracles.get("all_ok"):
        blockers.append(f"synthetic oracles failed: {oracles.get('n_pass')}/{oracles.get('n_checks')}")

    # H1 scientific outcome (separate, not technical blocker)
    a_completed = [r for r in a_recs.values() if r.get("status") == "COMPLETED"]
    a_converged = [r for r in a_completed if r.get("converged") is True]
    h1 = {
        "nominal": 45,
        "completed": len(a_completed),
        "converged": len(a_converged),
        "all_converged": len(a_completed) == 45 and len(a_converged) == 45,
        "note": "Scientific outcome separate from technical audit pass/fail.",
    }

    technical_pass = len(blockers) == 0
    report = {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "technical_pass": technical_pass,
        "blockers": blockers,
        "warnings": warnings,
        "coverage": {
            "phase_a_expected": len(a_expected), "phase_a_present": len(a_recs),
            "phase_a_missing": missing_a, "phase_a_extra": extra_a,
            "phase_b_expected": len(b_expected), "phase_b_present": len(b_recs),
            "phase_b_missing": missing_b, "phase_b_extra": extra_b,
        },
        "phase_b_parity_failures": parity_failures,
        "phase_b_accounting_failures": accounting_failures,
        "synthetic_oracles": oracles,
        "H1_scientific_outcome": h1,
    }
    atomic_write_json(rd / "STAGE4A_AUDIT.json", report)
    status = "PASS" if technical_pass else "FAIL"
    (rd / "STAGE4A_AUDIT_REPORT.md").write_text(
        f"# Stage 4A audit\nRun `{args.run_id}` · {utcnow()} · **{status}**\n\n"
        f"- phase_a: {len(a_recs)}/{len(a_expected)} present\n"
        f"- phase_b: {len(b_recs)}/{len(b_expected)} present\n"
        f"- parity_failures: {len(parity_failures)}\n"
        f"- accounting_failures: {len(accounting_failures)}\n"
        f"- synthetic_oracles: {oracles.get('n_pass')}/{oracles.get('n_checks')}\n"
        f"- H1 (scientific, separate): converged {h1['converged']}/{h1['completed']} completed\n\n"
        + ("## Blockers\n" + "\n".join(f"- {b}" for b in blockers) + "\n" if blockers else "No technical blockers.\n"),
        encoding="utf-8")
    print(f"  audit: {status}")
    return 0 if technical_pass else 1


# ---------------------------------------------------------------------------
# report

def cmd_report(args) -> int:
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    audit_p = rd / "STAGE4A_AUDIT.json"
    audit = load_json(audit_p) if audit_p.exists() else {"technical_pass": False, "blockers": ["audit missing"]}
    a_dir = rd / "phase_a_records"
    b_dir = rd / "phase_b_records"
    a_recs = [load_json(p) for p in sorted(a_dir.glob("*.json"))] if a_dir.exists() else []
    b_recs = [load_json(p) for p in sorted(b_dir.glob("*.json"))] if b_dir.exists() else []

    # Phase A summary
    by_ds = {}
    for r in a_recs:
        ds = r.get("dataset", "?")
        by_ds.setdefault(ds, []).append(r)
    a_lines = ["| dataset | n | completed | converged | mean_acc_raw | mean_acc_scaled | mean_bacc_raw | mean_bacc_scaled |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds, recs in sorted(by_ds.items()):
        comp = [r for r in recs if r.get("status") == "COMPLETED"]
        conv = [r for r in comp if r.get("converged") is True]
        def _mean(vals):
            vals = [v for v in vals if isinstance(v, (int, float))]
            return sum(vals) / len(vals) if vals else None
        raw_acc = _mean([r.get("baseline", {}).get("accuracy") for r in comp])
        sc_acc = _mean([r.get("accuracy") for r in comp])
        raw_b = _mean([r.get("baseline", {}).get("balanced_accuracy") for r in comp])
        sc_b = _mean([r.get("balanced_accuracy") for r in comp])

        def fmt(x):
            return f"{x:.4f}" if isinstance(x, float) else "NA"

        a_lines.append(f"| {ds} | {len(recs)} | {len(comp)} | {len(conv)} | {fmt(raw_acc)} | {fmt(sc_acc)} | {fmt(raw_b)} | {fmt(sc_b)} |")

    # Phase B summary
    b_lines = ["| key | status | parity_ok | interpretable | n_selected | baseline_n |",
               "|---|---|---:|---:|---:|---:|"]
    for r in b_recs:
        b_lines.append(f"| {r.get('selection_key')} | {r.get('status')} | {str(r.get('parity_ok'))} | {str(r.get('trace_interpretable'))} | {r.get('n_selected')} | {r.get('baseline_n_selected')} |")

    report = f"""# Stage 4A Root-Cause Investigation Report

Run `{args.run_id}` · {utcnow()}
Source run: `{cfg.get('source_run_id')}`

**EXPLORATORY / POST-HOC.** Hypotheses informed by already-viewed V2 results. Not an independent preregistration. No improvement claim.

## Technical audit
- technical_pass: **{audit.get('technical_pass')}**
- blockers: {len(audit.get('blockers', []))}

## Phase A — SVM conditioning (45 nominal fits)
{"".join(chr(10) + line for line in a_lines)}

H1 scientific outcome (separate): {json.dumps(audit.get('H1_scientific_outcome', {}), sort_keys=True)}

## Phase B — V2 trace replays (8 nominal)
{"".join(chr(10) + line for line in b_lines)}

## Caveats
- Overlapping folds/seeds are not independent; report aggregates as diagnostic.
- Phase B traces are interpretable only when parity_ok and accounting checks pass.
- Synthetic oracles are mathematical diagnostics only; historical legacy asymmetry is reference, not a new porting bug.
- No causal claims from count correlations alone. No tuning to paper counts.

## Proposed Stage 4B (NOT IMPLEMENTED)
- consistent conditional gain, pool redundancy checks preserving synergy, cardinality mitigation, fixed-split order stability, consistent continuous scoring.
"""
    (rd / "STAGE4A_REPORT.md").write_text(report, encoding="utf-8")
    print(f"  report: {rd / 'STAGE4A_REPORT.md'}")
    return 0


# ---------------------------------------------------------------------------
# CLI

def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 4A root-cause investigation (manual CLI)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--run-id", required=True)
    p.add_argument("--source-run-id", required=True)
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("preflight")
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("svm")
    p.add_argument("--run-id", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(func=cmd_svm)

    p = sub.add_parser("trace")
    p.add_argument("--run-id", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--include-extreme-diagnostics", action="store_true")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("audit")
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("report")
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_report)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
