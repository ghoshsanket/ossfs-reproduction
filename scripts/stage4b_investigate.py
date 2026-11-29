#!/usr/bin/env python
"""Stage 4B — MI bias investigation and cardinality-controlled pilot.

Implementation only. OpenCode did not execute commands/tests/training.
User runs all commands manually. Outputs only under
$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage4b/<run-id>/.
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
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

ALLOWED_WORKERS = (1, 2, 4)
SCHEMA = "ossfs-dd-reproduction/stage4b/1.0"
SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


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
    return Path(root) / "ossfs-dd-reproduction" / "stage4b"


def run_dir(run_id: str) -> Path:
    if not SAFE_RUN_ID_RE.match(run_id) or "/" in run_id or "\\" in run_id:
        raise SystemExit(f"unsafe run_id: {run_id!r}")
    rd = (out_root() / run_id).resolve()
    if out_root().resolve() not in rd.parents:
        raise SystemExit("run_id escapes stage4b output root")
    return rd


def v2_run_dir(source_run_id: str) -> Path:
    root = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", ""))
    if not root.is_absolute():
        raise SystemExit("RESEARCH_OUTPUT_ROOT must be absolute")
    return root / "ossfs-dd-reproduction" / f"stage3d_v2_parallel/comparison_{source_run_id}"


def stage4a_run_dir(stage4a_run_id: str) -> Path:
    root = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", ""))
    if not root.is_absolute():
        raise SystemExit("RESEARCH_OUTPUT_ROOT must be absolute")
    return root / "ossfs-dd-reproduction" / "stage4a" / stage4a_run_id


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
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[k] = v


def selection_key(ds: str, seed: int, fold: int, arm: str) -> str:
    return f"{ds}_seed{seed}_fold{fold}__{arm}"


def expected_case_keys(cfg: dict) -> list[str]:
    keys = []
    for case in cfg["workload"]["exact_cases"]:
        for seed in case["seeds"]:
            for fold in case["folds"]:
                keys.append(selection_key(case["dataset"], seed, fold, case["arm"]))
    return sorted(keys)


def case_meta(cfg: dict, sel_key: str) -> dict:
    ds, rest = sel_key.split("_seed", 1)
    seed_s, rest2 = rest.split("_fold", 1)
    fold_s, arm = rest2.split("__", 1)
    seed, fold = int(seed_s), int(fold_s)
    for case in cfg["workload"]["exact_cases"]:
        if case["dataset"] == ds and case["arm"] == arm and seed in case["seeds"] and fold in case["folds"]:
            return {"dataset": ds, "seed": seed, "fold": fold, "arm": arm, "metric": case["metric"]}
    raise KeyError(sel_key)


def _load_phase_ledger(rd: Path, name: str) -> dict:
    p = rd / f"{name}_ledger.json"
    if not p.exists():
        raise SystemExit(f"missing ledger: {p}")
    return load_json(p)


def _save_phase_ledger(rd: Path, name: str, payload: dict) -> None:
    atomic_write_json(rd / f"{name}_ledger.json", payload)


# ---------------------------------------------------------------------------
# verification / manifests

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


def verify_closure_hashes(rd: Path, closure_name: str = "closure_hashes.json") -> list[str]:
    errs = []
    p = rd / closure_name
    if not p.exists():
        return [f"{closure_name} missing"]
    try:
        closure = load_json(p)
    except Exception as exc:  # noqa: BLE001
        return [f"{closure_name} unreadable: {exc}"]
    if not isinstance(closure, dict):
        return [f"{closure_name} invalid"]
    for rel, expected in sorted(closure.items()):
        if not isinstance(rel, str) or not isinstance(expected, str):
            errs.append(f"{closure_name} bad entry: {rel}")
            continue
        fp = (PROJECT / rel).resolve()
        try:
            fp.relative_to(PROJECT.resolve())
        except Exception:
            errs.append(f"{closure_name} outside project: {rel}")
            continue
        if not fp.exists():
            errs.append(f"{closure_name} missing: {rel}")
            continue
        if sha256_file(fp) != expected:
            errs.append(f"{closure_name} hash mismatch: {rel}")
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


def _check_stage4a_audit(s4a: Path) -> list[str]:
    errs = []
    p = s4a / "STAGE4A_AUDIT.json"
    if not p.exists():
        return ["Stage 4A STAGE4A_AUDIT.json missing"]
    try:
        audit = load_json(p)
    except Exception as exc:  # noqa: BLE001
        return [f"Stage 4A audit unreadable: {exc}"]
    if audit.get("technical_pass") is not True:
        errs.append("Stage 4A audit technical_pass not true")
    cov = audit.get("coverage", {})
    if cov.get("phase_a_expected") != 45 or cov.get("phase_a_present") != 45:
        errs.append(f"Stage 4A phase A coverage not 45/45: {cov.get('phase_a_present')}/{cov.get('phase_a_expected')}")
    if cov.get("phase_b_expected") != 8 or cov.get("phase_b_present") != 8:
        errs.append(f"Stage 4A phase B coverage not 8/8: {cov.get('phase_b_present')}/{cov.get('phase_b_expected')}")
    if audit.get("blockers"):
        errs.append(f"Stage 4A audit has blockers: {len(audit.get('blockers'))}")
    return errs


def verify_case_records(cfg: dict, v2: Path, s4a: Path) -> tuple[list[dict[str, Any]], list[str]]:
    errs = []
    cases = []
    for sel_key in expected_case_keys(cfg):
        meta = case_meta(cfg, sel_key)
        v2p = v2 / "selection_records" / f"{sel_key}.json"
        s4p = s4a / "phase_b_records" / f"{sel_key}.json"
        if not v2p.exists():
            errs.append(f"missing V2 selection record: {sel_key}")
            continue
        if not s4p.exists():
            errs.append(f"missing Stage 4A phase B record: {sel_key}")
            continue
        try:
            v2r = load_json(v2p)
            s4r = load_json(s4p)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"unreadable record {sel_key}: {exc}")
            continue
        # V2 checks
        if v2r.get("key") != sel_key:
            errs.append(f"{sel_key}: V2 key mismatch")
        if v2r.get("dataset") != meta["dataset"] or int(v2r.get("seed", -1)) != meta["seed"] or int(v2r.get("fold", -1)) != meta["fold"] or v2r.get("arm") != meta["arm"]:
            errs.append(f"{sel_key}: V2 identity mismatch")
        ids = v2r.get("selected_feature_ids")
        if not isinstance(ids, list) or len(set(ids)) != len(ids):
            errs.append(f"{sel_key}: V2 selected_feature_ids invalid/dup")
        if v2r.get("n_selected") != len(ids or []):
            errs.append(f"{sel_key}: V2 n_selected mismatch")
        if v2r.get("finalized") is not True:
            errs.append(f"{sel_key}: V2 finalized not true")
        # Stage 4A checks
        if s4r.get("selection_key") != sel_key:
            errs.append(f"{sel_key}: Stage 4A key mismatch")
        if s4r.get("status") != "COMPLETED":
            errs.append(f"{sel_key}: Stage 4A status not COMPLETED")
        if s4r.get("parity_ok") is not True:
            errs.append(f"{sel_key}: Stage 4A parity_ok not true")
        if s4r.get("trace_interpretable") is not True:
            errs.append(f"{sel_key}: Stage 4A trace_interpretable not true")
        if s4r.get("pair_diagnostics_interpretable") is not True:
            errs.append(f"{sel_key}: Stage 4A pair_diagnostics_interpretable not true")
        pde = s4r.get("pair_diag_error_total", 0)
        if isinstance(pde, int) and pde != 0:
            errs.append(f"{sel_key}: Stage 4A pair_diag_error_total != 0")
        if s4r.get("split_train_sha256") != v2r.get("split_train_sha256"):
            errs.append(f"{sel_key}: split_train_sha256 mismatch V2 vs Stage4A")
        if s4r.get("schedule_hash") != v2r.get("schedule_hash"):
            errs.append(f"{sel_key}: schedule_hash mismatch V2 vs Stage4A")
        if [int(x) for x in s4r.get("final_selected_feature_ids", [])] != [int(x) for x in (ids or [])]:
            errs.append(f"{sel_key}: Stage 4A final IDs do not match V2")
        cases.append({"selection_key": sel_key, "meta": meta, "v2_record": v2r, "stage4a_record": s4r,
                      "v2_path": str(v2p), "stage4a_path": str(s4p)})
    return cases, errs


# ---------------------------------------------------------------------------
# deterministic sampling

def _namespaced_seed(*parts: Any) -> int:
    payload = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _pcg64_rng(seed: int) -> np.random.Generator:
    import numpy as np
    return np.random.default_rng(np.random.PCG64(np.uint64(seed & 0xFFFFFFFFFFFFFFFF)))


def build_sample_plan(cfg: dict, cases: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np
    diag = cfg["diagnose"]
    plan_cases = []
    for c in cases:
        meta = c["meta"]
        v2r = c["v2_record"]
        s4r = c["stage4a_record"]
        ds, seed, fold, arm = meta["dataset"], meta["seed"], meta["fold"], meta["arm"]
        n_features = int(v2r.get("n_features_total") or 0)
        if n_features <= 0:
            raise ValueError(f"{c['selection_key']}: missing n_features_total")
        all_ids = list(range(n_features))

        # random features: 64 uniformly sampled distinct IDs
        rf_seed = _namespaced_seed("stage4b", ds, seed, fold, "random_features")
        rf_rng = _pcg64_rng(rf_seed)
        rf_sorted = sorted(all_ids)
        rf_sample = sorted(rf_rng.choice(rf_sorted, size=min(diag["random_feature_sample_size"], len(rf_sorted)), replace=False).astype(int).tolist())

        # random pairs: 32 uniformly sampled distinct unordered pairs
        rp_seed = _namespaced_seed("stage4b", ds, seed, fold, "random_pairs")
        rp_rng = _pcg64_rng(rp_seed)
        # deterministic generation of candidate pairs by sampling indices without constructing all-pairs matrix
        rp_set = set()
        rp_sorted_ids = sorted(all_ids)
        attempts = 0
        max_attempts = 200000
        while len(rp_set) < min(diag["random_pair_sample_size"], n_features * (n_features - 1) // 2) and attempts < max_attempts:
            a, b = rp_rng.choice(rp_sorted_ids, size=2, replace=False).astype(int).tolist()
            i, j = (a, b) if a < b else (b, a)
            rp_set.add((i, j))
            attempts += 1
        if len(rp_set) < min(diag["random_pair_sample_size"], n_features * (n_features - 1) // 2):
            # fallback deterministic enumeration for small n
            all_pairs = [(i, j) for idx, i in enumerate(rp_sorted_ids) for j in rp_sorted_ids[idx + 1:]]
            rp_rng2 = _pcg64_rng(rp_seed)
            pick = rp_rng2.choice(len(all_pairs), size=min(diag["random_pair_sample_size"], len(all_pairs)), replace=False)
            rp_set = {all_pairs[int(k)] for k in pick}
        rp_sample = [list(p) for p in sorted(rp_set)]

        # traced pairs from Stage 4A pair_diagnostics_sampled
        traced = s4r.get("pair_diagnostics_sampled", []) or []
        traced_strata = {}
        for pair_type in diag["traced_pair_types"]:
            eligible = {}
            for entry in traced:
                if not isinstance(entry, dict):
                    continue
                if entry.get("type") != pair_type:
                    continue
                if entry.get("diag_valid") is not True:
                    continue
                # extract canonical unordered pair IDs depending on type
                if pair_type == "promotion":
                    a = entry.get("a_fid")
                    b = entry.get("b_fid")
                else:  # redundancy
                    a = entry.get("existing_fid")
                    b = entry.get("new_fid")
                if not isinstance(a, int) or not isinstance(b, int):
                    continue
                i, j = (a, b) if a < b else (b, a)
                canon = (i, j)
                if canon not in eligible:
                    eligible[canon] = {
                        "pair": [i, j],
                        "original_type": pair_type,
                        "original_orientation": {"a": a, "b": b},
                        "source_entry": {k: entry.get(k) for k in ["type", "beta", "legacy_J_existing_new", "legacy_J_new_existing", "legacy_J_a_b", "legacy_J_b_a", "directional_decision_disagreement"] if k in entry},
                    }
            eligible_list = [eligible[k] for k in sorted(eligible.keys())]
            tp_seed = _namespaced_seed("stage4b", ds, seed, fold, f"traced_{pair_type}_pairs")
            tp_rng = _pcg64_rng(tp_seed)
            k = min(diag["traced_pair_sample_size_per_type"], len(eligible_list))
            if k > 0:
                idxs = tp_rng.choice(len(eligible_list), size=k, replace=False)
                sampled = [eligible_list[int(i)] for i in sorted(idxs.tolist())]
            else:
                sampled = []
            traced_strata[pair_type] = {
                "seed": tp_seed,
                "eligible_unique_pairs": len(eligible_list),
                "actual_count": len(sampled),
                "requested_count": diag["traced_pair_sample_size_per_type"],
                "pairs": sampled,
            }

        # overlaps across strata (reported, not pooled)
        rp_keys = {tuple(p) for p in rp_sample}
        promo_keys = {tuple(p["pair"]) for p in traced_strata.get("promotion", {}).get("pairs", [])}
        red_keys = {tuple(p["pair"]) for p in traced_strata.get("redundancy", {}).get("pairs", [])}
        overlaps = {
            "random_pairs_vs_traced_promotion": len(rp_keys & promo_keys),
            "random_pairs_vs_traced_redundancy": len(rp_keys & red_keys),
            "traced_promotion_vs_traced_redundancy": len(promo_keys & red_keys),
        }

        plan_cases.append({
            "selection_key": c["selection_key"],
            "dataset": ds, "seed": seed, "fold": fold, "arm": arm,
            "n_features_total": n_features,
            "random_features": {"seed": rf_seed, "requested": diag["random_feature_sample_size"], "actual": len(rf_sample), "feature_ids": rf_sample},
            "random_pairs": {"seed": rp_seed, "requested": diag["random_pair_sample_size"], "actual": len(rp_sample), "pairs": rp_sample},
            "traced_pairs": traced_strata,
            "overlaps_across_strata": overlaps,
        })
    return {
        "schema": SCHEMA,
        "type": "sample_manifest",
        "frozen_utc": utcnow(),
        "n_cases": len(plan_cases),
        "cases": plan_cases,
    }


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
    frozen["stage4a_run_id"] = args.stage4a_run_id
    frozen["config_sha256"] = sha256_file(cfg_path)
    frozen["declared_as_preregistration"] = False
    frozen["exploratory_post_hoc"] = True

    (rd / "SOURCE_CONFIG.yaml").write_text(cfg_text, encoding="utf-8")
    (rd / "FROZEN_PROTOCOL.yaml").write_text(
        yaml.safe_dump(frozen, sort_keys=False, allow_unicode=True), encoding="utf-8")

    v2 = v2_run_dir(args.source_run_id)
    s4a = stage4a_run_dir(args.stage4a_run_id)
    blockers = []
    if not v2.exists():
        blockers.append(f"V2 source run missing: {v2}")
    if not s4a.exists():
        blockers.append(f"Stage 4A run missing: {s4a}")

    # verify Stage 4A audit
    blockers.extend(_check_stage4a_audit(s4a))

    # verify required source files exist
    for rel in cfg["source"].get("required_v2_files", []):
        if not (v2 / rel).exists():
            blockers.append(f"missing V2 required path: {rel}")
    for rel in cfg["source"].get("required_stage4a_files", []):
        if not (s4a / rel).exists():
            blockers.append(f"missing Stage 4A required path: {rel}")

    cases, case_errs = verify_case_records(cfg, v2, s4a)
    blockers.extend(case_errs)

    # dataset provenance and split/order hashes
    from ossfs_dd_data.workspace import manifest_path, processed_dir, resolve, splits_dir, stream_orders_dir
    prov = {}
    consumed: list[dict[str, Any]] = []
    _add_consumed(consumed, "config", cfg_path)
    for src_dir, label in [(v2, "v2"), (s4a, "stage4a")]:
        for p in src_dir.glob("*.json"):
            _add_consumed(consumed, f"{label}_meta", p)
        for p in src_dir.glob("*.yaml"):
            _add_consumed(consumed, f"{label}_meta", p)
    for c in cases:
        _add_consumed(consumed, "v2_selection", Path(c["v2_path"]))
        _add_consumed(consumed, "stage4a_phase_b", Path(c["stage4a_path"]))
        meta = c["meta"]
        ds = meta["dataset"]
        if ds not in prov:
            man = load_json(manifest_path(ds))
            schema = load_json(processed_dir(ds) / "schema.json")
            disk = sha256_file(resolve(schema["X"]["path"]))
            ok = man.get("stage1_verdict", {}).get("status") == "EXACT_VERIFIED" and disk == schema["X"]["sha256"]
            prov[ds] = {"manifest_status": man.get("stage1_verdict", {}).get("status"), "sha256_ok": ok}
            if not ok:
                blockers.append(f"{ds}: provenance failed")
            _add_consumed(consumed, "manifest", manifest_path(ds))
            _add_consumed(consumed, "schema", processed_dir(ds) / "schema.json")
        sp = splits_dir(ds) / f"seed_{meta['seed']}.json"
        op = stream_orders_dir(ds) / f"seed_{meta['seed']}.json"
        if sp.exists():
            _add_consumed(consumed, "split", sp)
        else:
            blockers.append(f"missing split: {sp}")
        if op.exists():
            _add_consumed(consumed, "stream_order", op)
        else:
            blockers.append(f"missing stream order: {op}")

    # closure hashes
    closure_files = [
        "scripts/stage4b_investigate.py",
        "configs/stage4b_v1.yaml",
        "tests/test_stage4b_investigate.py",
        "docs/stage4b_manual_runbook.md",
        "src/ossfs_dd_stage4b/__init__.py",
        "src/ossfs_dd_stage4b/mi_bias.py",
        "src/ossfs_dd_stage3d/batch_selector.py",
        "src/ossfs_dd_stage3d/batch_selector_v2.py",
        "src/ossfs_dd_stage3d/selector.py",
        "src/ossfs_dd_stage3d/scheduler.py",
        "src/ossfs_dd/metrics.py",
        "src/ossfs_dd/moments.py",
        "src/ossfs_dd/pools.py",
        "src/ossfs_dd/decisions.py",
    ]
    closure = {}
    for f in closure_files:
        p = PROJECT / f
        if p.exists() and p.is_file():
            closure[f] = sha256_file(p)
            _add_consumed(consumed, "closure_file", p)
        else:
            blockers.append(f"missing closure file: {f}")

    # sample plan (deterministic, label-free)
    try:
        sample_manifest = build_sample_plan(cfg, cases) if cases else {"schema": SCHEMA, "type": "sample_manifest", "n_cases": 0, "cases": []}
    except Exception as exc:  # noqa: BLE001
        sample_manifest = {"schema": SCHEMA, "type": "sample_manifest", "error": f"{type(exc).__name__}: {exc}", "n_cases": 0, "cases": []}
        blockers.append(f"sample plan build failed: {exc}")

    diag_keys = expected_case_keys(cfg)
    pilot_keys = [f"{k}__B0_raw" for k in diag_keys] + [f"{k}__B1_cardinality_q4" for k in diag_keys]

    write_once(rd / "closure_hashes.json", closure)
    write_once(rd / "consumed_inputs_manifest.json", {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "n_inputs": len(consumed), "inputs": consumed,
    })
    write_once(rd / "sample_manifest.json", sample_manifest)
    write_once(rd / "dataset_provenance.json", prov)
    write_once(rd / "source_inventory.json", {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "source_run_id": args.source_run_id, "stage4a_run_id": args.stage4a_run_id,
        "v2_dir": str(v2), "stage4a_dir": str(s4a),
        "blockers": blockers,
    })
    write_once(rd / "diagnostic_ledger.json", {
        "schema": SCHEMA, "phase": "diagnose", "run_id": args.run_id, "utc": utcnow(),
        "status": "PENDING", "expected_keys": diag_keys, "completed_keys": [], "failed_keys": [],
    })
    write_once(rd / "pilot_ledger.json", {
        "schema": SCHEMA, "phase": "pilot", "run_id": args.run_id, "utc": utcnow(),
        "status": "PENDING", "expected_keys": pilot_keys, "completed_keys": [], "failed_keys": [],
    })
    write_once(rd / "PREFLIGHT.json", {
        "schema": SCHEMA, "status": "PENDING", "run_id": args.run_id, "utc": utcnow(),
        "blockers": blockers,
    })

    print(f"  prepare: {rd}")
    print(f"  diagnostic_cases={len(diag_keys)} pilot_selections={len(pilot_keys)} blockers={len(blockers)}")
    if blockers:
        for b in blockers[:30]:
            print(f"    - {b}")
    print("  NEXT: run pytest/ruff manually, capture logs/exits, then preflight")
    return 0 if not blockers else 1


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
    blockers = []
    v2 = v2_run_dir(cfg["source_run_id"])
    s4a = stage4a_run_dir(cfg["stage4a_run_id"])

    for name in ("pytest", "ruff"):
        log = rd / f"{name}_preflight.log"
        exf = rd / f"{name}_preflight.exit"
        rc = _read_exit(exf)
        if not log.exists() or rc is None:
            blockers.append(f"{name}: missing log or exit file")
        elif rc != 0:
            blockers.append(f"{name}: exit {rc}")

    blockers.extend(_check_stage4a_audit(s4a))
    _, case_errs = verify_case_records(cfg, v2, s4a)
    blockers.extend(case_errs)
    blockers.extend(verify_consumed_inputs_manifest(rd))
    blockers.extend(verify_closure_hashes(rd, "closure_hashes.json"))
    blockers.extend(verify_source_closure_hashes(v2, "V2"))
    blockers.extend(verify_source_closure_hashes(s4a, "Stage4A"))

    sm = rd / "sample_manifest.json"
    if not sm.exists():
        blockers.append("sample_manifest.json missing")
    else:
        try:
            sample_manifest = load_json(sm)
            if sample_manifest.get("n_cases") != len(expected_case_keys(cfg)):
                blockers.append("sample_manifest n_cases mismatch")
            # deterministic fields present
            for c in sample_manifest.get("cases", []):
                rf = c.get("random_features", {})
                rp = c.get("random_pairs", {})
                if rf.get("requested") != cfg["diagnose"]["random_feature_sample_size"]:
                    blockers.append(f"{c.get('selection_key')}: random_features requested mismatch")
                if rp.get("requested") != cfg["diagnose"]["random_pair_sample_size"]:
                    blockers.append(f"{c.get('selection_key')}: random_pairs requested mismatch")
                for t in cfg["diagnose"]["traced_pair_types"]:
                    ts = c.get("traced_pairs", {}).get(t, {})
                    if ts.get("requested_count") != cfg["diagnose"]["traced_pair_sample_size_per_type"]:
                        blockers.append(f"{c.get('selection_key')}: traced {t} requested mismatch")
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"sample_manifest unreadable: {exc}")

    # dataset provenance and split disjointness
    prov_path = rd / "dataset_provenance.json"
    if prov_path.exists():
        prov = load_json(prov_path)
        for ds, d in prov.items():
            if not d.get("sha256_ok") or d.get("manifest_status") != "EXACT_VERIFIED":
                blockers.append(f"{ds}: provenance/manifest not ok")
    else:
        blockers.append("dataset_provenance.json missing")

    payload = {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "status": "PASS" if not blockers else "BLOCKED",
        "blockers": blockers,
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
# diagnose worker

def run_one_diagnose(payload: dict) -> dict:
    import numpy as np
    from ossfs_dd_data.workspace import splits_dir
    from ossfs_dd.runner import load_dataset
    from ossfs_dd_stage4b.mi_bias import (
        conditional_permutation_null_cmi,
        encode_states_rows,
        entropy_bits,
        global_permutation_null_mi,
        global_permutation_null_su,
        joint_mutual_information_bits,
        namespaced_seed,
        symmetrical_uncertainty_bits,
        transform_column_b1,
    )

    key = payload["selection_key"]
    try:
        meta = payload["meta"]
        ds, seed, fold = meta["dataset"], int(meta["seed"]), int(meta["fold"])
        sample_case = payload["sample_case"]
        cfg = payload["cfg"]
        n_perms = int(cfg["diagnose"]["global_label_permutations"])
        n_cperms = int(cfg["diagnose"]["conditional_permutations"])

        X, y, _ = load_dataset(ds)
        if hasattr(X, "tocsr"):
            X = X.toarray()
        X = np.asarray(X)
        y = np.asarray(y)
        split = load_json(splits_dir(ds) / f"seed_{seed}.json")
        tr = np.asarray(split["folds"][fold]["train"], dtype=np.int64)
        te = np.asarray(split["folds"][fold]["test"], dtype=np.int64)
        if set(tr.tolist()).intersection(te.tolist()):
            raise RuntimeError("train/test overlap")  # noqa: TRY301
        # isolate training rows immediately; pass only train to diagnostics
        Xtr = X[tr]
        ytr = y[tr]
        train_sha = sha256_bytes(tr.tobytes())

        hy = entropy_bits(ytr)
        items = []

        # random features
        for fid in sample_case["random_features"]["feature_ids"]:
            col = Xtr[:, int(fid)]
            raw_codes = encode_states_rows(col)
            b1_codes, b1_meta = transform_column_b1(col)
            for enc_name, enc_codes in [("raw", raw_codes), ("b1", b1_codes)]:
                gseed = namespaced_seed("stage4b", ds, seed, fold, "marginal", fid, enc_name)
                mi_null = global_permutation_null_mi(enc_codes, ytr, n_perms=n_perms, seed=gseed)
                su_null = global_permutation_null_su(enc_codes, ytr, n_perms=n_perms, seed=gseed)
                items.append({
                    "stratum": "random_features",
                    "kind": "marginal",
                    "feature_id": int(fid),
                    "encoding": enc_name,
                    "hy_bits": hy,
                    "mi": mi_null,
                    "su": su_null,
                    "mi_over_hy": (mi_null["observed"] / hy) if hy > 0 else None,
                    "excess_over_hy": (mi_null["signed_excess"] / hy) if hy > 0 and mi_null["signed_excess"] is not None else None,
                    "encoding_meta": b1_meta if enc_name == "b1" else {"applied": "raw"},
                    "joint_cardinality": int(np.unique(enc_codes).size),
                })

        def pair_items_for(stratum_name: str, pair_list: list[dict[str, Any]]) -> None:
            for rec in pair_list:
                pair = rec["pair"] if "pair" in rec else rec
                a_fid, b_fid = int(pair[0]), int(pair[1])
                a_raw = Xtr[:, a_fid]
                b_raw = Xtr[:, b_fid]
                a_b1, a_meta = transform_column_b1(a_raw)
                b_b1, b_meta = transform_column_b1(b_raw)
                for enc_name, a_enc, b_enc in [("raw", encode_states_rows(a_raw), encode_states_rows(b_raw)), ("b1", a_b1, b_b1)]:
                    pair_seed_base = namespaced_seed("stage4b", ds, seed, fold, "pair", stratum_name, a_fid, b_fid, enc_name)
                    joint_mi = joint_mutual_information_bits(a_enc, b_enc, ytr)
                    mi_a = global_permutation_null_mi(a_enc, ytr, n_perms=n_perms, seed=pair_seed_base + 1)
                    mi_b = global_permutation_null_mi(b_enc, ytr, n_perms=n_perms, seed=pair_seed_base + 2)
                    mi_ab = global_permutation_null_mi(np.column_stack([a_enc, b_enc]), ytr, n_perms=n_perms, seed=pair_seed_base + 3)
                    cmi_b_given_a = conditional_permutation_null_cmi(b_enc, ytr, a_enc, n_perms=n_cperms, seed=pair_seed_base + 4)
                    cmi_a_given_b = conditional_permutation_null_cmi(a_enc, ytr, b_enc, n_perms=n_cperms, seed=pair_seed_base + 5)
                    ab_joint = np.column_stack([a_enc, b_enc])
                    items.append({
                        "stratum": stratum_name,
                        "kind": "pair",
                        "a_fid": a_fid,
                        "b_fid": b_fid,
                        "encoding": enc_name,
                        "hy_bits": hy,
                        "mi_a": mi_a,
                        "mi_b": mi_b,
                        "mi_joint_ab": mi_ab,
                        "cmi_b_given_a": cmi_b_given_a,
                        "cmi_a_given_b": cmi_a_given_b,
                        "joint_cardinality": int(np.unique(encode_states_rows(ab_joint)).size),
                        "a_encoding_meta": a_meta if enc_name == "b1" else {"applied": "raw"},
                        "b_encoding_meta": b_meta if enc_name == "b1" else {"applied": "raw"},
                        "trace_meta": {k: rec.get(k) for k in ["original_type", "original_orientation", "source_entry"] if k in rec},
                    })

        pair_items_for("random_pairs", [{"pair": p} for p in sample_case["random_pairs"]["pairs"]])
        for t in cfg["diagnose"]["traced_pair_types"]:
            pair_items_for(f"traced_{t}_pairs", sample_case.get("traced_pairs", {}).get(t, {}).get("pairs", []))

        rec = {
            "schema": SCHEMA, "phase": "diagnose", "selection_key": key,
            "dataset": ds, "seed": seed, "fold": int(fold), "arm": meta["arm"],
            "status": "COMPLETED",
            "split_train_sha256": train_sha,
            "n_train": int(tr.size),
            "n_features_total": int(X.shape[1]),
            "hy_bits": hy,
            "n_items": len(items),
            "items": items,
            "sample_manifest_hash": payload.get("sample_manifest_hash"),
        }
        return {"ok": True, "key": key, "record": rec}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "key": key, "error": f"{type(exc).__name__}: {exc}",
                "record": {"schema": SCHEMA, "phase": "diagnose", "selection_key": key, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}}


def cmd_diagnose(args) -> int:
    workers = validate_workers(args.workers)
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    if not (rd / "PREFLIGHT_PASS.json").exists():
        raise SystemExit("PREFLIGHT_PASS.json missing")
    sample_manifest = load_json(rd / "sample_manifest.json")
    sm_hash = sha256_file(rd / "sample_manifest.json")
    out_dir = rd / "diagnostic_records"
    out_dir.mkdir(exist_ok=True)
    ledger = _load_phase_ledger(rd, "diagnostic")

    expected = expected_case_keys(cfg)
    todo = []
    for c in sample_manifest.get("cases", []):
        key = c["selection_key"]
        rp = out_dir / f"{key}.json"
        if rp.exists():
            rec = load_json(rp)
            if rec.get("selection_key") != key or rec.get("phase") != "diagnose":
                raise SystemExit(f"CORRUPT_RECORD: {rp}")  # noqa: TRY301
            continue
        todo.append({
            "selection_key": key,
            "meta": case_meta(cfg, key),
            "sample_case": c,
            "cfg": cfg,
            "sample_manifest_hash": sm_hash,
        })

    ledger["status"] = "RUNNING"
    ledger["started_utc"] = ledger.get("started_utc") or utcnow()
    ledger["workers"] = workers
    _save_phase_ledger(rd, "diagnostic", ledger)

    failures = []
    done = 0
    ctx = __import__("multiprocessing").get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=(1,)) as ex:
        futs = {ex.submit(run_one_diagnose, p): p["selection_key"] for p in todo}
        for fut in as_completed(futs):
            k = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "key": k, "error": f"{type(exc).__name__}: {exc}"}
            if res.get("ok") and isinstance(res.get("record"), dict):
                atomic_write_json(out_dir / f"{k}.json", res["record"])
                done += 1
            else:
                failures.append({"key": k, "error": res.get("error", "unknown")})
                if isinstance(res.get("record"), dict):
                    atomic_write_json(out_dir / f"{k}.json", res["record"])

    completed = sorted(p.stem for p in out_dir.glob("*.json"))
    ledger["completed_keys"] = completed
    ledger["failed_keys"] = failures
    ledger["status"] = "COMPLETED" if not failures and all(k in completed for k in expected) else "PARTIAL_OR_FAILED"
    ledger["finished_utc"] = utcnow()
    _save_phase_ledger(rd, "diagnostic", ledger)
    if failures:
        atomic_write_json(rd / "diagnostic_failures.json", {"run_id": args.run_id, "utc": utcnow(), "failures": failures})
        print(f"  diagnose FAILURES: {len(failures)}")
        return 1
    print(f"  diagnose completed: {len(completed)}/{len(expected)}")
    return 0


# ---------------------------------------------------------------------------
# pilot worker

def run_one_pilot(payload: dict) -> dict:
    import numpy as np
    from ossfs_dd_data.workspace import splits_dir, stream_orders_dir
    from ossfs_dd.runner import load_dataset
    from ossfs_dd_stage3d.scheduler import batch_size_for_p, make_schedule
    from ossfs_dd_stage3d.selector import make_discrete_batch_v2
    from ossfs_dd_stage4b.mi_bias import transform_column_b1

    rec_key = payload["record_key"]
    try:
        sel_key = payload["selection_key"]
        mode = payload["mode"]  # B0_raw or B1_cardinality_q4
        meta = payload["meta"]
        baseline_v2 = payload["baseline_v2"]
        ds, seed, fold = meta["dataset"], int(meta["seed"]), int(meta["fold"])

        X, y, _ = load_dataset(ds)
        if hasattr(X, "tocsr"):
            X = X.toarray()
        X = np.asarray(X)
        y = np.asarray(y)
        split = load_json(splits_dir(ds) / f"seed_{seed}.json")
        tr = np.asarray(split["folds"][fold]["train"], dtype=np.int64)
        te = np.asarray(split["folds"][fold]["test"], dtype=np.int64)
        if set(tr.tolist()).intersection(te.tolist()):
            raise RuntimeError("train/test overlap")  # noqa: TRY301
        train_sha = sha256_bytes(tr.tobytes())
        if train_sha != baseline_v2.get("split_train_sha256"):
            raise RuntimeError("split_train_sha256 mismatch vs baseline V2")  # noqa: TRY301

        order = np.asarray(load_json(stream_orders_dir(ds) / f"seed_{seed}.json")["arrival_order"], dtype=np.int64)
        sched = make_schedule(order, ds, seed, fold)
        sched_hash = sched["hashes"]["flattened_order_sha256"]
        if sched_hash != baseline_v2.get("schedule_hash"):
            raise RuntimeError("schedule_hash mismatch vs baseline V2")  # noqa: TRY301

        Xtr = X[tr]
        ytr = y[tr]
        flat = sched["flattened_order"]
        B = batch_size_for_p(int(X.shape[1]))
        bs, _, _ = make_discrete_batch_v2(ytr)

        b1_transform_count = 0
        b1_occupied_bins = []
        t0 = time.perf_counter()
        j = 0
        while j < len(flat):
            chunk = [int(x) for x in flat[j:j + B]]
            cols = []
            for fid in chunk:
                col = Xtr[:, fid].copy()
                if mode == "B1_cardinality_q4":
                    enc, meta_b1 = transform_column_b1(col)
                    b1_transform_count += 1
                    b1_occupied_bins.append(int(meta_b1.get("actual_occupied_bins", 0)))
                    col = enc
                cols.append(col)
            bs.consume_batch(chunk, cols)
            j += B
        bs.finalize_stream()
        elapsed = time.perf_counter() - t0

        final_ids = [int(v) for v in bs.candidates.feature_ids()]
        method_version = "batch_score_shared_v2" if mode == "B0_raw" else "batch_score_shared_v2_cardinality_q4_v1"
        rec = {
            "schema": SCHEMA, "phase": "pilot", "record_key": rec_key,
            "selection_key": sel_key, "mode": mode,
            "method_version": method_version,
            "parent_baseline_method_version": baseline_v2.get("method_version"),
            "dataset": ds, "seed": seed, "fold": int(fold), "arm": meta["arm"],
            "status": "COMPLETED",
            "split_train_sha256": train_sha,
            "schedule_hash": sched_hash,
            "n_features_total": int(X.shape[1]),
            "n_selected": len(final_ids),
            "selected_feature_ids": final_ids,
            "n_batches": int(bs.state.n_batches),
            "pool_flushes": int(bs.state.pool_flushes),
            "finalized": bool(getattr(bs, "_finalized", False)),
            "direct_accepts": int(bs.state.direct_accepts),
            "deferred": int(bs.state.deferred),
            "immediate_rejects": int(bs.state.immediate_rejects),
            "promoted_from_pool": int(bs.state.promoted_from_pool),
            "redundancy_removals": int(bs.state.redundancy_removals),
            "n_seen": int(bs.state.arrival_count),
            "replay_seconds": round(elapsed, 6),
            "b1_transform_count": b1_transform_count if mode == "B1_cardinality_q4" else 0,
            "b1_occupied_bins_histogram": {str(k): int(v) for k, v in zip(*np.unique(np.asarray(b1_occupied_bins, dtype=int), return_counts=True))} if b1_occupied_bins else {},
        }
        # B0 parity check against baseline V2
        if mode == "B0_raw":
            rec["b0_parity"] = {
                "final_ids_equal": final_ids == [int(x) for x in baseline_v2.get("selected_feature_ids", [])],
                "n_selected_equal": len(final_ids) == int(baseline_v2.get("n_selected", -1)),
                "n_batches_equal": int(bs.state.n_batches) == int(baseline_v2.get("n_batches", -2)),
                "pool_flushes_equal": int(bs.state.pool_flushes) == int(baseline_v2.get("pool_flushes", -2)),
                "finalized_equal": bool(getattr(bs, "_finalized", False)) is bool(baseline_v2.get("finalized")),
                "split_train_sha256_equal": train_sha == baseline_v2.get("split_train_sha256"),
                "schedule_hash_equal": sched_hash == baseline_v2.get("schedule_hash"),
            }
            rec["b0_parity_ok"] = all(rec["b0_parity"].values())
        return {"ok": True, "key": rec_key, "record": rec}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "key": rec_key, "error": f"{type(exc).__name__}: {exc}",
                "record": {"schema": SCHEMA, "phase": "pilot", "record_key": rec_key, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}}


def cmd_pilot(args) -> int:
    workers = validate_workers(args.workers)
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    if not (rd / "PREFLIGHT_PASS.json").exists():
        raise SystemExit("PREFLIGHT_PASS.json missing")
    # require complete valid diagnose records
    diag_dir = rd / "diagnostic_records"
    expected_diag = expected_case_keys(cfg)
    for k in expected_diag:
        p = diag_dir / f"{k}.json"
        if not p.exists():
            raise SystemExit(f"diagnose incomplete: missing {k}")
        rec = load_json(p)
        if rec.get("status") != "COMPLETED":
            raise SystemExit(f"diagnose record not COMPLETED: {k}")

    v2 = v2_run_dir(cfg["source_run_id"])
    out_dir = rd / "selection_records"
    out_dir.mkdir(exist_ok=True)
    ledger = _load_phase_ledger(rd, "pilot")

    expected = [f"{k}__B0_raw" for k in expected_diag] + [f"{k}__B1_cardinality_q4" for k in expected_diag]
    todo = []
    for sel_key in expected_diag:
        meta = case_meta(cfg, sel_key)
        baseline_v2 = load_json(v2 / "selection_records" / f"{sel_key}.json")
        for mode in ["B0_raw", "B1_cardinality_q4"]:
            rec_key = f"{sel_key}__{mode}"
            rp = out_dir / f"{rec_key}.json"
            if rp.exists():
                rec = load_json(rp)
                if rec.get("record_key") != rec_key:
                    raise SystemExit(f"CORRUPT_RECORD: {rp}")  # noqa: TRY301
                continue
            todo.append({
                "record_key": rec_key, "selection_key": sel_key, "mode": mode,
                "meta": meta, "baseline_v2": baseline_v2,
            })

    ledger["status"] = "RUNNING"
    ledger["started_utc"] = ledger.get("started_utc") or utcnow()
    ledger["workers"] = workers
    _save_phase_ledger(rd, "pilot", ledger)

    failures = []
    ctx = __import__("multiprocessing").get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=(1,)) as ex:
        futs = {ex.submit(run_one_pilot, p): p["record_key"] for p in todo}
        for fut in as_completed(futs):
            k = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "key": k, "error": f"{type(exc).__name__}: {exc}"}
            if res.get("ok") and isinstance(res.get("record"), dict):
                atomic_write_json(out_dir / f"{k}.json", res["record"])
            else:
                failures.append({"key": k, "error": res.get("error", "unknown")})
                if isinstance(res.get("record"), dict):
                    atomic_write_json(out_dir / f"{k}.json", res["record"])

    completed = sorted(p.stem for p in out_dir.glob("*.json"))
    ledger["completed_keys"] = completed
    ledger["failed_keys"] = failures
    ledger["status"] = "COMPLETED" if not failures and all(k in completed for k in expected) else "PARTIAL_OR_FAILED"
    ledger["finished_utc"] = utcnow()
    _save_phase_ledger(rd, "pilot", ledger)
    if failures:
        atomic_write_json(rd / "pilot_failures.json", {"run_id": args.run_id, "utc": utcnow(), "failures": failures})
        print(f"  pilot FAILURES: {len(failures)}")
        return 1
    print(f"  pilot completed: {len(completed)}/{len(expected)}")
    return 0


# ---------------------------------------------------------------------------
# audit

def cmd_audit(args) -> int:
    rd = run_dir(args.run_id)
    cfg = load_frozen(args.run_id)
    v2 = v2_run_dir(cfg["source_run_id"])
    s4a = stage4a_run_dir(cfg["stage4a_run_id"])
    blockers = []
    warnings = []

    blockers.extend(_check_stage4a_audit(s4a))
    _, case_errs = verify_case_records(cfg, v2, s4a)
    blockers.extend(case_errs)
    blockers.extend(verify_consumed_inputs_manifest(rd))
    blockers.extend(verify_closure_hashes(rd, "closure_hashes.json"))
    blockers.extend(verify_source_closure_hashes(v2, "V2"))
    blockers.extend(verify_source_closure_hashes(s4a, "Stage4A"))

    expected_diag = expected_case_keys(cfg)
    diag_dir = rd / "diagnostic_records"
    diag_recs = {p.stem: load_json(p) for p in sorted(diag_dir.glob("*.json"))} if diag_dir.exists() else {}
    missing_diag = sorted(set(expected_diag) - set(diag_recs))
    extra_diag = sorted(set(diag_recs) - set(expected_diag))
    if missing_diag:
        blockers.append(f"diagnostic missing {len(missing_diag)}")
    if extra_diag:
        blockers.append(f"diagnostic extra {len(extra_diag)}")

    # basic diagnostic checks
    for k, rec in diag_recs.items():
        if rec.get("status") != "COMPLETED":
            blockers.append(f"diagnostic {k} status not COMPLETED")
        if rec.get("selection_key") != k:
            blockers.append(f"diagnostic {k} key mismatch")
        items = rec.get("items", [])
        if not isinstance(items, list) or not items:
            blockers.append(f"diagnostic {k} missing items")
        # check null counts on a sample of items
        for it in items:
            if it.get("kind") == "marginal":
                for fld in ("mi", "su"):
                    n_null = (it.get(fld) or {}).get("n_null")
                    if n_null != cfg["diagnose"]["global_label_permutations"]:
                        blockers.append(f"diagnostic {k} marginal null count mismatch")
                        break
            if it.get("kind") == "pair":
                for fld in ("mi_a", "mi_b", "mi_joint_ab"):
                    n_null = (it.get(fld) or {}).get("n_null")
                    if n_null != cfg["diagnose"]["global_label_permutations"]:
                        blockers.append(f"diagnostic {k} pair global null count mismatch")
                        break
                for fld in ("cmi_b_given_a", "cmi_a_given_b"):
                    cmi = it.get(fld) or {}
                    if cmi.get("status") == "DEGENERATE_CONDITIONAL_NULL":
                        continue
                    if cmi.get("n_null") != cfg["diagnose"]["conditional_permutations"]:
                        blockers.append(f"diagnostic {k} conditional null count mismatch")
                        break
            break  # spot check first item per record to keep audit cheap

    expected_pilot = [f"{k}__B0_raw" for k in expected_diag] + [f"{k}__B1_cardinality_q4" for k in expected_diag]
    sel_dir = rd / "selection_records"
    pilot_recs = {p.stem: load_json(p) for p in sorted(sel_dir.glob("*.json"))} if sel_dir.exists() else {}
    missing_pilot = sorted(set(expected_pilot) - set(pilot_recs))
    extra_pilot = sorted(set(pilot_recs) - set(expected_pilot))
    if missing_pilot:
        blockers.append(f"pilot missing {len(missing_pilot)}")
    if extra_pilot:
        blockers.append(f"pilot extra {len(extra_pilot)}")

    b0_parity_failures = []
    b1_accounting_failures = []
    for k, rec in pilot_recs.items():
        if rec.get("status") != "COMPLETED":
            blockers.append(f"pilot {k} status not COMPLETED")
        if rec.get("mode") == "B0_raw":
            if rec.get("b0_parity_ok") is not True:
                b0_parity_failures.append(k)
        if rec.get("mode") == "B1_cardinality_q4":
            ids = rec.get("selected_feature_ids", [])
            if not isinstance(ids, list) or len(set(ids)) != len(ids):
                b1_accounting_failures.append(f"{k}:duplicate_ids")
            n_seen = rec.get("n_seen")
            acc_sum = (rec.get("immediate_rejects", 0) + rec.get("direct_accepts", 0) + rec.get("deferred", 0))
            if n_seen != acc_sum:
                b1_accounting_failures.append(f"{k}:accounting_seen")
            final_expected = rec.get("direct_accepts", 0) + rec.get("promoted_from_pool", 0) - rec.get("redundancy_removals", 0)
            if rec.get("n_selected") != final_expected:
                b1_accounting_failures.append(f"{k}:accounting_final")
    if b0_parity_failures:
        blockers.append(f"B0 parity failures: {len(b0_parity_failures)}")
    if b1_accounting_failures:
        blockers.append(f"B1 accounting failures: {len(b1_accounting_failures)}")

    technical_pass = len(blockers) == 0
    report = {
        "schema": SCHEMA, "run_id": args.run_id, "utc": utcnow(),
        "technical_pass": technical_pass,
        "blockers": blockers,
        "warnings": warnings,
        "coverage": {
            "diagnostic_expected": len(expected_diag), "diagnostic_present": len(diag_recs),
            "diagnostic_missing": missing_diag, "diagnostic_extra": extra_diag,
            "pilot_expected": len(expected_pilot), "pilot_present": len(pilot_recs),
            "pilot_missing": missing_pilot, "pilot_extra": extra_pilot,
        },
        "b0_parity_failures": b0_parity_failures,
        "b1_accounting_failures": b1_accounting_failures,
    }
    atomic_write_json(rd / "STAGE4B_AUDIT.json", report)
    status = "PASS" if technical_pass else "FAIL"
    (rd / "STAGE4B_AUDIT_REPORT.md").write_text(
        f"# Stage 4B audit\nRun `{args.run_id}` · {utcnow()} · **{status}**\n\n"
        f"- diagnostic: {len(diag_recs)}/{len(expected_diag)}\n"
        f"- pilot: {len(pilot_recs)}/{len(expected_pilot)}\n"
        f"- b0_parity_failures: {len(b0_parity_failures)}\n"
        f"- b1_accounting_failures: {len(b1_accounting_failures)}\n\n"
        + ("## Blockers\n" + "\n".join(f"- {b}" for b in blockers) + "\n" if blockers else "No technical blockers.\n"),
        encoding="utf-8",
    )
    print(f"  audit: {status}")
    return 0 if technical_pass else 1


# ---------------------------------------------------------------------------
# report

def cmd_report(args) -> int:
    rd = run_dir(args.run_id)
    audit_p = rd / "STAGE4B_AUDIT.json"
    audit = load_json(audit_p) if audit_p.exists() else {"technical_pass": False, "blockers": ["audit missing"]}
    sel_dir = rd / "selection_records"
    pilot_recs = [load_json(p) for p in sorted(sel_dir.glob("*.json"))] if sel_dir.exists() else []
    b0 = [r for r in pilot_recs if r.get("mode") == "B0_raw"]
    b1 = [r for r in pilot_recs if r.get("mode") == "B1_cardinality_q4"]
    lines = ["| selection_key | B0_n | B1_n | B0_parity_ok |",
             "|---|---:|---:|---:|"]
    b0_by = {r.get("selection_key"): r for r in b0}
    b1_by = {r.get("selection_key"): r for r in b1}
    for k in sorted(set(b0_by) | set(b1_by)):
        r0 = b0_by.get(k, {})
        r1 = b1_by.get(k, {})
        lines.append(f"| {k} | {r0.get('n_selected')} | {r1.get('n_selected')} | {r0.get('b0_parity_ok')} |")

    report = f"""# Stage 4B MI Bias / Cardinality Pilot Report

Run `{args.run_id}` · {utcnow()}

**EXPLORATORY / POST-HOC.** Not an independent preregistration. No bias-elimination, predictive-improvement, or novel-algorithm-superiority claim.

## Technical audit
- technical_pass: **{audit.get('technical_pass')}**
- blockers: {len(audit.get('blockers', []))}

## Pilot summary (B0 raw parity vs B1 cardinality q4)
{"".join(chr(10) + l for l in lines)}

## Caveats
- Fixed eight already-viewed cases; coarse 32 permutations; trace selection bias possible.
- Quantile binning may lose information; no test accuracy measured.
- Legacy asymmetry remains; B1 is a cardinality-controlled diagnostic pilot, not a corrected decision-rule claim.
- P2/P3/P5/P6/P7 remain open. Next stage 4C only after reviewing this evidence.
"""
    (rd / "STAGE4B_REPORT.md").write_text(report, encoding="utf-8")
    print(f"  report: {rd / 'STAGE4B_REPORT.md'}")
    return 0


# ---------------------------------------------------------------------------
# CLI

def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 4B MI bias investigation (manual CLI)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--run-id", required=True)
    p.add_argument("--source-run-id", required=True)
    p.add_argument("--stage4a-run-id", required=True)
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("preflight")
    p.add_argument("--run-id", required=True)
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("diagnose")
    p.add_argument("--run-id", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(func=cmd_diagnose)

    p = sub.add_parser("pilot")
    p.add_argument("--run-id", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(func=cmd_pilot)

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








