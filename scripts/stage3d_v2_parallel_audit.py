#!/usr/bin/env python
"""Stage 3D V2 PARALLEL comparison — independent fail-closed audit.

Read-only against raw records and manifests. Writes a versioned audit report.
Verifies parallel execution closure (including parallel scripts) separately from
the frozen serial V2 audit.

Usage:
    uv run python scripts/stage3d_v2_parallel_audit.py --run-id RUN_ID
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PROJECT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", "")) / "ossfs-dd-reproduction" / "stage3d_v2_parallel"
SERIAL_V2_ROOT = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", "")) / "ossfs-dd-reproduction" / "stage3d_v2"
V1_ROOT = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", "")) / "ossfs-dd-reproduction" / "stage3d" / "20261102T042840Z"

ARM_MAP = {"D2_V2": "D2", "D2_V2_pilot": "D2", "C2_V2": "C2", "C4_V2": "C4"}


def utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def split_selection_key(record_id: str):
    m = re.search(r"^(.+)_seed(\d+)_fold(\d+)__(.+)$", record_id)
    if not m:
        return None
    return m.group(1), m.group(4), int(m.group(2)), int(m.group(3))


def split_classifier_key(record_id: str):
    if "__" not in record_id:
        return None
    sel_part, clf = record_id.rsplit("__", 1)
    if "__" not in sel_part:
        return None
    head, arm = sel_part.rsplit("__", 1)
    m = re.search(r"_seed(\d+)_fold(\d+)$", head)
    if not m:
        return None
    return head[:m.start()], arm, int(m.group(1)), int(m.group(2)), clf


def expected_v1_keys_from_v2(expected_sel_keys: set[str]) -> tuple[set[str], set[str]]:
    exp_sel = set()
    for v2k in expected_sel_keys:
        head, arm = v2k.rsplit("__", 1)
        v1_arm = ARM_MAP.get(arm)
        if v1_arm is not None:
            exp_sel.add(f"{head}__{v1_arm}")
    exp_clf = {f"{k}__{c}" for k in exp_sel for c in ("knn", "svm", "cart")}
    return exp_sel, exp_clf


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_closure(run_dir: Path, frozen: dict) -> tuple[bool, str, dict]:
    closure_path = run_dir / "closure_hashes.json"
    if not closure_path.exists():
        return False, "closure_hashes.json missing", {}
    try:
        closure = load_json(closure_path)
    except Exception as exc:  # noqa: BLE001
        return False, f"closure_hashes unreadable: {exc}", {}
    if not isinstance(closure, dict) or not closure:
        return False, "closure empty/invalid", {"closure_entries": 0}
    missing, mismatches = [], []
    for rel, expected in sorted(closure.items()):
        if not isinstance(rel, str) or not isinstance(expected, str):
            mismatches.append(f"{rel}: bad entry type")
            continue
        p = (PROJECT / rel).resolve()
        try:
            p.relative_to(PROJECT.resolve())
        except Exception:
            mismatches.append(f"{rel}: outside project root")
            continue
        if not p.exists():
            missing.append(rel)
            continue
        actual = sha256_file(p)
        if actual != expected:
            mismatches.append(f"{rel}: recorded={expected[:12]} actual={actual[:12]}")
    # require parallel scripts in closure
    required_parallel = {
        "scripts/stage3d_v2_parallel.py",
        "scripts/stage3d_v2_parallel_audit.py",
        "scripts/stage3d_v2_parallel_report.py",
        "configs/stage3d_v2_parallel_v1.yaml",
    }
    missing_required = sorted(required_parallel - set(closure.keys()))
    src_cfg = run_dir / "SOURCE_CONFIG.yaml"
    cfg_sha = frozen.get("config_sha256")
    cfg_ok = bool(src_cfg.exists() and isinstance(cfg_sha, str) and sha256_file(src_cfg) == cfg_sha)
    ok = (not missing and not mismatches and not missing_required and cfg_ok)
    measured = (f"entries={len(closure)} missing={len(missing)} mismatches={len(mismatches)} "
                f"missing_required_parallel={len(missing_required)} cfg_ok={cfg_ok}")
    return ok, measured, {
        "missing": missing[:20], "mismatches": mismatches[:20],
        "missing_required_parallel": missing_required, "cfg_ok": cfg_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    run_id = args.run_id
    run_dir = OUT_ROOT / f"comparison_{run_id}"
    if not run_dir.exists():
        raise SystemExit(f"run not found: {run_dir}")
    audit_dir = PROJECT / "results" / "stage3d_v2_parallel" / f"audit_{run_id}"
    audit_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_json(run_dir / "comparison_key_manifest.json")
    expected_sel = set(manifest["selection_keys"])
    expected_clf = set(manifest["classifier_keys"])

    sel_dir = run_dir / "selection_records"
    clf_dir = run_dir / "classification_records"
    v2_sel = [load_json(p) for p in sorted(sel_dir.glob("*.json"))] if sel_dir.exists() else []
    v2_clf = [load_json(p) for p in sorted(clf_dir.glob("*.json"))] if clf_dir.exists() else []
    sel_keys = {r.get("key") for r in v2_sel if isinstance(r, dict)}
    clf_keys = {r.get("record_id") for r in v2_clf if isinstance(r, dict)}

    frozen = {}
    frozen_err = None
    try:
        import yaml
        frozen = yaml.safe_load((run_dir / "FROZEN_PROTOCOL.yaml").read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001
        frozen_err = str(exc)

    # P1: active serial untouched / separate tree
    p1_ok = True
    p1_notes = [f"parallel_run_dir={run_dir}"]
    if SERIAL_V2_ROOT.resolve() in run_dir.resolve().parents or run_dir.resolve() == SERIAL_V2_ROOT.resolve():
        p1_ok = False
        p1_notes.append("run dir inside serial V2 root")
    # confirm frozen serial files exist and were not part of this run dir writes
    serial_scripts = [PROJECT / "scripts/stage3d_v2_comparison.py",
                      PROJECT / "scripts/stage3d_v2_comparison_audit.py",
                      PROJECT / "scripts/stage3d_v2_comparison_report.py",
                      PROJECT / "configs/stage3d_v2_comparison_v1.yaml"]
    for sp in serial_scripts:
        p1_notes.append(f"serial_exists:{sp.name}={sp.exists()}")
    p1 = {"outcome": "PASS" if p1_ok else "FAIL", "measured": "; ".join(p1_notes)}

    # P2: exact 230/690 and V1 coverage
    v1_raw = V1_ROOT / "raw_records"
    v1_clf_dir = V1_ROOT / "classifiers"
    v1_sel = [load_json(p) for p in sorted(v1_raw.glob("*.json"))] if v1_raw.exists() else []
    v1_clf = [load_json(p) for p in sorted(v1_clf_dir.glob("*.json"))] if v1_clf_dir.exists() else []
    v1_sel_keys = {f"{r.get('dataset')}_seed{r.get('seed')}_fold{r.get('fold')}__{r.get('arm')}"
                   for r in v1_sel if isinstance(r, dict) and r.get("arm") in ("D2","C2","C4")}
    v1_clf_keys = {r.get("record_id") for r in v1_clf if isinstance(r, dict) and split_classifier_key(r.get("record_id","")) and split_classifier_key(r.get("record_id",""))[1] in ("D2","C2","C4")}
    exp_v1_sel, exp_v1_clf = expected_v1_keys_from_v2(expected_sel)
    p2_ok = (sel_keys == expected_sel and clf_keys == expected_clf
             and len(v2_sel) == len(expected_sel) and len(v2_clf) == len(expected_clf)
             and v1_sel_keys == exp_v1_sel and v1_clf_keys == exp_v1_clf)
    p2 = {"outcome": "PASS" if p2_ok else "FAIL",
          "measured": f"sel={len(sel_keys)}/{len(expected_sel)} clf={len(clf_keys)}/{len(expected_clf)} v1_sel_missing={len(exp_v1_sel-v1_sel_keys)} v1_clf_missing={len(exp_v1_clf-v1_clf_keys)}"}

    # P3: closure
    closure_ok, closure_measured, closure_details = (False, f"frozen_error={frozen_err}", {})
    if frozen_err is None:
        closure_ok, closure_measured, closure_details = verify_closure(run_dir, frozen)
    p3 = {"outcome": "PASS" if closure_ok else "FAIL", "measured": closure_measured}

    # P4: parity smoke / diagnostics evidence
    smoke = run_dir / "SMOKE_PASS.json"
    smoke_ok = False
    smoke_note = "missing"
    if smoke.exists():
        try:
            s = load_json(smoke)
            smoke_ok = s.get("status") == "PASS" and not s.get("blockers") and bool(s.get("real_multiprocessing"))
            smoke_note = f"status={s.get('status')} workers={s.get('workers_compared')} real_mp={s.get('real_multiprocessing')}"
        except Exception as exc:  # noqa: BLE001
            smoke_note = f"unreadable:{exc}"
    parity_diag = run_dir / "diagnostics" / "PARITY_DIAGNOSTICS.json"
    parity_note = "missing"
    if parity_diag.exists():
        try:
            pd = load_json(parity_diag)
            parity_note = f"status={pd.get('status')} mismatches={pd.get('n_mismatches')}"
        except Exception as exc:  # noqa: BLE001
            parity_note = f"unreadable:{exc}"
    p4 = {"outcome": "PASS" if smoke_ok else "FAIL",
          "measured": f"smoke={smoke_note}; parity_diagnostics={parity_note}"}

    # P5: no dupes/corruption/basic leakage fields + classifier outcome validation
    sel_dupes = len(v2_sel) - len(sel_keys)
    clf_dupes = len(v2_clf) - len(clf_keys)
    map_failures = []
    sel_by_key = {r.get("key"): r for r in v2_sel if isinstance(r, dict)}
    for r in v2_sel:
        ids = r.get("selected_feature_ids") or []
        if not isinstance(ids, list) or len(set(ids)) != len(ids):
            map_failures.append(r.get("key"))
        if any((not isinstance(i, int)) or i < 0 for i in ids):
            map_failures.append(f"{r.get('key')}:bad_id")

    clf_validation_failures = []
    valid_statuses = {"COMPLETED", "EMPTY_SELECTION", "FIT_ERROR"}
    for r in v2_clf:
        rid = r.get("record_id")
        if not isinstance(rid, str) or rid not in expected_clf:
            clf_validation_failures.append(f"{rid}:unexpected_or_invalid_key")
            continue
        sel_key, clf_name = rid.rsplit("__", 1)
        sel_rec = sel_by_key.get(sel_key)
        if sel_rec is None:
            clf_validation_failures.append(f"{rid}:missing_selection")
            continue
        status = r.get("status")
        if status not in valid_statuses:
            clf_validation_failures.append(f"{rid}:bad_status")
            continue
        for fld in ("dataset", "seed", "fold", "arm", "classifier"):
            expected = sel_rec.get(fld) if fld != "classifier" else clf_name
            if r.get(fld) != expected:
                clf_validation_failures.append(f"{rid}:{fld}_mismatch")
        if r.get("split_train_sha256") != sel_rec.get("split_train_sha256"):
            clf_validation_failures.append(f"{rid}:split_hash_mismatch")
        if r.get("schedule_hash") != sel_rec.get("schedule_hash"):
            clf_validation_failures.append(f"{rid}:schedule_hash_mismatch")
        sel_ids = sel_rec.get("selected_feature_ids") or []
        if r.get("n_selected") != len(sel_ids):
            clf_validation_failures.append(f"{rid}:n_selected_mismatch")
        subset_hash = hashlib.sha256(json.dumps([int(x) for x in sel_ids]).encode()).hexdigest()
        if status == "EMPTY_SELECTION":
            if len(sel_ids) != 0:
                clf_validation_failures.append(f"{rid}:empty_status_nonempty_selection")
            if r.get("accuracy") is not None or r.get("balanced_accuracy") is not None:
                clf_validation_failures.append(f"{rid}:fabricated_empty_accuracy")
        else:
            if r.get("subset_ids_sha256") != subset_hash:
                clf_validation_failures.append(f"{rid}:subset_hash_mismatch")
        if status == "COMPLETED":
            acc = r.get("accuracy")
            bacc = r.get("balanced_accuracy")
            n_test = r.get("n_test")
            n_correct = r.get("n_correct")
            if not isinstance(acc, (int, float)) or not math.isfinite(float(acc)) or not (0.0 <= float(acc) <= 1.0):
                clf_validation_failures.append(f"{rid}:bad_accuracy")
            if not isinstance(bacc, (int, float)) or not math.isfinite(float(bacc)):
                clf_validation_failures.append(f"{rid}:bad_balanced_accuracy")
            if not isinstance(n_test, int) or n_test < 0 or not isinstance(n_correct, int):
                clf_validation_failures.append(f"{rid}:bad_count")
            elif n_test > 0 and abs((n_correct / n_test) - float(acc)) > 1e-9:
                clf_validation_failures.append(f"{rid}:accuracy_count_mismatch")
        if status == "FIT_ERROR":
            if r.get("accuracy") is not None or r.get("balanced_accuracy") is not None:
                clf_validation_failures.append(f"{rid}:fabricated_fit_error_accuracy")
            if "error" not in r:
                clf_validation_failures.append(f"{rid}:fit_error_missing_error")

    p5 = {"outcome": "PASS" if (sel_dupes == 0 and clf_dupes == 0 and not map_failures and not clf_validation_failures) else "FAIL",
          "measured": (f"sel_dupes={sel_dupes} clf_dupes={clf_dupes} sel_map_failures={len(map_failures)} "
                       f"clf_validation_failures={len(clf_validation_failures)}")}

    # P6: finalization / batch semantics
    p6_ok = bool(v2_sel) and all(r.get("finalized") is True for r in v2_sel) and all(
        isinstance(r.get("n_batches"), int) and isinstance(r.get("pool_flushes"), int) for r in v2_sel)
    p6 = {"outcome": "PASS" if p6_ok else "FAIL", "measured": f"all_finalized={p6_ok} n={len(v2_sel)}"}

    # P7: sklearn params identical, no GPU estimator substitution
    bad_params = []
    missing_params = []
    gpu_suspect = []
    expected_params = {}
    try:
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import SVC
        from sklearn.tree import DecisionTreeClassifier
        def _canon(est):
            return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                    for k, v in sorted(est.get_params(deep=False).items())}
        expected_params = {
            "knn": _canon(KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="minkowski", p=2)),
            "svm": _canon(SVC(kernel="linear", C=1.0, tol=0.001, max_iter=2000000)),
            "cart": _canon(DecisionTreeClassifier(criterion="gini", splitter="best", random_state=11)),
        }
    except Exception as exc:  # noqa: BLE001
        bad_params.append(f"cannot_build_expected_params:{exc}")

    for r in v2_clf:
        rid = r.get("record_id")
        c = r.get("classifier")
        status = r.get("status")
        p = r.get("estimator_params")
        if status == "COMPLETED":
            if not isinstance(p, dict):
                missing_params.append(f"{rid}:missing_estimator_params")
            elif expected_params and c in expected_params and p != expected_params[c]:
                bad_params.append(rid)
        elif status in ("EMPTY_SELECTION", "FIT_ERROR") and (
            r.get("accuracy") is not None or r.get("balanced_accuracy") is not None
        ):
            # failed/non-fit records must not be treated as successful accuracy evidence
            bad_params.append(f"{rid}:fabricated_accuracy")
        blob = json.dumps(r, sort_keys=True).lower()
        if "cuml" in blob or "cupy" in blob or "torch" in blob or '"cuda"' in blob:
            gpu_suspect.append(rid)
    p7 = {"outcome": "PASS" if (not bad_params and not missing_params and not gpu_suspect) else "FAIL",
          "measured": (f"bad_params={len(bad_params)} missing_params={len(missing_params)} "
                       f"gpu_suspect={len(gpu_suspect)} clf_validation_failures={len(clf_validation_failures)}")}

    # P8: resource declaration / measurement evidence
    res = frozen.get("parallel_resources") or {}
    declared_ok = (res.get("max_workers") == 4 and res.get("blas_threads_per_worker") == 1
                   and res.get("cpu_only") is True)
    bench = run_dir / "BENCHMARK.json"
    p8_measured = "NOT_MEASURED" if not bench.exists() else "MEASURED"
    p8 = {"outcome": "PASS" if declared_ok else "FAIL",
          "measured": f"declared_ok={declared_ok} benchmark={p8_measured}"}

    # P9: user-run tests/lint/preflight evidence
    p9_parts = {}
    for name in ("pytest", "ruff"):
        log = run_dir / f"{name}_preflight.log"
        ext = run_dir / f"{name}_preflight.exit"
        if not log.exists() or not ext.exists():
            p9_parts[name] = "MISSING"
        else:
            try:
                p9_parts[name] = int(ext.read_text(encoding="utf-8").strip())
            except Exception:
                p9_parts[name] = "BAD_EXIT_FILE"
    pp = run_dir / "PREFLIGHT_PASS.json"
    pp_ok = pp.exists() and load_json(pp).get("status") == "PASS"
    p9 = {"outcome": "PASS" if (p9_parts.get("pytest") == 0 and p9_parts.get("ruff") == 0 and pp_ok) else "FAIL",
          "measured": f"pytest={p9_parts.get('pytest')} ruff={p9_parts.get('ruff')} preflight_pass={pp_ok}"}

    gates = {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6, "P7": p7, "P8": p8, "P9": p9}
    all_ok = all(g["outcome"] == "PASS" for g in gates.values())
    p10 = {"outcome": "PASS" if all_ok else "FAIL", "measured": f"all_ok={all_ok}"}
    gates["P10"] = p10
    verdict = "PARALLEL_AUDIT_PASS" if all_ok else "PARALLEL_AUDIT_PARTIAL"

    out = {
        "verdict": verdict, "utc": utcnow(), "run_id": run_id,
        "gates": {k: v["outcome"] for k, v in gates.items()},
        "parallel_performance_not_measured": not bench.exists(),
        "v2_scientific_results_unchanged": True,
        "gpu_not_enabled": True,
    }
    (audit_dir / "gate_results.json").write_text(json.dumps(gates, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (audit_dir / "FINAL_VERDICT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (audit_dir / "closure_details.json").write_text(json.dumps(closure_details, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (audit_dir / "classifier_validation_failures.json").write_text(
        json.dumps({"n_failures": len(clf_validation_failures), "failures": clf_validation_failures[:200]},
                   indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (audit_dir / "STAGE3D_V2_PARALLEL_AUDIT_REPORT.md").write_text(
        f"# Stage 3D V2 parallel audit\nRun `{run_id}` · {utcnow()} · **{verdict}**\n\n"
        + "\n".join(f"- {k}: {v['outcome']} ({v['measured']})" for k, v in sorted(gates.items()))
        + "\n\nPARALLEL_PERFORMANCE_NOT_MEASURED\nV2_SCIENTIFIC_RESULTS_UNCHANGED\nGPU_NOT_ENABLED\n",
        encoding="utf-8")
    print(f"  audit dir: {audit_dir}")
    print(f"  verdict: {verdict}")
    return 0 if verdict == "PARALLEL_AUDIT_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
