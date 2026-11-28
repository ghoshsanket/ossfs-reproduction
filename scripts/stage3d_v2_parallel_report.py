#!/usr/bin/env python
"""Stage 3D V2 PARALLEL comparison — report from raw records only."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PROJECT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path(os.environ.get("RESEARCH_OUTPUT_ROOT", "")) / "ossfs-dd-reproduction" / "stage3d_v2_parallel"


def utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    run_dir = OUT_ROOT / f"comparison_{args.run_id}"
    if not run_dir.exists():
        raise SystemExit(f"run not found: {run_dir}")
    report_dir = PROJECT / "results" / "stage3d_v2_parallel" / f"report_{args.run_id}"
    report_dir.mkdir(parents=True, exist_ok=True)

    audit_dir = PROJECT / "results" / "stage3d_v2_parallel" / f"audit_{args.run_id}"
    audit_verdict = "NOT_AUDITED"
    if (audit_dir / "FINAL_VERDICT.json").exists():
        audit_verdict = json.loads((audit_dir / "FINAL_VERDICT.json").read_text(encoding="utf-8")).get("verdict", "NOT_AUDITED")

    sel_dir = run_dir / "selection_records"
    clf_dir = run_dir / "classification_records"
    v2_sel = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(sel_dir.glob("*.json"))] if sel_dir.exists() else []
    v2_clf = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(clf_dir.glob("*.json"))] if clf_dir.exists() else []

    by_ds = {}
    for r in v2_sel:
        by_ds.setdefault(r.get("dataset"), []).append(r.get("n_selected", 0))
    ds_rows = [(d, len(v), round(float(np.mean(v)), 1) if v else "n/a") for d, v in sorted(by_ds.items())]

    by_clf = {}
    for c in v2_clf:
        ds = c.get("dataset") or c.get("record_id", "").split("_seed")[0]
        arm = c.get("arm", "?")
        cn = c.get("classifier", "?")
        acc = c.get("accuracy")
        if acc is not None:
            by_clf.setdefault((ds, arm, cn), []).append(acc)
    clf_rows = [(k[0], k[1], k[2], len(v), round(float(np.mean(v)), 4))
                for k, v in sorted(by_clf.items())]

    has_clf = bool(v2_clf)
    lines = [
        "# Stage 3D V2 parallel comparison report", "",
        f"Run `{args.run_id}` · generated {utcnow()} · audit verdict **{audit_verdict}**", "",
        "> Descriptive only. Not valid evidence unless independent parallel audit verdict is `PARALLEL_AUDIT_PASS` with exit code 0.", "",
        "## Selection summary", "", "| Dataset | Runs | Mean n_selected |", "|---|---|---|",
    ]
    lines += [f"| {d} | {n} | {m} |" for d, n, m in ds_rows]
    lines += ["", "## Classifier accuracy (dataset × arm × classifier)", "",
              "| Dataset | Arm | Classifier | N | Mean accuracy |", "|---|---|---|---|---|"]
    lines += [f"| {d} | {a} | {c} | {n} | {m} |" for d, a, c, n, m in clf_rows]
    lines += ["", "## Status", "",
              "**PARALLEL_PERFORMANCE_NOT_MEASURED** unless benchmark artifacts exist and were audited.",
              "**V2_SCIENTIFIC_RESULTS_UNCHANGED** until manual runs and audits complete.",
              "**GPU_NOT_ENABLED** unless a separately validated user-run path exists.",
              "**V2_PERFORMANCE_MEASURED** only with complete audited evidence." if has_clf and audit_verdict == "PARALLEL_AUDIT_PASS"
              else "**V2_PERFORMANCE_NOT_MEASURED**.",
              "", f"FINAL_VERDICT: {audit_verdict}", ""]
    (report_dir / "STAGE3D_V2_PARALLEL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (report_dir / "FINAL_VERDICT.json").write_text(json.dumps({
        "verdict": audit_verdict, "utc": utcnow(), "run_id": args.run_id,
        "parallel_performance_not_measured": True,
        "v2_scientific_results_unchanged": True, "gpu_not_enabled": True,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"  report dir: {report_dir}")
    print(f"  audit verdict: {audit_verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
