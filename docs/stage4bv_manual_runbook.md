# Stage 4B-V — Predictive Validation Manual Runbook

**IMPLEMENTATION ONLY / NOT EXECUTED BY OPENCODE.**  
`STAGE4BV_IMPLEMENTATION_ONLY` · `COMMANDS_EXECUTED=0` · `FITS_EXECUTED=0` · `SELECTIONS_EXECUTED=0`

Stage 4B-V is a bounded exploratory follow-up to Stage 4B. It is **not** an independent preregistration, confirmatory test, or noninferiority claim. No feature selection, no discretization at classifier time, no tuning.

## Scope / freeze safety

- New files only. Do not edit prior stage files/configs/data/splits/outputs/audit closures.
- Outputs only under `$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage4bv/<run-id>/`.
- Source Stage 4B (read-only): `stage4b/stage4b_20261130T060759Z/`
- Source V2 (read-only): `stage3d_v2_parallel/comparison_v2par_20261128T084705Z/`
- Stage 4A provenance verified via Stage 4B/V2 references (read-only): `stage4a/stage4a_20261129T050443Z/`

## Fixed workload

- 8 cases × 2 modes (B0_raw, B1_cardinality_q4) × 3 classifiers (knn, svm, cart) = **48 nominal outcome keys / 24 pairs**.
- Cases: ARCENE `D2_V2`, DEXTER `D2_V2_pilot`, seeds 11/17, folds 0/1.
- KNN/CART: raw original selected numerical columns, no scaling. SVM: `Pipeline(StandardScaler(), SVC(kernel='linear',C=1.0,tol=0.001,max_iter=2000000,probability=False))`, scaler fit on train only. `n_jobs=1` for KNN is an execution-only constraint.

## Manual commands (owner-run only)

```bash
cd /home/iemiedc2026/Documents/Sanket/Research
export RESEARCH_PROJECT_NAME=ossfs-dd-reproduction
source scripts/research-env.sh
cd "$RESEARCH_PROJECT_ROOT"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pytest -o addopts='' -q tests/test_stage4bv_validate.py && ruff check .
# Stop on failure.
VAL_RUN_ID="stage4bv_$(date -u +%Y%m%dT%H%M%SZ)"
VAL_RUN_DIR="$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage4bv/${VAL_RUN_ID}"
python scripts/stage4bv_validate.py prepare --run-id "$VAL_RUN_ID" --stage4b-run-id stage4b_20261130T060759Z --source-run-id v2par_20261128T084705Z --config configs/stage4bv_v1.yaml
# Stop on failure.
python -m pytest -o addopts='' -q > "$VAL_RUN_DIR/pytest_preflight.log" 2>&1
printf '%s\n' "$?" > "$VAL_RUN_DIR/pytest_preflight.exit"
ruff check . > "$VAL_RUN_DIR/ruff_preflight.log" 2>&1
printf '%s\n' "$?" > "$VAL_RUN_DIR/ruff_preflight.exit"
cat "$VAL_RUN_DIR/"*.exit
# Both must be 0.
python scripts/stage4bv_validate.py preflight --run-id "$VAL_RUN_ID" && \
python scripts/stage4bv_validate.py classify --run-id "$VAL_RUN_ID" --workers 4 && \
python scripts/stage4bv_validate.py audit --run-id "$VAL_RUN_ID" && \
python scripts/stage4bv_validate.py report --run-id "$VAL_RUN_ID"
# Only after PASS:
cat "$VAL_RUN_DIR/STAGE4BV_REPORT.md"
cat "$VAL_RUN_DIR/STAGE4BV_AUDIT_REPORT.md"
tar -czf "$HOME/Paper2_${VAL_RUN_ID}_complete.tar.gz" -C "$(dirname "$VAL_RUN_DIR")" "$(basename "$VAL_RUN_DIR")"
gzip -t "$HOME/Paper2_${VAL_RUN_ID}_complete.tar.gz"
```

## Hard stops

- Any source/binding/hash/provenance mismatch, missing Stage 4B PASS/coverage, B0 parity mismatch, or invalid selection IDs.
- Pytest/ruff exit nonzero or missing logs.
- Missing/extra/duplicate/corrupt classification records, confusion-matrix/count mismatch, or stale audit binding.
- Nonzero audit. Report requires technical PASS.

## Caveats

- Exploratory descriptive screen only; same test partitions already used by prior stages. No independent validation/noninferiority/superiority claim.
- No test-set tuning, no hyperparameter search, no post-hoc threshold changes.
- Scaled SVM is a different preprocessing condition from historical raw SVM; no historical raw-SVM parity claim.
- A valid EMPTY_SELECTION is terminal/unavailable, not a completed fit or zero-accuracy imputation.