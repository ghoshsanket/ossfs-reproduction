# Stage 4B — MI Bias Investigation and Cardinality-Controlled Pilot

**IMPLEMENTATION ONLY / NOT EXECUTED BY OPENCODE.**  
`STAGE4B_IMPLEMENTATION_ONLY` · `COMMANDS_EXECUTED=0` · `DIAGNOSTIC_CASES_EXECUTED=0` · `SELECTIONS_EXECUTED=0` · `FITS_EXECUTED=0`

Stage 4B is a **new exploratory diagnostic and controlled selection pilot**. It is not an independent preregistration. No bias-elimination, predictive-improvement, or novel-algorithm-superiority claim.

## Scope / freeze safety

- Add new files only. **Do not edit** prior stage files, audit closures, splits, datasets, or results.
- Outputs only under `$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage4b/<run-id>/`.
- Source V2 run: `stage3d_v2_parallel/comparison_v2par_20261128T084705Z/` (read-only).
- Stage 4A run: `stage4a/stage4a_20261129T050443Z/` (read-only; audit must be technical PASS 45/45, 8/8, no blockers).
- No test labels used. No classifier fits, no held-out scoring.

## Fixed workload

- **8 diagnostic cases:** ARCENE `D2_V2`, DEXTER `D2_V2_pilot`, seeds 11/17, folds 0/1. Per case: 64 random distinct features, 32 random distinct unordered pairs, up to 32 traced promotion pairs, up to 32 traced redundancy pairs (strata separate). 32 global label permutations (+ conditional controls) as specified.
- **16 pilot selections:** 8 × B0 raw V2 parity replay + 8 × B1 cardinality-controlled (`batch_score_shared_v2_cardinality_q4_v1`) using same frozen V2 selector/factory, per-arrival B1 transform, 0 fits, 0 held-out scoring.
- Independent diagnostic/pilot ledgers. Max 4 workers, default 2.

## Manual commands (user-run only)

```bash
cd /home/iemiedc2026/Documents/Sanket/Research
export RESEARCH_PROJECT_NAME=ossfs-dd-reproduction
source scripts/research-env.sh
cd "$RESEARCH_PROJECT_ROOT"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pytest -o addopts='' -q tests/test_stage4b_investigate.py
ruff check .
# Stop if either fails. Only then prepare.
BIAS_RUN_ID="stage4b_$(date -u +%Y%m%dT%H%M%SZ)"
BIAS_RUN_DIR="$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage4b/${BIAS_RUN_ID}"
python scripts/stage4b_investigate.py prepare --run-id "$BIAS_RUN_ID" --source-run-id v2par_20261128T084705Z --stage4a-run-id stage4a_20261129T050443Z --config configs/stage4b_v1.yaml
# Stop on prepare failure.
python -m pytest -o addopts='' -q > "$BIAS_RUN_DIR/pytest_preflight.log" 2>&1
printf '%s\n' "$?" > "$BIAS_RUN_DIR/pytest_preflight.exit"
ruff check . > "$BIAS_RUN_DIR/ruff_preflight.log" 2>&1
printf '%s\n' "$?" > "$BIAS_RUN_DIR/ruff_preflight.exit"
cat "$BIAS_RUN_DIR/"*.exit
# Both must be 0.
python scripts/stage4b_investigate.py preflight --run-id "$BIAS_RUN_ID" && \
python scripts/stage4b_investigate.py diagnose --run-id "$BIAS_RUN_ID" --workers 4 && \
python scripts/stage4b_investigate.py pilot --run-id "$BIAS_RUN_ID" --workers 4 && \
python scripts/stage4b_investigate.py audit --run-id "$BIAS_RUN_ID" && \
python scripts/stage4b_investigate.py report --run-id "$BIAS_RUN_ID"
# If all pass, archive outside output tree.
tar -czf "$HOME/Paper2_${BIAS_RUN_ID}_complete.tar.gz" -C "$(dirname "$BIAS_RUN_DIR")" "$(basename "$BIAS_RUN_DIR")"
gzip -t "$HOME/Paper2_${BIAS_RUN_ID}_complete.tar.gz"
```

## Hard stops

- Missing/corrupt source records, hash mismatch, Stage 4A audit not technical PASS, or missing 8/8 trace parity/interpretable records.
- Preflight blockers, pytest/ruff exit nonzero.
- Missing/unexpected/duplicate keys, worker error, nonfinite scores, B0 parity failure, B1 accounting failure.
- Any write outside `stage4b/<run-id>/` or modification of prior stage artifacts.

## Caveats

- Fixed eight already-viewed cases; coarse 32 permutations; trace selection bias possible.
- B1 quantile binning is a candidate cardinality mitigation, not an unbiased estimator or general-purpose discretizer. Possible information loss.
- Conditional null degeneracy is reported explicitly; not evidence of conditional independence/dependence.
- No test accuracy, no causal claim, no tuning to paper feature counts. Legacy asymmetry remains. P2/P3/P5/P6/P7 remain open.
- Stage 4C conditional gain only after reviewing this evidence.