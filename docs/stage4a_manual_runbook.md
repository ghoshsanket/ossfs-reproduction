# Stage 4A — Root-Cause Investigation Manual Runbook

**IMPLEMENTATION ONLY / NOT EXECUTED BY OPENCODE.**  
`STAGE4A_IMPLEMENTATION_ONLY` · `COMMANDS_EXECUTED=0` · `FITS_EXECUTED=0` · `TRACE_REPLAYS_EXECUTED=0`

Stage 4A is a **new bounded diagnostic stage**. It is **exploratory/post-hoc** (informed by already-viewed V2 parallel results), not an independent preregistration. No improvement claim is made.

## Scope / freeze safety

- **Read-only reuse** of frozen Stage 3D/V2/V2-parallel source, configs, splits, datasets, and outputs. Do not edit them.
- **Outputs only** under `$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage4a/<run-id>/`.
- No old audit closure is retrofitted. No destructive actions.
- Source baseline run (read-only): `stage3d_v2_parallel/comparison_v2par_20261128T084705Z`.

## Fixed workload

- **Phase A (SVM conditioning, 45 fits):** GINA, MADELON, GISETTE × seeds `[11,17,23]` × folds `[0,1,2,3,4]`, arm `D2_V2_pilot`. Reuses exact baseline selected IDs and train/test indices. Fits `Pipeline(StandardScaler(), SVC(kernel='linear',C=1.0,tol=0.001,max_iter=2000000,probability=False))` on train only; predicts held-out test once per predetermined fit. No new selection/tuning.
- **Phase B (V2 trace replay, 8 replays):** ARCENE `D2_V2` and DEXTER `D2_V2_pilot` × seeds `[11,17]` × folds `[0,1]`. Train-only replay with frozen V2 scheduler/factories/selectors. Optional ARCENE extreme-case diagnostics are separate and **not default** (`--include-extreme-diagnostics`).
- Independent Phase A/B ledgers. Technical PASS requires exact 45+8, baseline linkage/hash checks, 8/8 parity, trace accounting, and synthetic oracles. H1 is a scientific outcome reported separately.

## Manual commands (user-run only)

```bash
cd /home/iemiedc2026/Documents/Sanket/Research
export RESEARCH_PROJECT_NAME=ossfs-dd-reproduction
source scripts/research-env.sh
cd "$RESEARCH_PROJECT_ROOT"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1) Focused tests (optional, user-run)
python -m pytest -o addopts='' -q tests/test_stage4a_investigate.py

# 2) Prepare
RUN_ID="stage4a_$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage4a/${RUN_ID}"
python scripts/stage4a_investigate.py prepare \
  --run-id "$RUN_ID" \
  --source-run-id v2par_20261128T084705Z \
  --config configs/stage4a_v1.yaml

# 3) Capture manual test/lint evidence for preflight
python -m pytest -o addopts='' -q > "$RUN_DIR/pytest_preflight.log" 2>&1
printf '%s\n' "$?" > "$RUN_DIR/pytest_preflight.exit"
ruff check . > "$RUN_DIR/ruff_preflight.log" 2>&1
printf '%s\n' "$?" > "$RUN_DIR/ruff_preflight.exit"
# STOP if either exit is nonzero.

# 4) Preflight
python scripts/stage4a_investigate.py preflight --run-id "$RUN_ID"

# 5) Phase A — SVM conditioning (45 fits)
python scripts/stage4a_investigate.py svm --run-id "$RUN_ID" --workers 4

# 6) Phase B — trace replay (8 replays; parity required before interpretation)
python scripts/stage4a_investigate.py trace --run-id "$RUN_ID" --workers 4

# 7) Audit + report
python scripts/stage4a_investigate.py audit --run-id "$RUN_ID"; echo "audit_exit=$?"
python scripts/stage4a_investigate.py report --run-id "$RUN_ID"
```

## Hard stops

- Any missing/corrupt baseline linkage or hash mismatch.
- Any preflight blocker.
- Any Phase B parity mismatch: **do not interpret trace**.
- Any trace accounting failure, duplicate final IDs, or synthetic-oracle failure.
- Any attempt to write outside `stage4a/<run-id>/` or modify frozen artifacts.

## Caveats

- Phase A test metrics are exploratory diagnostics, not tuning criteria. Overlapping folds/seeds are not independent.
- H1 negative scientific outcome is not a technical audit failure if outcomes are valid and explicit.
- Phase B reports observed trajectories/diagnostics only; no causal claim from count correlations alone.
- Legacy pair-score asymmetry/orientation issue is a historical reference in archived MATLAB-compatible code, not a new porting bug.
- Proposed Stage 4B interventions are documented only; **not implemented**.
