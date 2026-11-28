# Stage 3D V2 Parallel — Manual Runbook (UNEXECUTED)

**IMPLEMENTATION ONLY.** OpenCode did not execute any commands, tests, lint, training, evaluation, or benchmarks. The user runs every command manually.

## Safety / freeze compatibility

- **Do not touch** the active serial run `comparison_20261102T042840Z` or any existing `stage3d_v2/comparison_*` run directory.
- **Do not edit** frozen serial files: `scripts/stage3d_v2_comparison.py`, `scripts/stage3d_v2_comparison_audit.py`, `scripts/stage3d_v2_comparison_report.py`, `configs/stage3d_v2_comparison_v1.yaml`, or Stage 3D selection/scoring modules.
- Parallel outputs go only to `$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage3d_v2_parallel/`.
- Parallel source closure is verified independently by `stage3d_v2_parallel_audit.py`; it includes parallel scripts/config and does not retrofit old serial audits.
- Recommended: let the active serial run finish, then run its original `classify/audit/report` unmodified before/after parallel benchmarking in a separate run ID.

## CLI signatures (new, separately versioned)

```text
python scripts/stage3d_v2_parallel.py prepare   --config PATH --run-id RUN_ID
python scripts/stage3d_v2_parallel.py preflight --run-id RUN_ID
python scripts/stage3d_v2_parallel.py smoke     --run-id RUN_ID [--workers {1,2,4}]   # default 2, real spawn multiprocessing
python scripts/stage3d_v2_parallel.py parity    --run-id RUN_ID [--reference-workers 1] [--workers {1,2,4}]
python scripts/stage3d_v2_parallel.py benchmark --run-id RUN_ID [--workers 1 2 4]
python scripts/stage3d_v2_parallel.py evaluate  --run-id RUN_ID --authorize-full-evaluation [--workers {1,2,4}] [--resume]
python scripts/stage3d_v2_parallel.py classify  --run-id RUN_ID --authorize-classification [--workers {1,2,4}] [--resume]
python scripts/stage3d_v2_parallel.py status    --run-id RUN_ID

python scripts/stage3d_v2_parallel_audit.py --run-id RUN_ID
python scripts/stage3d_v2_parallel_report.py --run-id RUN_ID
```

Workers allowed by frozen parallel config: `1,2,4`. Do not silently use 8. BLAS/OMP/MKL/NUMEXPR threads should be 1 per worker.

## Manual command sequence (safe order, all UNEXECUTED)

```bash
# 0) Activate environment (user-run)
cd /home/iemiedc2026/Documents/Sanket/Research
export RESEARCH_PROJECT_NAME=ossfs-dd-reproduction
source scripts/research-env.sh
cd "$RESEARCH_PROJECT_ROOT"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1) Focused tests (user-run)
python -m pytest -o addopts='' -q \
  tests/test_stage3d_v2_parallel_contract.py \
  tests/test_stage3d_v2_execution_fixes.py \
  tests/test_stage3d_v2_audit_final_contract.py

# 2) Full tests + lint (user-run)
python -m pytest -o addopts='' -q
ruff check .

# 3) Prepare new parallel run ID (separate tree; does NOT touch serial run)
RUN_ID="v2par_$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$RESEARCH_OUTPUT_ROOT/ossfs-dd-reproduction/stage3d_v2_parallel/comparison_${RUN_ID}"
python scripts/stage3d_v2_parallel.py prepare \
  --config configs/stage3d_v2_parallel_v1.yaml --run-id "$RUN_ID"

# Capture test/lint evidence for parallel preflight/audit
python -m pytest -o addopts='' -q > "$RUN_DIR/pytest_preflight.log" 2>&1
printf '%s\n' "$?" > "$RUN_DIR/pytest_preflight.exit"
ruff check . > "$RUN_DIR/ruff_preflight.log" 2>&1
printf '%s\n' "$?" > "$RUN_DIR/ruff_preflight.exit"
# STOP if either exit is nonzero.

# 4) Preflight (user-run)
python scripts/stage3d_v2_parallel.py preflight --run-id "$RUN_ID"

# 5) Real multiprocessing parity smoke (user-run)
python scripts/stage3d_v2_parallel.py smoke --run-id "$RUN_ID" --workers 2

# 6) Measured parity/speed diagnostics (user-run, bounded; writes diagnostics/*.json and BENCHMARK.json)
python scripts/stage3d_v2_parallel.py parity --run-id "$RUN_ID" --reference-workers 1 --workers 2
python scripts/stage3d_v2_parallel.py benchmark --run-id "$RUN_ID" --workers 1 2
# Optional: /usr/bin/time -v for RSS/CPU; record p50/p95 manually if desired.
# Do NOT write into active serial run. Do NOT claim speedup without measured data.

# 7) Full parallel evaluation (user-run, after smoke PASS)
python scripts/stage3d_v2_parallel.py evaluate \
  --run-id "$RUN_ID" --authorize-full-evaluation --workers 2

# 8) Classification (user-run)
python scripts/stage3d_v2_parallel.py classify \
  --run-id "$RUN_ID" --authorize-classification --workers 2

# Resume only same RUN_ID on interruption:
# python scripts/stage3d_v2_parallel.py evaluate  --run-id "$RUN_ID" --authorize-full-evaluation --workers 2 --resume
# python scripts/stage3d_v2_parallel.py classify --run-id "$RUN_ID" --authorize-classification --workers 2 --resume

# 9) Independent audit + report (user-run)
python scripts/stage3d_v2_parallel_audit.py --run-id "$RUN_ID"; echo "audit_exit=$?"
python scripts/stage3d_v2_parallel_report.py --run-id "$RUN_ID"
python scripts/stage3d_v2_parallel.py status --run-id "$RUN_ID"
```

## Hard stops

- Any pytest/ruff nonzero before preflight.
- `PREFLIGHT_PASS.json` or `SMOKE_PASS.json` missing/not PASS before evaluate/classify.
- `selection_failures.json` / `classification_failures.json` created.
- `CORRUPT_RECORD` / `STALE_CACHE` / duplicate write refusal.
- Audit exit nonzero or `PARALLEL_AUDIT_PARTIAL`.

## What this does NOT prove

- `PARALLEL_PERFORMANCE_NOT_MEASURED` until user-run benchmarks are recorded and audited.
- `V2_SCIENTIFIC_RESULTS_UNCHANGED` until manual runs and audits complete with exact parity evidence.
- `GPU_NOT_ENABLED` unless a separately validated user-run GPU path exists. No GPU sklearn substitution is allowed in primary comparison.