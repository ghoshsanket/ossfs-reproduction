# Stage 3D V2 — GPU Feasibility (Exploratory, NOT ENABLED)

**Status: `GPU_NOT_ENABLED`.** This is an implementation/planning note only. OpenCode executed no commands, no benchmarks, no installs, and no GPU validation.

## Scope

GPU acceleration is **optional and exploratory**. It is not part of the primary Stage 3D V2 controlled comparison and must not silently replace any CPU/serial scientific path.

## Non-negotiable constraints

- Do not install or update CUDA drivers, system packages, or global Python packages.
- Do not change frozen serial V2 code/config/artifacts or active run directories.
- Do not substitute sklearn `KNeighborsClassifier`, `SVC(kernel="linear", C=1.0, tol=0.001, max_iter=2000000)`, or `DecisionTreeClassifier` with GPU estimators in the primary 230/690 comparison.
- Any GPU candidate must be a separately named, separately versioned, user-run experiment with explicit `gpu_exploratory` records and independent audit.
- No GPU speedup or equivalence claim without user-run measured data and exact validation.

## Feasibility assessment plan (user-run only)

1. **Inventory only (user-run/manual):** check existing environment for CUDA-visible device and already-installed libraries (e.g., `cupy`, `cuml`, `torch`, `rapids`) without installing anything. Record versions and `nvidia-smi`/device visibility as evidence.
2. **Identify candidate kernels:** only embarrassingly parallel numerical kernels (e.g., batched marginal Fisher-Z/correlation computations) are plausible candidates. The stateful streaming selection decision logic, pool lifecycle, and batch-boundary semantics are order-sensitive and must not be parallelized within a selection key.
3. **CPU oracle first:** for any candidate kernel, build a CPU reference on small fixed inputs and require numerical agreement within predeclared tolerance; then require exact selected feature IDs/order on preregistered parity cases.
4. **Measure transfer overhead:** include host↔device transfer and kernel launch overhead in wall-clock. On DGX Spark unified memory, still measure end-to-end.
5. **Fail closed:** if libraries unavailable, numerical mismatch, selected-ID mismatch, or no end-to-end gain, report `GPU_NOT_ENABLED` / `NOT_SUPPORTED`.

## Candidate paths (all exploratory)

| Candidate | Potential benefit | Risk | Required proof before use |
|---|---|---|---|
| Batched Fisher-Z / correlation kernel | Possible for continuous scoring batches | Numerical drift, transfer overhead, changed selection | CPU oracle, exact selected IDs, same schedule/splits/hashes |
| cuML KNN/SVM/CART | Possible classifier speedup | Not sklearn-identical; different solver/params may change results | Must remain separate non-comparable arm; never primary 230/690 |
| GPU array ops in preprocessing | Low/unclear | Data movement overhead, subtle dtype changes | Exact value/hash equality |

## Current decision

- Primary comparison: **CPU sklearn, frozen params, unchanged**.
- Parallel acceleration: **CPU process pool only**, separately versioned, parity-gated.
- GPU: **`GPU_NOT_ENABLED`** until user-run inventory + parity + benchmark evidence exists in a separate audited path.