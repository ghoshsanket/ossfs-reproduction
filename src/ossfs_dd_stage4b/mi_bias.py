"""Pure estimators, encoders, and null controls for Stage 4B.

No model training, no test data access, no side effects. All computations are
training-only and deterministic given explicit seeds/inputs.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

BITS_TOL = 1e-10


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def namespaced_seed(*parts: Any) -> int:
    payload = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _as_1d(x: Any) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return arr


def encode_states_1d(x: Any) -> np.ndarray:
    arr = reject_nonfinite_numeric(x, "states")
    if arr.ndim != 1:
        raise ValueError("expected 1D scalar states")
    _, inv = np.unique(arr, return_inverse=True)
    return np.asarray(inv, dtype=np.int64).reshape(-1)


def encode_states_rows(x: Any) -> np.ndarray:
    arr = reject_nonfinite_numeric(x, "states")
    if arr.ndim == 1:
        return encode_states_1d(arr)
    if arr.ndim == 2:
        _, inv = np.unique(
            arr, axis=0, return_inverse=True
        )
        return np.asarray(
            inv, dtype=np.int64
        ).reshape(-1)
    raise ValueError(
        f"unsupported ndim for state encoding: {arr.ndim}"
    )


def reject_nonfinite_numeric(x: Any, name: str = "array") -> np.ndarray:
    arr = np.asarray(x)
    if arr.size == 0:
        raise ValueError(f"empty {name}")
    if np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.bool_):
        if not np.all(np.isfinite(arr.astype(np.float64, copy=False))):
            raise ValueError(f"nonfinite numeric values in {name}")
    return arr


def validate_same_n(*arrays: Any) -> int:
    ns = []
    for a in arrays:
        arr = np.asarray(a)
        if arr.ndim == 0:
            ns.append(1)
        else:
            ns.append(int(arr.shape[0]))
    if not ns:
        return 0
    if len(set(ns)) != 1:
        raise ValueError(f"unequal sample counts: {ns}")
    return ns[0]


def _entropy_from_codes(codes: np.ndarray) -> float:
    n = int(codes.size)
    if n == 0:
        return 0.0
    counts = np.bincount(np.asarray(codes, dtype=np.int64))
    probs = counts[counts > 0].astype(np.float64) / n
    h = -float(np.sum(probs * np.log2(probs)))
    if h < -BITS_TOL:
        raise ValueError(f"negative entropy: {h}")
    if h < 0:
        h = 0.0
    return h


def entropy_bits(x: Any) -> float:
    reject_nonfinite_numeric(x, "x")
    validate_same_n(x)
    return _entropy_from_codes(encode_states_rows(x))


def mutual_information_bits(x: Any, y: Any) -> float:
    reject_nonfinite_numeric(x, "x")
    reject_nonfinite_numeric(y, "y")
    n = validate_same_n(x, y)
    x_codes = encode_states_rows(x)
    y_codes = encode_states_rows(y)
    hx = _entropy_from_codes(x_codes)
    hy = _entropy_from_codes(y_codes)
    xy = encode_states_rows(np.column_stack([x_codes, y_codes]))
    hxy = _entropy_from_codes(xy)
    mi = hx + hy - hxy
    upper = min(hx, hy) + BITS_TOL
    if mi < -BITS_TOL or mi > upper or not math.isfinite(mi):
        raise ValueError(f"invalid MI: {mi}, upper={upper}, hx={hx}, hy={hy}, hxy={hxy}, n={n}")
    if mi < 0:
        mi = 0.0
    if mi > min(hx, hy):
        mi = min(hx, hy)
    return float(mi)


def symmetrical_uncertainty_bits(x: Any, y: Any) -> float:
    hx = entropy_bits(x)
    hy = entropy_bits(y)
    den = hx + hy
    if den <= BITS_TOL:
        return 0.0
    su = 2.0 * mutual_information_bits(x, y) / den
    if su < -BITS_TOL or su > 1.0 + BITS_TOL or not math.isfinite(su):
        raise ValueError(f"invalid SU: {su}")
    return float(min(1.0, max(0.0, su)))


def joint_mutual_information_bits(a: Any, b: Any, y: Any) -> float:
    validate_same_n(a, b, y)
    ab = np.column_stack([encode_states_rows(a), encode_states_rows(b)])
    return mutual_information_bits(ab, y)


def conditional_mutual_information_bits(a: Any, y: Any, given: Any) -> float:
    """I(A;Y|Given) in bits using chain rule: I(A,Given;Y) - I(Given;Y)."""
    reject_nonfinite_numeric(a, "a")
    reject_nonfinite_numeric(y, "y")
    reject_nonfinite_numeric(given, "given")
    validate_same_n(a, y, given)
    joint_ag = np.column_stack([encode_states_rows(a), encode_states_rows(given)])
    mi_joint = mutual_information_bits(joint_ag, y)
    mi_given = mutual_information_bits(given, y)
    cmi = mi_joint - mi_given
    # also bounded by H(A|Given), H(Y|Given) but clamp only tiny roundoff
    ha_g = entropy_bits(np.column_stack([encode_states_rows(a), encode_states_rows(given)])) - entropy_bits(given)
    hy_g = entropy_bits(np.column_stack([encode_states_rows(y), encode_states_rows(given)])) - entropy_bits(given)
    upper = max(0.0, min(ha_g, hy_g)) + BITS_TOL
    if cmi < -BITS_TOL or cmi > upper or not math.isfinite(cmi):
        raise ValueError(f"invalid CMI: {cmi}, upper={upper}")
    if cmi < 0:
        cmi = 0.0
    if cmi > upper - BITS_TOL:
        cmi = min(cmi, max(0.0, upper - BITS_TOL))
    return float(cmi)


# ---------------------------------------------------------------------------
# B1 cardinality-controlled encoding

def transform_column_b1(col: Any) -> tuple[np.ndarray, dict[str, Any]]:
    x = _as_1d(col)
    n = int(x.size)
    if n == 0:
        raise ValueError("empty column")
    # reject nonfinite
    if not np.all(np.isfinite(x)):
        raise ValueError("nonfinite values in column")
    unique_vals, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    unique_count = int(unique_vals.size)
    ties_present = bool(np.any(counts > 1))
    singleton_state_fraction = float(np.mean(counts == 1)) if counts.size else 0.0
    singleton_sample_fraction = float(np.sum(counts[counts == 1]) / n) if n else 0.0

    meta: dict[str, Any] = {
        "transform_id": "batch_score_shared_v2_cardinality_q4_v1",
        "n": n,
        "unique_count": unique_count,
        "ties_present": ties_present,
        "singleton_state_fraction": singleton_state_fraction,
        "singleton_sample_fraction": singleton_sample_fraction,
    }

    if unique_count <= 8:
        encoded = np.asarray(inv, dtype=np.int64).reshape(-1)
        meta.update({
            "applied": "identity_preserve_low_cardinality",
            "quantiles": None,
            "edges": [],
            "actual_occupied_bins": int(np.unique(encoded).size),
            "parameters": {"threshold_unique_count": 8},
        })
        return encoded, meta

    quantiles = [0.25, 0.50, 0.75]
    raw_edges = np.quantile(x, quantiles, method="inverted_cdf")
    observed_max = float(np.max(x))
    # remove duplicate edges and any edge >= observed maximum
    edges: list[float] = []
    for e in raw_edges.tolist():
        ef = float(e)
        if ef >= observed_max:
            continue
        if not edges or ef != edges[-1]:
            edges.append(ef)
    edges_arr = np.asarray(edges, dtype=np.float64)
    binned = np.searchsorted(edges_arr, x, side="left").astype(np.int64)
    # deterministic dense re-encoding of occupied bins
    occupied = np.unique(binned)
    remap = {int(old): i for i, old in enumerate(occupied.tolist())}
    encoded = np.vectorize(remap.get)(binned).astype(np.int64)
    actual_occupied = int(np.unique(encoded).size)
    if actual_occupied > 4:
        raise ValueError(f"B1 produced >4 occupied bins: {actual_occupied}")
    meta.update({
        "applied": "quantile_inverted_cdf_searchsorted_left",
        "quantiles": quantiles,
        "edges": [float(e) for e in edges_arr.tolist()],
        "actual_occupied_bins": actual_occupied,
        "parameters": {
            "threshold_unique_count": 8,
            "quantiles": quantiles,
            "method": "inverted_cdf",
            "searchsorted_side": "left",
            "max_bins": 4,
        },
    })
    return encoded, meta


# ---------------------------------------------------------------------------
# Null controls

def _perm_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(np.random.PCG64(np.uint64(seed & 0xFFFFFFFFFFFFFFFF)))


def permutation_bank(y: Any, *, n_perms: int, seed: int) -> dict[str, Any]:
    n = validate_same_n(y)
    if int(n_perms) < 0:
        raise ValueError("invalid permutation count")
    y_codes = encode_states_rows(y)
    rng = _perm_rng(int(seed))
    perms = []
    for _ in range(int(n_perms)):
        perms.append(rng.permutation(y_codes).astype(np.int64, copy=False))
    bank = {
        "seed": int(seed),
        "n_perms": int(n_perms),
        "n_samples": int(n),
        "y_codes_hash": sha256_bytes(np.asarray(y_codes, dtype=np.int64).tobytes()),
        "permutations": perms,
    }
    bank["bank_hash"] = sha256_bytes(
        b"".join(np.asarray(p, dtype=np.int64).tobytes() for p in perms)
    )
    return bank


def null_from_bank_mi(x: Any, y: Any, bank: dict[str, Any]) -> dict[str, Any]:
    n = validate_same_n(x, y)
    y_codes = encode_states_rows(y)
    if sha256_bytes(np.asarray(y_codes, dtype=np.int64).tobytes()) != bank.get("y_codes_hash"):
        raise ValueError("permutation bank y hash mismatch")
    obs = mutual_information_bits(x, y_codes)
    nulls = [mutual_information_bits(x, yp) for yp in bank.get("permutations", [])]
    out = summarize_null(obs, nulls, n=n)
    out["permutation_bank_seed"] = bank.get("seed")
    out["permutation_bank_hash"] = bank.get("bank_hash")
    return out


def null_from_bank_su(x: Any, y: Any, bank: dict[str, Any]) -> dict[str, Any]:
    n = validate_same_n(x, y)
    y_codes = encode_states_rows(y)
    if sha256_bytes(np.asarray(y_codes, dtype=np.int64).tobytes()) != bank.get("y_codes_hash"):
        raise ValueError("permutation bank y hash mismatch")
    obs = symmetrical_uncertainty_bits(x, y_codes)
    nulls = [symmetrical_uncertainty_bits(x, yp) for yp in bank.get("permutations", [])]
    out = summarize_null(obs, nulls, n=n)
    out["permutation_bank_seed"] = bank.get("seed")
    out["permutation_bank_hash"] = bank.get("bank_hash")
    return out


def global_permutation_null_mi(x: Any, y: Any, *, n_perms: int, seed: int) -> dict[str, Any]:
    n = validate_same_n(x, y)
    y_codes = encode_states_rows(y)
    obs = mutual_information_bits(x, y_codes)
    rng = _perm_rng(seed)
    nulls: list[float] = []
    for _ in range(int(n_perms)):
        yp = rng.permutation(y_codes)
        nulls.append(mutual_information_bits(x, yp))
    return summarize_null(obs, nulls, n=n)


def global_permutation_null_su(x: Any, y: Any, *, n_perms: int, seed: int) -> dict[str, Any]:
    n = validate_same_n(x, y)
    y_codes = encode_states_rows(y)
    obs = symmetrical_uncertainty_bits(x, y_codes)
    rng = _perm_rng(seed)
    nulls = []
    for _ in range(int(n_perms)):
        yp = rng.permutation(y_codes)
        nulls.append(symmetrical_uncertainty_bits(x, yp))
    return summarize_null(obs, nulls, n=n)


def summarize_null(observed: float, nulls: list[float], *, n: int) -> dict[str, Any]:
    arr = np.asarray(nulls, dtype=np.float64)
    mean = float(np.mean(arr)) if arr.size else float("nan")
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    q = np.quantile(arr, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist() if arr.size else [None] * 5
    excess = float(observed - mean) if arr.size else float("nan")
    ratio_of_sums = float(np.sum(arr) / (observed * arr.size)) if (arr.size and abs(observed) > BITS_TOL) else None
    tail_fraction = float((1 + int(np.sum(arr >= observed))) / (arr.size + 1)) if arr.size else None
    return {
        "observed": float(observed),
        "n_null": int(arr.size),
        "null_values": [float(v) for v in arr.tolist()],
        "null_mean": mean,
        "null_sd": sd,
        "null_quantiles": {"min": q[0], "q25": q[1], "median": q[2], "q75": q[3], "max": q[4]},
        "signed_excess": excess,
        "ratio_of_sums_null_over_observed": ratio_of_sums,
        "descriptive_tail_fraction": tail_fraction,
        "n_samples": int(n),
    }


def conditional_permutation_null_cmi(a: Any, y: Any, given: Any, *, n_perms: int, seed: int) -> dict[str, Any]:
    """Permute labels within each conditioning-state group of given."""
    n = validate_same_n(a, y, given)
    a_codes = encode_states_rows(a)
    y_codes = encode_states_rows(y)
    g_codes = encode_states_rows(given)
    obs = conditional_mutual_information_bits(a_codes, y_codes, g_codes)

    groups: dict[int, np.ndarray] = {}
    for idx, g in enumerate(g_codes.tolist()):
        groups.setdefault(int(g), []).append(idx)
    group_arrays = [np.asarray(v, dtype=np.int64) for v in groups.values()]
    singleton_groups = sum(1 for g in group_arrays if g.size == 1)
    groups_ge2_distinct_labels = sum(1 for g in group_arrays if g.size > 1 and np.unique(y_codes[g]).size >= 2)
    movable = sum(int(g.size) for g in group_arrays if g.size > 1 and np.unique(y_codes[g]).size >= 2)
    movable_fraction = float(movable / n) if n else 0.0

    # estimate distinct effective permutations as product of within-group factorials is large; track practical degeneracy
    can_permute = any(g.size > 1 and np.unique(y_codes[g]).size >= 2 for g in group_arrays)
    if not can_permute:
        return {
            "status": "DEGENERATE_CONDITIONAL_NULL",
            "observed": float(obs),
            "n_null": 0,
            "null_values": [],
            "null_mean": None,
            "null_sd": None,
            "null_quantiles": None,
            "signed_excess": None,
            "ratio_of_sums_null_over_observed": None,
            "descriptive_tail_fraction": None,
            "n_samples": int(n),
            "singleton_conditioning_groups": int(singleton_groups),
            "groups_with_ge2_distinct_labels": int(groups_ge2_distinct_labels),
            "movable_sample_fraction": movable_fraction,
            "distinct_effective_permutations_estimate": 1,
            "null_variance": 0.0,
        }

    rng = _perm_rng(seed)
    nulls = []
    for _ in range(int(n_perms)):
        yp = y_codes.copy()
        for g in group_arrays:
            if g.size <= 1:
                continue
            if np.unique(yp[g]).size < 2:
                continue
            yp[g] = rng.permutation(yp[g])
        nulls.append(conditional_mutual_information_bits(a_codes, yp, g_codes))
    summary = summarize_null(obs, nulls, n=n)
    summary.update({
        "status": "OK",
        "singleton_conditioning_groups": int(singleton_groups),
        "groups_with_ge2_distinct_labels": int(groups_ge2_distinct_labels),
        "movable_sample_fraction": movable_fraction,
        "distinct_effective_permutations_estimate": None,
        "null_variance": float(np.var(np.asarray(nulls, dtype=np.float64), ddof=1)) if len(nulls) > 1 else 0.0,
    })
    return summary
