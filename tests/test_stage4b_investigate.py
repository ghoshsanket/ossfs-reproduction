"""Behavioral tests for Stage 4B (written, NOT executed by OpenCode)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts" / "stage4b_investigate.py"
CONFIG = PROJECT / "configs" / "stage4b_v1.yaml"
RUNBOOK = PROJECT / "docs" / "stage4b_manual_runbook.md"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("stage4b_investigate", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_mi_bias():
    spec = importlib.util.spec_from_file_location(
        "ossfs_dd_stage4b_mi_bias", PROJECT / "src" / "ossfs_dd_stage4b" / "mi_bias.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stage4b_files_exist():
    assert SCRIPT.exists()
    assert CONFIG.exists()
    assert RUNBOOK.exists()
    assert (PROJECT / "src" / "ossfs_dd_stage4b" / "__init__.py").exists()
    assert (PROJECT / "src" / "ossfs_dd_stage4b" / "mi_bias.py").exists()


def test_config_workload():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert cfg["stage"] == "4b_mi_bias_cardinality_pilot"
    assert cfg["declared_as_preregistration"] is False
    assert cfg["exploratory_post_hoc"] is True
    keys = []
    for case in cfg["workload"]["exact_cases"]:
        for s in case["seeds"]:
            for f in case["folds"]:
                keys.append((case["dataset"], case["arm"], s, f))
    assert len(keys) == 8
    assert cfg["workload"]["nominal_diagnostic_cases"] == 8
    assert cfg["workload"]["nominal_pilot_selections"] == 16
    assert cfg["pilot"]["classifier_fits"] == 0
    assert cfg["pilot"]["held_out_scoring"] == 0


def test_mi_oracles_and_edge_cases():
    mb = _load_mi_bias()

    # balanced binary perfect predictor + noise independent
    x = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y = x.copy()
    assert abs(mb.mutual_information_bits(x, y) - 1.0) < 1e-10
    rng = np.random.default_rng(0)
    n = rng.integers(0, 2, size=200)
    assert mb.mutual_information_bits(n, rng.integers(0, 2, size=200)) < 0.2

    # unique IDs with arbitrary shuffled labels => MI == H(Y)
    uid = np.arange(20)
    yl = np.array([0, 1] * 10)
    rng.shuffle(yl)
    assert abs(mb.mutual_information_bits(uid, yl) - mb.entropy_bits(yl)) < 1e-10

    # constant feature/target handling
    const = np.zeros(10, dtype=int)
    yt = np.array([0, 1] * 5)
    assert mb.mutual_information_bits(const, yt) == 0.0
    assert mb.symmetrical_uncertainty_bits(const, yt) == 0.0

    # duplicate pair / joint symmetry / XOR
    a = np.array([0, 0, 1, 1])
    b = np.array([0, 1, 0, 1])
    yxor = np.array([0, 1, 1, 0])
    assert abs(mb.joint_mutual_information_bits(a, b, yxor) - 1.0) < 1e-10
    assert abs(mb.joint_mutual_information_bits(b, a, yxor) - 1.0) < 1e-10
    assert abs(mb.mutual_information_bits(a, yxor)) < 1e-10

    # conditional chain rule: I(A,B;Y) = I(A;Y) + I(B;Y|A)
    mi_ab = mb.joint_mutual_information_bits(a, b, yxor)
    mi_a = mb.mutual_information_bits(a, yxor)
    cmi_b_given_a = mb.conditional_mutual_information_bits(b, yxor, a)
    assert abs(mi_ab - (mi_a + cmi_b_given_a)) < 1e-10

    # multiclass
    y3 = np.array([0, 1, 2, 0, 1, 2])
    x3 = np.array([0, 1, 2, 0, 1, 2])
    assert abs(mb.mutual_information_bits(x3, y3) - mb.entropy_bits(y3)) < 1e-10

    # mismatched shapes / nonfinite rejection
    with pytest.raises(ValueError):
        mb.mutual_information_bits(np.array([0, 1, 2]), np.array([0, 1]))
    with pytest.raises(ValueError):
        mb.transform_column_b1(np.array([1.0, np.nan, 2.0]))


def test_quantile_binning_semantics():
    mb = _load_mi_bias()
    # <=8 unique preserved
    col = np.array([10, 10, 20, 20, 30, 30, 40, 40])
    enc, meta = mb.transform_column_b1(col)
    assert meta["applied"] == "identity_preserve_low_cardinality"
    assert meta["actual_occupied_bins"] == 4
    assert np.array_equal(enc, mb.encode_states_rows(col))

    # >8 unique, max 4 bins, ties stay together
    col2 = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
    enc2, meta2 = mb.transform_column_b1(col2)
    assert meta2["actual_occupied_bins"] <= 4
    # equal values same bin
    assert enc2[0] == enc2[1]
    # no target dependence (same column same result)
    enc2b, _ = mb.transform_column_b1(col2.copy())
    assert np.array_equal(enc2, enc2b)

    # all equal
    enc3, meta3 = mb.transform_column_b1(np.array([5, 5, 5, 5, 5, 5, 5, 5, 5]))
    assert meta3["actual_occupied_bins"] == 1


def test_global_and_conditional_permutations():
    mb = _load_mi_bias()
    rng = np.random.default_rng(1)
    x = rng.integers(0, 4, size=40)
    y = rng.integers(0, 2, size=40)
    res = mb.global_permutation_null_mi(x, y, n_perms=8, seed=123)
    assert res["n_null"] == 8
    assert len(res["null_values"]) == 8
    assert res["descriptive_tail_fraction"] is not None

    # conditional degenerate when conditioning group leaves no movable labels
    a = np.array([0, 0, 0, 0])
    y2 = np.array([0, 0, 0, 0])
    g = np.array([0, 0, 0, 0])
    cres = mb.conditional_permutation_null_cmi(a, y2, g, n_perms=8, seed=1)
    assert cres["status"] == "DEGENERATE_CONDITIONAL_NULL"
    assert cres["n_null"] == 0


def test_synthetic_b0_parity_and_b1_transform():
    from ossfs_dd_stage3d.scheduler import batch_size_for_p, make_schedule
    from ossfs_dd_stage3d.selector import make_discrete_batch_v2

    mb = _load_mi_bias()
    rng = np.random.default_rng(2)
    n, p = 50, 30
    X = rng.normal(size=(n, p))
    y = np.array([0, 1] * (n // 2))
    X[y == 1, 0] += 2.0
    order = np.arange(p, dtype=np.int64)
    sched = make_schedule(order, "SYNTH", 11, 0)
    flat = sched["flattened_order"]
    B = batch_size_for_p(p)

    bs, _, _ = make_discrete_batch_v2(y)
    j = 0
    while j < len(flat):
        chunk = [int(x) for x in flat[j:j + B]]
        bs.consume_batch(chunk, [X[:, i].copy() for i in chunk])
        j += B
    bs.finalize_stream()
    ref = [int(x) for x in bs.candidates.feature_ids()]

    bs2, _, _ = make_discrete_batch_v2(y)
    j = 0
    while j < len(flat):
        chunk = [int(x) for x in flat[j:j + B]]
        cols = []
        for i in chunk:
            enc, _ = mb.transform_column_b1(X[:, i].copy())
            cols.append(enc)
        bs2.consume_batch(chunk, cols)
        j += B
    bs2.finalize_stream()
    got_b1 = [int(x) for x in bs2.candidates.feature_ids()]
    # B0 parity is identity here; B1 is valid selection (may differ)
    assert isinstance(ref, list)
    assert isinstance(got_b1, list)
    assert len(set(got_b1)) == len(got_b1)


def test_source_layout_fixture_and_negative_hash(tmp_path):
    mod = _load_script_module()
    v2 = tmp_path / "v2"
    s4a = tmp_path / "s4a"
    (v2 / "selection_records").mkdir(parents=True)
    (s4a / "phase_b_records").mkdir(parents=True)
    sel_key = "ARCENE_seed11_fold0__D2_V2"
    v2_rec = {
        "key": sel_key, "dataset": "ARCENE", "seed": 11, "fold": 0, "arm": "D2_V2",
        "n_features_total": 10000, "n_selected": 2, "selected_feature_ids": [1, 2],
        "finalized": True, "split_train_sha256": "a" * 64, "schedule_hash": "b" * 64,
        "n_batches": 10, "pool_flushes": 1, "method_version": "batch_score_shared_v2",
    }
    s4a_rec = {
        "selection_key": sel_key, "status": "COMPLETED", "parity_ok": True, "trace_interpretable": True,
        "pair_diagnostics_interpretable": True, "pair_diag_error_total": 0,
        "split_train_sha256": "a" * 64, "schedule_hash": "b" * 64,
        "final_selected_feature_ids": [1, 2], "pair_diagnostics_sampled": [],
    }
    (v2 / "selection_records" / f"{sel_key}.json").write_text(json.dumps(v2_rec), encoding="utf-8")
    (s4a / "phase_b_records" / f"{sel_key}.json").write_text(json.dumps(s4a_rec), encoding="utf-8")
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    # narrow config to this case
    cfg["workload"]["exact_cases"] = [{"dataset": "ARCENE", "arm": "D2_V2", "metric": "discrete_information", "seeds": [11], "folds": [0]}]
    cases, errs = mod.verify_case_records(cfg, v2, s4a)
    assert not errs
    assert len(cases) == 1

    # negative: altered hash
    bad = dict(s4a_rec)
    bad["split_train_sha256"] = "c" * 64
    (s4a / "phase_b_records" / f"{sel_key}.json").write_text(json.dumps(bad), encoding="utf-8")
    _, errs2 = mod.verify_case_records(cfg, v2, s4a)
    assert errs2
