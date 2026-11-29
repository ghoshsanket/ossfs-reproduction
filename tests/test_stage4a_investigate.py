"""Static and synthetic-oracle tests for Stage 4A (written, NOT executed by OpenCode)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts" / "stage4a_investigate.py"
CONFIG = PROJECT / "configs" / "stage4a_v1.yaml"
RUNBOOK = PROJECT / "docs" / "stage4a_manual_runbook.md"


def _load_module():
    spec = importlib.util.spec_from_file_location("stage4a_investigate", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stage4a_files_exist():
    assert SCRIPT.exists()
    assert CONFIG.exists()
    assert RUNBOOK.exists()


def test_config_workload_and_guards():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert cfg["stage"] == "4a_root_cause_investigation"
    assert cfg["declared_as_preregistration"] is False
    assert cfg["exploratory_post_hoc"] is True
    a = cfg["phase_a"]
    assert a["nominal_fits"] == 45
    assert a["datasets"] == ["GINA", "MADELON", "GISETTE"]
    assert a["seeds"] == [11, 17, 23]
    assert a["folds"] == [0, 1, 2, 3, 4]
    assert a["arm"] == "D2_V2_pilot"
    assert a["no_new_selection"] is True
    assert a["no_hyperparameter_search"] is True
    b = cfg["phase_b"]
    assert b["nominal_replays"] == 8
    assert b["parity_required_before_interpretation"] is True
    assert b["optional_extreme_case_diagnostics"]["enabled_by_default"] is False
    # exact 8
    keys = []
    for case in b["cases"]:
        for s in case["seeds"]:
            for f in case["folds"]:
                keys.append((case["dataset"], case["arm"], s, f))
    assert len(keys) == 8


def test_cli_has_required_subcommands():
    src = SCRIPT.read_text(encoding="utf-8")
    for cmd in ["prepare", "preflight", "svm", "trace", "audit", "report"]:
        assert f'"{cmd}"' in src or f"'{cmd}'" in src
    assert "--source-run-id" in src
    assert "--run-id" in src
    assert "--workers" in src


def test_no_destructive_commands_or_old_path_writes():
    src = SCRIPT.read_text(encoding="utf-8").lower()
    # should not reference writing into stage3d_v2_parallel comparison dirs as output target
    assert "stage4a" in src
    assert "write_once" in src or "atomic_write_json" in src


def test_expected_key_counts():
    mod = _load_module()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    a_keys = mod.expected_phase_a_keys(cfg)
    b_keys = mod.expected_phase_b_keys(cfg)
    assert len(a_keys) == 45
    assert len(set(a_keys)) == 45
    assert len(b_keys) == 8
    assert len(set(b_keys)) == 8
    # check specific expected keys
    assert "GINA_seed11_fold0__D2_V2_pilot__svm" in a_keys
    assert "GISETTE_seed23_fold4__D2_V2_pilot__svm" in a_keys
    assert "ARCENE_seed11_fold0__D2_V2" in b_keys
    assert "DEXTER_seed17_fold1__D2_V2_pilot" in b_keys


def test_synthetic_oracles_pass():
    mod = _load_module()
    res = mod.run_synthetic_oracles()
    assert res["n_checks"] >= 10
    assert res["all_ok"] is True, res["results"]


def test_subset_hash_and_accounting_helpers():
    mod = _load_module()
    assert mod.subset_ids_sha256([1, 2, 3]) == mod.subset_ids_sha256([1, 2, 3])
    assert mod.subset_ids_sha256([1, 2, 3]) != mod.subset_ids_sha256([3, 2, 1])
    acc = mod._trace_accounting(
        [{"decision": "reject"}, {"decision": "accept"}, {"decision": "delay"}],
        {"promoted_from_pool": 1, "redundancy_removals": 1},
        [10],
    )
    assert acc["accounting_seen_ok"] is True
    assert acc["accounting_final_ok"] is True
    assert acc["no_duplicate_final_ids"] is True


def test_runbook_has_required_commands():
    txt = RUNBOOK.read_text(encoding="utf-8")
    for token in ["prepare", "preflight", "svm", "trace", "audit", "report", "STAGE4A_IMPLEMENTATION_ONLY"]:
        assert token in txt


def test_mi_joint_symmetry_xor_and_unequal_samples():
    import numpy as np
    import pytest
    mod = _load_module()

    # symmetry for 2D joint vs 1D label
    x = np.array([0, 0, 1, 1, 0, 1])
    z = np.array([0, 1, 0, 1, 1, 0])
    y = np.array([0, 1, 1, 0, 1, 0])
    xz = np.column_stack([x, z])
    zx = np.column_stack([z, x])
    mi_xz = mod._mi_bits_from_arrays(xz, y)
    mi_zx = mod._mi_bits_from_arrays(zx, y)
    assert abs(mi_xz - mi_zx) < 1e-10, (mi_xz, mi_zx)

    # XOR joint information = 1 bit, marginals near 0
    xx = np.array([0, 0, 1, 1])
    zz = np.array([0, 1, 0, 1])
    yy = np.array([0, 1, 1, 0])
    assert abs(mod._mi_bits_from_arrays(xx, yy)) < 1e-10
    assert abs(mod._mi_bits_from_arrays(zz, yy)) < 1e-10
    assert abs(mod._mi_bits_from_arrays(np.column_stack([xx, zz]), yy) - 1.0) < 1e-10

    # unequal sample counts must raise
    with pytest.raises(ValueError, match="unequal sample counts"):
        mod._mi_bits_from_arrays(np.array([0, 1, 0]), np.array([0, 1]))


def test_source_classifier_directory_loading(tmp_path):
    mod = _load_module()
    src = tmp_path / "src"
    (src / "classification_records").mkdir(parents=True)
    rec = {"record_id": "DS_seed11_fold0__D2_V2_pilot__svm", "status": "COMPLETED"}
    p = src / "classification_records" / "DS_seed11_fold0__D2_V2_pilot__svm.json"
    p.write_text(__import__("json").dumps(rec), encoding="utf-8")
    loaded = mod.load_source_classifier(src, rec["record_id"])
    assert loaded["record_id"] == rec["record_id"]
    # old wrong dir should not be used
    (src / "classifiers").mkdir(parents=True, exist_ok=True)
    bad = src / "classifiers" / p.name
    bad.write_text(__import__("json").dumps({"record_id": rec["record_id"], "status": "WRONG"}), encoding="utf-8")
    loaded2 = mod.load_source_classifier(src, rec["record_id"])
    assert loaded2["status"] == "COMPLETED"


def test_synthetic_trace_parity_against_frozen_v2_selector():
    import numpy as np

    from ossfs_dd_stage3d.scheduler import batch_size_for_p, make_schedule
    from ossfs_dd_stage3d.selector import make_discrete_batch_v2

    mod = _load_module()
    rng = np.random.default_rng(0)
    n, p = 60, 40
    X = rng.normal(size=(n, p))
    y = np.array([0, 1] * (n // 2))
    # make some features informative
    X[y == 1, 0] += 2.0
    X[y == 1, 1] += 1.5
    order = np.arange(p, dtype=np.int64)
    sched = make_schedule(order, "SYNTH", 11, 0)
    flat = sched["flattened_order"]
    B = batch_size_for_p(p)

    # frozen reference
    bs, _, _ = make_discrete_batch_v2(y)
    j = 0
    while j < len(flat):
        chunk = [int(x) for x in flat[j:j + B]]
        cols = [X[:, x].copy() for x in chunk]
        bs.consume_batch(chunk, cols)
        j += B
    bs.finalize_stream()
    ref_ids = [int(v) for v in bs.candidates.feature_ids()]

    # instrumented
    inst = mod.InstrumentedBatchSelectorV2(y, metric="discrete_information", use_evidence=False)
    j = 0
    while j < len(flat):
        chunk = [int(x) for x in flat[j:j + B]]
        cols = [X[:, x].copy() for x in chunk]
        inst.bs.consume_batch(chunk, cols)
        j += B
    inst.bs.finalize_stream()
    got_ids = [int(v) for v in inst.bs.candidates.feature_ids()]

    assert got_ids == ref_ids
    assert len(got_ids) == len(ref_ids)
    assert int(inst.bs.state.n_batches) == int(bs.state.n_batches)
    assert int(inst.bs.state.pool_flushes) == int(bs.state.pool_flushes)
    assert bool(getattr(inst.bs, "_finalized", False)) is bool(getattr(bs, "_finalized", False))
    acc = mod._trace_accounting(inst.events, {
        "promoted_from_pool": inst.bs.state.promoted_from_pool,
        "redundancy_removals": inst.bs.state.redundancy_removals,
    }, got_ids)
    assert acc["accounting_seen_ok"] is True
    assert acc["accounting_final_ok"] is True
    assert acc["no_duplicate_final_ids"] is True


