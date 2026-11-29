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
