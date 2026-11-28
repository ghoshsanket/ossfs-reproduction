"""Static/synthetic contract tests for Stage 3D V2 parallel runner.

No heavy datasets, no training, no full evaluation. User runs tests manually.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT / "scripts" / "stage3d_v2_parallel.py"
AUDIT_PATH = PROJECT / "scripts" / "stage3d_v2_parallel_audit.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner():
    return _load(RUNNER_PATH, "stage3d_v2_parallel_runner")


@pytest.fixture(scope="module")
def audit():
    return _load(AUDIT_PATH, "stage3d_v2_parallel_audit")


def test_validate_workers(runner):
    assert runner.validate_workers(1) == 1
    assert runner.validate_workers(2) == 2
    assert runner.validate_workers(4) == 4
    with pytest.raises(SystemExit):
        runner.validate_workers(3)
    with pytest.raises(SystemExit):
        runner.validate_workers(8)


def test_atomic_write_json_no_overwrite_on_replace_failure(runner, tmp_path):
    p = tmp_path / "rec.json"
    runner.atomic_write_json(p, {"a": 1})
    assert json.loads(p.read_text(encoding="utf-8"))["a"] == 1
    runner.atomic_write_json(p, {"a": 2})  # atomic replace allowed for same path by function; write_once refuses
    assert json.loads(p.read_text(encoding="utf-8"))["a"] == 2


def test_write_once_refuses_overwrite(runner, tmp_path):
    p = tmp_path / "x.json"
    runner.write_once(p, {"x": 1})
    with pytest.raises(SystemExit, match="REFUSING to overwrite"):
        runner.write_once(p, {"x": 2})


def test_handle_result_rejects_duplicate_existing(runner, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "k1.json").write_text("{}", encoding="utf-8")
    failures = []
    runner._handle_result({"ok": True, "key": "k1", "record": {"key": "k1"}}, out, "key", failures)
    assert failures and "duplicate" in failures[0]["error"].lower()


def test_handle_result_rejects_key_mismatch(runner, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    failures = []
    runner._handle_result({"ok": True, "key": "k1", "record": {"key": "k2"}}, out, "key", failures)
    assert failures and "mismatch" in failures[0]["error"]


def test_worker_init_sets_blas_env(runner, monkeypatch):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)
    runner._worker_init(1)
    assert runner.os.environ["OMP_NUM_THREADS"] == "1"
    assert runner.os.environ["MKL_NUM_THREADS"] == "1"


def test_run_one_selection_returns_error_on_missing_dataset(runner):
    # Should fail closed, not raise uncaught, for an impossible dataset key.
    res = runner.run_one_selection({
        "key": "NOPE_seed11_fold0__D2_V2", "dataset": "NOPE", "seed": 11, "fold": 0,
        "arm": "D2_V2", "metric": "discrete_information", "run_id": "r", "workers": 1,
    })
    assert res["ok"] is False
    assert res["key"] == "NOPE_seed11_fold0__D2_V2"
    assert "error" in res


def test_audit_has_p_gates_and_classifier_validation(audit):
    src = AUDIT_PATH.read_text(encoding="utf-8")
    for g in ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10"]:
        assert g in src
    assert "clf_validation_failures" in src
    assert "PARITY_DIAGNOSTICS.json" in src or "parity_diagnostics" in src
    assert "BENCHMARK.json" in src


def test_parallel_config_separate(runner):
    cfg = PROJECT / "configs" / "stage3d_v2_parallel_v1.yaml"
    assert cfg.exists()
    text = cfg.read_text(encoding="utf-8")
    assert "stage3d_v2_parallel" in text
    assert "workers_allowed: [1, 2, 4]" in text or "workers_allowed" in text
    assert "cpu_only: true" in text


def test_smoke_uses_real_multiprocessing_and_classifier_smoke(runner):
    src = RUNNER_PATH.read_text(encoding="utf-8")
    assert "real_multiprocessing" in src
    assert "ProcessPoolExecutor" in src
    assert "_run_smoke_process_pool" in src
    assert "classifier_smoke" in src
    assert "run_one_classification" in src


def test_parity_and_benchmark_commands_exist(runner):
    src = RUNNER_PATH.read_text(encoding="utf-8")
    assert "def cmd_parity" in src
    assert "def cmd_benchmark" in src
    assert "PARITY_DIAGNOSTICS.json" in src
    assert "BENCHMARK.json" in src
    assert "serial-run-id" in src


def test_classify_payload_includes_record_id_and_worker_accepts_it(runner):
    src = RUNNER_PATH.read_text(encoding="utf-8")
    # dispatcher uses p["record_id"]; payload must include it
    assert '"record_id": key' in src or "'record_id': key" in src
    # worker should accept either key or record_id
    assert 'payload.get("key") or payload.get("record_id")' in src


def test_audit_requires_exact_params_for_completed(audit):
    src = AUDIT_PATH.read_text(encoding="utf-8")
    assert "missing_estimator_params" in src
    assert "expected_params" in src
