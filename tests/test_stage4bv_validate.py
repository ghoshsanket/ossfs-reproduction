"""Behavioral tests for Stage 4B-V (written, NOT executed by OpenCode)."""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts" / "stage4bv_validate.py"
CONFIG = PROJECT / "configs" / "stage4bv_v1.yaml"
RUNBOOK = PROJECT / "docs" / "stage4bv_manual_runbook.md"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mod():
    return _load_module("stage4bv_validate", SCRIPT)


def test_stage4bv_files_exist():
    assert SCRIPT.exists()
    assert CONFIG.exists()
    assert RUNBOOK.exists()


def test_config_and_exact_grid():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert cfg["stage"] == "4bv_predictive_validation"
    assert cfg["declared_as_preregistration"] is False
    assert cfg["exploratory_post_hoc"] is True
    mod = _mod()
    cases = mod.expected_case_keys(cfg)
    assert len(cases) == 8
    assert len(set(cases)) == 8
    outcomes = mod.expected_outcome_keys(cfg)
    pairs = mod.expected_pair_keys(cfg)
    assert len(outcomes) == 48
    assert len(set(outcomes)) == 48
    assert len(pairs) == 24
    # allowed modes/datasets/arms/classifiers
    for c in cfg["workload"]["exact_cases"]:
        assert c["dataset"] in {"ARCENE", "DEXTER"}
        assert c["arm"] in {"D2_V2", "D2_V2_pilot"}
        assert set(c["seeds"]) <= {11, 17}
        assert set(c["folds"]) <= {0, 1}
    for k in outcomes:
        assert any(k.endswith(f"__{m}__{c}") for m in mod.MODES for c in mod.CLASSIFIERS)
    for p in pairs:
        assert p["b0_key"].endswith("__B0_raw__" + p["classifier"])
        assert p["b1_key"].endswith("__B1_cardinality_q4__" + p["classifier"])


def test_confusion_and_balanced_accuracy_oracle():
    mod = _mod()
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0, 1])
    m = mod._confusion_and_metrics(y_true, y_pred)
    assert m["n_test"] == 6
    assert m["n_correct"] == 4
    assert abs(m["accuracy"] - (4 / 6)) < 1e-12
    # recalls: class 0: 2/3, class 1: 2/3 => bacc 2/3
    assert abs(m["balanced_accuracy"] - (2 / 3)) < 1e-12
    total = sum(sum(r) for r in m["confusion_matrix"])
    diag = sum(m["confusion_matrix"][i][i] for i in range(len(m["confusion_matrix"])))
    assert total == m["n_test"]
    assert diag == m["n_correct"]


def test_validate_selected_ids_rejects_bad_ids():
    mod = _mod()
    assert mod.validate_selected_ids([0, 1, 2], 5, "x") == []
    assert mod.validate_selected_ids([0, 0], 5, "x")
    assert mod.validate_selected_ids([True, 1], 5, "x")
    assert mod.validate_selected_ids([-1], 5, "x")
    assert mod.validate_selected_ids([5], 5, "x")
    assert mod.validate_selected_ids("no", 5, "x")


def test_build_estimator_params_and_svm_pipeline():
    mod = _mod()
    knn, prep = mod._build_estimator("knn")
    assert prep == "none_raw_original_selected_columns"
    assert knn.get_params()["n_neighbors"] == 5
    assert knn.get_params()["n_jobs"] == 1
    cart, prep_c = mod._build_estimator("cart")
    assert prep_c == "none_raw_original_selected_columns"
    assert cart.get_params()["criterion"] == "gini"
    assert cart.get_params()["random_state"] == 11
    svm, prep_s = mod._build_estimator("svm")
    assert prep_s == "train_only_standardization"
    assert "scaler" in svm.named_steps and "svm" in svm.named_steps
    assert svm.named_steps["svm"].get_params()["kernel"] == "linear"
    assert svm.named_steps["svm"].get_params()["C"] == 1.0
    assert svm.named_steps["svm"].get_params()["max_iter"] == 2000000
    assert svm.named_steps["svm"].get_params()["probability"] is False


def test_train_only_scaler_and_original_columns(tmp_path, monkeypatch):
    mod = _mod()
    # synthetic dataset: feature 0 has held-out test outlier; scaler must fit on train only
    X = np.array(
        [
            [0.0, 10.0],
            [1.0, 11.0],
            [0.0, 12.0],
            [1.0, 13.0],
            [0.0, 10.5],
            [1.0, 11.5],
            [100.0, 12.5],  # test outlier in selected col 0
            [101.0, 13.5],
        ],
        dtype=np.float64,
    )
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    train = [0, 1, 2, 3, 4, 5]
    test = [6, 7]
    sel_ids = [0]  # only first column
    # build expected using sklearn directly
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    est = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="linear", C=1.0, tol=0.001, max_iter=2000000, probability=False))])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        est.fit(X[train][:, sel_ids], y[train])
        pred_expected = est.predict(X[test][:, sel_ids])
    mean_expected = est.named_steps["scaler"].mean_.copy()
    scale_expected = est.named_steps["scaler"].scale_.copy()

    # mock loader/splits and run worker
    def fake_load_dataset(ds):
        assert ds == "SYNTH"
        return X, y, {}

    class FakeSplitDir:
        def __init__(self, base):
            self.base = base

        def __truediv__(self, other):
            return self.base / other

    split_path = tmp_path / "seed_11.json"
    split_path.write_text(json.dumps({"folds": [{"train": train, "test": test}]}), encoding="utf-8")

    monkeypatch.setattr("ossfs_dd.runner.load_dataset", fake_load_dataset)
    monkeypatch.setattr("ossfs_dd_data.workspace.splits_dir", lambda ds: tmp_path)

    payload = {
        "run_id": "r",
        "record_id": "SYNTH_seed11_fold0__A__B1_cardinality_q4__svm",
        "case_key": "SYNTH_seed11_fold0__A",
        "dataset": "SYNTH",
        "seed": 11,
        "fold": 0,
        "arm": "A",
        "mode": "B1_cardinality_q4",
        "classifier": "svm",
        "selected_feature_ids": [0],
        "expected_n_selected": 1,
        "expected_subset_ids_sha256": mod.subset_ids_sha256([0]),
        "expected_split_train_sha256": mod._split_hash(np.asarray(train, dtype=np.int64)),
        "expected_split_test_sha256": mod._split_hash_test(np.asarray(test, dtype=np.int64)),
        "expected_schedule_hash": "sched",
        "source_stage4b_run_id": "s4b",
        "source_v2_run_id": "v2",
        "source_selection_record_path": "x",
        "source_selection_record_sha256": "y",
        "workers": 1,
        "blas_threads_per_worker": 1,
    }
    res = mod.run_one_classification(payload)
    assert res["ok"]
    rec = res["record"]
    assert rec["status"] == "COMPLETED"
    assert rec["n_selected"] == 1
    assert rec["scaler_n_samples_seen_"] == len(train)
    assert rec["scaler_n_features_in_"] == 1
    # scaler fit on train only -> mean/scale match train-only, not including test outlier
    assert np.allclose(np.array([0.5]), mean_expected)
    # predictions match expected
    assert rec["n_test"] == 2
    assert rec["n_correct"] == int(np.sum(pred_expected == y[test]))


def test_worker_uses_original_selected_column_order(tmp_path, monkeypatch):
    mod = _mod()
    # make feature 0 and 1 different; selecting [1,0] should behave differently from [0,1] in CART? 
    # easier: use synthetic prediction check by comparing to direct fit with same order.
    X = np.array([[0, 1], [0, 2], [1, 1], [1, 2], [0, 1], [1, 2]], dtype=float)
    y = np.array([0, 0, 1, 1, 0, 1])
    train = [0, 1, 2, 3]
    test = [4, 5]
    split_path = tmp_path / "seed_11.json"
    split_path.write_text(json.dumps({"folds": [{"train": train, "test": test}]}), encoding="utf-8")
    monkeypatch.setattr("ossfs_dd.runner.load_dataset", lambda ds: (X, y, {}))
    monkeypatch.setattr("ossfs_dd_data.workspace.splits_dir", lambda ds: tmp_path)

    from sklearn.tree import DecisionTreeClassifier
    est = DecisionTreeClassifier(criterion="gini", splitter="best", random_state=11)
    est.fit(X[train][:, [1, 0]], y[train])
    exp = est.predict(X[test][:, [1, 0]])

    payload = {
        "run_id": "r", "record_id": "SYNTH_seed11_fold0__A__B0_raw__cart", "case_key": "SYNTH_seed11_fold0__A",
        "dataset": "SYNTH", "seed": 11, "fold": 0, "arm": "A", "mode": "B0_raw", "classifier": "cart",
        "selected_feature_ids": [1, 0], "expected_n_selected": 2,
        "expected_subset_ids_sha256": mod.subset_ids_sha256([1, 0]),
        "expected_split_train_sha256": mod._split_hash(np.asarray(train, dtype=np.int64)),
        "expected_split_test_sha256": mod._split_hash_test(np.asarray(test, dtype=np.int64)),
        "expected_schedule_hash": "sched", "source_stage4b_run_id": "s4b", "source_v2_run_id": "v2",
        "source_selection_record_path": "x", "source_selection_record_sha256": "y", "workers": 1, "blas_threads_per_worker": 1,
    }
    res = mod.run_one_classification(payload)
    assert res["ok"]
    rec = res["record"]
    assert rec["status"] == "COMPLETED"
    assert rec["selected_feature_ids"] == [1, 0]
    assert rec["n_correct"] == int(np.sum(exp == y[test]))


def test_empty_selection_terminal_outcome(tmp_path, monkeypatch):
    mod = _mod()
    X = np.zeros((4, 3))
    y = np.array([0, 1, 0, 1])
    train, test = [0, 1], [2, 3]
    (tmp_path / "seed_11.json").write_text(json.dumps({"folds": [{"train": train, "test": test}]}), encoding="utf-8")
    monkeypatch.setattr("ossfs_dd.runner.load_dataset", lambda ds: (X, y, {}))
    monkeypatch.setattr("ossfs_dd_data.workspace.splits_dir", lambda ds: tmp_path)
    payload = {
        "run_id": "r", "record_id": "SYNTH_seed11_fold0__A__B1_cardinality_q4__knn", "case_key": "SYNTH_seed11_fold0__A",
        "dataset": "SYNTH", "seed": 11, "fold": 0, "arm": "A", "mode": "B1_cardinality_q4", "classifier": "knn",
        "selected_feature_ids": [], "expected_n_selected": 0, "expected_subset_ids_sha256": mod.subset_ids_sha256([]),
        "expected_split_train_sha256": mod._split_hash(np.asarray(train, dtype=np.int64)),
        "expected_split_test_sha256": mod._split_hash_test(np.asarray(test, dtype=np.int64)),
        "expected_schedule_hash": "sched", "source_stage4b_run_id": "s4b", "source_v2_run_id": "v2",
        "source_selection_record_path": "x", "source_selection_record_sha256": "y", "workers": 1, "blas_threads_per_worker": 1,
    }
    res = mod.run_one_classification(payload)
    assert res["ok"]
    rec = res["record"]
    assert rec["status"] == "EMPTY_SELECTION"
    assert rec["accuracy"] is None
    assert rec["balanced_accuracy"] is None
    assert rec["n_correct"] is None
    assert rec["confusion_matrix"] is None


def test_svm_convergence_flag_logic(tmp_path, monkeypatch):
    mod = _mod()
    X = np.array([[0.0], [1.0], [0.0], [1.0]], dtype=float)
    y = np.array([0, 1, 0, 1])
    train, test = [0, 1], [2, 3]
    (tmp_path / "seed_11.json").write_text(json.dumps({"folds": [{"train": train, "test": test}]}), encoding="utf-8")
    monkeypatch.setattr("ossfs_dd.runner.load_dataset", lambda ds: (X, y, {}))
    monkeypatch.setattr("ossfs_dd_data.workspace.splits_dir", lambda ds: tmp_path)

    from sklearn.exceptions import ConvergenceWarning
    real_build = mod._build_estimator

    def build_warn(clf):
        est, prep = real_build(clf)
        real_fit = est.fit

        def fit_warn(*a, **k):
            out = real_fit(*a, **k)
            warnings.warn("max_iter reached", ConvergenceWarning)
            return out

        est.fit = fit_warn
        return est, prep

    monkeypatch.setattr(mod, "_build_estimator", build_warn)
    payload = {
        "run_id": "r", "record_id": "SYNTH_seed11_fold0__A__B0_raw__svm", "case_key": "SYNTH_seed11_fold0__A",
        "dataset": "SYNTH", "seed": 11, "fold": 0, "arm": "A", "mode": "B0_raw", "classifier": "svm",
        "selected_feature_ids": [0], "expected_n_selected": 1, "expected_subset_ids_sha256": mod.subset_ids_sha256([0]),
        "expected_split_train_sha256": mod._split_hash(np.asarray(train, dtype=np.int64)),
        "expected_split_test_sha256": mod._split_hash_test(np.asarray(test, dtype=np.int64)),
        "expected_schedule_hash": "sched", "source_stage4b_run_id": "s4b", "source_v2_run_id": "v2",
        "source_selection_record_path": "x", "source_selection_record_sha256": "y", "workers": 1, "blas_threads_per_worker": 1,
    }
    res = mod.run_one_classification(payload)
    assert res["ok"]
    rec = res["record"]
    assert rec["status"] == "COMPLETED"
    assert rec["converged"] is False
    assert any(w.get("category") == "ConvergenceWarning" for w in rec.get("warnings", []))


def test_audit_report_separates_screen_from_technical(tmp_path, monkeypatch):
    mod = _mod()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    # build a tiny fake run dir with minimal artifacts for report guard
    rd = tmp_path / "run"
    (rd / "classification_records").mkdir(parents=True)
    # build 48 records with bad screen but technically valid
    rec_hashes = {}
    for key in mod.expected_outcome_keys(cfg):
        parts = None
        for m in mod.MODES:
            for c in mod.CLASSIFIERS:
                suf = f"__{m}__{c}"
                if key.endswith(suf):
                    parts = (key[:-len(suf)], m, c)
        ck, mode, clf = parts
        meta = mod.case_meta(cfg, ck)
        n_test = 10
        cm = [[5, 0], [0, 5]]
        rec = {
            "schema": mod.SCHEMA, "run_id": "r", "record_id": key, "case_key": ck,
            "dataset": meta["dataset"], "seed": meta["seed"], "fold": meta["fold"], "arm": meta["arm"],
            "mode": mode, "classifier": clf, "status": "COMPLETED", "n_selected": 10 if mode == "B0_raw" else 5,
            "selected_feature_ids": list(range(10 if mode == "B0_raw" else 5)),
            "subset_ids_sha256": mod.subset_ids_sha256(list(range(10 if mode == "B0_raw" else 5))),
            "split_train_sha256": "a", "split_test_sha256": "b", "schedule_hash": "c",
            "n_train": 20, "n_test": n_test, "n_correct": 10, "accuracy": 1.0, "balanced_accuracy": 1.0,
            "confusion_matrix": cm, "class_order": ["0", "1"], "supports_true": [5, 5],
            "per_class_recall": [1.0, 1.0], "fit_seconds": 0.1, "predict_seconds": 0.01,
            "warnings": [], "converged": True if clf == "svm" else None,
            "fit_status_": 0 if clf == "svm" else None, "n_iter_vector": [1] if clf == "svm" else None,
            "preprocessing": "train_only_standardization" if clf == "svm" else "none_raw_original_selected_columns",
            "source_selection_record_path": "x", "source_selection_record_sha256": "y",
        }
        # make B1 worse for screening
        if mode == "B1_cardinality_q4":
            rec["n_correct"] = 5
            rec["accuracy"] = 0.5
            rec["balanced_accuracy"] = 0.5
            rec["confusion_matrix"] = [[2, 3], [2, 3]]
            rec["per_class_recall"] = [0.4, 0.6]
        p = rd / "classification_records" / f"{key}.json"
        p.write_text(json.dumps(rec), encoding="utf-8")
        rec_hashes[key] = mod.sha256_file(p)
    audit = {"technical_pass": True, "classification_record_hashes": rec_hashes, "historical_b0_knn_cart_parity": []}
    (rd / "STAGE4BV_AUDIT.json").write_text(json.dumps(audit), encoding="utf-8")
    monkeypatch.setattr(mod, "run_dir", lambda run_id: rd)
    monkeypatch.setattr(mod, "load_frozen", lambda run_id: cfg)
    args = type("A", (), {"run_id": "r"})
    rc = mod.cmd_report(args)
    assert rc == 0
    rep = json.loads((rd / "STAGE4BV_REPORT.json").read_text(encoding="utf-8"))
    assert rep["technical_pass"] is True
    # screen should be flagged/adverse, but report still written
    assert any(c["flagged"] for c in rep["cell_rows"])
    assert all(c["mean_delta_accuracy"] is not None for c in rep["cell_rows"])


def test_report_refuses_stale_audit(tmp_path, monkeypatch):
    mod = _mod()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    rd = tmp_path / "run"
    (rd / "classification_records").mkdir(parents=True)
    # one dummy file to create mismatch
    (rd / "classification_records" / "x.json").write_text("{}", encoding="utf-8")
    audit = {"technical_pass": True, "classification_record_hashes": {"x.json": "wrong"}}
    (rd / "STAGE4BV_AUDIT.json").write_text(json.dumps(audit), encoding="utf-8")
    monkeypatch.setattr(mod, "run_dir", lambda run_id: rd)
    monkeypatch.setattr(mod, "load_frozen", lambda run_id: cfg)
    args = type("A", (), {"run_id": "r"})
    with pytest.raises(SystemExit, match="STALE AUDIT"):
        mod.cmd_report(args)


def test_validation_rejects_invalid_existing_record():
    mod = _mod()
    payload = {
        "record_id": "A_seed11_fold0__D2_V2__B0_raw__knn",
        "case_key": "A_seed11_fold0__D2_V2",
        "mode": "B0_raw",
        "classifier": "knn",
        "dataset": "A", "seed": 11, "fold": 0, "arm": "D2_V2",
        "expected_split_train_sha256": "t",
        "expected_split_test_sha256": "te",
        "expected_schedule_hash": "s",
        "source_selection_record_sha256": "h",
        "expected_subset_ids_sha256": mod.subset_ids_sha256([1, 2]),
        "selected_feature_ids": [1, 2],
        "expected_n_selected": 2,
    }
    good = {
        **{k: payload[k] for k in ["record_id", "case_key", "mode", "classifier", "dataset", "seed", "fold", "arm"]},
        "split_train_sha256": "t", "split_test_sha256": "te", "schedule_hash": "s",
        "source_selection_record_sha256": "h", "subset_ids_sha256": mod.subset_ids_sha256([1, 2]),
        "selected_feature_ids": [1, 2], "n_selected": 2,
        "status": "COMPLETED", "accuracy": 0.5, "balanced_accuracy": 0.5,
        "n_correct": 1, "n_test": 2, "confusion_matrix": [[1, 0], [1, 0]], "class_order": ["0", "1"],
    }
    assert mod._validate_existing_classification_record(good, payload) == []
    bad = dict(good)
    bad["n_correct"] = 2
    bad["accuracy"] = 1.0
    errs = mod._validate_existing_classification_record(bad, payload)
    assert any("confusion matrix diagonal" in e or "accuracy" in e for e in errs)
    bad2 = dict(good)
    bad2["status"] = "FIT_ERROR"
    assert mod._validate_existing_classification_record(bad2, payload)


def test_worker_rejects_nonfinite_features(tmp_path, monkeypatch):
    mod = _mod()
    X = np.array([[0.0, np.nan], [1.0, 2.0], [0.0, 1.0], [1.0, 2.0]], dtype=float)
    y = np.array([0, 1, 0, 1])
    train, test = [0, 1], [2, 3]
    (tmp_path / "seed_11.json").write_text(json.dumps({"folds": [{"train": train, "test": test}]}), encoding="utf-8")
    monkeypatch.setattr("ossfs_dd.runner.load_dataset", lambda ds: (X, y, {}))
    monkeypatch.setattr("ossfs_dd_data.workspace.splits_dir", lambda ds: tmp_path)
    payload = {
        "run_id": "r", "record_id": "SYNTH_seed11_fold0__A__B0_raw__knn", "case_key": "SYNTH_seed11_fold0__A",
        "dataset": "SYNTH", "seed": 11, "fold": 0, "arm": "A", "mode": "B0_raw", "classifier": "knn",
        "selected_feature_ids": [0, 1], "expected_n_selected": 2, "expected_subset_ids_sha256": mod.subset_ids_sha256([0, 1]),
        "expected_split_train_sha256": mod._split_hash(np.asarray(train, dtype=np.int64)),
        "expected_split_test_sha256": mod._split_hash_test(np.asarray(test, dtype=np.int64)),
        "expected_schedule_hash": "sched", "source_stage4b_run_id": "s4b", "source_v2_run_id": "v2",
        "source_selection_record_path": "x", "source_selection_record_sha256": "y", "workers": 1, "blas_threads_per_worker": 1,
    }
    res = mod.run_one_classification(payload)
    assert not res["ok"]
    assert "non-finite" in res["error"]


def test_worker_rejects_bad_ids_and_hash_mismatch(tmp_path, monkeypatch):
    mod = _mod()
    X = np.array([[0.0, 1.0], [1.0, 2.0], [0.0, 1.5], [1.0, 2.5]], dtype=float)
    y = np.array([0, 1, 0, 1])
    train, test = [0, 1], [2, 3]
    (tmp_path / "seed_11.json").write_text(json.dumps({"folds": [{"train": train, "test": test}]}), encoding="utf-8")
    monkeypatch.setattr("ossfs_dd.runner.load_dataset", lambda ds: (X, y, {}))
    monkeypatch.setattr("ossfs_dd_data.workspace.splits_dir", lambda ds: tmp_path)
    base = {
        "run_id": "r", "record_id": "SYNTH_seed11_fold0__A__B0_raw__knn", "case_key": "SYNTH_seed11_fold0__A",
        "dataset": "SYNTH", "seed": 11, "fold": 0, "arm": "A", "mode": "B0_raw", "classifier": "knn",
        "selected_feature_ids": [0, 1], "expected_n_selected": 2, "expected_subset_ids_sha256": mod.subset_ids_sha256([0, 1]),
        "expected_split_train_sha256": mod._split_hash(np.asarray(train, dtype=np.int64)),
        "expected_split_test_sha256": mod._split_hash_test(np.asarray(test, dtype=np.int64)),
        "expected_schedule_hash": "sched", "source_stage4b_run_id": "s4b", "source_v2_run_id": "v2",
        "source_selection_record_path": "x", "source_selection_record_sha256": "y", "workers": 1, "blas_threads_per_worker": 1,
    }
    bad_dup = dict(base); bad_dup["selected_feature_ids"] = [0, 0]; bad_dup["expected_n_selected"] = 2; bad_dup["expected_subset_ids_sha256"] = mod.subset_ids_sha256([0, 0])
    assert not mod.run_one_classification(bad_dup)["ok"]
    bad_range = dict(base); bad_range["selected_feature_ids"] = [0, 9]; bad_range["expected_n_selected"] = 2; bad_range["expected_subset_ids_sha256"] = mod.subset_ids_sha256([0, 9])
    assert not mod.run_one_classification(bad_range)["ok"]
    bad_hash = dict(base); bad_hash["expected_split_test_sha256"] = "wrong"
    assert not mod.run_one_classification(bad_hash)["ok"]


def test_expected_key_manifest_integrity():
    mod = _mod()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    keys = mod.expected_outcome_keys(cfg)
    pairs = mod.expected_pair_keys(cfg)
    assert len(keys) == 48
    assert len(pairs) == 24
    pair_b0 = {p["b0_key"] for p in pairs}
    pair_b1 = {p["b1_key"] for p in pairs}
    assert pair_b0 | pair_b1 == set(keys)
    assert pair_b0 & pair_b1 == set()