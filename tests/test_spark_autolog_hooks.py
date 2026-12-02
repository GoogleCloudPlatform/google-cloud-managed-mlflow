# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for Managed MLflow mlflow.pyspark.ml allowlist and cache-guard hooks."""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import threading
import types
import unittest.mock
from pathlib import Path
from typing import Any

import mlflow.pyspark.ml
import pytest

from google_cloud_managed_mlflow.spark import autolog, hooks, install_spark_hooks

_GCP_TRACKING_URI = (
    "https://mlflow.googleapis.com/v1/projects/my-project"
    "/locations/us-central1/namespaces/my-namespace"
)
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)


@pytest.fixture(autouse=True)
def _install_and_isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    install_spark_hooks()
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_AUTH", raising=False)
    monkeypatch.delenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", raising=False)

    import mlflow.tracking._model_registry.utils as mr_utils
    import mlflow.tracking._tracking_service.utils as tr_utils

    monkeypatch.setattr(tr_utils, "_tracking_uri", None, raising=False)
    monkeypatch.setattr(mr_utils, "_registry_uri", None, raising=False)


def _set_gcp_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", _GCP_TRACKING_URI)


class _ConfStub:
    def __init__(self, values: dict[str, Any] | None = None) -> None:
        self._values = dict(values or {})

    def get(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)


def _make_connect_spark_stub(conf: dict[str, Any] | None = None) -> Any:
    """Construct a Spark Connect session stub without a sparkContext."""

    class SparkSession:
        def __init__(self) -> None:
            self.conf = _ConfStub(conf)

    SparkSession.__module__ = "pyspark.sql.connect.session"
    return SparkSession()


def _install_fake_pyspark_ml(
    monkeypatch: pytest.MonkeyPatch,
    *,
    base_mod: types.ModuleType | None = None,
    eval_mod: types.ModuleType | None = None,
) -> tuple[types.ModuleType, types.ModuleType]:
    """Install fake ``pyspark.ml`` submodules while keeping ``pyspark.ml`` synced."""
    fake_pyspark = sys.modules.get("pyspark") or types.ModuleType("pyspark")
    fake_ml = types.ModuleType("pyspark.ml")
    if base_mod is not None:
        monkeypatch.setattr(fake_ml, "base", base_mod, raising=False)
        monkeypatch.setitem(sys.modules, "pyspark.ml.base", base_mod)
    if eval_mod is not None:
        monkeypatch.setattr(fake_ml, "evaluation", eval_mod, raising=False)
        monkeypatch.setitem(sys.modules, "pyspark.ml.evaluation", eval_mod)
    monkeypatch.setattr(fake_pyspark, "ml", fake_ml, raising=False)
    monkeypatch.setitem(sys.modules, "pyspark", fake_pyspark)
    monkeypatch.setitem(sys.modules, "pyspark.ml", fake_ml)
    return fake_pyspark, fake_ml


# ---------------------------------------------------------------------------
# 1. Cold-Import, Bootstrap, & Non-GCP Coexistence
# ---------------------------------------------------------------------------


def test_cold_import_isolation_with_autolog_registered() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "from google_cloud_managed_mlflow.spark import install_spark_hooks; "
            "install_spark_hooks(); "
            "assert 'mlflow' not in sys.modules, 'mlflow was eagerly imported'; "
            "assert 'pyspark' not in sys.modules, 'pyspark was eagerly imported'; "
            "print('OK')"
        ),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": _REPO_ROOT},
    )
    assert proc.stdout.strip() == "OK"


@pytest.mark.parametrize("tracking_uri", ["http://localhost:5000", "sqlite:///tmp.db"])
def test_non_gcp_coexistence_pyspark_ml_delegates_unchanged(
    monkeypatch: pytest.MonkeyPatch, tracking_uri: str
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    assert not hooks.is_managed_context()
    assert getattr(
        mlflow.pyspark.ml._read_log_model_allowlist, hooks.PATCH_MARKER, False
    )
    assert getattr(mlflow.pyspark.ml.autolog, hooks.PATCH_MARKER, False)

    fake_pyspark_ml = types.ModuleType("mlflow.pyspark.ml")
    allowlist_sentinel = {"pyspark.ml.classification.LogisticRegressionModel"}
    autolog_calls: list[dict[str, Any]] = []

    def fake_allowlist() -> set[str]:
        return allowlist_sentinel

    def fake_autolog(disable: bool = False, **kwargs: Any) -> str:
        autolog_calls.append({"disable": disable, **kwargs})
        return "orig-autolog"

    fake_pyspark_ml._read_log_model_allowlist = fake_allowlist  # type: ignore[attr-defined]
    fake_pyspark_ml.autolog = fake_autolog  # type: ignore[attr-defined]
    autolog.patch_pyspark_ml(fake_pyspark_ml)

    assert fake_pyspark_ml._read_log_model_allowlist() is allowlist_sentinel
    assert fake_pyspark_ml.autolog(disable=False) == "orig-autolog"
    assert autolog_calls == [{"disable": False}]


def test_cold_subprocess_import_mlflow_pyspark_ml_with_entry_points(
    tmp_path: Path,
) -> None:
    dist_info = tmp_path / "google_cloud_managed_mlflow-0.1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: google-cloud-managed-mlflow\nVersion: 0.1.0\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[mlflow.request_auth_provider]\n"
        "google-cloud-auth = "
        "google_cloud_managed_mlflow.auth:GoogleCloudAuthProvider\n\n"
        "[mlflow.tracking_store]\n"
        "https = google_cloud_managed_mlflow.tracking_store:build_tracking_store\n\n"
        "[mlflow.model_registry_store]\n"
        "https = google_cloud_managed_mlflow.registry_store:build_registry_store\n\n"
        "[mlflow.artifact_repository]\n"
        "gs = google_cloud_managed_mlflow.gcs_artifact_repo:"
        "GcpGCSArtifactRepository\n"
        "models = google_cloud_managed_mlflow.models_artifact_repo:"
        "GcpModelsArtifactRepository\n",
        encoding="utf-8",
    )

    script = (
        "import mlflow.pyspark.ml\n"
        "marker = '__mlflow_gcp_spark_patched__'\n"
        "assert getattr(mlflow.pyspark.ml._read_log_model_allowlist, marker, False)\n"
        "assert getattr(mlflow.pyspark.ml.autolog, marker, False)\n"
        "print('COLD_PYSPARK_ML_OK')\n"
    )
    env = {
        **os.environ,
        "MLFLOW_TRACKING_URI": _GCP_TRACKING_URI,
        "PYTHONPATH": f"{tmp_path}{os.pathsep}{_REPO_ROOT}",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert proc.stdout.strip().splitlines()[-1] == "COLD_PYSPARK_ML_OK"


@pytest.mark.parametrize(
    "pre_module",
    [
        "google_cloud_managed_mlflow.tracking_store",
        "google_cloud_managed_mlflow.registry_store",
    ],
)
def test_pre_mlflow_import_installs_pyspark_ml_hooks(pre_module: str) -> None:
    script = (
        "import sys\n"
        f"import {pre_module}\n"
        "assert 'mlflow' not in sys.modules\n"
        "import mlflow.pyspark.ml\n"
        "marker = '__mlflow_gcp_spark_patched__'\n"
        "assert getattr(mlflow.pyspark.ml._read_log_model_allowlist, marker, False)\n"
        "assert getattr(mlflow.pyspark.ml.autolog, marker, False)\n"
        "print('PRE_MLFLOW_AUTOLOG_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": _REPO_ROOT},
    )
    assert proc.stdout.strip().splitlines()[-1] == "PRE_MLFLOW_AUTOLOG_OK"


def test_patch_pyspark_ml_is_idempotent() -> None:
    first_allowlist = mlflow.pyspark.ml._read_log_model_allowlist
    first_autolog = mlflow.pyspark.ml.autolog

    install_spark_hooks()
    autolog.patch_pyspark_ml(mlflow.pyspark.ml)

    assert mlflow.pyspark.ml._read_log_model_allowlist is first_allowlist
    assert mlflow.pyspark.ml.autolog is first_autolog
    allowlist_wrapped = getattr(first_allowlist, "__wrapped__", None)
    autolog_wrapped = getattr(first_autolog, "__wrapped__", None)
    assert allowlist_wrapped is not None
    assert autolog_wrapped is not None
    assert not getattr(allowlist_wrapped, hooks.PATCH_MARKER, False)
    assert not getattr(autolog_wrapped, hooks.PATCH_MARKER, False)


# ---------------------------------------------------------------------------
# 2. Allowlist & Cache Guard
# ---------------------------------------------------------------------------


def test_pyspark_ml_allowlist_connect_custom_conf_and_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_gcp_tracking(monkeypatch)
    connect_spark = _make_connect_spark_stub()

    with unittest.mock.patch.object(
        autolog, "_active_session", return_value=connect_spark
    ):
        allowlist = mlflow.pyspark.ml._read_log_model_allowlist()

    assert "xgboost.spark.estimator.SparkXGBClassifierModel" in allowlist
    assert "xgboost.spark.core.SparkXGBClassifierModel" in allowlist
    assert "pyspark.ml.classification.LogisticRegressionModel" in allowlist

    # Custom allowlist via spark.conf (never touches sparkContext)
    custom_file = tmp_path / "custom_allowlist.txt"
    custom_file.write_text("custom.pkg.MyEstimatorModel\n", encoding="utf-8")
    connect_with_custom = _make_connect_spark_stub(
        {"spark.mlflow.pysparkml.autolog.logModelAllowlistFile": str(custom_file)}
    )
    with unittest.mock.patch.object(
        autolog, "_active_session", return_value=connect_with_custom
    ):
        custom_allowlist = mlflow.pyspark.ml._read_log_model_allowlist()

    assert "custom.pkg.MyEstimatorModel" in custom_allowlist
    assert "xgboost.spark.estimator.SparkXGBClassifierModel" in custom_allowlist

    # Invalid custom path falls back to built-in allowlist + xgboost entries
    connect_with_missing = _make_connect_spark_stub(
        {
            "spark.mlflow.pysparkml.autolog.logModelAllowlistFile": str(
                tmp_path / "missing.txt"
            )
        }
    )
    with unittest.mock.patch.object(
        autolog, "_active_session", return_value=connect_with_missing
    ):
        fallback_allowlist = mlflow.pyspark.ml._read_log_model_allowlist()

    assert "pyspark.ml.classification.LogisticRegressionModel" in fallback_allowlist
    assert "xgboost.spark.estimator.SparkXGBClassifierModel" in fallback_allowlist


def test_pyspark_ml_autolog_cache_guard_preserves_caller_and_releases_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)

    class _BaseEstimator:
        pass

    class _MockEstimator(_BaseEstimator):
        fit: Any = None

    unpersist_calls: list[str] = []

    class _Dataset:
        def __init__(self, cached: bool) -> None:
            self.is_cached = cached

        def unpersist(self) -> _Dataset:
            self.is_cached = False
            unpersist_calls.append("unpersist")
            return self

    # Simulate mlflow/utils/autologging_utils/safety.py filename on patched fit
    code_ns: dict[str, Any] = {}
    exec(
        compile(
            "def fit(self, dataset, should_fail=False):\n"
            "    dataset.is_cached = True\n"
            "    try:\n"
            "        if should_fail:\n"
            "            raise RuntimeError('fit boom')\n"
            "        return 'fitted'\n"
            "    finally:\n"
            "        if not should_fail:\n"
            "            dataset.unpersist()\n",
            "/tmp/mlflow/utils/autologging_utils/safety.py",
            "exec",
        ),
        code_ns,
    )
    _MockEstimator.fit = code_ns["fit"]

    fake_base = types.ModuleType("pyspark.ml.base")
    fake_base.Estimator = _BaseEstimator  # type: ignore[attr-defined]
    _install_fake_pyspark_ml(monkeypatch, base_mod=fake_base)

    autolog._guard_estimator_fits()
    est = _MockEstimator()

    # Case 1: Caller-owned cache (dataset.is_cached=True) is preserved!
    caller_df = _Dataset(cached=True)
    assert est.fit(caller_df) == "fitted"
    assert caller_df.is_cached is True
    assert unpersist_calls == []
    caller_df.unpersist()
    assert caller_df.is_cached is False
    unpersist_calls.clear()

    # Case 2: Autolog-only cache is unpersisted even when fit raises!
    uncached_df = _Dataset(cached=False)
    with pytest.raises(RuntimeError, match="fit boom"):
        est.fit(uncached_df, should_fail=True)
    assert uncached_df.is_cached is False
    assert unpersist_calls == ["unpersist"]


def test_concurrent_guarded_fit_preserves_and_restores_unpersist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    unpersist_calls: list[str] = []

    class _CachedDataset:
        is_cached = True

        def unpersist(self) -> _CachedDataset:
            unpersist_calls.append("unpersist")
            self.is_cached = False
            return self

    barrier = threading.Barrier(4)

    def fake_autolog_fit(self: Any, dataset: Any) -> str:
        barrier.wait(timeout=5.0)
        dataset.unpersist()
        return "ok"

    guarded_fit = autolog._make_guarded_fit(fake_autolog_fit)
    ds = _CachedDataset()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(guarded_fit, object(), ds) for _ in range(4)]
        results = [f.result() for f in futures]

    assert results == ["ok", "ok", "ok", "ok"]
    assert ds.is_cached is True
    assert unpersist_calls == []
    assert autolog._PROTECTED_DATASETS == {}
    ds.unpersist()
    assert unpersist_calls == ["unpersist"]
    assert ds.is_cached is False


def test_concurrent_uncached_dataset_stays_cached_mid_fit_and_unpersists_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    unpersist_calls: list[str] = []

    class _UncachedDataset:
        is_cached = False

        def unpersist(self) -> _UncachedDataset:
            unpersist_calls.append("unpersist")
            self.is_cached = False
            return self

    barrier = threading.Barrier(2)
    observed_mid_fit: list[bool] = []

    def fake_autolog_fit(self: Any, dataset: Any) -> str:
        dataset.is_cached = True
        barrier.wait(timeout=5.0)
        dataset.unpersist()
        observed_mid_fit.append(bool(dataset.is_cached))
        return "ok"

    guarded_fit = autolog._make_guarded_fit(fake_autolog_fit)
    ds = _UncachedDataset()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(guarded_fit, object(), ds) for _ in range(2)]
        results = [f.result() for f in futures]

    assert results == ["ok", "ok"]
    assert observed_mid_fit == [True, True]
    assert ds.is_cached is False
    assert unpersist_calls == ["unpersist"]
    assert autolog._PROTECTED_DATASETS == {}

    class _SlottedDataset:
        __slots__ = ("is_cached",)

        def __init__(self) -> None:
            self.is_cached = True

        def unpersist(self) -> _SlottedDataset:
            return self

    slotted_ds = _SlottedDataset()
    slotted_guarded = autolog._make_guarded_fit(lambda _self, _ds: "slotted-ok")
    assert slotted_guarded(object(), slotted_ds) == "slotted-ok"


def test_real_mlflow_pyspark_ml_autolog_applies_cache_guard_and_disable_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    try:
        from pyspark.ml.base import Estimator as RealEstimator
    except ImportError:

        class _StubEstimator:
            def fit(self, dataset: Any, params: Any = None) -> str:
                return "fitted"

        class _StubModel:
            def transform(self, dataset: Any, params: Any = None) -> Any:
                return dataset

        class _StubEvaluator:
            def evaluate(self, dataset: Any, params: Any = None) -> float:
                return 1.0

        fake_base = types.ModuleType("pyspark.ml.base")
        fake_eval = types.ModuleType("pyspark.ml.evaluation")
        fake_base.Estimator = _StubEstimator  # type: ignore[attr-defined]
        fake_base.Model = _StubModel  # type: ignore[attr-defined]
        fake_eval.Evaluator = _StubEvaluator  # type: ignore[attr-defined]
        _install_fake_pyspark_ml(monkeypatch, base_mod=fake_base, eval_mod=fake_eval)
        RealEstimator = _StubEstimator

    mlflow.pyspark.ml.autolog(disable=True, silent=True)
    for cls in autolog._all_estimator_classes():
        assert not getattr(cls.__dict__.get("fit"), hooks.PATCH_MARKER, False)

    mlflow.pyspark.ml.autolog(disable=False, silent=True)
    current_fit = RealEstimator.__dict__.get("fit")
    assert getattr(current_fit, hooks.PATCH_MARKER, False) is True
