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

"""Tests for Managed MLflow lazy Spark hooks and mlflow.pyfunc.spark_udf."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import logging
import os
import subprocess
import sys
import types
import unittest.mock
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import pytest

from google_cloud_managed_mlflow.spark import hooks, install_spark_hooks

_GCP_TRACKING_URI = (
    "https://mlflow.googleapis.com/v1/projects/my-project"
    "/locations/us-central1/namespaces/my-namespace"
)
_GCP_REGISTRY_URI = (
    "https://mlflow.googleapis.com/v1/projects/my-project"
    "/locations/us-central1/registries/my-registry"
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


def _set_gcp_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", _GCP_REGISTRY_URI)


# ---------------------------------------------------------------------------
# 1. Cold-Import Isolation
# ---------------------------------------------------------------------------


def test_cold_import_isolation() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "import google_cloud_managed_mlflow; "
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


# ---------------------------------------------------------------------------
# 2. Non-GCP MLflow URI Coexistence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tracking_uri", ["http://localhost:5000", "sqlite:///tmp.db"])
def test_non_gcp_coexistence_delegates_unchanged(
    monkeypatch: pytest.MonkeyPatch, tracking_uri: str
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    assert not hooks.is_managed_context()
    assert getattr(mlflow.pyfunc.spark_udf, hooks.PATCH_MARKER, False)

    udf_sentinel = object()
    called: list[tuple[Any, Any]] = []

    def fake_udf(
        spark: Any,
        model_uri: Any,
        result_type: Any = None,
        env_manager: Any = None,
        params: Any = None,
        extra_env: Any = None,
        prebuilt_env_uri: Any = None,
        model_config: Any = None,
    ) -> Any:
        called.append((model_uri, extra_env))
        return udf_sentinel

    fake_pyfunc = types.ModuleType("mlflow.pyfunc")
    fake_pyfunc.spark_udf = fake_udf  # type: ignore[attr-defined]
    hooks.patch_pyfunc(fake_pyfunc)
    assert (
        fake_pyfunc.spark_udf(None, "models:/m/1", extra_env={"K": "V"}) is udf_sentinel
    )
    assert called == [("models:/m/1", {"K": "V"})]


# ---------------------------------------------------------------------------
# 3. Bootstrap, Entry Points, & Mid-Import Deferral
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bootstrap_stmt",
    [
        (
            "from google_cloud_managed_mlflow.tracking_store import "
            "build_tracking_store; "
            f"build_tracking_store('{_GCP_TRACKING_URI}')"
        ),
        (
            "from google_cloud_managed_mlflow.auth import "
            "GoogleCloudAuthProvider; "
            "GoogleCloudAuthProvider().get_auth()"
        ),
        (
            "from google_cloud_managed_mlflow.tracking_store import "
            "ensure_tracking_store_registered; "
            "ensure_tracking_store_registered()"
        ),
        (
            "from google_cloud_managed_mlflow.registry_store import "
            "ensure_registry_store_registered; "
            "ensure_registry_store_registered()"
        ),
        (
            "from google_cloud_managed_mlflow.registry_store import "
            "build_registry_store; "
            f"build_registry_store('{_GCP_REGISTRY_URI}')"
        ),
        (
            "import os; "
            f"os.environ['MLFLOW_TRACKING_URI'] = '{_GCP_TRACKING_URI}'; "
            "from google_cloud_managed_mlflow.gcs_artifact_repo import "
            "GcpGCSArtifactRepository; "
            "GcpGCSArtifactRepository('gs://my-bucket/artifacts')"
        ),
    ],
)
def test_bootstrap_before_import_patches_post_import(bootstrap_stmt: str) -> None:
    script = (
        "import sys; "
        f"{bootstrap_stmt}; "
        "assert 'mlflow.pyfunc' not in sys.modules; "
        "import mlflow.pyfunc; "
        "assert getattr(mlflow.pyfunc.spark_udf, "
        "'__mlflow_gcp_spark_patched__', False); "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": _REPO_ROOT},
    )
    assert proc.stdout.strip() == "OK"


def test_models_artifact_repo_installs_spark_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google_cloud_managed_mlflow.models_artifact_repo import (
        GcpModelsArtifactRepository,
    )

    _set_gcp_tracking(monkeypatch)
    fake_client = unittest.mock.MagicMock()
    fake_client.get_logged_model.return_value.artifact_location = (
        "gs://my-bucket/models/m-123/artifacts"
    )
    with (
        unittest.mock.patch(
            "google_cloud_managed_mlflow.spark.install_spark_hooks"
        ) as mock_install,
        unittest.mock.patch("mlflow.MlflowClient", return_value=fake_client),
    ):
        repo = GcpModelsArtifactRepository("models:/m-123")
        assert repo.is_logged_model_uri is True
        assert mock_install.call_count >= 1


def test_cold_subprocess_import_mlflow_pyfunc_first_with_entry_points(
    tmp_path: Path,
) -> None:
    """Importing mlflow.pyfunc cold with entry points patches spark_udf cleanly."""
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
        "import mlflow.pyfunc\n"
        "from google_cloud_managed_mlflow.registry_store import (\n"
        "    ensure_registry_store_registered,\n"
        ")\n"
        "from google_cloud_managed_mlflow.tracking_store import (\n"
        "    ensure_tracking_store_registered,\n"
        ")\n"
        "marker = '__mlflow_gcp_spark_patched__'\n"
        "assert getattr(mlflow.pyfunc.spark_udf, marker, False)\n"
        "assert ensure_registry_store_registered() is True\n"
        "assert ensure_tracking_store_registered() is True\n"
        "print('COLD_IMPORT_OK')\n"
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
    assert proc.stdout.strip().splitlines()[-1] == "COLD_IMPORT_OK"


@pytest.mark.parametrize(
    "pre_module",
    [
        "google_cloud_managed_mlflow.tracking_store",
        "google_cloud_managed_mlflow.registry_store",
    ],
)
def test_pre_mlflow_import_installs_hooks_in_cold_subprocess(
    pre_module: str,
) -> None:
    script = (
        "import sys\n"
        f"import {pre_module}\n"
        "assert 'mlflow' not in sys.modules\n"
        "import mlflow.pyfunc\n"
        "marker = '__mlflow_gcp_spark_patched__'\n"
        "assert getattr(mlflow.pyfunc.spark_udf, marker, False)\n"
        "print('PRE_MLFLOW_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": _REPO_ROOT},
    )
    assert proc.stdout.strip().splitlines()[-1] == "PRE_MLFLOW_OK"


def test_when_imported_mid_init_defers_and_finder_not_double_wrapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-import _initializing=True modules run callbacks once init completes."""
    mod_name = "test_fake_mid_init_mod"
    fake_mod = types.ModuleType(mod_name)
    spec = importlib.machinery.ModuleSpec(mod_name, None)
    spec._initializing = True  # type: ignore[attr-defined]
    fake_mod.__spec__ = spec
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)

    observed: list[str] = []

    def cb(mod: types.ModuleType) -> None:
        observed.append(str(getattr(mod, "ready", "missing")))

    hooks.when_imported(mod_name, cb)
    hooks.when_imported(mod_name, cb)
    assert observed == []

    fake_mod.ready = "yes"  # type: ignore[attr-defined]
    orig_cls = importlib.machinery.ModuleSpec
    spec._initializing = False  # type: ignore[attr-defined]
    assert observed == ["yes"]
    assert type(spec) is orig_cls

    # _PostImportFinder does not double-wrap an already wrapped _PostImportLoader
    inner_loader = importlib.machinery.SourceFileLoader("dummy", "/tmp/dummy.py")
    wrapped_loader = hooks._PostImportLoader(inner_loader, "mlflow.pyfunc")
    fake_spec = importlib.machinery.ModuleSpec("mlflow.pyfunc", wrapped_loader)

    class _CachingFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any,
            target: types.ModuleType | None = None,
        ) -> importlib.machinery.ModuleSpec | None:
            return fake_spec if fullname == "mlflow.pyfunc" else None

    monkeypatch.setattr(sys, "meta_path", [hooks._PostImportFinder(), _CachingFinder()])
    finder = sys.meta_path[0]
    assert finder.find_spec("mlflow.pyfunc", None) is fake_spec
    assert fake_spec.loader is wrapped_loader


def test_run_hook_safely_isolates_callback_exceptions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mod = types.ModuleType("dummy_mod")

    def broken_hook(_module: types.ModuleType) -> None:
        raise RuntimeError("upstream symbol drift")

    with caplog.at_level(logging.WARNING):
        hooks._run_hook_safely(broken_hook, mod)

    assert "broken_hook" in caplog.text
    assert "dummy_mod" in caplog.text


def test_patch_hooks_are_idempotent_and_reset_callbacks_deduplicate() -> None:
    first_udf = mlflow.pyfunc.spark_udf

    install_spark_hooks()
    hooks.patch_pyfunc(mlflow.pyfunc)

    assert mlflow.pyfunc.spark_udf is first_udf
    assert not getattr(first_udf.__wrapped__, hooks.PATCH_MARKER, False)

    calls: list[str] = []

    def _cb() -> None:
        calls.append("ran")

    hooks.register_reset_callback(_cb)
    hooks.register_reset_callback(_cb)
    try:
        hooks.reset_spark_hooks_for_testing()
        assert calls == ["ran"]
        assert not getattr(mlflow.pyfunc.spark_udf, hooks.PATCH_MARKER, False)
    finally:
        with hooks._HOOK_LOCK:
            if _cb in hooks._RESET_CALLBACKS:
                hooks._RESET_CALLBACKS.remove(_cb)
        install_spark_hooks()


def test_hybrid_registry_gcp_tracking_local_does_not_pollute_auth_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlflow.store.tracking.rest_store import RestStore

    from google_cloud_managed_mlflow.tracking_store import build_tracking_store

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", _GCP_REGISTRY_URI)

    captured: list[dict[str, str] | None] = []

    def _fake_udf(spark: Any, uri: str, extra_env: dict[str, str] | None = None) -> str:
        captured.append(extra_env)
        return "udf-ok"

    fake_pyfunc = types.ModuleType("mlflow.pyfunc")
    fake_pyfunc.spark_udf = _fake_udf  # type: ignore[attr-defined]
    hooks.patch_pyfunc(fake_pyfunc)

    assert fake_pyfunc.spark_udf(None, "models:/my-model@champion") == "udf-ok"
    assert "MLFLOW_TRACKING_AUTH" not in os.environ
    assert captured[-1] == {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI}

    store = build_tracking_store("http://localhost:5000")
    assert type(store) is RestStore


# ---------------------------------------------------------------------------
# 4. patch_pyfunc: spark_udf
# ---------------------------------------------------------------------------


def test_pyfunc_spark_udf_injects_registry_env_kw_and_positional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)
    monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", "https://127.0.0.1:8443")

    captured: list[dict[str, str] | None] = []

    def fake_udf(
        spark: Any,
        model_uri: Any,
        result_type: Any = None,
        env_manager: Any = None,
        params: dict[str, Any] | None = None,
        extra_env: dict[str, str] | None = None,
        prebuilt_env_uri: str | None = None,
        model_config: Any = None,
    ) -> str:
        captured.append(extra_env)
        return "udf-ok"

    fake_mod = types.ModuleType("mlflow.pyfunc")
    fake_mod.spark_udf = fake_udf  # type: ignore[attr-defined]
    hooks.patch_pyfunc(fake_mod)

    # Keyword extra_env preserves existing keys and adds MLFLOW_REGISTRY_URI + override
    user_env = {"CUSTOM_VAR": "123"}
    assert (
        fake_mod.spark_udf(None, "models:/my-model@champion", extra_env=user_env)
        == "udf-ok"
    )
    assert user_env == {"CUSTOM_VAR": "123"}  # caller dict not mutated
    assert captured[-1] == {
        "CUSTOM_VAR": "123",
        "MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI,
        "MLFLOW_GCP_ENDPOINT_OVERRIDE": "https://127.0.0.1:8443",
    }

    # Positional extra_env does not overwrite user-specified MLFLOW_REGISTRY_URI
    custom_reg = (
        "https://mlflow.googleapis.com/v1/projects/other-project"
        "/locations/us-central1/registries/other-reg"
    )
    fake_mod.spark_udf(
        None,
        "models:/my-model@champion",
        "double",
        None,
        None,
        {"MLFLOW_REGISTRY_URI": custom_reg, "FOO": "bar"},
    )
    assert captured[-1] == {
        "MLFLOW_REGISTRY_URI": custom_reg,
        "FOO": "bar",
        "MLFLOW_GCP_ENDPOINT_OVERRIDE": "https://127.0.0.1:8443",
    }

    # No extra_env passed
    fake_mod.spark_udf(None, "models:/my-model@champion")
    assert captured[-1] == {
        "MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI,
        "MLFLOW_GCP_ENDPOINT_OVERRIDE": "https://127.0.0.1:8443",
    }


def test_pyfunc_spark_udf_skips_injection_without_gcp_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    # No MLFLOW_REGISTRY_URI -> resolved registry URI is the namespace tracking URI
    captured: list[dict[str, str] | None] = []

    def fake_udf(
        spark: Any,
        model_uri: Any,
        result_type: Any = None,
        env_manager: Any = None,
        params: dict[str, Any] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> str:
        captured.append(extra_env)
        return "udf-ok"

    fake_mod = types.ModuleType("mlflow.pyfunc")
    fake_mod.spark_udf = fake_udf  # type: ignore[attr-defined]
    hooks.patch_pyfunc(fake_mod)

    fake_mod.spark_udf(None, "runs:/r1/m")
    assert captured[-1] is None


def test_pyfunc_spark_udf_propagates_endpoint_override_without_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", "https://127.0.0.1:8443")
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "https://127.0.0.1:8443/v1/projects/my-project"
        "/locations/us-central1/namespaces/my-namespace",
    )

    captured: list[dict[str, str] | None] = []

    def fake_udf(
        spark: Any,
        model_uri: Any,
        result_type: Any = None,
        env_manager: Any = None,
        params: dict[str, Any] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> str:
        captured.append(extra_env)
        return "udf-ok"

    fake_mod = types.ModuleType("mlflow.pyfunc")
    fake_mod.spark_udf = fake_udf  # type: ignore[attr-defined]
    hooks.patch_pyfunc(fake_mod)

    assert fake_mod.spark_udf(None, "runs:/run-123/model") == "udf-ok"
    assert captured == [{"MLFLOW_GCP_ENDPOINT_OVERRIDE": "https://127.0.0.1:8443"}]
