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

import concurrent.futures
import importlib.abc
import importlib.machinery
import inspect
import logging
import os
import subprocess
import sys
import threading
import types
import unittest.mock
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import pytest
from mlflow.exceptions import MlflowException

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


def _make_patched_pyfunc(udf: Any) -> types.ModuleType:
    fake_mod = types.ModuleType("mlflow.pyfunc")
    fake_mod.spark_udf = udf  # type: ignore[attr-defined]
    hooks.patch_pyfunc(fake_mod)
    return fake_mod


def _make_capturing_pyfunc() -> tuple[types.ModuleType, list[dict[str, str] | None]]:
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

    return _make_patched_pyfunc(fake_udf), captured


def _run_python_subprocess(
    script: str,
    *,
    extra_env: dict[str, str] | None = None,
    pythonpath_prefix: Path | None = None,
) -> str:
    pythonpath = (
        f"{pythonpath_prefix}{os.pathsep}{_REPO_ROOT}"
        if pythonpath_prefix is not None
        else _REPO_ROOT
    )
    env = {**os.environ, **(extra_env or {}), "PYTHONPATH": pythonpath}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
        env=env,
    )
    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# 1. Cold-Import Isolation
# ---------------------------------------------------------------------------


def test_cold_import_isolation() -> None:
    out = _run_python_subprocess(
        "import sys; "
        "import google_cloud_managed_mlflow; "
        "from google_cloud_managed_mlflow.spark import install_spark_hooks; "
        "install_spark_hooks(); "
        "assert 'mlflow' not in sys.modules, 'mlflow was eagerly imported'; "
        "assert 'pyspark' not in sys.modules, 'pyspark was eagerly imported'; "
        "print('OK')"
    )
    assert out == "OK"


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

    fake_pyfunc = _make_patched_pyfunc(fake_udf)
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
        f"assert getattr(mlflow.pyfunc.spark_udf, {hooks.PATCH_MARKER!r}, False); "
        "print('OK')"
    )
    assert _run_python_subprocess(script) == "OK"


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
        unittest.mock.patch(
            "google_cloud_managed_mlflow.tracking_store."
            "ensure_tracking_store_registered"
        ),
        unittest.mock.patch(
            "google_cloud_managed_mlflow.gcs_artifact_repo.GcpGCSArtifactRepository",
            return_value=unittest.mock.MagicMock(),
        ),
        unittest.mock.patch("mlflow.MlflowClient", return_value=fake_client),
    ):
        repo = GcpModelsArtifactRepository("models:/m-123")
        assert repo.is_logged_model_uri is True
        mock_install.assert_called_once()


def _write_entry_points_dist_info(tmp_path: Path) -> None:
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


def test_models_artifact_repo_registered_model_installs_spark_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google_cloud_managed_mlflow.models_artifact_repo import (
        GcpModelsArtifactRepository,
    )

    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)
    fake_client = unittest.mock.MagicMock()
    fake_client.get_model_version_download_uri.return_value = (
        "gs://my-bucket/models/my-model/1/artifacts"
    )
    with (
        unittest.mock.patch(
            "google_cloud_managed_mlflow.spark.install_spark_hooks"
        ) as mock_install,
        unittest.mock.patch(
            "google_cloud_managed_mlflow.registry_store."
            "ensure_registry_store_registered"
        ),
        unittest.mock.patch(
            "google_cloud_managed_mlflow.tracking_store."
            "ensure_tracking_store_registered"
        ),
        unittest.mock.patch("mlflow.MlflowClient", return_value=fake_client),
        unittest.mock.patch(
            "mlflow.store.artifact.utils.models.get_model_name_and_version",
            return_value=("my-model", "1"),
        ),
        unittest.mock.patch(
            "google_cloud_managed_mlflow.gcs_artifact_repo."
            "GcpGCSArtifactRepository.for_registered_model",
            return_value=unittest.mock.MagicMock(),
        ),
    ):
        repo = GcpModelsArtifactRepository("models:/my-model@champion")
        assert repo.model_name == "my-model"
        assert repo.model_version == "1"
        mock_install.assert_called_once()


def test_models_artifact_repo_non_gcp_skips_install_spark_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlflow.store.artifact.models_artifact_repo import ModelsArtifactRepository

    from google_cloud_managed_mlflow.models_artifact_repo import (
        GcpModelsArtifactRepository,
    )

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "sqlite:///reg.db")
    with (
        unittest.mock.patch(
            "google_cloud_managed_mlflow.spark.install_spark_hooks"
        ) as mock_install,
        unittest.mock.patch.object(
            ModelsArtifactRepository, "__init__", return_value=None
        ),
    ):
        GcpModelsArtifactRepository("models:/local-model/1")
        mock_install.assert_not_called()


def test_models_artifact_repo_fail_closed_skips_install_spark_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google_cloud_managed_mlflow.models_artifact_repo import (
        GcpModelsArtifactRepository,
    )

    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_INSECURE_TLS", "true")
    with unittest.mock.patch(
        "google_cloud_managed_mlflow.spark.install_spark_hooks"
    ) as mock_install:
        with pytest.raises(MlflowException, match="MLFLOW_TRACKING_INSECURE_TLS"):
            GcpModelsArtifactRepository("models:/m-123")
        with pytest.raises(MlflowException, match="MLFLOW_TRACKING_INSECURE_TLS"):
            GcpModelsArtifactRepository("models:/my-model/1")
        mock_install.assert_not_called()


def test_cold_subprocess_import_mlflow_pyfunc_first_with_entry_points(
    tmp_path: Path,
) -> None:
    """Importing mlflow.pyfunc cold with entry points patches spark_udf cleanly."""
    _write_entry_points_dist_info(tmp_path)

    script = (
        "import mlflow.pyfunc\n"
        "from google_cloud_managed_mlflow.registry_store import (\n"
        "    ensure_registry_store_registered,\n"
        ")\n"
        "from google_cloud_managed_mlflow.tracking_store import (\n"
        "    ensure_tracking_store_registered,\n"
        ")\n"
        f"assert getattr(mlflow.pyfunc.spark_udf, {hooks.PATCH_MARKER!r}, False)\n"
        "assert ensure_registry_store_registered() is True\n"
        "assert ensure_tracking_store_registered() is True\n"
        "print('COLD_IMPORT_OK')\n"
    )
    out = _run_python_subprocess(
        script,
        extra_env={"MLFLOW_TRACKING_URI": _GCP_TRACKING_URI},
        pythonpath_prefix=tmp_path,
    )
    assert out.splitlines()[-1] == "COLD_IMPORT_OK"


def test_cold_subprocess_from_mlflow_pyfunc_import_spark_udf_with_entry_points(
    tmp_path: Path,
) -> None:
    """`from mlflow.pyfunc import spark_udf` with entry points patches symbol."""
    _write_entry_points_dist_info(tmp_path)

    script = (
        "from mlflow.pyfunc import spark_udf\n"
        f"assert getattr(spark_udf, {hooks.PATCH_MARKER!r}, False)\n"
        "print('FROM_IMPORT_OK')\n"
    )
    out = _run_python_subprocess(
        script,
        extra_env={"MLFLOW_TRACKING_URI": _GCP_TRACKING_URI},
        pythonpath_prefix=tmp_path,
    )
    assert out.splitlines()[-1] == "FROM_IMPORT_OK"


def test_reload_mlflow_pyfunc_keeps_spark_udf_patched() -> None:
    """importlib.reload(mlflow.pyfunc) preserves the spark_udf patch."""
    script = (
        "import importlib\n"
        "import mlflow.pyfunc\n"
        "from google_cloud_managed_mlflow.spark import install_spark_hooks\n"
        "install_spark_hooks()\n"
        f"marker = {hooks.PATCH_MARKER!r}\n"
        "assert getattr(mlflow.pyfunc.spark_udf, marker, False)\n"
        "importlib.reload(mlflow.pyfunc)\n"
        "assert getattr(mlflow.pyfunc.spark_udf, marker, False)\n"
        "print('RELOAD_OK')\n"
    )
    out = _run_python_subprocess(script)
    assert out.splitlines()[-1] == "RELOAD_OK"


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
        f"assert getattr(mlflow.pyfunc.spark_udf, {hooks.PATCH_MARKER!r}, False)\n"
        "print('PRE_MLFLOW_OK')\n"
    )
    out = _run_python_subprocess(script)
    assert out.splitlines()[-1] == "PRE_MLFLOW_OK"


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

    fake_pyfunc, captured = _make_capturing_pyfunc()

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

    fake_mod, captured = _make_capturing_pyfunc()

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
    fake_mod, captured = _make_capturing_pyfunc()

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

    fake_mod, captured = _make_capturing_pyfunc()

    assert fake_mod.spark_udf(None, "runs:/run-123/model") == "udf-ok"
    assert captured == [{"MLFLOW_GCP_ENDPOINT_OVERRIDE": "https://127.0.0.1:8443"}]


def test_pyfunc_spark_udf_legacy_signature_without_extra_env_or_kwargs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Older spark_udf without extra_env or **kwargs delegates without TypeError."""
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    called: list[tuple[Any, Any, Any, Any]] = []

    def legacy_udf(
        spark: Any,
        model_uri: Any,
        result_type: Any = None,
        env_manager: Any = None,
    ) -> str:
        called.append((spark, model_uri, result_type, env_manager))
        return "legacy-ok"

    fake_mod = _make_patched_pyfunc(legacy_udf)

    with caplog.at_level(logging.DEBUG, logger=hooks.__name__):
        res = fake_mod.spark_udf("s", "models:/m/1", "double", "local")

    assert res == "legacy-ok"
    assert called == [("s", "models:/m/1", "double", "local")]
    assert "Skipping extra_env injection" in caplog.text


def test_pyfunc_spark_udf_var_kwargs_without_explicit_extra_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom spark_udf without extra_env param but with **kwargs injects cleanly."""
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    captured: list[dict[str, Any]] = []

    def var_kw_udf(spark: Any, model_uri: Any, **kwargs: Any) -> str:
        captured.append(kwargs)
        return "kw-ok"

    fake_mod = _make_patched_pyfunc(var_kw_udf)

    assert fake_mod.spark_udf(None, "models:/m/1", result_type="double") == "kw-ok"
    assert captured[-1] == {
        "result_type": "double",
        "extra_env": {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
    }

    caller_env = types.MappingProxyType({"USER_KEY": "val"})
    assert fake_mod.spark_udf(None, "models:/m/1", extra_env=caller_env) == "kw-ok"
    assert captured[-1] == {
        "extra_env": {
            "USER_KEY": "val",
            "MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI,
        }
    }


@pytest.mark.parametrize("override_val", ["", "   "])
def test_pyfunc_spark_udf_ignores_empty_or_whitespace_endpoint_override(
    monkeypatch: pytest.MonkeyPatch,
    override_val: str,
) -> None:
    _set_gcp_tracking(monkeypatch)
    monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", override_val)

    fake_mod, captured = _make_capturing_pyfunc()

    # Without GCP registry, extra_env remains None
    fake_mod.spark_udf(None, "runs:/r1/m")
    assert captured[-1] is None

    # With GCP registry, only MLFLOW_REGISTRY_URI is injected
    _set_gcp_registry(monkeypatch)
    fake_mod.spark_udf(None, "models:/m/1")
    assert captured[-1] == {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI}


def test_pyfunc_spark_udf_endpoint_override_valid_space_trimmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Space-padded valid override normalizes and injects without trailing spaces."""
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)
    fake_mod, captured = _make_capturing_pyfunc()

    monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", "  https://127.0.0.1:8443  ")
    fake_mod.spark_udf(None, "models:/m/1")
    assert captured[-1] == {
        "MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI,
        "MLFLOW_GCP_ENDPOINT_OVERRIDE": "https://127.0.0.1:8443",
    }


@pytest.mark.parametrize(
    "invalid_override",
    ["\nhttps://127.0.0.1:8443\n", "not-a-url", "http://example.com"],
)
def test_pyfunc_spark_udf_endpoint_override_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
    invalid_override: str,
) -> None:
    """Control-char, malformed, and non-loopback HTTP overrides are not injected."""
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)
    fake_mod, captured = _make_capturing_pyfunc()

    monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", invalid_override)
    fake_mod.spark_udf(None, "models:/m/1")
    assert captured[-1] == {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI}


def test_pyfunc_spark_udf_mapping_proxy_extra_env_no_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    fake_mod, captured = _make_capturing_pyfunc()

    backing = {"FOO": "bar"}
    proxy = types.MappingProxyType(backing)
    assert fake_mod.spark_udf(None, "models:/m/1", extra_env=proxy) == "udf-ok"
    assert backing == {"FOO": "bar"}
    assert captured[-1] == {
        "FOO": "bar",
        "MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI,
    }


def test_pyfunc_spark_udf_non_mapping_extra_env_delegates_native_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    received: list[Any] = []

    def strict_udf(
        spark: Any,
        model_uri: Any,
        result_type: Any = None,
        extra_env: Any = None,
    ) -> str:
        received.append(extra_env)
        raise ValueError("native invalid extra_env")

    fake_mod = _make_patched_pyfunc(strict_udf)
    with pytest.raises(ValueError, match="native invalid extra_env"):
        fake_mod.spark_udf(None, "models:/m/1", extra_env=123)
    assert received[-1] == 123


def test_pyfunc_spark_udf_invalid_args_delegate_native_type_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    def strict_udf(
        spark: Any,
        model_uri: Any,
        result_type: Any = None,
        extra_env: Any = None,
    ) -> str:
        return "ok"

    fake_mod = _make_patched_pyfunc(strict_udf)

    with pytest.raises(
        TypeError,
        match=r"strict_udf\(\) got an unexpected keyword argument 'unknown_kwarg'",
    ):
        fake_mod.spark_udf(None, "models:/m/1", unknown_kwarg=True)

    with pytest.raises(
        TypeError,
        match=r"strict_udf\(\) got multiple values for argument 'extra_env'",
    ):
        fake_mod.spark_udf(
            None, "models:/m/1", "double", {"A": "1"}, extra_env={"B": "2"}
        )

    with pytest.raises(
        TypeError,
        match=r"strict_udf\(\) missing 1 required positional argument: 'model_uri'",
    ):
        fake_mod.spark_udf(None)


def test_pyfunc_spark_udf_var_kwargs_non_mapping_extra_env_delegates_native_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    received_kw: list[Any] = []

    def var_kw_udf(spark: Any, model_uri: Any, **kwargs: Any) -> str:
        received_kw.append(kwargs.get("extra_env"))
        raise ValueError("native kw invalid extra_env")

    fake_kw_mod = _make_patched_pyfunc(var_kw_udf)
    with pytest.raises(ValueError, match="native kw invalid extra_env"):
        fake_kw_mod.spark_udf(None, "models:/m/1", extra_env=123)
    assert received_kw[-1] == 123


def test_pyfunc_spark_udf_alternate_leading_param_names_by_keyword(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrapper forwards keyword-passed leading args with alternate param names."""
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    observed: list[tuple[Any, Any, Any]] = []

    def alt_udf(session: Any, uri: Any, extra_env: Any = None) -> str:
        observed.append((session, uri, extra_env))
        return "alt-ok"

    fake_mod = _make_patched_pyfunc(alt_udf)
    assert fake_mod.spark_udf(session="s", uri="models:/m/1") == "alt-ok"
    assert observed == [
        ("s", "models:/m/1", {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI})
    ]


def test_pyfunc_spark_udf_positional_extra_env_none_and_dict_without_registry_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    fake_mod, captured = _make_capturing_pyfunc()

    # Positional extra_env=None
    fake_mod.spark_udf(None, "models:/m/1", None, None, None, None)
    assert captured[-1] == {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI}

    # Positional extra_env={"A": "1"} without MLFLOW_REGISTRY_URI
    caller_dict = {"A": "1"}
    fake_mod.spark_udf(None, "models:/m/1", None, None, None, caller_dict)
    assert caller_dict == {"A": "1"}
    assert captured[-1] == {"A": "1", "MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI}


def test_pyfunc_spark_udf_reverse_hybrid_gcp_tracking_explicit_non_gcp_registry() -> (
    None
):
    """GCP tracking + non-GCP registry URI does not inject MLFLOW_REGISTRY_URI."""
    mlflow.set_tracking_uri(_GCP_TRACKING_URI)
    mlflow.set_registry_uri("sqlite:///reg.db")

    fake_mod, captured = _make_capturing_pyfunc()

    assert fake_mod.spark_udf(None, "models:/m/1") == "udf-ok"
    assert captured == [None]


def test_pyfunc_spark_udf_programmatic_hybrid_local_tracking_gcp_registry() -> None:
    """Programmatic file:// tracking + GCP registry injects MLFLOW_REGISTRY_URI."""
    mlflow.set_tracking_uri("file:///tmp")
    mlflow.set_registry_uri(_GCP_REGISTRY_URI)

    fake_mod, captured = _make_capturing_pyfunc()

    assert fake_mod.spark_udf(None, "models:/m/1") == "udf-ok"
    assert captured == [{"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI}]


def test_multithreaded_concurrent_cold_install_spark_hooks() -> None:
    """16 concurrent cold install_spark_hooks() calls install 1 finder & 1 callback."""
    hooks.reset_spark_hooks_for_testing()
    barrier = threading.Barrier(16)

    def worker(_idx: int) -> None:
        barrier.wait(timeout=10)
        install_spark_hooks()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
            list(executor.map(worker, range(16)))

        assert (
            sum(
                1
                for finder in sys.meta_path
                if isinstance(finder, hooks._PostImportFinder)
            )
            == 1
        )
        assert hooks._HOOKS.get("mlflow.pyfunc") == [hooks.patch_pyfunc]
    finally:
        hooks.reset_spark_hooks_for_testing()
        install_spark_hooks()


def test_multithreaded_concurrent_patch_install_and_spark_udf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """16 concurrent threads calling install/patch/spark_udf produce wrap depth 1."""
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    call_count = 0
    count_lock = threading.Lock()

    def fake_udf(
        spark: Any,
        model_uri: Any,
        extra_env: dict[str, str] | None = None,
    ) -> dict[str, str] | None:
        nonlocal call_count
        with count_lock:
            call_count += 1
        return extra_env

    fake_mod = types.ModuleType("mlflow.pyfunc")
    fake_mod.spark_udf = fake_udf  # type: ignore[attr-defined]

    patch_barrier = threading.Barrier(16)
    orig_build = hooks._build_spark_udf_wrapper

    def synchronized_build(original_udf: Any, udf_signature: inspect.Signature) -> Any:
        wrapper = orig_build(original_udf, udf_signature)
        if original_udf is fake_udf:
            patch_barrier.wait(timeout=10)
        return wrapper

    monkeypatch.setattr(hooks, "_build_spark_udf_wrapper", synchronized_build)

    orig_patch_attr = hooks.patch_attr
    patch_results: list[bool] = []
    patch_results_lock = threading.Lock()

    def spy_patch_attr(target: Any, attr: str, wrapper: Any, original: Any) -> bool:
        patched = orig_patch_attr(target, attr, wrapper, original)
        with patch_results_lock:
            patch_results.append(patched)
        return patched

    monkeypatch.setattr(hooks, "patch_attr", spy_patch_attr)

    def worker(_idx: int) -> dict[str, str] | None:
        install_spark_hooks()
        hooks.patch_pyfunc(fake_mod)
        result: dict[str, str] | None = fake_mod.spark_udf(None, "models:/m/1")
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        results = list(executor.map(worker, range(16)))

    assert call_count == 16
    assert all(res == {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI} for res in results)
    assert len(patch_results) == 16
    assert patch_results.count(True) == 1
    assert (
        sum(
            1
            for target, attr, _ in hooks._APPLIED_PATCHES
            if target is fake_mod and attr == "spark_udf"
        )
        == 1
    )

    depth = 0
    fn: Any = fake_mod.spark_udf
    while hasattr(fn, "__wrapped__"):
        depth += 1
        fn = fn.__wrapped__
    assert depth == 1
    assert fn is fake_udf
