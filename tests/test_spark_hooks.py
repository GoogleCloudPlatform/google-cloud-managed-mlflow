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
import importlib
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

from google_cloud_managed_mlflow._validation import get_matching_endpoint_override
from google_cloud_managed_mlflow.spark import hooks, install_spark_hooks
from google_cloud_managed_mlflow.uri import is_gcp_context, resolve_managed_uris

_GCP_TRACKING_URI = (
    "https://mlflow.googleapis.com/v1/projects/my-project"
    "/locations/us-central1/namespaces/my-namespace"
)
_GCP_REGISTRY_URI = (
    "https://mlflow.googleapis.com/v1/projects/my-project"
    "/locations/us-central1/registries/my-registry"
)
_OVERRIDE_ORIGIN = "https://127.0.0.1:8443"
_OVERRIDE_TRACKING_URI = (
    f"{_OVERRIDE_ORIGIN}/v1/projects/my-project"
    "/locations/us-central1/namespaces/my-namespace"
)
_OVERRIDE_REGISTRY_URI = (
    f"{_OVERRIDE_ORIGIN}/v1/projects/my-project"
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


# ---------------------------------------------------------------------------
# 1. Cold-Subprocess Isolation & Entry-Point Wiring (5 focused tests)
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


# ---------------------------------------------------------------------------
# 2. In-Process Bootstrap Paths & Entry-Point Independence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bootstrap_fn",
    [
        lambda: __import__(
            "google_cloud_managed_mlflow.tracking_store",
            fromlist=["build_tracking_store"],
        ).build_tracking_store(_GCP_TRACKING_URI),
        lambda: __import__(
            "google_cloud_managed_mlflow.tracking_store",
            fromlist=["ensure_tracking_store_registered"],
        ).ensure_tracking_store_registered(),
        lambda: __import__(
            "google_cloud_managed_mlflow.registry_store",
            fromlist=["build_registry_store"],
        ).build_registry_store(_GCP_REGISTRY_URI),
        lambda: __import__(
            "google_cloud_managed_mlflow.registry_store",
            fromlist=["ensure_registry_store_registered"],
        ).ensure_registry_store_registered(),
        lambda: (
            __import__(
                "google_cloud_managed_mlflow.auth",
                fromlist=["GoogleCloudAuthProvider"],
            )
            .GoogleCloudAuthProvider()
            .get_auth()
        ),
    ],
    ids=[
        "build_tracking_store",
        "ensure_tracking_store_registered",
        "build_registry_store",
        "ensure_registry_store_registered",
        "GoogleCloudAuthProvider.get_auth",
    ],
)
def test_bootstrap_paths_install_and_patch_in_process(bootstrap_fn: Any) -> None:
    hooks.reset_spark_hooks_for_testing()
    assert not hooks.hooks_installed()
    assert not hooks.is_patched(mlflow.pyfunc.spark_udf)

    bootstrap_fn()

    assert hooks.hooks_installed()
    assert hooks.is_patched(mlflow.pyfunc.spark_udf)


def test_gcs_artifact_repo_gcp_vs_non_gcp_and_already_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google_cloud_managed_mlflow.gcs_artifact_repo import (
        GcpGCSArtifactRepository,
    )

    # Non-GCP context with hooks reset does NOT install Spark hooks
    hooks.reset_spark_hooks_for_testing()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    GcpGCSArtifactRepository("gs://my-bucket/artifacts")
    assert not hooks.hooks_installed()

    # GCP context with hooks reset DOES install Spark hooks
    _set_gcp_tracking(monkeypatch)
    GcpGCSArtifactRepository("gs://my-bucket/artifacts")
    assert hooks.hooks_installed()
    assert hooks.is_patched(mlflow.pyfunc.spark_udf)

    # Subsequent calls skip is_gcp_context() once hooks are installed
    with unittest.mock.patch(
        "google_cloud_managed_mlflow.uri.is_gcp_context",
        side_effect=AssertionError("is_gcp_context should be skipped"),
    ):
        GcpGCSArtifactRepository("gs://my-bucket/artifacts")


def test_models_artifact_repo_logged_model_installs_spark_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google_cloud_managed_mlflow.models_artifact_repo import (
        GcpModelsArtifactRepository,
    )

    hooks.reset_spark_hooks_for_testing()
    assert not hooks.hooks_installed()

    _set_gcp_tracking(monkeypatch)
    fake_client = unittest.mock.MagicMock()
    fake_client.get_logged_model.return_value.artifact_location = (
        "gs://my-bucket/models/m-123/artifacts"
    )
    with (
        unittest.mock.patch(
            "google_cloud_managed_mlflow.gcs_artifact_repo.GcpGCSArtifactRepository",
            return_value=unittest.mock.MagicMock(),
        ),
        unittest.mock.patch("mlflow.MlflowClient", return_value=fake_client),
    ):
        repo = GcpModelsArtifactRepository("models:/m-123")
        assert repo.is_logged_model_uri is True
        assert hooks.hooks_installed()
        assert hooks.is_patched(mlflow.pyfunc.spark_udf)


def test_models_artifact_repo_registered_model_installs_spark_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google_cloud_managed_mlflow.models_artifact_repo import (
        GcpModelsArtifactRepository,
    )

    hooks.reset_spark_hooks_for_testing()
    assert not hooks.hooks_installed()

    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)
    fake_client = unittest.mock.MagicMock()
    fake_client.get_model_version_download_uri.return_value = (
        "gs://my-bucket/models/my-model/1/artifacts"
    )
    with (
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
        assert hooks.hooks_installed()
        assert hooks.is_patched(mlflow.pyfunc.spark_udf)


def test_models_artifact_repo_non_gcp_skips_registry_import_and_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlflow.store.artifact.models_artifact_repo import ModelsArtifactRepository

    from google_cloud_managed_mlflow.models_artifact_repo import (
        GcpModelsArtifactRepository,
    )

    hooks.reset_spark_hooks_for_testing()
    monkeypatch.delitem(
        sys.modules, "google_cloud_managed_mlflow.registry_store", raising=False
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "sqlite:///reg.db")
    with unittest.mock.patch.object(
        ModelsArtifactRepository, "__init__", return_value=None
    ):
        GcpModelsArtifactRepository("models:/local-model/1")
    assert "google_cloud_managed_mlflow.registry_store" not in sys.modules
    assert not hooks.hooks_installed()


def test_models_artifact_repo_fail_closed_skips_install_spark_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google_cloud_managed_mlflow.models_artifact_repo import (
        GcpModelsArtifactRepository,
    )

    hooks.reset_spark_hooks_for_testing()
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_INSECURE_TLS", "true")

    with pytest.raises(MlflowException, match="MLFLOW_TRACKING_INSECURE_TLS"):
        GcpModelsArtifactRepository("models:/m-123")
    with pytest.raises(MlflowException, match="MLFLOW_TRACKING_INSECURE_TLS"):
        GcpModelsArtifactRepository("models:/my-model/1")
    assert not hooks.hooks_installed()


# ---------------------------------------------------------------------------
# 3. Post-Import Finder, Coexistence, Idempotency, & Resilience
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("peer_index", [0, 1])
def test_peer_delegating_finder_coexistence_no_recursion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    peer_index: int,
) -> None:
    """Coexists with a peer delegating MetaPathFinder at index 0 or 1."""
    mod_name = f"_spark_hooks_peer_test_mod_{peer_index}"
    (tmp_path / f"{mod_name}.py").write_text("VALUE = 42\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    events: list[str] = []

    class _PeerLoader(importlib.abc.Loader):
        def __init__(self, inner: importlib.abc.Loader) -> None:
            self._inner = inner

        def create_module(
            self, spec: importlib.machinery.ModuleSpec
        ) -> types.ModuleType | None:
            create = getattr(self._inner, "create_module", None)
            return create(spec) if callable(create) else None

        def exec_module(self, module: types.ModuleType) -> None:
            self._inner.exec_module(module)
            events.append(f"peer:{module.VALUE}")

    class _PeerDelegatingFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any,
            target: types.ModuleType | None = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname != mod_name:
                return None
            for finder in tuple(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec: importlib.machinery.ModuleSpec | None = find_spec(
                    fullname, path, target
                )
                if spec is not None and spec.loader is not None:
                    spec.loader = _PeerLoader(spec.loader)
                    return spec
            return None

    hooks.reset_spark_hooks_for_testing()
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(hooks, "_HOOKS", dict(hooks._HOOKS))

    peer_finder = _PeerDelegatingFinder()
    our_finder = hooks._PostImportFinder()
    with hooks._HOOK_LOCK:
        hooks._HOOKS[mod_name] = [lambda m: events.append(f"ours:{m.VALUE}")]
        hooks._HOOK_TARGETS = frozenset(hooks._HOOKS)
        hooks._FINDER_INSTALLED = True

    if peer_index == 0:
        sys.meta_path.insert(0, our_finder)
        sys.meta_path.insert(0, peer_finder)
    else:
        sys.meta_path.insert(0, peer_finder)
        sys.meta_path.insert(0, our_finder)

    try:
        mod = importlib.import_module(mod_name)
        assert mod.VALUE == 42
        assert set(events) == {"peer:42", "ours:42"}
    finally:
        sys.modules.pop(mod_name, None)


def test_post_import_finder_skips_double_wrap_and_untargeted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hooks.reset_spark_hooks_for_testing()
    install_spark_hooks()
    finder = next(f for f in sys.meta_path if isinstance(f, hooks._PostImportFinder))

    # Fast-path returns None for untargeted module names
    assert finder.find_spec("unrelated.module", None) is None

    # Does not double-wrap an already wrapped _PostImportLoader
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

    monkeypatch.setattr(sys, "meta_path", [finder, _CachingFinder()])
    assert finder.find_spec("mlflow.pyfunc", None) is fake_spec
    assert fake_spec.loader is wrapped_loader


def test_run_hook_safely_and_install_resilience(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = types.ModuleType("dummy_mod")

    def broken_hook(_module: types.ModuleType) -> None:
        raise RuntimeError("upstream symbol drift")

    with caplog.at_level(logging.WARNING, logger=hooks.__name__):
        hooks._run_hook_safely(broken_hook, mod)
    assert "broken_hook" in caplog.text
    assert "dummy_mod" in caplog.text

    # install_spark_hooks swallows internal errors gracefully
    hooks.reset_spark_hooks_for_testing()
    caplog.clear()
    broken_when_imported = unittest.mock.MagicMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr(hooks, "when_imported", broken_when_imported)
    with caplog.at_level(logging.DEBUG, logger=hooks.__name__):
        install_spark_hooks()
    broken_when_imported.assert_called_once_with("mlflow.pyfunc", hooks.patch_pyfunc)
    assert not hooks.hooks_installed()
    assert "Failed to install Spark hooks" in caplog.text


def test_patch_hooks_are_idempotent_and_reset_restores() -> None:
    first_udf = mlflow.pyfunc.spark_udf

    install_spark_hooks()
    hooks.patch_pyfunc(mlflow.pyfunc)
    assert mlflow.pyfunc.spark_udf is first_udf
    assert not hooks.is_patched(getattr(first_udf, "__wrapped__", None))

    # Missing or non-callable spark_udf is a no-op
    no_udf_mod = types.ModuleType("no_udf")
    hooks.patch_pyfunc(no_udf_mod)

    hooks.reset_spark_hooks_for_testing()
    assert not hooks.is_patched(mlflow.pyfunc.spark_udf)
    assert not hooks.hooks_installed()

    install_spark_hooks()
    assert hooks.is_patched(mlflow.pyfunc.spark_udf)


def test_when_imported_no_redundant_frozenset_on_duplicate() -> None:
    """Duplicate (fullname, callback) preserves _HOOK_TARGETS and _REGISTERED_HOOKS."""
    hooks.reset_spark_hooks_for_testing()
    mod_name = "_spark_hooks_dedup_target"

    def _cb(_mod: types.ModuleType) -> None:
        pass

    hooks.when_imported(mod_name, _cb)
    first_targets = hooks._HOOK_TARGETS
    first_registered = hooks._REGISTERED_HOOKS
    hooks.when_imported(mod_name, _cb)
    assert len(hooks._HOOKS[mod_name]) == 1
    assert hooks._HOOK_TARGETS is first_targets
    assert hooks._REGISTERED_HOOKS is first_registered


def test_install_spark_hooks_unrelated_registration_does_not_skip_install() -> None:
    """Unrelated when_imported() leaves hooks_installed() False and does not skip."""
    hooks.reset_spark_hooks_for_testing()
    hooks.when_imported("_spark_hooks_unrelated_mod", lambda _m: None)
    assert not hooks.hooks_installed()

    with unittest.mock.patch.object(
        hooks, "when_imported", wraps=hooks.when_imported
    ) as spy_when:
        install_spark_hooks()
        spy_when.assert_has_calls(
            [
                unittest.mock.call("mlflow.pyfunc", hooks.patch_pyfunc),
                unittest.mock.call("mlflow.spark", hooks.patch_spark),
            ]
        )
        assert spy_when.call_count == 2
    assert hooks.hooks_installed()
    assert hooks.is_patched(mlflow.pyfunc.spark_udf)


def test_install_spark_hooks_fast_path_when_settled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated install_spark_hooks() takes lock-free fast path when settled."""
    install_spark_hooks()
    assert hooks.hooks_installed()
    assert hooks.is_patched(mlflow.pyfunc.spark_udf)

    with unittest.mock.patch.object(hooks, "when_imported") as mock_when:
        install_spark_hooks()
        mock_when.assert_not_called()

    monkeypatch.delitem(sys.modules, "mlflow.pyfunc")
    with unittest.mock.patch.object(hooks, "when_imported") as mock_when:
        install_spark_hooks()
        mock_when.assert_not_called()


def test_install_spark_hooks_falls_through_for_unpatched_pyfunc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast path falls through if mlflow.pyfunc has an unpatched spark_udf."""
    install_spark_hooks()
    fake_pyfunc = types.ModuleType("mlflow.pyfunc")
    fake_pyfunc.spark_udf = lambda *_a, **_kw: "unpatched"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlflow.pyfunc", fake_pyfunc)

    with unittest.mock.patch.object(
        hooks, "when_imported", wraps=hooks.when_imported
    ) as spy_fallthrough:
        install_spark_hooks()
        spy_fallthrough.assert_has_calls(
            [
                unittest.mock.call("mlflow.pyfunc", hooks.patch_pyfunc),
                unittest.mock.call("mlflow.spark", hooks.patch_spark),
            ]
        )
        assert spy_fallthrough.call_count == 2
    assert hooks.is_patched(fake_pyfunc.spark_udf)


def test_post_import_finder_skips_legacy_load_module_only_loader(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy loaders implementing only load_module() import without AttributeError."""
    mod_name = "_spark_hooks_legacy_load_module_only"

    class _LegacyLoader(importlib.abc.Loader):
        def load_module(self, fullname: str) -> types.ModuleType:
            mod = sys.modules.setdefault(fullname, types.ModuleType(fullname))
            mod.__loader__ = self
            mod.LEGACY_VALUE = 99  # type: ignore[attr-defined]
            return mod

    class _LegacyFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any,
            target: types.ModuleType | None = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname == mod_name:
                return importlib.machinery.ModuleSpec(fullname, _LegacyLoader())
            return None

    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    hooks.reset_spark_hooks_for_testing()
    install_spark_hooks()
    sys.meta_path.insert(1, _LegacyFinder())

    invoked: list[types.ModuleType] = []
    hooks.when_imported(mod_name, invoked.append)
    with caplog.at_level(logging.DEBUG, logger=hooks.__name__):
        imported = importlib.import_module(mod_name)
    assert imported.LEGACY_VALUE == 99
    assert invoked == []
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.DEBUG
    assert "does not implement exec_module" in caplog.records[0].message
    assert mod_name in caplog.records[0].message


@pytest.mark.parametrize(
    ("mod_name", "spark_udf_attr", "has_attr", "expected_type"),
    [
        ("no_udf_debug", None, False, "NoneType"),
        ("str_udf_debug", "not-a-func", True, "str"),
    ],
)
def test_patch_pyfunc_logs_debug_when_spark_udf_not_callable(
    caplog: pytest.LogCaptureFixture,
    mod_name: str,
    spark_udf_attr: Any,
    has_attr: bool,
    expected_type: str,
) -> None:
    """patch_pyfunc logs DEBUG when spark_udf is missing or non-callable."""
    mod = types.ModuleType(mod_name)
    if has_attr:
        mod.spark_udf = spark_udf_attr  # type: ignore[attr-defined]
    with caplog.at_level(logging.DEBUG, logger=hooks.__name__):
        hooks.patch_pyfunc(mod)
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.DEBUG
    assert mod_name in caplog.records[0].message
    assert f"{expected_type} (not callable)" in caplog.records[0].message


def test_patch_pyfunc_silent_when_already_patched(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """patch_pyfunc emits no debug log when spark_udf is already patched."""
    patched_mod = _make_patched_pyfunc(lambda *_a, **_kw: "ok")
    with caplog.at_level(logging.DEBUG, logger=hooks.__name__):
        hooks.patch_pyfunc(patched_mod)
    assert caplog.records == []


# ---------------------------------------------------------------------------
# 4. URI Context Resolution & Regression Tests
# ---------------------------------------------------------------------------


def test_disconnected_spark_context_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disconnected Spark Connect context_fn raising RuntimeError never crashes."""
    import mlflow.tracking._model_registry.utils as mr_utils

    def _broken_ctx() -> str:
        raise RuntimeError("Spark Connect session disconnected")

    monkeypatch.setattr(
        mr_utils, "_get_registry_uri_from_context", _broken_ctx, raising=False
    )

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    res_local = resolve_managed_uris()
    assert res_local == ("http://localhost:5000", "http://localhost:5000", False)
    assert is_gcp_context() is False

    _set_gcp_tracking(monkeypatch)
    res_gcp = resolve_managed_uris()
    assert res_gcp == (_GCP_TRACKING_URI, _GCP_TRACKING_URI, True)
    assert is_gcp_context() is True


def test_set_registry_uri_empty_string_does_not_leak_stale_env_var() -> None:
    """mlflow.set_registry_uri('') overrides stale MLFLOW_REGISTRY_URI env var."""
    mlflow.set_tracking_uri(_GCP_TRACKING_URI)
    mlflow.set_registry_uri(_GCP_REGISTRY_URI)
    assert os.environ.get("MLFLOW_REGISTRY_URI") == _GCP_REGISTRY_URI

    mlflow.set_registry_uri("")
    res = resolve_managed_uris(tracking_uri="http://localhost:5000")
    assert res == ("http://localhost:5000", "http://localhost:5000", False)
    assert is_gcp_context(tracking_uri="http://localhost:5000") is False


@pytest.mark.parametrize(
    ("tracking_uri", "registry_uri", "use_env", "expected_env"),
    [
        pytest.param(
            "http://localhost:5000",
            None,
            True,
            None,
            id="non-gcp-http",
        ),
        pytest.param(
            "sqlite:///tmp.db",
            None,
            True,
            None,
            id="non-gcp-sqlite",
        ),
        pytest.param(
            "http://localhost:5000",
            _GCP_REGISTRY_URI,
            True,
            {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
            id="hybrid-env-local-tracking-gcp-registry",
        ),
        pytest.param(
            "file:///tmp",
            _GCP_REGISTRY_URI,
            False,
            {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
            id="hybrid-programmatic-local-tracking-gcp-registry",
        ),
        pytest.param(
            _GCP_TRACKING_URI,
            None,
            True,
            None,
            id="gcp-tracking-only",
        ),
        pytest.param(
            _GCP_TRACKING_URI,
            "sqlite:///reg.db",
            False,
            None,
            id="reverse-hybrid-gcp-tracking-local-registry",
        ),
        pytest.param(
            _GCP_TRACKING_URI,
            _GCP_REGISTRY_URI,
            True,
            {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
            id="full-gcp",
        ),
    ],
)
def test_hybrid_tracking_and_registry_matrix(
    monkeypatch: pytest.MonkeyPatch,
    tracking_uri: str,
    registry_uri: str | None,
    use_env: bool,
    expected_env: dict[str, str] | None,
) -> None:
    if use_env:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
        if registry_uri is not None:
            monkeypatch.setenv("MLFLOW_REGISTRY_URI", registry_uri)
    else:
        mlflow.set_tracking_uri(tracking_uri)
        if registry_uri is not None:
            mlflow.set_registry_uri(registry_uri)

    fake_pyfunc, captured = _make_capturing_pyfunc()
    assert fake_pyfunc.spark_udf(None, "models:/my-model/1") == "udf-ok"
    assert "MLFLOW_TRACKING_AUTH" not in os.environ
    assert captured == [expected_env]


# ---------------------------------------------------------------------------
# 5. Endpoint Override Scoping & Extra-Env Merging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("override_val", "tracking_uri", "registry_uri", "expected_override"),
    [
        pytest.param(
            "",
            _GCP_TRACKING_URI,
            "",
            "",
            id="empty-no-registry",
        ),
        pytest.param(
            "",
            _GCP_TRACKING_URI,
            _GCP_REGISTRY_URI,
            "",
            id="empty-with-registry",
        ),
        pytest.param(
            "   ",
            _GCP_TRACKING_URI,
            _GCP_REGISTRY_URI,
            "",
            id="whitespace-only",
        ),
        pytest.param(
            f"  {_OVERRIDE_ORIGIN}  ",
            _OVERRIDE_TRACKING_URI,
            _OVERRIDE_REGISTRY_URI,
            _OVERRIDE_ORIGIN,
            id="space-trimmed-match",
        ),
        pytest.param(
            f"\n{_OVERRIDE_ORIGIN}\n",
            _GCP_TRACKING_URI,
            _GCP_REGISTRY_URI,
            "",
            id="control-chars-rejected",
        ),
        pytest.param(
            "not-a-url",
            _GCP_TRACKING_URI,
            _GCP_REGISTRY_URI,
            "",
            id="malformed-rejected",
        ),
        pytest.param(
            "http://example.com",
            _GCP_TRACKING_URI,
            _GCP_REGISTRY_URI,
            "",
            id="non-loopback-http-rejected",
        ),
        pytest.param(
            _OVERRIDE_ORIGIN,
            _GCP_TRACKING_URI,
            _GCP_REGISTRY_URI,
            "",
            id="unrelated-override-not-forwarded",
        ),
        pytest.param(
            _OVERRIDE_ORIGIN,
            _OVERRIDE_TRACKING_URI,
            "",
            _OVERRIDE_ORIGIN,
            id="matches-tracking-without-registry",
        ),
        pytest.param(
            _OVERRIDE_ORIGIN,
            _GCP_TRACKING_URI,
            _OVERRIDE_REGISTRY_URI,
            _OVERRIDE_ORIGIN,
            id="matches-registry-only",
        ),
    ],
)
def test_endpoint_override_validation_and_origin_scoping(
    monkeypatch: pytest.MonkeyPatch,
    override_val: str,
    tracking_uri: str,
    registry_uri: str,
    expected_override: str,
) -> None:
    monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", override_val)
    assert (
        get_matching_endpoint_override(tracking_uri, registry_uri) == expected_override
    )

    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    if registry_uri:
        monkeypatch.setenv("MLFLOW_REGISTRY_URI", registry_uri)

    fake_mod, captured = _make_capturing_pyfunc()
    assert fake_mod.spark_udf(None, "models:/m/1") == "udf-ok"

    expected_dict: dict[str, str] = {}
    if registry_uri:
        expected_dict["MLFLOW_REGISTRY_URI"] = registry_uri
    if expected_override:
        expected_dict["MLFLOW_GCP_ENDPOINT_OVERRIDE"] = expected_override
    assert captured == ([expected_dict] if expected_dict else [None])


@pytest.mark.parametrize(
    ("call_style", "extra_env_arg", "expected_captured"),
    [
        pytest.param(
            "none",
            None,
            {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
            id="no-extra-env",
        ),
        pytest.param(
            "kw",
            {"CUSTOM_VAR": "123"},
            {"CUSTOM_VAR": "123", "MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
            id="kw-dict-preserves-caller-keys",
        ),
        pytest.param(
            "kw",
            types.MappingProxyType({"FOO": "bar"}),
            {"FOO": "bar", "MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
            id="kw-mapping-proxy",
        ),
        pytest.param(
            "pos",
            None,
            {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
            id="pos-none",
        ),
        pytest.param(
            "pos",
            {"A": "1"},
            {"A": "1", "MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
            id="pos-dict-without-registry-key",
        ),
        pytest.param(
            "pos",
            {
                "MLFLOW_REGISTRY_URI": (
                    "https://mlflow.googleapis.com/v1/projects/other-project"
                    "/locations/us-central1/registries/other-reg"
                ),
                "FOO": "bar",
            },
            {
                "MLFLOW_REGISTRY_URI": (
                    "https://mlflow.googleapis.com/v1/projects/other-project"
                    "/locations/us-central1/registries/other-reg"
                ),
                "FOO": "bar",
            },
            id="pos-preserves-explicit-registry-key",
        ),
    ],
)
def test_pyfunc_spark_udf_extra_env_merging(
    monkeypatch: pytest.MonkeyPatch,
    call_style: str,
    extra_env_arg: Any,
    expected_captured: dict[str, str],
) -> None:
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    snapshot = dict(extra_env_arg) if extra_env_arg is not None else None
    fake_mod, captured = _make_capturing_pyfunc()

    if call_style == "none":
        res = fake_mod.spark_udf(None, "models:/my-model@champion")
    elif call_style == "kw":
        res = fake_mod.spark_udf(
            None, "models:/my-model@champion", extra_env=extra_env_arg
        )
    else:
        res = fake_mod.spark_udf(
            None, "models:/my-model@champion", "double", None, None, extra_env_arg
        )

    assert res == "udf-ok"
    if isinstance(extra_env_arg, dict):
        assert extra_env_arg == snapshot
    assert captured == [expected_captured]


def test_pyfunc_spark_udf_legacy_and_var_kwargs_and_alt_names(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    # 1. Legacy signature without extra_env or **kwargs delegates cleanly
    called: list[tuple[Any, Any, Any, Any]] = []

    def legacy_udf(
        spark: Any,
        model_uri: Any,
        result_type: Any = None,
        env_manager: Any = None,
    ) -> str:
        called.append((spark, model_uri, result_type, env_manager))
        return "legacy-ok"

    legacy_mod = _make_patched_pyfunc(legacy_udf)
    with caplog.at_level(logging.DEBUG, logger=hooks.__name__):
        assert (
            legacy_mod.spark_udf("s", "models:/m/1", "double", "local") == "legacy-ok"
        )
    assert called == [("s", "models:/m/1", "double", "local")]
    assert "Skipping extra_env injection" in caplog.text

    # 2. **kwargs signature without explicit extra_env param injects cleanly
    captured_kw: list[dict[str, Any]] = []

    def var_kw_udf(spark: Any, model_uri: Any, **kwargs: Any) -> str:
        captured_kw.append(kwargs)
        return "kw-ok"

    kw_mod = _make_patched_pyfunc(var_kw_udf)
    assert kw_mod.spark_udf(None, "models:/m/1", result_type="double") == "kw-ok"
    assert captured_kw[-1] == {
        "result_type": "double",
        "extra_env": {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI},
    }

    # 3. Alternate leading parameter names forwarded by keyword
    observed_alt: list[tuple[Any, Any, Any]] = []

    def alt_udf(session: Any, uri: Any, extra_env: Any = None) -> str:
        observed_alt.append((session, uri, extra_env))
        return "alt-ok"

    alt_mod = _make_patched_pyfunc(alt_udf)
    assert alt_mod.spark_udf(session="s", uri="models:/m/1") == "alt-ok"
    assert observed_alt == [
        ("s", "models:/m/1", {"MLFLOW_REGISTRY_URI": _GCP_REGISTRY_URI})
    ]


@pytest.mark.parametrize("use_var_kwargs", [False, True], ids=["bound", "var_kwargs"])
def test_pyfunc_spark_udf_non_mapping_extra_env_delegates_native_error(
    monkeypatch: pytest.MonkeyPatch,
    use_var_kwargs: bool,
) -> None:
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    received: list[Any] = []

    def _var_kw_udf(spark: Any, model_uri: Any, **kwargs: Any) -> str:
        received.append(kwargs.get("extra_env"))
        raise ValueError("native invalid extra_env")

    def _bound_udf(
        spark: Any,
        model_uri: Any,
        result_type: Any = None,
        extra_env: Any = None,
    ) -> str:
        received.append(extra_env)
        raise ValueError("native invalid extra_env")

    target_udf: Any = _var_kw_udf if use_var_kwargs else _bound_udf

    fake_mod = _make_patched_pyfunc(target_udf)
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


# ---------------------------------------------------------------------------
# 6. Multithreaded Concurrency Tests
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------- mlflow.spark


def _make_patched_spark(load_fn: Any) -> types.ModuleType:
    fake_mod = types.ModuleType("mlflow.spark")
    fake_mod.load_model = load_fn  # type: ignore[attr-defined]
    hooks.patch_spark(fake_mod)
    return fake_mod


def _install_fake_pyspark(
    monkeypatch: pytest.MonkeyPatch,
    *,
    active_session: Any,
    loaded_uris: list[str],
    load_error: Exception | None = None,
) -> None:
    pyspark_pkg = types.ModuleType("pyspark")
    pyspark_sql = types.ModuleType("pyspark.sql")
    pyspark_ml = types.ModuleType("pyspark.ml")

    class FakeSparkSession:
        @staticmethod
        def getActiveSession() -> Any:
            return active_session

    class FakePipelineModel:
        @staticmethod
        def load(path: str) -> str:
            if load_error is not None:
                raise load_error
            loaded_uris.append(path)
            return f"pipeline:{path}"

    pyspark_sql.SparkSession = FakeSparkSession  # type: ignore[attr-defined]
    pyspark_ml.PipelineModel = FakePipelineModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyspark", pyspark_pkg)
    monkeypatch.setitem(sys.modules, "pyspark.sql", pyspark_sql)
    monkeypatch.setitem(sys.modules, "pyspark.ml", pyspark_ml)


def test_spark_load_model_direct_gcs_for_models_and_runs_uris(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """models:/ and runs:/ URIs load directly via PipelineModel.load('gs://...')."""
    _set_gcp_tracking(monkeypatch)
    _set_gcp_registry(monkeypatch)

    mlmodel_file = tmp_path / "MLmodel"
    mlmodel_file.write_text("flavors:\n  spark:\n    model_data: custom_sparkml\n")

    loaded_uris: list[str] = []
    _install_fake_pyspark(
        monkeypatch, active_session=object(), loaded_uris=loaded_uris
    )

    from mlflow.store.artifact.models_artifact_repo import ModelsArtifactRepository
    from mlflow.store.artifact.runs_artifact_repo import RunsArtifactRepository

    monkeypatch.setattr(
        ModelsArtifactRepository,
        "get_underlying_uri",
        staticmethod(lambda uri: "gs://my-bucket/reg/models/m1/versions/2"),
    )
    monkeypatch.setattr(
        RunsArtifactRepository,
        "get_underlying_uri",
        staticmethod(lambda uri: "gs://my-bucket/ns/exp/run1/artifacts/spark_model"),
    )
    downloaded_uris: list[str] = []

    def fake_download(artifact_uri: str) -> str:
        downloaded_uris.append(artifact_uri)
        return str(mlmodel_file)

    monkeypatch.setattr(mlflow.artifacts, "download_artifacts", fake_download)

    stock_calls: list[Any] = []

    def fake_stock(*a: Any, **kw: Any) -> str:
        stock_calls.append((a, kw))
        return "stock"

    fake_mod = _make_patched_spark(fake_stock)

    res_models = fake_mod.load_model("models:/my-model@champion")
    res_runs = fake_mod.load_model("runs:/run1/spark_model")

    assert res_models == "pipeline:gs://my-bucket/reg/models/m1/versions/2/custom_sparkml"
    assert (
        res_runs
        == "pipeline:gs://my-bucket/ns/exp/run1/artifacts/spark_model/custom_sparkml"
    )
    assert loaded_uris == [
        "gs://my-bucket/reg/models/m1/versions/2/custom_sparkml",
        "gs://my-bucket/ns/exp/run1/artifacts/spark_model/custom_sparkml",
    ]
    assert downloaded_uris == [
        "models:/my-model@champion/MLmodel",
        "runs:/run1/spark_model/MLmodel",
    ]
    assert stock_calls == []


def test_spark_load_model_passthrough_when_dfs_tmpdir_or_unmanaged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit dfs_tmpdir, dst_path, or non-managed context falls through to stock."""
    stock_calls: list[tuple[Any, Any, Any]] = []

    def fake_stock(
        model_uri: str,
        dfs_tmpdir: str | None = None,
        dst_path: str | None = None,
    ) -> str:
        stock_calls.append((model_uri, dfs_tmpdir, dst_path))
        return "stock-model"

    fake_mod = _make_patched_spark(fake_stock)

    # Non-managed context
    assert fake_mod.load_model("models:/m@champion") == "stock-model"

    # Managed context with explicit dfs_tmpdir or dst_path
    _set_gcp_tracking(monkeypatch)
    assert (
        fake_mod.load_model("models:/m@champion", dfs_tmpdir="gs://tmp/d")
        == "stock-model"
    )
    assert (
        fake_mod.load_model("models:/m@champion", dst_path="/tmp/dst")
        == "stock-model"
    )

    assert stock_calls == [
        ("models:/m@champion", None, None),
        ("models:/m@champion", "gs://tmp/d", None),
        ("models:/m@champion", None, "/tmp/dst"),
    ]


def test_spark_load_model_passthrough_when_no_active_session_or_non_gcs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Falls through to stock when SparkSession is inactive or URI is not gs://."""
    _set_gcp_tracking(monkeypatch)
    stock_calls: list[str] = []

    def fake_stock(
        model_uri: str,
        dfs_tmpdir: str | None = None,
        dst_path: str | None = None,
    ) -> str:
        stock_calls.append(model_uri)
        return "stock"

    fake_mod = _make_patched_spark(fake_stock)

    loaded_uris: list[str] = []
    _install_fake_pyspark(monkeypatch, active_session=None, loaded_uris=loaded_uris)
    assert fake_mod.load_model("gs://my-bucket/model") == "stock"

    _install_fake_pyspark(
        monkeypatch, active_session=object(), loaded_uris=loaded_uris
    )
    assert fake_mod.load_model("s3://other-bucket/model") == "stock"
    assert loaded_uris == []
    assert stock_calls == ["gs://my-bucket/model", "s3://other-bucket/model"]


def test_spark_load_model_falls_back_to_stock_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Errors during direct GCS load log a warning and fall back to stock load_model."""
    _set_gcp_tracking(monkeypatch)
    mlmodel_file = tmp_path / "MLmodel"
    mlmodel_file.write_text("flavors:\n  spark:\n    model_data: sparkml\n")
    monkeypatch.setattr(
        mlflow.artifacts, "download_artifacts", lambda artifact_uri: str(mlmodel_file)
    )

    loaded_uris: list[str] = []
    _install_fake_pyspark(
        monkeypatch,
        active_session=object(),
        loaded_uris=loaded_uris,
        load_error=RuntimeError("boom"),
    )

    stock_calls: list[str] = []

    def fake_stock(
        model_uri: str,
        dfs_tmpdir: str | None = None,
        dst_path: str | None = None,
    ) -> str:
        stock_calls.append(model_uri)
        return "stock-fallback"

    fake_mod = _make_patched_spark(fake_stock)

    with caplog.at_level(logging.WARNING):
        result = fake_mod.load_model("gs://my-bucket/model")

    assert result == "stock-fallback"
    assert stock_calls == ["gs://my-bucket/model"]
    assert "falling back to stock mlflow.spark.load_model" in caplog.text


def test_patch_spark_idempotent_and_resettable() -> None:
    """patch_spark is idempotent and reset_spark_hooks_for_testing restores original."""

    def orig_load(
        model_uri: str,
        dfs_tmpdir: str | None = None,
        dst_path: str | None = None,
    ) -> str:
        return model_uri

    fake_mod = types.ModuleType("mlflow.spark")
    fake_mod.load_model = orig_load  # type: ignore[attr-defined]

    hooks.patch_spark(fake_mod)
    first_wrapped = fake_mod.load_model
    assert hooks.is_patched(first_wrapped)

    hooks.patch_spark(fake_mod)
    assert fake_mod.load_model is first_wrapped

    hooks.reset_spark_hooks_for_testing()
    assert fake_mod.load_model is orig_load
