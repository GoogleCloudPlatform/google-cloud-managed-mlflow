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

"""Lazy post-import MLflow Spark and PyFunc hooks."""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import inspect
import logging
import sys
import threading
import types
from collections.abc import Callable, Mapping
from typing import Any

_logger = logging.getLogger(__name__)

PATCH_MARKER = "__mlflow_gcp_spark_patched__"
_PYFUNC_MODULE = "mlflow.pyfunc"
_SPARK_MODULE = "mlflow.spark"
# Non-reentrant lock serializing mutations to _HOOKS, _HOOK_TARGETS,
# _REGISTERED_HOOKS, _APPLIED_PATCHES, _FINDER_INSTALLED, and atomic
# attribute patching. Fast-path readers (find_spec, hooks_installed,
# install_spark_hooks) read immutable snapshots and _FINDER_INSTALLED
# lock-free and fall through to locked registration if state is unsettled.
# Invariant: never hold _HOOK_LOCK across imports, reflection, or callbacks.
_HOOK_LOCK = threading.Lock()
_HOOKS: dict[str, list[Callable[[types.ModuleType], None]]] = {}
_HOOK_TARGETS: frozenset[str] = frozenset()
_REGISTERED_HOOKS: frozenset[tuple[str, Callable[[types.ModuleType], None]]] = (
    frozenset()
)
_APPLIED_PATCHES: list[tuple[Any, str, Any]] = []
_FINDER_INSTALLED = False
_FIND_SPEC_STATE = threading.local()


def hooks_installed() -> bool:
    """Return True if the Spark post-import hooks and finder are installed."""
    return (
        _FINDER_INSTALLED
        and (_PYFUNC_MODULE, patch_pyfunc) in _REGISTERED_HOOKS
        and (_SPARK_MODULE, patch_spark) in _REGISTERED_HOOKS
    )


def _run_hook_safely(
    callback: Callable[[types.ModuleType], None], module: types.ModuleType
) -> None:
    try:
        callback(module)
    except Exception:
        _logger.warning(
            "Failed to apply Managed MLflow Spark hook %s to %s; "
            "falling back to stock MLflow behavior.",
            getattr(callback, "__name__", repr(callback)),
            module.__name__,
            exc_info=True,
        )


def _wrap_spec_loader(
    spec: importlib.machinery.ModuleSpec, fullname: str
) -> importlib.machinery.ModuleSpec:
    # _PostImportLoader delegates via PEP 451 exec_module(); skip wrapping
    # legacy PEP 302 load_module()-only loaders so imports do not fail.
    if spec.loader is not None and not isinstance(spec.loader, _PostImportLoader):
        if callable(getattr(spec.loader, "exec_module", None)):
            spec.loader = _PostImportLoader(spec.loader, fullname)
        else:
            _logger.debug(
                "Skipping Managed MLflow post-import hook for %s: "
                "loader %r does not implement exec_module.",
                fullname,
                spec.loader,
            )
    return spec


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """Run registered callbacks immediately after target modules are imported."""

    def find_spec(
        self,
        fullname: str,
        path: Any,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in _HOOK_TARGETS:
            return None
        active: set[str] | None = getattr(_FIND_SPEC_STATE, "active", None)
        if active is None:
            active = set()
            _FIND_SPEC_STATE.active = active
        if fullname in active:
            return None
        active.add(fullname)
        try:
            meta_path = tuple(sys.meta_path)
            try:
                start_idx = meta_path.index(self) + 1
            except ValueError:
                start_idx = 0
            for finder in meta_path[start_idx:]:
                if isinstance(finder, _PostImportFinder):
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec: importlib.machinery.ModuleSpec | None = find_spec(
                    fullname, path, target
                )
                if spec is None or spec.loader is None:
                    continue
                return _wrap_spec_loader(spec, fullname)
            return None
        finally:
            active.discard(fullname)


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, loader: importlib.abc.Loader, fullname: str) -> None:
        self._loader = loader
        self._fullname = fullname

    def create_module(
        self, spec: importlib.machinery.ModuleSpec
    ) -> types.ModuleType | None:
        create = getattr(self._loader, "create_module", None)
        return create(spec) if callable(create) else None

    def exec_module(self, module: types.ModuleType) -> None:
        self._loader.exec_module(module)
        with _HOOK_LOCK:
            callbacks = list(_HOOKS.get(self._fullname, ()))
        for callback in callbacks:
            _run_hook_safely(callback, module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


def when_imported(fullname: str, callback: Callable[[types.ModuleType], None]) -> None:
    """Invoke ``callback(module)`` now if initialized, or on import completion."""
    global _FINDER_INSTALLED, _HOOK_TARGETS, _REGISTERED_HOOKS
    call_now: types.ModuleType | None = None
    with _HOOK_LOCK:
        if not _FINDER_INSTALLED:
            sys.meta_path.insert(0, _PostImportFinder())
            _FINDER_INSTALLED = True
        callbacks = _HOOKS.setdefault(fullname, [])
        if callback not in callbacks:
            callbacks.append(callback)
            _HOOK_TARGETS = frozenset(_HOOKS)
            _REGISTERED_HOOKS = _REGISTERED_HOOKS | {(fullname, callback)}
        loaded = sys.modules.get(fullname)
        if isinstance(loaded, types.ModuleType):
            call_now = loaded
    if call_now is not None:
        _run_hook_safely(callback, call_now)


def install_spark_hooks() -> None:
    """Install lazy post-import hooks for MLflow PyFunc and Spark."""
    try:
        # Lock-free hot path: skip when_imported() once registered, unless
        # mlflow.pyfunc or mlflow.spark is loaded with an unpatched callable.
        if hooks_installed():
            pyfunc_mod = sys.modules.get(_PYFUNC_MODULE)
            spark_mod = sys.modules.get(_SPARK_MODULE)
            pyfunc_ok = not isinstance(pyfunc_mod, types.ModuleType) or is_patched(
                getattr(pyfunc_mod, "spark_udf", None)
            )
            spark_ok = not isinstance(spark_mod, types.ModuleType) or is_patched(
                getattr(spark_mod, "load_model", None)
            )
            if pyfunc_ok and spark_ok:
                return
        when_imported(_PYFUNC_MODULE, patch_pyfunc)
        when_imported(_SPARK_MODULE, patch_spark)
    except Exception:
        _logger.debug("Failed to install Spark hooks", exc_info=True)


def reset_spark_hooks_for_testing() -> None:
    """Restore patched MLflow callables and clear global hook state."""
    global _FINDER_INSTALLED, _HOOK_TARGETS, _REGISTERED_HOOKS
    with _HOOK_LOCK:
        _HOOKS.clear()
        _HOOK_TARGETS = frozenset()
        _REGISTERED_HOOKS = frozenset()
        applied = list(reversed(_APPLIED_PATCHES))
        _APPLIED_PATCHES.clear()
        sys.meta_path[:] = [
            finder
            for finder in sys.meta_path
            if not isinstance(finder, _PostImportFinder)
        ]
        _FINDER_INSTALLED = False

    for target, attr, original in applied:
        try:
            if is_patched(getattr(target, attr, None)):
                setattr(target, attr, original)
        except Exception:
            _logger.debug(
                "Failed to restore %s.%s during test reset", target, attr, exc_info=True
            )


def _mark(func: Callable[..., Any], original: Callable[..., Any]) -> Callable[..., Any]:
    setattr(func, PATCH_MARKER, True)
    func.__wrapped__ = original  # type: ignore[attr-defined]
    return func


def is_patched(func: Any) -> bool:
    """Return True if ``func`` was wrapped by a Managed MLflow hook."""
    return bool(getattr(func, PATCH_MARKER, False))


def patch_attr(
    target: Any, attr: str, wrapper: Callable[..., Any], original: Any
) -> bool:
    """Atomically patch ``target.attr`` if still ``original``."""
    with _HOOK_LOCK:
        current = getattr(target, attr, None)
        if current is None or current is not original or is_patched(original):
            return False
        setattr(target, attr, _mark(wrapper, original))
        _APPLIED_PATCHES.append((target, attr, original))
        return True


def _ensure_managed_registrations(eff_tracking: str, eff_registry: str) -> None:
    from google_cloud_managed_mlflow.auth import ensure_auth_provider_registered
    from google_cloud_managed_mlflow.uri import (
        is_gcp_registry_uri,
        is_gcp_tracking_uri,
    )

    ensure_auth_provider_registered()
    if is_gcp_tracking_uri(eff_tracking):
        from google_cloud_managed_mlflow.tracking_store import (
            ensure_tracking_store_registered,
        )

        ensure_tracking_store_registered()
    if is_gcp_registry_uri(eff_registry):
        from google_cloud_managed_mlflow.registry_store import (
            ensure_registry_store_registered,
        )

        ensure_registry_store_registered()


# --------------------------------------------------------------------- mlflow.pyfunc


_ExtraEnvRewriter = Callable[
    [tuple[Any, ...], dict[str, Any], dict[str, str]],
    tuple[tuple[Any, ...], dict[str, Any]],
]


def _collect_udf_env_defaults(eff_tracking: str, eff_registry: str) -> dict[str, str]:
    from google_cloud_managed_mlflow._validation import (
        ENDPOINT_OVERRIDE_ENV_VAR,
        get_matching_endpoint_override,
    )
    from google_cloud_managed_mlflow.uri import is_gcp_registry_uri

    defaults: dict[str, str] = {}
    if is_gcp_registry_uri(eff_registry):
        defaults["MLFLOW_REGISTRY_URI"] = eff_registry
    # Forward MLFLOW_GCP_ENDPOINT_OVERRIDE only when it matches an active URI
    # origin. GOOGLE_CLOUD_MANAGED_MLFLOW_AUTH_MODE is intentionally not
    # propagated because driver and executor identities can differ in GCS IAM
    # permissions.
    endpoint_override = get_matching_endpoint_override(eff_tracking, eff_registry)
    if endpoint_override:
        defaults[ENDPOINT_OVERRIDE_ENV_VAR] = endpoint_override
    return defaults


def _merge_udf_extra_env(
    existing: Any,
    defaults: dict[str, str],
) -> dict[str, str] | None:
    if existing is not None and not isinstance(existing, Mapping):
        return None
    merged: dict[str, str] = dict(existing) if existing else {}
    for key, value in defaults.items():
        merged.setdefault(key, value)
    return merged


def _rewrite_bound_extra_env(
    udf_signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    defaults: dict[str, str],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    try:
        bound = udf_signature.bind(*args, **kwargs)
    except TypeError:
        # Let original_udf raise its native TypeError for invalid caller args.
        return args, kwargs
    merged = _merge_udf_extra_env(bound.arguments.get("extra_env"), defaults)
    if merged is None:
        # Let original_udf raise its native error for non-Mapping extra_env.
        return args, kwargs
    bound.arguments["extra_env"] = merged
    return bound.args, dict(bound.kwargs)


def _rewrite_kwarg_extra_env(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    defaults: dict[str, str],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    merged = _merge_udf_extra_env(kwargs.get("extra_env"), defaults)
    if merged is None:
        # Let original_udf raise its native error for non-Mapping extra_env.
        return args, kwargs
    new_kwargs = dict(kwargs)
    new_kwargs["extra_env"] = merged
    return args, new_kwargs


def _build_extra_env_rewriter(
    udf_signature: inspect.Signature,
) -> _ExtraEnvRewriter | None:
    if "extra_env" in udf_signature.parameters:
        return functools.partial(_rewrite_bound_extra_env, udf_signature)
    if any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in udf_signature.parameters.values()
    ):
        return _rewrite_kwarg_extra_env
    return None


def _build_spark_udf_wrapper(
    original_udf: Callable[..., Any],
    udf_signature: inspect.Signature,
) -> Callable[..., Any]:
    rewriter = _build_extra_env_rewriter(udf_signature)

    @functools.wraps(original_udf)
    def spark_udf(*args: Any, **kwargs: Any) -> Any:
        from google_cloud_managed_mlflow.uri import resolve_managed_uris

        eff_tracking, eff_registry, managed = resolve_managed_uris()
        if not managed:
            return original_udf(*args, **kwargs)
        _ensure_managed_registrations(eff_tracking, eff_registry)
        defaults = _collect_udf_env_defaults(eff_tracking, eff_registry)
        if not defaults:
            return original_udf(*args, **kwargs)
        if rewriter is None:
            _logger.debug(
                "Skipping extra_env injection because spark_udf signature %s "
                "accepts neither 'extra_env' nor **kwargs.",
                udf_signature,
            )
            return original_udf(*args, **kwargs)
        call_args, call_kwargs = rewriter(args, kwargs, defaults)
        return original_udf(*call_args, **call_kwargs)

    return spark_udf


def patch_pyfunc(module: types.ModuleType) -> None:
    """Install hooks on ``mlflow.pyfunc`` (idempotent)."""
    original_udf = getattr(module, "spark_udf", None)
    if is_patched(original_udf):
        return
    if not callable(original_udf):
        _logger.debug(
            "Skipping Managed MLflow spark_udf hook on %s: "
            "spark_udf attribute is %s (not callable).",
            getattr(module, "__name__", repr(module)),
            type(original_udf).__name__,
        )
        return

    udf_signature = inspect.signature(original_udf)
    wrapper = _build_spark_udf_wrapper(original_udf, udf_signature)
    patch_attr(module, "spark_udf", wrapper, original_udf)


# ---------------------------------------------------------------------- mlflow.spark


def _resolve_underlying_gs_uri(model_uri: str) -> str | None:
    """Resolve ``models:/``, ``runs:/``, or ``gs://`` URIs to canonical ``gs://``."""
    from mlflow.store.artifact.models_artifact_repo import ModelsArtifactRepository
    from mlflow.store.artifact.runs_artifact_repo import RunsArtifactRepository

    uri = model_uri
    for _ in range(4):
        if uri.startswith("gs://"):
            return uri
        if uri.startswith("models:/"):
            resolved = ModelsArtifactRepository.get_underlying_uri(uri)
            if not isinstance(resolved, str):
                return None
            uri = resolved
        elif uri.startswith("runs:/"):
            resolved = RunsArtifactRepository.get_underlying_uri(uri)
            if not isinstance(resolved, str):
                return None
            uri = resolved
        else:
            return None
    return uri if uri.startswith("gs://") else None


def _read_spark_model_data_subpath(model_uri: str) -> str:
    """Download only ``MLmodel`` and return ``flavors.spark.model_data``."""
    import importlib

    import mlflow

    yaml_mod = importlib.import_module("yaml")
    mlmodel_local: str = mlflow.artifacts.download_artifacts(
        artifact_uri=f"{model_uri.rstrip('/')}/MLmodel"
    )
    with open(mlmodel_local, encoding="utf-8") as f:
        mlmodel_meta = yaml_mod.safe_load(f) or {}
    if not isinstance(mlmodel_meta, Mapping):
        return "sparkml"
    flavors = mlmodel_meta.get("flavors")
    if not isinstance(flavors, Mapping):
        return "sparkml"
    spark_flavor = flavors.get("spark")
    if not isinstance(spark_flavor, Mapping):
        return "sparkml"
    model_data = spark_flavor.get("model_data", "sparkml")
    return model_data if isinstance(model_data, str) and model_data else "sparkml"


def _build_spark_load_model_wrapper(
    original_load_model: Callable[..., Any],
) -> Callable[..., Any]:
    @functools.wraps(original_load_model)
    def load_model(
        model_uri: str,
        dfs_tmpdir: str | None = None,
        dst_path: str | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        from google_cloud_managed_mlflow.uri import resolve_managed_uris

        eff_tracking, eff_registry, managed = resolve_managed_uris()
        if (
            not managed
            or dfs_tmpdir is not None
            or dst_path is not None
            or args
            or kwargs
        ):
            if args:
                return original_load_model(
                    model_uri, dfs_tmpdir, dst_path, *args, **kwargs
                )
            return original_load_model(
                model_uri,
                dfs_tmpdir=dfs_tmpdir,
                dst_path=dst_path,
                **kwargs,
            )

        _ensure_managed_registrations(eff_tracking, eff_registry)
        try:
            import importlib

            pyspark_sql = importlib.import_module("pyspark.sql")
            pyspark_ml = importlib.import_module("pyspark.ml")
            spark_session_cls = getattr(pyspark_sql, "SparkSession", None)
            pipeline_model_cls = getattr(pyspark_ml, "PipelineModel", None)
            if spark_session_cls is None or pipeline_model_cls is None:
                return original_load_model(
                    model_uri, dfs_tmpdir=dfs_tmpdir, dst_path=dst_path
                )

            if spark_session_cls.getActiveSession() is None:
                return original_load_model(
                    model_uri, dfs_tmpdir=dfs_tmpdir, dst_path=dst_path
                )

            underlying_gs_uri = _resolve_underlying_gs_uri(model_uri)
            if underlying_gs_uri is None:
                return original_load_model(
                    model_uri, dfs_tmpdir=dfs_tmpdir, dst_path=dst_path
                )

            model_data_subpath = _read_spark_model_data_subpath(model_uri)
            sparkml_gs_uri = (
                f"{underlying_gs_uri.rstrip('/')}/{model_data_subpath.lstrip('/')}"
            )
            _logger.info(
                "Managed MLflow Spark hook: loading PipelineModel directly from %s "
                "(zero staging copy; fs.defaultFS unchanged).",
                sparkml_gs_uri,
            )
            return pipeline_model_cls.load(sparkml_gs_uri)
        except Exception:
            _logger.warning(
                "Managed MLflow direct GCS load_model hook failed for %s; "
                "falling back to stock mlflow.spark.load_model.",
                model_uri,
                exc_info=True,
            )
            return original_load_model(
                model_uri, dfs_tmpdir=dfs_tmpdir, dst_path=dst_path
            )

    return load_model


def patch_spark(module: types.ModuleType) -> None:
    """Install direct-GCS load hook on ``mlflow.spark`` (idempotent)."""
    original_load_model = getattr(module, "load_model", None)
    if is_patched(original_load_model):
        return
    if not callable(original_load_model):
        _logger.debug(
            "Skipping Managed MLflow spark.load_model hook on %s: "
            "load_model attribute is %s (not callable).",
            getattr(module, "__name__", repr(module)),
            type(original_load_model).__name__,
        )
        return

    wrapper = _build_spark_load_model_wrapper(original_load_model)
    patch_attr(module, "load_model", wrapper, original_load_model)
