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
# Non-reentrant lock guarding _HOOKS, _APPLIED_PATCHES, _RESET_CALLBACKS,
# _FINDER_INSTALLED, and atomic attribute patching.
# Invariant: never hold _HOOK_LOCK across imports, reflection, or callbacks.
_HOOK_LOCK = threading.Lock()
_HOOKS: dict[str, list[Callable[[types.ModuleType], None]]] = {}
_APPLIED_PATCHES: list[tuple[Any, str, Any]] = []
_RESET_CALLBACKS: list[Callable[[], None]] = []
_FINDER_INSTALLED = False


def register_reset_callback(cb: Callable[[], None]) -> None:
    """Register a teardown callback invoked by ``reset_spark_hooks_for_testing``."""
    with _HOOK_LOCK:
        if cb not in _RESET_CALLBACKS:
            _RESET_CALLBACKS.append(cb)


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


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """Run registered callbacks immediately after target modules are imported."""

    def find_spec(
        self,
        fullname: str,
        path: Any,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        with _HOOK_LOCK:
            has_hook = fullname in _HOOKS
        if not has_hook:
            return None
        for finder in tuple(sys.meta_path):
            if isinstance(finder, _PostImportFinder):
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec: importlib.machinery.ModuleSpec | None = find_spec(
                fullname, path, target
            )
            if spec is not None and spec.loader is not None:
                if not isinstance(spec.loader, _PostImportLoader):
                    spec.loader = _PostImportLoader(spec.loader, fullname)
                return spec
        return None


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


def _attach_post_init_spec(spec: Any, fullname: str, loaded: types.ModuleType) -> bool:
    """Defer post-import callbacks until ``spec._initializing`` clears.

    Cold ``import mlflow.pyfunc`` imports ``mlflow.tracking._model_registry.utils``
    and triggers plugin entry-point discovery while ``mlflow.pyfunc`` is still
    mid-execution (``_initializing == True`` and target functions are not yet
    bound). Waiting for ``_initializing = False`` avoids mid-import
    ``AttributeError`` while still patching before ``import mlflow.pyfunc`` returns.

    Returns True if callback invocation was deferred, or False if
    ``_initializing`` had already cleared (caller must invoke immediately).
    """
    orig_cls = spec.__class__
    if getattr(orig_cls, "_mlflow_gcp_post_init", False):
        if getattr(spec, "_initializing", False):
            return True
        spec.__class__ = getattr(orig_cls, "_mlflow_gcp_orig_cls", orig_cls)
        return False

    class _PostInitSpec(orig_cls):  # type: ignore[valid-type, misc]
        _mlflow_gcp_post_init = True
        _mlflow_gcp_orig_cls = orig_cls

        def __setattr__(self, name: str, value: Any) -> None:
            super().__setattr__(name, value)
            if name == "_initializing" and not value:
                self.__class__ = orig_cls
                if sys.modules.get(fullname) is loaded:
                    with _HOOK_LOCK:
                        callbacks = list(_HOOKS.get(fullname, ()))
                    for cb in callbacks:
                        _run_hook_safely(cb, loaded)

    try:
        spec.__class__ = _PostInitSpec
    except TypeError:
        _logger.debug(
            "Unable to attach post-init spec wrapper for %s", fullname, exc_info=True
        )
        return False

    if not getattr(spec, "_initializing", False):
        if spec.__class__ is _PostInitSpec:
            spec.__class__ = orig_cls
        return False
    return True


def when_imported(fullname: str, callback: Callable[[types.ModuleType], None]) -> None:
    """Invoke ``callback(module)`` now if initialized, or on import completion."""
    global _FINDER_INSTALLED
    call_now: types.ModuleType | None = None
    with _HOOK_LOCK:
        if not _FINDER_INSTALLED:
            sys.meta_path.insert(0, _PostImportFinder())
            _FINDER_INSTALLED = True
        callbacks = _HOOKS.setdefault(fullname, [])
        if callback not in callbacks:
            callbacks.append(callback)
        loaded = sys.modules.get(fullname)
        if isinstance(loaded, types.ModuleType):
            spec = getattr(loaded, "__spec__", None)
            if spec is not None and getattr(spec, "_initializing", False):
                if not _attach_post_init_spec(spec, fullname, loaded):
                    call_now = loaded
            else:
                call_now = loaded
    if call_now is not None:
        _run_hook_safely(callback, call_now)


def install_spark_hooks() -> None:
    """Install lazy post-import hooks for MLflow PySpark ML and PyFunc."""
    try:
        from google_cloud_managed_mlflow.spark.autolog import patch_pyspark_ml

        when_imported("mlflow.pyspark.ml", patch_pyspark_ml)
        when_imported("mlflow.pyfunc", patch_pyfunc)
    except Exception:
        _logger.debug("Failed to install Spark hooks", exc_info=True)


def reset_spark_hooks_for_testing() -> None:
    """Restore patched MLflow callables and clear global hook state."""
    global _FINDER_INSTALLED
    with _HOOK_LOCK:
        _HOOKS.clear()
        applied = list(reversed(_APPLIED_PATCHES))
        _APPLIED_PATCHES.clear()
        reset_callbacks = list(_RESET_CALLBACKS)
        sys.meta_path[:] = [
            finder
            for finder in sys.meta_path
            if not isinstance(finder, _PostImportFinder)
        ]
        _FINDER_INSTALLED = False

    for cb in reset_callbacks:
        try:
            cb()
        except Exception:
            _logger.debug(
                "Reset callback %r failed during test reset", cb, exc_info=True
            )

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


_is_patched = is_patched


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


def ensure_managed_context(
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
) -> bool:
    """Return True if targeting Managed MLflow, registering auth/stores if active.

    For a pure, side-effect-free predicate without store/auth registration, use
    ``google_cloud_managed_mlflow.uri.is_gcp_context``.
    """
    from google_cloud_managed_mlflow.uri import resolve_managed_uris

    eff_tracking, eff_registry, managed = resolve_managed_uris(
        tracking_uri, registry_uri
    )
    if managed:
        _ensure_managed_registrations(eff_tracking, eff_registry)
    return managed


is_managed_context = ensure_managed_context


# --------------------------------------------------------------------- mlflow.pyfunc


_ExtraEnvRewriter = Callable[
    [tuple[Any, ...], dict[str, Any], dict[str, str]],
    tuple[tuple[Any, ...], dict[str, Any]],
]


def _collect_udf_env_defaults(eff_registry: str) -> dict[str, str]:
    from google_cloud_managed_mlflow._validation import (
        ENDPOINT_OVERRIDE_ENV_VAR,
        get_validated_endpoint_override,
    )
    from google_cloud_managed_mlflow.uri import is_gcp_registry_uri

    defaults: dict[str, str] = {}
    if is_gcp_registry_uri(eff_registry):
        defaults["MLFLOW_REGISTRY_URI"] = eff_registry
    endpoint_override = get_validated_endpoint_override()
    if endpoint_override:
        defaults[ENDPOINT_OVERRIDE_ENV_VAR] = endpoint_override
    return defaults


def _merge_udf_extra_env(
    existing: Mapping[str, str] | None,
    defaults: dict[str, str],
) -> dict[str, str]:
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
    existing: Any = bound.arguments.get("extra_env")
    if existing is not None and not isinstance(existing, Mapping):
        # Let original_udf raise its native error for non-Mapping extra_env.
        return args, kwargs
    bound.arguments["extra_env"] = _merge_udf_extra_env(existing, defaults)
    return bound.args, dict(bound.kwargs)


def _rewrite_kwarg_extra_env(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    defaults: dict[str, str],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    existing: Any = kwargs.get("extra_env")
    if existing is not None and not isinstance(existing, Mapping):
        # Let original_udf raise its native error for non-Mapping extra_env.
        return args, kwargs
    new_kwargs = dict(kwargs)
    new_kwargs["extra_env"] = _merge_udf_extra_env(existing, defaults)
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
        defaults = _collect_udf_env_defaults(eff_registry)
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
    if not callable(original_udf) or is_patched(original_udf):
        return

    udf_signature = inspect.signature(original_udf)
    wrapper = _build_spark_udf_wrapper(original_udf, udf_signature)
    patch_attr(module, "spark_udf", wrapper, original_udf)
