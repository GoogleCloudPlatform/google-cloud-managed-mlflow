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

"""Lazy PySpark ML autologging allowlist and DataFrame cache guard hooks."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import logging
import os
import threading
import types
from collections.abc import Callable
from typing import Any

from google_cloud_managed_mlflow.spark import hooks

_logger = logging.getLogger(__name__)

XGBOOST_ALLOWLIST_ENTRIES = (
    "xgboost.spark.*",
    "xgboost.spark.core.SparkXGBClassifierModel",
    "xgboost.spark.core.SparkXGBRegressorModel",
    "xgboost.spark.core.SparkXGBRankerModel",
    "xgboost.spark.estimator.SparkXGBClassifierModel",
    "xgboost.spark.estimator.SparkXGBRegressorModel",
    "xgboost.spark.estimator.SparkXGBRankerModel",
)


@dataclasses.dataclass
class _ProtectedDatasetEntry:
    ref_count: int
    caller_owned: bool
    # Strong reference prevents id(dataset) recycling while ref_count > 0.
    dataset: Any
    orig_unpersist: Any


_GUARD_LOCK = threading.Lock()
_PROTECTED_DATASETS: dict[int, _ProtectedDatasetEntry] = {}


def reset_autolog_guard_for_testing() -> None:
    """Restore any guarded datasets and clear active cache-guard tracking."""
    with _GUARD_LOCK:
        for entry in _PROTECTED_DATASETS.values():
            try:
                if entry.orig_unpersist is None:
                    entry.dataset.__dict__.pop("unpersist", None)
                else:
                    entry.dataset.unpersist = entry.orig_unpersist
            except (AttributeError, TypeError):
                pass
        _PROTECTED_DATASETS.clear()


hooks.register_reset_callback(reset_autolog_guard_for_testing)


def _active_session() -> Any:
    """Return the active SparkSession (classic or Connect), or None."""
    try:
        from pyspark.sql import SparkSession

        return SparkSession.getActiveSession()
    except Exception:
        return None


def _guard_on_import(_module: types.ModuleType) -> None:
    _guard_estimator_fits()


def patch_pyspark_ml(module: types.ModuleType) -> None:
    """Install hooks on ``mlflow.pyspark.ml`` (idempotent)."""
    original_allowlist = getattr(module, "_read_log_model_allowlist", None)
    if callable(original_allowlist) and not hooks.is_patched(original_allowlist):

        @functools.wraps(original_allowlist)
        def _read_log_model_allowlist() -> Any:
            if not hooks.ensure_managed_context():
                return original_allowlist()
            # Upstream _read_log_model_allowlist accesses spark.sparkContext._conf,
            # raising [JVM_ATTRIBUTE_NOT_SUPPORTED] on Spark Connect and restricted
            # clusters; read via spark.conf instead across all Managed MLflow runs.
            import importlib.resources

            builtin = importlib.resources.files(module.__name__).joinpath(
                "log_model_allowlist.txt"
            )
            spark = _active_session()
            custom = None
            if spark is not None:
                try:
                    custom = spark.conf.get(
                        "spark.mlflow.pysparkml.autolog.logModelAllowlistFile", None
                    )
                except Exception:
                    custom = None
            allowlist: set[str]
            with importlib.resources.as_file(builtin) as builtin_path:
                try:
                    allowlist = set(
                        module._read_log_model_allowlist_from_file(
                            custom or builtin_path.as_posix()
                        )
                    )
                except Exception:
                    _logger.exception(
                        "Reading allowlist %s failed; using built-in.", custom
                    )
                    allowlist = set(
                        module._read_log_model_allowlist_from_file(
                            builtin_path.as_posix()
                        )
                    )
            allowlist.update(XGBOOST_ALLOWLIST_ENTRIES)
            return allowlist

        hooks.patch_attr(
            module,
            "_read_log_model_allowlist",
            _read_log_model_allowlist,
            original_allowlist,
        )

    original_autolog = getattr(module, "autolog", None)
    if callable(original_autolog) and not hooks.is_patched(original_autolog):
        autolog_signature = inspect.signature(original_autolog)

        @functools.wraps(original_autolog)
        def autolog(*args: Any, **kwargs: Any) -> Any:
            if not hooks.ensure_managed_context():
                return original_autolog(*args, **kwargs)
            result = original_autolog(*args, **kwargs)
            try:
                bound = autolog_signature.bind_partial(*args, **kwargs)
                disable = bool(bound.arguments.get("disable", False))
            except TypeError:
                disable = False
            if not disable:
                _guard_estimator_fits()
                hooks.when_imported("xgboost.spark", _guard_on_import)
                hooks.when_imported("xgboost.spark.estimator", _guard_on_import)
            return result

        hooks.patch_attr(module, "autolog", autolog, original_autolog)


def _all_estimator_classes() -> list[type[Any]]:
    try:
        from pyspark.ml.base import Estimator
    except ImportError:
        return []

    seen: list[type[Any]] = [Estimator]
    stack: list[type[Any]] = [Estimator]
    while stack:
        cls = stack.pop()
        for sub in cls.__subclasses__():
            if sub not in seen:
                seen.append(sub)
                stack.append(sub)
    return seen


def _is_autolog_patched_fit(cls: type[Any], current: Any) -> bool:
    if (
        "_gorilla_active_patch_fit" in cls.__dict__
        or "_gorilla_original_fit" in cls.__dict__
    ):
        return True
    code = getattr(current, "__code__", None)
    filename = str(getattr(code, "co_filename", "")).replace(os.sep, "/")
    return "mlflow/utils/autologging_utils" in filename


def _guard_estimator_fits() -> None:
    """Wrap autolog-patched ``fit`` methods to protect caller-owned caches.

    MLflow autologging persists the training DataFrame and unpersists it at the
    end of ``fit``. If the caller had already cached the DataFrame, that would
    evict the caller's cache; if logging failed midway, the autolog cache would
    leak. The guard keeps caller caches and always releases autolog-only caches.
    """
    for cls in _all_estimator_classes():
        current = cls.__dict__.get("fit")
        if current is None or hooks.is_patched(current):
            continue
        if not _is_autolog_patched_fit(cls, current):
            continue
        hooks.patch_attr(cls, "fit", _make_guarded_fit(current), current)


def _make_guarded_fit(patched_fit: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(patched_fit)
    def fit(self: Any, dataset: Any, *args: Any, **kwargs: Any) -> Any:
        if not hooks.ensure_managed_context() or not hasattr(dataset, "is_cached"):
            return patched_fit(self, dataset, *args, **kwargs)

        ds_id = id(dataset)
        slotted_or_unreadable = False
        with _GUARD_LOCK:
            entry = _PROTECTED_DATASETS.get(ds_id)
            if entry is None:
                try:
                    caller_owned = bool(dataset.is_cached)
                    orig_unpersist = dataset.__dict__.get("unpersist")
                    dataset.unpersist = lambda *a, **k: dataset
                except (AttributeError, TypeError):
                    slotted_or_unreadable = True
                except Exception:
                    slotted_or_unreadable = True
                else:
                    _PROTECTED_DATASETS[ds_id] = _ProtectedDatasetEntry(
                        ref_count=1,
                        caller_owned=caller_owned,
                        dataset=dataset,
                        orig_unpersist=orig_unpersist,
                    )
            else:
                entry.ref_count += 1
        if slotted_or_unreadable:
            return patched_fit(self, dataset, *args, **kwargs)
        try:
            return patched_fit(self, dataset, *args, **kwargs)
        finally:
            should_unpersist = False
            with _GUARD_LOCK:
                entry = _PROTECTED_DATASETS.get(ds_id)
                if entry is not None:
                    entry.ref_count -= 1
                    if entry.ref_count <= 0:
                        _PROTECTED_DATASETS.pop(ds_id, None)
                        try:
                            if entry.orig_unpersist is None:
                                entry.dataset.__dict__.pop("unpersist", None)
                            else:
                                entry.dataset.unpersist = entry.orig_unpersist
                        except (AttributeError, TypeError):
                            pass
                        should_unpersist = not entry.caller_owned
            if should_unpersist:
                try:
                    if dataset.is_cached:
                        dataset.unpersist()
                except Exception:  # pragma: no cover - best effort cleanup
                    _logger.debug("Failed to release autolog cache", exc_info=True)

    return fit
