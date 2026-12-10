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

"""Scoped run-end terminal summary hook for Google Cloud Managed MLflow."""

from __future__ import annotations

import functools
import inspect
import logging
import sys
import threading
from collections.abc import Callable, Mapping
from typing import Any

__all__ = [
    "install_run_url_hook",
    "is_log_url_patched",
    "reset_run_url_hook_for_testing",
]

_logger = logging.getLogger(__name__)
_TRACKING_CLIENT_MODULE = "mlflow.tracking._tracking_service.client"
_LOG_URL_PATCH_MARKER = "__mlflow_gcp_log_url_patched__"
_DATA_AGENT_KIT_UI_HINT = "View it in Data Agent Kit: Data Science > Experiments."
# Serializes writes to TrackingServiceClient._log_url.
# Never hold _LOG_URL_HOOK_LOCK across imports or callbacks.
_LOG_URL_HOOK_LOCK = threading.Lock()


def is_log_url_patched(func: object) -> bool:
    """Return True if ``func`` is our Managed MLflow _log_url wrapper."""
    return func is not None and getattr(func, _LOG_URL_PATCH_MARKER, None) is func


def _get_loaded_tracking_client_cls() -> type[Any] | None:
    client_mod = sys.modules.get(_TRACKING_CLIENT_MODULE)
    client_cls = getattr(client_mod, "TrackingServiceClient", None)
    return client_cls if isinstance(client_cls, type) else None


def _is_gcp_tracking_store(store: object) -> bool:
    """Return True if ``store`` is a Google Cloud Managed MLflow tracking store."""
    # Check the class (not the instance) so this survives tracking store class-cache
    # rebuilds and avoids MagicMock attribute synthesis on non-GCP mock stores.
    return getattr(type(store), "_is_gcp_tracking_store", False) is True


def _non_empty_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text or None


def _should_suppress_run_url() -> bool:
    """Mirror upstream ``TrackingServiceClient._log_url`` suppression checks."""
    try:
        from mlflow.utils.databricks_utils import is_in_databricks_notebook

        if is_in_databricks_notebook():
            return True
    except Exception:
        _logger.debug("Failed to probe Databricks notebook environment.", exc_info=True)

    try:
        from mlflow.environment_variables import MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT

        if MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.get():
            return True
    except Exception:
        _logger.debug(
            "Falling back to env check for MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.",
            exc_info=True,
        )
        from google_cloud_managed_mlflow import auth

        if auth.is_truthy_env("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"):
            return True

    return False


def _is_genai_evaluate_run(run: object) -> bool:
    """Mirror upstream ``TrackingServiceClient._log_url`` GenAI eval run check."""
    data = getattr(run, "data", None)
    tags = getattr(data, "tags", None)
    if not isinstance(tags, Mapping):
        return False

    try:
        from mlflow.utils.mlflow_tags import (
            MLFLOW_RUN_TYPE,
            MLFLOW_RUN_TYPE_GENAI_EVALUATE,
        )
    except (ImportError, AttributeError):
        run_type_key = "mlflow.runType"
        eval_type = "genai_evaluate"
    else:
        run_type_key = MLFLOW_RUN_TYPE
        eval_type = MLFLOW_RUN_TYPE_GENAI_EVALUATE

    return bool(tags.get(run_type_key) == eval_type)


def _format_run_summary(
    run_name: str | None,
    run_id: str,
    experiment_id: str | None,
    *,
    include_emoji: bool = True,
) -> str:
    """Format the terminal summary line printed when a Managed MLflow run ends."""
    prefix = "🏃 " if include_emoji else ""
    details = [f"run_id={run_id}"]
    if experiment_id:
        details.append(f"experiment_id={experiment_id}")
    detail_str = ", ".join(details)
    if run_name:
        return f"{prefix}Run {run_name} ({detail_str}). {_DATA_AGENT_KIT_UI_HINT}\n"
    return f"{prefix}Run ({detail_str}). {_DATA_AGENT_KIT_UI_HINT}\n"


def _sanitize_for_encoding(text: str, encoding: str) -> str:
    try:
        return text.encode(encoding, errors="replace").decode(
            encoding, errors="replace"
        )
    except (UnicodeEncodeError, LookupError):
        return text.encode("ascii", errors="replace").decode("ascii")


def _write_run_summary(
    run_name: str | None,
    run_id: str,
    experiment_id: str | None,
) -> None:
    """Write the formatted run summary to stdout with encoding fallback."""
    stdout = sys.stdout
    if stdout is None:
        return

    try:
        try:
            stdout.write(_format_run_summary(run_name, run_id, experiment_id))
            return
        except UnicodeEncodeError:
            raw_encoding = getattr(stdout, "encoding", None)
            encoding = (
                raw_encoding
                if isinstance(raw_encoding, str) and raw_encoding
                else "ascii"
            )
            plain = _format_run_summary(
                run_name, run_id, experiment_id, include_emoji=False
            )
            safe = _sanitize_for_encoding(plain, encoding)
            try:
                stdout.write(safe)
            except UnicodeEncodeError:
                stdout.write(_sanitize_for_encoding(plain, "ascii"))
    except Exception:
        _logger.debug("Failed to write run summary to stdout.", exc_info=True)


def _log_gcp_run_summary(store: Any, run_id: str) -> None:
    """Emit a Managed MLflow run summary instead of a broken OSS UI hash URL."""
    if _should_suppress_run_url():
        return

    run_name: str | None = None
    experiment_id: str | None = None
    try:
        run = store.get_run(run_id)
    except Exception:
        _logger.debug(
            "Failed to fetch run %s while formatting run summary.",
            run_id,
            exc_info=True,
        )
    else:
        if _is_genai_evaluate_run(run):
            return
        info = getattr(run, "info", None)
        run_name = _non_empty_str(getattr(info, "run_name", None))
        experiment_id = _non_empty_str(getattr(info, "experiment_id", None))

    _write_run_summary(run_name, run_id, experiment_id)


def _build_log_url_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    try:
        orig_sig: inspect.Signature | None = inspect.signature(original)
    except (TypeError, ValueError):
        orig_sig = None

    @functools.wraps(original)
    def _gcp_log_url(self: Any, *args: Any, **kwargs: Any) -> Any:
        store = self.store
        if not _is_gcp_tracking_store(store):
            return original(self, *args, **kwargs)
        if orig_sig is not None:
            try:
                bound = orig_sig.bind(self, *args, **kwargs)
            except TypeError:
                # Preserve upstream TypeError for malformed calls.
                return original(self, *args, **kwargs)
            if "run_id" in bound.arguments:
                run_id = bound.arguments["run_id"]
            elif len(bound.args) >= 2:
                run_id = bound.args[1]
            else:
                run_id = None
        else:
            if (
                len(args) > 1
                or (args and "run_id" in kwargs)
                or (not args and "run_id" not in kwargs)
                or (set(kwargs) - {"run_id"})
            ):
                return original(self, *args, **kwargs)
            run_id = args[0] if args else kwargs["run_id"]

        if not isinstance(run_id, str) or not run_id:
            return None
        _log_gcp_run_summary(store, run_id)
        return None

    setattr(_gcp_log_url, _LOG_URL_PATCH_MARKER, _gcp_log_url)
    return _gcp_log_url


def install_run_url_hook() -> None:
    """Patch TrackingServiceClient._log_url for Managed MLflow stores (idempotent).

    MLflow's TrackingServiceClient._log_url constructs ``{host}/#/experiments/...``
    for any RestStore subclass without providing a store-level customization hook,
    which emits broken UI links pointing at the Managed MLflow API endpoint.
    """
    loaded_cls = _get_loaded_tracking_client_cls()
    if loaded_cls is not None and is_log_url_patched(
        getattr(loaded_cls, "_log_url", None)
    ):
        return

    try:
        from mlflow.tracking._tracking_service.client import TrackingServiceClient
    except Exception:
        _logger.debug(
            "Skipping Managed MLflow _log_url hook: failed to import "
            "TrackingServiceClient.",
            exc_info=True,
        )
        return

    with _LOG_URL_HOOK_LOCK:
        original = getattr(TrackingServiceClient, "_log_url", None)
        if is_log_url_patched(original):
            return
        if not callable(original):
            _logger.debug(
                "Skipping Managed MLflow _log_url hook: _log_url is %s (not callable).",
                type(original).__name__,
            )
            return

        client_cls: Any = TrackingServiceClient
        client_cls._log_url = _build_log_url_wrapper(original)


def reset_run_url_hook_for_testing() -> None:
    """Restore patched TrackingServiceClient._log_url."""
    with _LOG_URL_HOOK_LOCK:
        target_cls = _get_loaded_tracking_client_cls()
        if target_cls is not None:
            current = getattr(target_cls, "_log_url", None)
            if is_log_url_patched(current):
                original = getattr(current, "__wrapped__", None)
                if original is not None:
                    target_cls._log_url = original
