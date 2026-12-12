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
import os
import sys
import threading
import unicodedata
from collections.abc import Callable, Mapping
from typing import Any

__all__ = [
    "RUN_UI_HINT_ENV_VAR",
    "format_run_summary",
    "install_run_url_hook",
    "is_log_url_patched",
    "reset_run_url_hook_for_testing",
]

_logger = logging.getLogger(__name__)
_TRACKING_CLIENT_MODULE = "mlflow.tracking._tracking_service.client"
_LOG_URL_PATCH_MARKER = "__mlflow_gcp_log_url_patched__"
RUN_UI_HINT_ENV_VAR = "GOOGLE_CLOUD_MANAGED_MLFLOW_RUN_UI_HINT"
_SUPPRESS_URL_ENV_VAR = "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"
_RUN_SUMMARY_PREFIX = "🏃 "
_MAX_WRAPPER_CHAIN_DEPTH = 32
# Bounded CAS retries so concurrent non-GCP wrappers cannot spin indefinitely.
_MAX_INSTALL_ATTEMPTS = 2
_UNBOUND = object()
# Serializes writes to TrackingServiceClient._log_url.
# Never hold across imports, reflection, or callbacks.
_LOG_URL_HOOK_LOCK = threading.Lock()
_DEFAULT_LOG_URL_SIG = inspect.Signature(
    [
        inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("run_id", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ]
)


def is_log_url_patched(func: object) -> bool:
    """Return True if ``func`` itself is our Managed MLflow _log_url wrapper.

    Checks direct identity rather than outer wrapper chains so external wrappers
    cannot silently match via copied attributes.
    """
    # Storing _gcp_log_url as its own marker value defeats functools.wraps
    # copying __dict__.
    return func is not None and getattr(func, _LOG_URL_PATCH_MARKER, None) is func


def _has_log_url_patch(func: object) -> bool:
    """Return True if ``func`` or its ``__wrapped__`` chain includes our patch."""
    curr: object = func
    seen: set[int] = set()
    for _ in range(_MAX_WRAPPER_CHAIN_DEPTH):
        if curr is None or id(curr) in seen:
            return False
        if is_log_url_patched(curr):
            return True
        seen.add(id(curr))
        curr = getattr(curr, "__wrapped__", None)
    return False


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

        return bool(MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.get())
    except ValueError:
        _logger.warning(
            "Invalid %s value; falling back to env check.",
            _SUPPRESS_URL_ENV_VAR,
            exc_info=True,
        )
    except Exception:
        _logger.debug(
            "Failed to read %s; falling back to env check.",
            _SUPPRESS_URL_ENV_VAR,
            exc_info=True,
        )

    from google_cloud_managed_mlflow import auth

    return auth.is_truthy_env(_SUPPRESS_URL_ENV_VAR)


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


def format_run_summary(
    run_id: str,
    run: Any = None,
    *,
    ui_hint: str | None = None,
    include_emoji: bool = True,
) -> str:
    """Format the terminal summary line printed when a Managed MLflow run ends.

    When ``ui_hint`` is ``None`` or empty/whitespace, emits an IDE-agnostic
    summary without a trailing hint. The returned string always ends with ``\\n``.
    """
    info = getattr(run, "info", None)
    run_name = _non_empty_str(getattr(info, "run_name", None))
    experiment_id = _non_empty_str(getattr(info, "experiment_id", None))
    prefix = _RUN_SUMMARY_PREFIX if include_emoji else ""
    label = f"Run {run_name}" if run_name else "Run"
    details = [f"run_id={run_id}"]
    if experiment_id:
        details.append(f"experiment_id={experiment_id}")
    summary = f"{prefix}{label} ({', '.join(details)})"
    hint = ui_hint.strip() if isinstance(ui_hint, str) else ""
    return f"{summary}. {hint}\n" if hint else f"{summary}\n"


def _contains_terminal_control_or_break(text: str) -> bool:
    return any(unicodedata.category(ch) in {"Cc", "Zl", "Zp"} for ch in text)


def _resolve_run_ui_hint() -> str | None:
    raw_hint = os.environ.get(RUN_UI_HINT_ENV_VAR)
    if not isinstance(raw_hint, str):
        return None
    hint = raw_hint.strip()
    if not hint:
        return None
    if _contains_terminal_control_or_break(hint):
        _logger.debug(
            "Ignoring %s because it contains control characters.",
            RUN_UI_HINT_ENV_VAR,
        )
        return None
    return hint


def _sanitize_for_encoding(text: str, encoding: str) -> str:
    try:
        return text.encode(encoding, errors="replace").decode(
            encoding, errors="replace"
        )
    except LookupError:
        return text.encode("ascii", errors="replace").decode("ascii")


def _write_run_summary(
    run_id: str,
    run: Any,
    *,
    ui_hint: str | None = None,
) -> None:
    """Write the formatted run summary to stdout with encoding fallback."""
    stdout = sys.stdout
    if stdout is None:
        return

    try:
        try:
            stdout.write(
                format_run_summary(run_id, run, ui_hint=ui_hint, include_emoji=True)
            )
            return
        except UnicodeEncodeError:
            pass
        plain = format_run_summary(run_id, run, ui_hint=ui_hint, include_emoji=False)
        raw_encoding = getattr(stdout, "encoding", None)
        encoding = (
            raw_encoding if isinstance(raw_encoding, str) and raw_encoding else None
        )
        if encoding and encoding.lower() != "ascii":
            try:
                stdout.write(_sanitize_for_encoding(plain, encoding))
                return
            except UnicodeEncodeError:
                pass
        stdout.write(_sanitize_for_encoding(plain, "ascii"))
    except Exception:
        _logger.debug("Failed to write run summary to stdout.", exc_info=True)


def _log_gcp_run_summary(store: Any, run_id: str) -> None:
    """Emit a Managed MLflow run summary instead of a broken OSS UI hash URL."""
    if _should_suppress_run_url():
        return

    try:
        run = store.get_run(run_id)
    except Exception:
        _logger.debug(
            "Failed to fetch run %s while formatting run summary.",
            run_id,
            exc_info=True,
        )
        return

    if _is_genai_evaluate_run(run):
        return
    ui_hint = _resolve_run_ui_hint()
    _write_run_summary(run_id, run, ui_hint=ui_hint)


def _is_passthrough_wrapper_sig(sig: inspect.Signature) -> bool:
    params = list(sig.parameters.values())
    if not params:
        return False
    has_varargs = any(
        p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in params
    )
    if not has_varargs:
        return False
    first = params[0]
    if first.kind not in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.VAR_POSITIONAL,
    ):
        return False
    return all(
        p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in params[1:]
    )


def _get_callable_signature(func: Callable[..., Any]) -> inspect.Signature:
    """Resolve the effective call signature for ``func``.

    Walks ``__wrapped__`` one layer at a time (bounded and cycle-guarded)
    only across passthrough wrappers so wrappers adding concrete parameters
    retain those parameters instead of rejecting valid calls.
    """
    curr: object = func
    seen: set[int] = set()
    for _ in range(_MAX_WRAPPER_CHAIN_DEPTH):
        if curr is None or id(curr) in seen or not callable(curr):
            break
        seen.add(id(curr))
        try:
            sig = inspect.signature(curr, follow_wrapped=False)
        except (TypeError, ValueError):
            return _DEFAULT_LOG_URL_SIG
        if not _is_passthrough_wrapper_sig(sig):
            return sig
        next_wrapped = getattr(curr, "__wrapped__", None)
        if next_wrapped is None:
            return sig
        curr = next_wrapped
    return _DEFAULT_LOG_URL_SIG


def _extract_run_id(
    sig: inspect.Signature,
    client: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    try:
        bound = sig.bind(client, *args, **kwargs)
    except TypeError:
        return _UNBOUND
    # 3-tier lookup:
    # 1) Explicit 'run_id' parameter in bound.arguments.
    # 2) Strict single-argument validation for passthrough (*args, **kwargs) wrappers
    #    so extra/unexpected args delegate to original and raise native TypeError.
    # 3) Second positional argument in bound.args (concrete signature with
    #    renamed positional parameter).
    if "run_id" in bound.arguments:
        return bound.arguments["run_id"]
    if _is_passthrough_wrapper_sig(sig):
        if len(bound.args) == 1 and set(bound.kwargs) == {"run_id"}:
            return bound.kwargs["run_id"]
        if len(bound.args) == 2 and not bound.kwargs:
            return bound.args[1]
        return _UNBOUND
    return bound.args[1] if len(bound.args) >= 2 else _UNBOUND


def _call_original(
    original: Callable[..., Any],
    instance: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    getter = getattr(type(original), "__get__", None)
    if callable(getter):
        bound_method: Callable[..., Any] = getter(original, instance, type(instance))
        return bound_method(*args, **kwargs)
    return original(instance, *args, **kwargs)


def _build_log_url_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
    orig_sig = _get_callable_signature(original)

    @functools.wraps(original)
    def _gcp_log_url(self: Any, *args: Any, **kwargs: Any) -> Any:
        store = self.store
        if not _is_gcp_tracking_store(store):
            return _call_original(original, self, args, kwargs)
        run_id = _extract_run_id(orig_sig, self, args, kwargs)
        if run_id is _UNBOUND:
            # Preserve upstream TypeError semantics for malformed or duplicate calls.
            return _call_original(original, self, args, kwargs)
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
    Fails open on unexpected errors so store initialization never raises.
    """
    try:
        loaded_cls = _get_loaded_tracking_client_cls()
        if loaded_cls is not None and _has_log_url_patch(
            getattr(loaded_cls, "_log_url", None)
        ):
            return

        from mlflow.tracking._tracking_service.client import TrackingServiceClient

        client_cls: Any = TrackingServiceClient
        for _ in range(_MAX_INSTALL_ATTEMPTS):
            original = getattr(client_cls, "_log_url", None)
            if _has_log_url_patch(original):
                return
            if not callable(original):
                _logger.debug(
                    "Skipping Managed MLflow _log_url hook: "
                    "_log_url is %s (not callable).",
                    type(original).__name__,
                )
                return

            wrapper = _build_log_url_wrapper(original)
            with _LOG_URL_HOOK_LOCK:
                current = getattr(client_cls, "_log_url", None)
                if _has_log_url_patch(current) or not callable(current):
                    return
                if current is original:
                    client_cls._log_url = wrapper
                    return
        _logger.debug(
            "Skipping Managed MLflow _log_url hook after %d concurrent "
            "replacement attempts.",
            _MAX_INSTALL_ATTEMPTS,
        )
    except Exception:
        _logger.debug(
            "Skipping Managed MLflow _log_url hook due to unexpected error.",
            exc_info=True,
        )


def reset_run_url_hook_for_testing() -> None:
    """Restore patched TrackingServiceClient._log_url when it is directly our wrapper.

    Leaves external or outer wrappers untouched so test teardown never clobbers
    unrelated monkeypatches or third-party hooks.
    """
    with _LOG_URL_HOOK_LOCK:
        target_cls = _get_loaded_tracking_client_cls()
        if target_cls is not None:
            current = getattr(target_cls, "_log_url", None)
            if is_log_url_patched(current):
                original = getattr(current, "__wrapped__", None)
                if original is not None:
                    target_cls._log_url = original
