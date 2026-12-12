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

"""Tests for Managed MLflow scoped run-end URL suppression and summary hook."""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import inspect
import io
import json
import logging
import os
import subprocess
import sys
import threading
import types
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, TypeAlias
from unittest import mock

import mlflow
import pytest
import requests
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.store.tracking.rest_store import RestStore
from mlflow.tracking._tracking_service.client import TrackingServiceClient

from google_cloud_managed_mlflow import _run_url_hook as run_url_hook, tracking_store
from google_cloud_managed_mlflow._run_url_hook import (
    _LOG_URL_HOOK_LOCK,
    _MAX_WRAPPER_CHAIN_DEPTH,
    RUN_UI_HINT_ENV_VAR,
    _is_gcp_tracking_store,
    _is_genai_evaluate_run,
    _should_suppress_run_url,
    format_run_summary,
    install_run_url_hook,
    is_log_url_patched,
    reset_run_url_hook_for_testing,
)

_Cap: TypeAlias = pytest.CaptureFixture[str]
_LogCap: TypeAlias = pytest.LogCaptureFixture
_Mp: TypeAlias = pytest.MonkeyPatch
_NS = "/projects/p/locations/us-central1/namespaces/ns"
_GCP_URI = f"https://mlflow.googleapis.com/v1{_NS}"
_OSS_URI = "http://localhost:5000"
_HTTPS_OSS_URI = "https://oss-mlflow.example.com"
_LOGGER = "google_cloud_managed_mlflow._run_url_hook"
_DAK_HINT = "View it in Data Agent Kit: Data Science > Experiments."
_FORBIDDEN = (
    "googleapis.com",
    "http://",
    "https://",
    "#/experiments/",
    "View run",
    "View experiment",
)
_BAD_ARITY: tuple[tuple[tuple[Any, ...], dict[str, Any]], ...] = (
    ((), {}),
    (("r1", "r2"), {}),
    (("r1",), {"run_id": "r1"}),
    ((), {"run_id": "r1", "extra": 1}),
    ((), {"extra": 1}),
)
_UNSET = object()


@pytest.fixture(autouse=True)
def _isolate_run_url_hook_env(monkeypatch: _Mp) -> Iterator[None]:
    for var in (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT",
        "MLFLOW_GCP_ENDPOINT_OVERRIDE",
        RUN_UI_HINT_ENV_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    import mlflow.tracking._tracking_service.utils as tr_utils
    import mlflow.tracking.fluent as fluent

    monkeypatch.setattr(tr_utils, "_tracking_uri", None, raising=False)
    try:
        yield
    finally:
        stack: Any = getattr(fluent, "_active_run_stack", None)
        if callable(set_stack := getattr(stack, "set", None)):
            set_stack([])
        elif isinstance(stack, list):
            stack.clear()


def _c(*args: Any, **kwargs: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
    return args, kwargs


def _resp(data: dict[str, Any] | None = None) -> requests.Response:
    r = requests.Response()
    r.status_code = 200
    r._content = json.dumps(data or {}).encode("utf-8")
    r.headers["Content-Type"] = "application/json"
    return r


def _run_payload(
    rid: str = "r1",
    eid: str | None = "42",
    name: str | None = "run",
    tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "run_id": rid,
        "run_uuid": rid,
        "status": "RUNNING",
        "start_time": 1700000000000,
        "lifecycle_stage": "active",
    }
    if eid is not None:
        info["experiment_id"] = eid
    if name is not None:
        info["run_name"] = name
    return {
        "run": {
            "info": info,
            "data": {"tags": [{"key": k, "value": v} for k, v in (tags or {}).items()]},
        }
    }


def _runs(*specs: tuple[str, str, str]) -> dict[str, dict[str, Any]]:
    return {r: _run_payload(r, e, n) for r, e, n in specs}


def _fake_run(
    name: str | None = "test-run", eid: str | None = "42", tags: Any = _UNSET
) -> Any:
    return types.SimpleNamespace(
        info=types.SimpleNamespace(run_name=name, experiment_id=eid),
        data=types.SimpleNamespace(tags={} if tags is _UNSET else tags),
    )


def _assert_summary(
    out: str,
    rid: str,
    name: str | None = None,
    eid: str | None = None,
    hint: str | None = None,
) -> None:
    lines = out.splitlines()
    assert len(lines) == 1 and out.endswith("\n"), f"Unexpected stdout: {out!r}"
    line = lines[0]
    assert all(t not in line for t in _FORBIDDEN) and f"run_id={rid}" in line
    assert (f"Run {name} (" if name else "Run (") in line
    assert f"experiment_id={eid}" in line if eid else "experiment_id=" not in line
    assert line.endswith(")" if hint is None else f"). {hint}")


def _assert_log(
    caplog: _LogCap,
    level: int,
    substr: str,
    *,
    exc_type: type[BaseException] | None = None,
) -> None:
    hits = [
        r
        for r in caplog.records
        if r.name == _LOGGER and r.levelno == level and substr in r.getMessage()
    ]
    assert hits, f"Missing log({level}, {substr!r}) in {caplog.records!r}"
    if exc_type is not None:
        assert any(isinstance((r.exc_info or (None, None))[1], exc_type) for r in hits)


@contextlib.contextmanager
def _stub_gcp(
    run: Any = None, *, get_err: Exception | None = None
) -> Iterator[tuple[MlflowClient, Any, Any]]:
    tracking_store.ensure_tracking_store_registered()
    client = MlflowClient(tracking_uri=_GCP_URI)
    get_kw: dict[str, Any] = {
        "autospec": True,
        ("side_effect" if get_err else "return_value"): get_err or run,
    }
    store = client._tracking_client.store
    with (
        mock.patch.object(store, "get_run", **get_kw) as m_g,
        mock.patch.object(store, "update_run_info", autospec=True) as m_u,
    ):
        yield client, m_g, m_u


class _FakeRestBackend:
    def __init__(self, runs: dict[str, dict[str, Any]] | None = None) -> None:
        self._lock = threading.Lock()
        self.runs: dict[str, dict[str, Any]] = dict(runs or {})
        self.update_run_calls: list[dict[str, Any]] = []
        self._n = 0

    def handle(self, *args: Any, **kwargs: Any) -> requests.Response:
        ep, params, body = (
            str(kwargs.get("endpoint", "")),
            kwargs.get("params") or {},
            kwargs.get("json") or {},
        )
        with self._lock:
            if ep.endswith("/runs/create"):
                self._n += 1
                rid = f"run-created-{self._n}"
                tags = {
                    t["key"]: t["value"]
                    for t in body.get("tags", [])
                    if isinstance(t, dict) and "key" in t and "value" in t
                }
                self.runs[rid] = _run_payload(
                    rid,
                    str(body.get("experiment_id", "0")),
                    body.get("run_name") or f"auto-{self._n}",
                    tags,
                )
                return _resp(self.runs[rid])
            if ep.endswith("/runs/get"):
                return _resp(
                    self.runs[str(params.get("run_id") or body.get("run_id") or "")]
                )
            if ep.endswith("/runs/update"):
                rid = str(body.get("run_id", ""))
                self.update_run_calls.append(dict(body))
                existing = self.runs.get(rid)
                info = (
                    dict(existing["run"]["info"])
                    if existing
                    else _run_payload(rid)["run"]["info"]
                )
                info.update(
                    status=str(body.get("status", "FINISHED")),
                    end_time=body.get("end_time", 1700000001000),
                )
                if existing:
                    existing["run"]["info"] = info
                return _resp({"run_info": info})
        if ep.endswith("/experiments/get"):
            eid = str(params.get("experiment_id", "0"))
            return _resp(
                {
                    "experiment": {
                        "experiment_id": eid,
                        "name": f"e-{eid}",
                        "artifact_location": f"gs://b/e/{eid}",
                        "lifecycle_stage": "active",
                    }
                }
            )
        raise AssertionError(f"Unexpected REST endpoint in test backend: {ep!r}")


@contextlib.contextmanager
def _rest_backend(
    runs: dict[str, dict[str, Any]] | None = None,
    *,
    uri: str | None = None,
    exp_id: str | None = None,
) -> Iterator[_FakeRestBackend]:
    backend = _FakeRestBackend(runs=runs)
    tracking_store.ensure_tracking_store_registered()
    if uri is not None:
        mlflow.set_tracking_uri(uri)
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch(
                "mlflow.utils.rest_utils.http_request",
                autospec=True,
                side_effect=backend.handle,
            )
        )
        if exp_id is not None:
            stack.enter_context(
                mock.patch("mlflow.tracking.fluent._active_experiment_id", exp_id)
            )
        yield backend


class _SigHookLogUrl:
    def __init__(
        self,
        on_sig: Callable[[], None] | Exception,
        delegate: Callable[[Any, str], None] | None = None,
    ) -> None:
        self._on_sig, self._delegate = on_sig, delegate
        self.lock_states: list[bool] = []

    @property
    def __signature__(self) -> inspect.Signature:
        self.lock_states.append(_LOG_URL_HOOK_LOCK.locked())
        if isinstance(self._on_sig, Exception):
            raise self._on_sig
        self._on_sig()
        return inspect.Signature(
            [
                inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                inspect.Parameter("run_id", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            ]
        )

    def __get__(self, inst: Any, owner: Any = None) -> Any:
        return self if inst is None else types.MethodType(self, inst)

    def __call__(self, client: Any, run_id: str) -> None:
        if self._delegate:
            self._delegate(client, run_id)


class _BrokenPipeStdout:
    def __init__(self, *, fail_after_unicode: bool = False) -> None:
        self._fail_after_unicode, self._calls, self.encoding = (
            fail_after_unicode,
            0,
            "ascii" if fail_after_unicode else "utf-8",
        )

    def write(self, text: str) -> int:
        self._calls += 1
        if self._fail_after_unicode and self._calls == 1:
            text.encode("ascii")
        raise BrokenPipeError("stdout closed")


class TestRunSummaryFormatting:
    @pytest.mark.parametrize(
        ("run_name", "exp_id", "expected"),
        [
            (None, "42", "🏃 Run (run_id=r1, experiment_id=42)\n"),
            ("", "42", "🏃 Run (run_id=r1, experiment_id=42)\n"),
            ("named", None, "🏃 Run named (run_id=r1)\n"),
            ("named", "", "🏃 Run named (run_id=r1)\n"),
            (None, None, "🏃 Run (run_id=r1)\n"),
            ("exp0", "0", "🏃 Run exp0 (run_id=r1, experiment_id=0)\n"),
            (None, "0", "🏃 Run (run_id=r1, experiment_id=0)\n"),
        ],
    )
    def test_run_summary_field_edge_cases(
        self, run_name: str | None, exp_id: str | None, expected: str, capsys: _Cap
    ) -> None:
        with _stub_gcp(_fake_run(run_name, exp_id)) as (c, _, m_u):
            c.set_terminated("r1")
        assert capsys.readouterr().out == expected
        m_u.assert_called_once()

    @pytest.mark.parametrize(
        ("has_run", "hint", "emoji", "expected"),
        [
            (True, None, True, "🏃 Run my-run (run_id=r1, experiment_id=42)\n"),
            (True, "   ", True, "🏃 Run my-run (run_id=r1, experiment_id=42)\n"),
            (True, "", True, "🏃 Run my-run (run_id=r1, experiment_id=42)\n"),
            (
                True,
                "Open.",
                True,
                "🏃 Run my-run (run_id=r1, experiment_id=42). Open.\n",
            ),
            (True, None, False, "Run my-run (run_id=r1, experiment_id=42)\n"),
            (True, "Open.", False, "Run my-run (run_id=r1, experiment_id=42). Open.\n"),
            (False, "", True, "🏃 Run (run_id=r1)\n"),
        ],
    )
    def test_format_run_summary_ui_hint_and_emoji_parametrization(
        self, has_run: bool, hint: str | None, emoji: bool, expected: str
    ) -> None:
        assert (
            format_run_summary(
                "r1",
                _fake_run("my-run", "42") if has_run else None,
                ui_hint=hint,
                include_emoji=emoji,
            )
            == expected
        )

    @pytest.mark.parametrize(
        ("env_val", "expected_hint"),
        [(None, None), ("", None), ("   ", None), (f"  {_DAK_HINT}  ", _DAK_HINT)],
    )
    def test_run_ui_hint_env_var_opt_in_and_blank_values(
        self,
        env_val: str | None,
        expected_hint: str | None,
        monkeypatch: _Mp,
        capsys: _Cap,
    ) -> None:
        if env_val is not None:
            monkeypatch.setenv(RUN_UI_HINT_ENV_VAR, env_val)
        with _rest_backend(
            _runs(("gcp-h", "14", "hint-gcp"), ("oss-h", "15", "hint-oss"))
        ):
            MlflowClient(tracking_uri=_GCP_URI).set_terminated("gcp-h")
            _assert_summary(
                capsys.readouterr().out, "gcp-h", "hint-gcp", "14", expected_hint
            )
            MlflowClient(tracking_uri=_OSS_URI).set_terminated("oss-h")
            oss_out = capsys.readouterr().out
            assert (
                f"{_OSS_URI}/#/experiments/15/runs/oss-h" in oss_out
                and "Data Agent Kit" not in oss_out
            )

    @pytest.mark.parametrize(
        "bad_hint",
        ["a\nb", "a\rb", "a\tb", "a\x1bb", "a\x85b", "a\x9bb", "a\u2028b", "a\u2029b"],
    )
    def test_run_ui_hint_env_var_ignores_control_characters(
        self, bad_hint: str, monkeypatch: _Mp, capsys: _Cap, caplog: _LogCap
    ) -> None:
        monkeypatch.setenv(RUN_UI_HINT_ENV_VAR, bad_hint)
        with (
            caplog.at_level(logging.DEBUG, logger=_LOGGER),
            _stub_gcp(_fake_run("ctrl", "16")) as (c, _, m_u),
        ):
            c.set_terminated("ctrl-1")
        _assert_summary(capsys.readouterr().out, "ctrl-1", "ctrl", "16")
        _assert_log(caplog, logging.DEBUG, RUN_UI_HINT_ENV_VAR)
        m_u.assert_called_once()


class TestRunLifecycleAndStatuses:
    @pytest.mark.parametrize(
        ("base_prefix", "override"),
        [
            ("https://mlflow.googleapis.com/v1", None),
            ("https://us-central1-mlflow.googleapis.com/v1", None),
            ("https://custom.sub.googleapis.com/v1alpha", None),
            (
                "https://custom-gw.example.com:8443/v1",
                "https://custom-gw.example.com:8443",
            ),
        ],
    )
    def test_with_start_run_prints_summary_across_hosts(
        self, base_prefix: str, override: str | None, monkeypatch: _Mp, capsys: _Cap
    ) -> None:
        if override is not None:
            monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", override)
        with _rest_backend(uri=f"{base_prefix}{_NS}", exp_id="42"):
            with mlflow.start_run(experiment_id="42", run_name="model-train") as run:
                rid = run.info.run_id
        out = capsys.readouterr().out
        _assert_summary(out, rid, "model-train", "42")
        assert out == f"🏃 Run model-train (run_id={rid}, experiment_id=42)\n"

    def test_explicit_start_run_and_end_run_prints_summary(self, capsys: _Cap) -> None:
        with _rest_backend(uri=_GCP_URI, exp_id="42"):
            run = mlflow.start_run(experiment_id="42", run_name="explicit-run")
            try:
                pass
            finally:
                mlflow.end_run()
        _assert_summary(capsys.readouterr().out, run.info.run_id, "explicit-run", "42")

    def test_loopback_override_store_prints_summary(
        self, monkeypatch: _Mp, capsys: _Cap
    ) -> None:
        origin = "http://127.0.0.1:8080"
        uri = f"{origin}/v1{_NS}"
        monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", origin)
        store = tracking_store.build_tracking_store(uri)
        assert isinstance(store, tracking_store.GcpTrackingRestStore)
        with (
            mock.patch(
                "mlflow.tracking._tracking_service.utils._get_store",
                autospec=True,
                return_value=store,
            ),
            _rest_backend(_runs(("lb-1", "5", "emu"))),
        ):
            MlflowClient(tracking_uri=uri).set_terminated("lb-1")
        _assert_summary(capsys.readouterr().out, "lb-1", "emu", "5")

    @pytest.mark.parametrize("status", [None, "FINISHED", "FAILED", "KILLED"])
    def test_termination_statuses_print_summary(
        self, status: str | None, capsys: _Cap
    ) -> None:
        name = f"run-{(status or 'default').lower()}"
        with _rest_backend(_runs(("st-1", "12", name))) as backend:
            client = MlflowClient(tracking_uri=_GCP_URI)
            client.set_terminated("st-1") if status is None else client.set_terminated(
                "st-1", status=status
            )
        _assert_summary(capsys.readouterr().out, "st-1", name, "12")
        assert backend.update_run_calls[-1]["status"] == (status or "FINISHED")

    def test_context_manager_exception_marks_failed_and_prints_summary(
        self, capsys: _Cap
    ) -> None:
        with _rest_backend(uri=_GCP_URI, exp_id="9") as backend:
            rid = ""
            with pytest.raises(RuntimeError, match="boom"):
                with mlflow.start_run(experiment_id="9", run_name="failing") as run:
                    rid = run.info.run_id
                    raise RuntimeError("boom")
        _assert_summary(capsys.readouterr().out, rid, "failing", "9")
        assert backend.update_run_calls[-1]["status"] == "FAILED"

    def test_nested_runs_print_summary_for_child_and_parent(self, capsys: _Cap) -> None:
        with _rest_backend(uri=_GCP_URI, exp_id="10"):
            with mlflow.start_run(experiment_id="10", run_name="parent") as parent:
                with mlflow.start_run(
                    experiment_id="10", run_name="child", nested=True
                ) as child:
                    cid = child.info.run_id
                pid = parent.info.run_id
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 2
        _assert_summary(lines[0] + "\n", cid, "child", "10")
        _assert_summary(lines[1] + "\n", pid, "parent", "10")


class TestMultiBackendCoexistence:
    def test_multi_backend_coexistence_sequential(
        self, tmp_path: Path, capsys: _Cap
    ) -> None:
        with _rest_backend(
            _runs(
                ("gcp-1", "101", "g1"),
                ("http-1", "202", "o1"),
                ("https-1", "303", "o2"),
                ("gcp-2", "104", "g2"),
            )
        ):
            gcp = MlflowClient(tracking_uri=_GCP_URI)
            gcp.set_terminated("gcp-1")
            _assert_summary(capsys.readouterr().out, "gcp-1", "g1", "101")
            for uri, rid, name, eid in (
                (_OSS_URI, "http-1", "o1", "202"),
                (_HTTPS_OSS_URI, "https-1", "o2", "303"),
            ):
                MlflowClient(tracking_uri=uri).set_terminated(rid)
                out = capsys.readouterr().out
                assert (
                    f"View run {name} at: {uri}/#/experiments/{eid}/runs/{rid}" in out
                )
                assert f"View experiment at: {uri}/#/experiments/{eid}" in out
            local = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlruns.db'}")
            lr = local.create_run(experiment_id="0", run_name="local")
            capsys.readouterr()
            local.set_terminated(lr.info.run_id)
            assert capsys.readouterr().out == ""
            gcp.set_terminated("gcp-2")
            _assert_summary(capsys.readouterr().out, "gcp-2", "g2", "104")

    def test_multi_backend_coexistence_concurrent_threads(self, tmp_path: Path) -> None:
        num, backends = (
            4,
            (
                (_GCP_URI, "gcp", "1"),
                (_OSS_URI, "http", "2"),
                (_HTTPS_OSS_URI, "https", "3"),
            ),
        )
        specs = [
            (f"{p}-t-{i}", f"{ep}{i}", f"{p}-th-{i}")
            for i in range(num)
            for _, p, ep in backends
        ]
        local = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'concurrent.db'}")
        local_rid = local.create_run(
            experiment_id="0", run_name="sqlite-th-0"
        ).info.run_id
        written, write_lock, barrier = (
            [],
            threading.Lock(),
            threading.Barrier(num * 3 + 1),
        )

        def _write(text: str) -> int:
            with write_lock:
                written.append(text)
            return len(text)

        def _worker(target: MlflowClient | str, rid: str) -> None:
            try:
                client = (
                    MlflowClient(tracking_uri=target)
                    if isinstance(target, str)
                    else target
                )
                barrier.wait(timeout=10)
                client.set_terminated(rid)
            except BaseException:
                barrier.abort()
                raise

        jobs: list[tuple[MlflowClient | str, str]] = [
            (uri, f"{p}-t-{i}") for i in range(num) for uri, p, _ in backends
        ] + [(local, local_rid)]
        stream = types.SimpleNamespace(
            encoding="utf-8", write=_write, flush=lambda: None
        )
        with (
            _rest_backend(_runs(*specs)),
            mock.patch.object(sys, "stdout", stream),
            concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool,
        ):
            for fut in [pool.submit(_worker, t, r) for t, r in jobs]:
                fut.result(timeout=15)

        combined = "".join(written)
        lines = combined.splitlines()
        assert "googleapis.com" not in combined and local_rid not in combined
        for i in range(num):
            _assert_summary(
                next(ln for ln in lines if f"gcp-t-{i}" in ln) + "\n",
                f"gcp-t-{i}",
                f"gcp-th-{i}",
                f"1{i}",
            )
            assert sum(1 for ln in lines if f"gcp-t-{i}" in ln) == 1
            for uri, p, ep in backends[1:]:
                hits = [ln for ln in lines if f"{p}-t-{i}" in ln]
                url = f"{uri}/#/experiments/{ep}{i}/runs/{p}-t-{i}"
                assert len(hits) == 1 and f"View run {p}-th-{i} at: {url}" in hits[0]

    def test_non_google_only_never_patches_log_url_in_process(
        self, tmp_path: Path, capsys: _Cap
    ) -> None:
        orig: Any = TrackingServiceClient._log_url
        assert (
            not is_log_url_patched(orig)
            and tracking_store.ensure_tracking_store_registered()
        )
        with _rest_backend(_runs(("oss-http", "1", "h"), ("oss-https", "2", "s"))):
            for uri, rid in ((_OSS_URI, "oss-http"), (_HTTPS_OSS_URI, "oss-https")):
                mlflow.set_tracking_uri(uri)
                MlflowClient(tracking_uri=uri).set_terminated(rid)
            sc = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'non_g.db'}")
            sc.set_terminated(sc.create_run(experiment_id="0").info.run_id)
        assert TrackingServiceClient._log_url is orig and not is_log_url_patched(orig)
        out = capsys.readouterr().out
        assert (
            f"{_OSS_URI}/#/experiments/1/runs/oss-http" in out
            and f"{_HTTPS_OSS_URI}/#/experiments/2/runs/oss-https" in out
        )

    def test_non_google_only_never_patches_log_url_fresh_subprocess(self) -> None:
        code = "\n".join(
            [
                "import sys",
                "from mlflow.tracking._tracking_service.client import (",
                "    TrackingServiceClient as TC,",
                ")",
                "orig = TC._log_url",
                "import google_cloud_managed_mlflow.tracking_store as ts",
                "assert ts.ensure_tracking_store_registered() is True",
                f"ts.build_tracking_store({_HTTPS_OSS_URI!r})",
                "assert 'google_cloud_managed_mlflow._run_url_hook' not in sys.modules",
                "assert TC._log_url is orig",
                "from google_cloud_managed_mlflow import _run_url_hook as h",
                "assert not h.is_log_url_patched(TC._log_url)",
                "print('OK')",
            ]
        )
        root, pp = (
            str(Path(__file__).resolve().parent.parent),
            os.environ.get("PYTHONPATH", ""),
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
            env={**os.environ, "PYTHONPATH": f"{root}{os.pathsep}{pp}" if pp else root},
        )
        assert res.returncode == 0 and "OK" in res.stdout, res.stderr


class TestSuppressionParity:
    @pytest.mark.parametrize(
        ("env_val", "suppressed", "warn"),
        [
            ("true", True, False),
            ("TRUE", True, False),
            ("1", True, False),
            ("false", False, False),
            ("0", False, False),
            ("", False, True),
            ("invalid", False, True),
            ("yes", True, True),
        ],
    )
    def test_suppression_env_var_parity_and_malformed_values(
        self,
        env_val: str,
        suppressed: bool,
        warn: bool,
        monkeypatch: _Mp,
        capsys: _Cap,
        caplog: _LogCap,
    ) -> None:
        monkeypatch.setenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", env_val)
        with (
            caplog.at_level(logging.WARNING, logger=_LOGGER),
            _stub_gcp(_fake_run("env", "15")) as (c, m_g, m_u),
        ):
            assert is_log_url_patched(TrackingServiceClient._log_url)
            c.set_terminated("run-env")
        if warn:
            _assert_log(
                caplog, logging.WARNING, "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"
            )
        out = capsys.readouterr().out
        assert (
            (out == "" and m_g.call_count == 0) if suppressed else (m_g.call_count == 1)
        )
        if not suppressed:
            _assert_summary(out, "run-env", "env", "15")
        m_u.assert_called_once()

    @pytest.mark.parametrize(
        "env_val,expected",
        [("true", True), ("1", True), ("false", False), ("0", False), (None, False)],
    )
    @pytest.mark.parametrize(
        "mode", ["import_error", "attribute_error", "runtime_error"]
    )
    def test_should_suppress_run_url_fallback_logs_debug_without_warning(
        self,
        mode: str,
        env_val: str | None,
        expected: bool,
        monkeypatch: _Mp,
        caplog: _LogCap,
    ) -> None:
        if env_val is not None:
            monkeypatch.setenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", env_val)
        mod: Any = (
            None
            if mode == "import_error"
            else types.ModuleType("mlflow.environment_variables")
        )
        if mode == "runtime_error":
            mod.MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT = mock.Mock(
                get=mock.Mock(side_effect=RuntimeError("boom"))
            )
        monkeypatch.setitem(sys.modules, "mlflow.environment_variables", mod)
        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            assert _should_suppress_run_url() is expected
        _assert_log(caplog, logging.DEBUG, "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT")
        assert not any(
            r.name == _LOGGER and r.levelno >= logging.WARNING for r in caplog.records
        )

    def test_suppression_parity_databricks_notebook_skips_output_and_get_run(
        self, capsys: _Cap
    ) -> None:
        with (
            mock.patch(
                "mlflow.utils.databricks_utils.is_in_databricks_notebook",
                autospec=True,
                return_value=True,
            ),
            _stub_gcp() as (c, m_g, m_u),
        ):
            c.set_terminated("dbx-run")
        assert capsys.readouterr().out == "" and m_g.call_count == 0
        m_u.assert_called_once()

    def test_suppression_parity_genai_evaluate_run_tag(self, capsys: _Cap) -> None:
        from mlflow.utils.mlflow_tags import (
            MLFLOW_RUN_TYPE,
            MLFLOW_RUN_TYPE_GENAI_EVALUATE,
        )

        runs = {
            "eval": _run_payload(
                "eval", "88", "genai", {MLFLOW_RUN_TYPE: MLFLOW_RUN_TYPE_GENAI_EVALUATE}
            ),
            "norm": _run_payload("norm", "88", "regular", {MLFLOW_RUN_TYPE: "other"}),
        }
        with _rest_backend(runs) as backend:
            client = MlflowClient(tracking_uri=_GCP_URI)
            client.set_terminated("eval")
            assert (
                capsys.readouterr().out == ""
                and backend.update_run_calls[-1]["run_id"] == "eval"
            )
            client.set_terminated("norm")
            _assert_summary(capsys.readouterr().out, "norm", "regular", "88")

    @pytest.mark.parametrize("mode", ["import_error", "attribute_error"])
    def test_is_genai_evaluate_run_import_error_fallback(
        self, mode: str, monkeypatch: _Mp
    ) -> None:
        monkeypatch.setitem(
            sys.modules,
            "mlflow.utils.mlflow_tags",
            None
            if mode == "import_error"
            else types.ModuleType("mlflow.utils.mlflow_tags"),
        )
        assert (
            _is_genai_evaluate_run(_fake_run(tags={"mlflow.runType": "genai_evaluate"}))
            is True
        )
        assert (
            _is_genai_evaluate_run(_fake_run(tags={"mlflow.runType": "other"})) is False
        )


class TestStdoutEncodingAndResilience:
    def test_get_run_failure_skips_summary_and_updates_run_info(
        self, capsys: _Cap, caplog: _LogCap
    ) -> None:
        with (
            caplog.at_level(logging.DEBUG, logger=_LOGGER),
            _stub_gcp(get_err=MlflowException("err")) as (c, _, m_u),
        ):
            c.set_terminated("resilient-99", status="FINISHED", end_time=123456)
        assert capsys.readouterr().out == ""
        _assert_log(caplog, logging.DEBUG, "resilient-99")
        m_u.assert_called_once()
        assert (
            m_u.call_args.args[0] == "resilient-99"
            and m_u.call_args.kwargs["end_time"] == 123456
        )

    @pytest.mark.parametrize(
        ("enc", "name", "rid", "out_name"),
        [
            ("ascii", "plain", "a1", "plain"),
            ("ascii", "café-🚀", "a1", "caf?-?"),
            ("latin-1", "café-🚀", "l1", "café-?"),
        ],
    )
    def test_unicode_encode_error_falls_back_to_stream_encoding(
        self, enc: str, name: str, rid: str, out_name: str
    ) -> None:
        buf = io.BytesIO()
        stream = io.TextIOWrapper(buf, encoding=enc)
        with (
            _stub_gcp(_fake_run(name, "7")) as (c, _, m_u),
            mock.patch.object(sys, "stdout", stream),
        ):
            c.set_terminated(rid)
            stream.flush()
        written = buf.getvalue().decode(enc)
        assert written == f"Run {out_name} (run_id={rid}, experiment_id=7)\n"
        assert "🏃" not in written and all(t not in written for t in _FORBIDDEN)
        m_u.assert_called_once()

    @pytest.mark.parametrize(
        "stream_encoding", ["unknown-codec-xyz", "utf-8", object()]
    )
    def test_stdout_encoding_fallback_streams(self, stream_encoding: Any) -> None:
        written: list[str] = []

        class _AsciiStdout:
            encoding = stream_encoding

            def write(self, text: str) -> int:
                text.encode("ascii")
                written.append(text)
                return len(text)

        with (
            _stub_gcp(_fake_run("café-run", "4")) as (c, _, m_u),
            mock.patch.object(sys, "stdout", _AsciiStdout()),
        ):
            c.set_terminated("enc-1")
        assert written == ["Run caf?-run (run_id=enc-1, experiment_id=4)\n"]
        m_u.assert_called_once()

    @pytest.mark.parametrize(
        ("stdout_factory", "expected_writes"),
        [
            (lambda: None, 0),
            (lambda: _BrokenPipeStdout(), 1),
            (lambda: _BrokenPipeStdout(fail_after_unicode=True), 2),
        ],
    )
    def test_stdout_resilience_updates_run_info(
        self, stdout_factory: Callable[[], Any], expected_writes: int
    ) -> None:
        stdout_obj = stdout_factory()
        with (
            _stub_gcp(_fake_run("resilient", "8")) as (c, _, m_u),
            mock.patch.object(sys, "stdout", stdout_obj),
        ):
            c.set_terminated("pipe-1")
        if stdout_obj is not None:
            assert stdout_obj._calls == expected_writes
        m_u.assert_called_once()


class TestSignatureAndWrapperInterop:
    def _interop(
        self,
        monkeypatch: _Mp,
        capsys: _Cap,
        wrapper: Any,
        gcp: Sequence[str | tuple[str, tuple[tuple[Any, ...], dict[str, Any]]]],
        oss: Sequence[tuple[tuple[Any, ...], dict[str, Any]]] = (),
        bad: Sequence[tuple[tuple[Any, ...], dict[str, Any]]] = (),
    ) -> Any:
        monkeypatch.setattr(TrackingServiceClient, "_log_url", wrapper)
        norm = [(x, ((x,), {})) if isinstance(x, str) else x for x in gcp]
        with _stub_gcp(_fake_run("w-run", "35")) as (c, _, _):
            assert is_log_url_patched(TrackingServiceClient._log_url)
            tc: Any = c._tracking_client
            for _, (args, kwargs) in norm:
                tc._log_url(*args, **kwargs)
            for args, kwargs in bad:
                with pytest.raises(TypeError):
                    tc._log_url(*args, **kwargs)
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == len(norm)
        for line, (rid, _) in zip(lines, norm, strict=True):
            _assert_summary(line + "\n", rid, "w-run", "35")
        if not oss:
            return None
        oss_tc: Any = MlflowClient(tracking_uri=_OSS_URI)._tracking_client
        for args, kwargs in oss:
            oss_tc._log_url(*args, **kwargs)
        return oss_tc

    @pytest.mark.parametrize("bad_run_id", ["", None, 123])
    def test_empty_and_non_string_run_id_on_gcp_store_returns_none_without_dead_url(
        self, bad_run_id: Any, capsys: _Cap
    ) -> None:
        with _stub_gcp() as (c, m_get, _):
            tc: Any = c._tracking_client
            assert tc._log_url(bad_run_id) is None
        assert capsys.readouterr().out == "" and m_get.call_count == 0

    @pytest.mark.parametrize(("args", "kwargs"), _BAD_ARITY)
    def test_malformed_arity_preserves_stock_type_error(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        tracking_store.ensure_tracking_store_registered()
        tc: Any = MlflowClient(tracking_uri=_GCP_URI)._tracking_client
        with pytest.raises(TypeError):
            tc._log_url(*args, **kwargs)

    def test_log_url_keyword_argument_invocation(self, capsys: _Cap) -> None:
        with _rest_backend(_runs(("kw-gcp", "55", "kw-g"), ("kw-oss", "66", "kw-o"))):
            MlflowClient(tracking_uri=_GCP_URI)._tracking_client._log_url(
                run_id="kw-gcp"
            )
            _assert_summary(capsys.readouterr().out, "kw-gcp", "kw-g", "55")
            MlflowClient(tracking_uri=_OSS_URI)._tracking_client._log_url(
                run_id="kw-oss"
            )
            assert f"{_OSS_URI}/#/experiments/66/runs/kw-oss" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "shape", ["renamed", "extra_opt", "extra_kw", "stacked", "non_self"]
    )
    def test_wrapper_signature_shapes_and_passthrough_interop(
        self, shape: str, monkeypatch: _Mp, capsys: _Cap
    ) -> None:
        calls: list[tuple[Any, ...]] = []

        def _orig(client: Any, run_id: str) -> None:
            assert not _is_gcp_tracking_store(client.store)
            calls.append((run_id, "orig"))

        if shape == "renamed":

            def _renamed(self: Any, rid: str) -> None:
                assert not _is_gcp_tracking_store(self.store)
                calls.append((rid,))

            self._interop(monkeypatch, capsys, _renamed, ["r1"], [_c("oss-r")])
            assert calls == [("oss-r",)]
        elif shape == "extra_opt":

            def _future(self: Any, run_id: str, run: Any = None) -> None:
                raise AssertionError(f"Stock _log_url leaked for {run_id!r}")

            self._interop(
                monkeypatch,
                capsys,
                _future,
                [("o1", _c("o1", run=None)), ("o1", _c(run_id="o1", run=_fake_run()))],
            )
        elif shape == "extra_kw":

            @functools.wraps(_orig)
            def _wrap(self: Any, run_id: str, *, source: str = "sdk") -> None:
                assert not _is_gcp_tracking_store(self.store)
                calls.append((run_id, source))
                _orig(self, run_id)

            self._interop(
                monkeypatch,
                capsys,
                _wrap,
                [("e1", _c("e1", source="nb")), ("e2", _c(run_id="e2", source="cli"))],
                [_c("oss", source="oss")],
            )
            assert calls == [("oss", "oss"), ("oss", "orig")]
        elif shape == "stacked":

            @functools.wraps(_orig)
            def _mid(client: Any, run_id: str, *, source: str = "sdk") -> None:
                calls.append((run_id, source))
                _orig(client, run_id)

            @functools.wraps(_mid)
            def _outer(client: Any, *args: Any, **kwargs: Any) -> Any:
                return _mid(client, *args, **kwargs)

            self._interop(
                monkeypatch,
                capsys,
                _outer,
                [("s1", _c("s1", source="nb"))],
                [_c("oss", source="cli")],
            )
            assert calls == [("oss", "cli"), ("oss", "orig")]
        else:

            @functools.wraps(_orig)
            def _pass(client: Any, *args: Any, **kwargs: Any) -> Any:
                return _orig(client, *args, **kwargs)

            self._interop(monkeypatch, capsys, _pass, ["ns-1"], bad=[_c(unexpected=1)])

    def test_descriptor_method_wrapper_binds_instance_on_non_gcp_store(
        self, monkeypatch: _Mp, capsys: _Cap
    ) -> None:
        bound: list[tuple[Any, str]] = []

        class _Desc:
            def __get__(self, inst: Any, owner: Any = None) -> Any:
                if inst is None:
                    return self

                def _bound(run_id: str) -> None:
                    assert not _is_gcp_tracking_store(inst.store)
                    bound.append((inst, run_id))

                return _bound

            def __call__(self, inst: Any, run_id: str) -> None:
                raise AssertionError("Expected descriptor __get__ binding")

        oss_tc = self._interop(
            monkeypatch, capsys, _Desc(), ["desc-gcp"], [_c("desc-oss")]
        )
        assert bound == [(oss_tc, "desc-oss")]

    @pytest.mark.parametrize(
        "include_self", [True, False], ids=["with_self", "varargs"]
    )
    def test_varargs_wrapper_handles_keyword_run_id_and_rejects_malformed_and_duplicate(
        self, include_self: bool, monkeypatch: _Mp, capsys: _Cap
    ) -> None:
        delegated: list[str] = []

        def _inner(self: Any, run_id: str) -> None:
            assert not _is_gcp_tracking_store(self.store)
            delegated.append(run_id)

        wrap: Any = (
            (lambda self, *a, **kw: _inner(self, *a, **kw))
            if include_self
            else (lambda *a, **kw: _inner(*a, **kw))
        )
        self._interop(
            monkeypatch,
            capsys,
            wrap,
            ["vp-1", ("vk-1", _c(run_id="vk-1"))],
            [_c("op"), _c(run_id="ok")],
            _BAD_ARITY,
        )
        assert delegated == ["op", "ok"]

    @pytest.mark.parametrize(
        "err",
        [ValueError("no sig"), TypeError("bad")],
        ids=["value_error", "type_error"],
    )
    def test_uninspectable_callable_falls_back_to_default_signature(
        self, err: Exception, monkeypatch: _Mp, capsys: _Cap
    ) -> None:
        delegated: list[str] = []

        def _delegate(client: Any, run_id: str) -> None:
            assert not _is_gcp_tracking_store(client.store)
            delegated.append(run_id)

        self._interop(
            monkeypatch,
            capsys,
            _SigHookLogUrl(err, _delegate),
            ["op-1", ("ok-1", _c(run_id="ok-1"))],
            [_c("oss-op")],
            _BAD_ARITY,
        )
        assert delegated == ["oss-op"]


class TestHookInstallationAndReset:
    def test_install_run_url_hook_idempotent_and_thread_safe(self) -> None:
        orig: Any = TrackingServiceClient._log_url
        assert not is_log_url_patched(orig)
        barrier = threading.Barrier(16)

        def _installer() -> None:
            try:
                barrier.wait(timeout=10)
                install_run_url_hook()
            except BaseException:
                barrier.abort()
                raise

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            for fut in [pool.submit(_installer) for _ in range(16)]:
                fut.result(timeout=10)
        patched = TrackingServiceClient._log_url
        assert (
            is_log_url_patched(patched)
            and getattr(patched, "__wrapped__", None) is orig
        )
        install_run_url_hook()
        assert TrackingServiceClient._log_url is patched
        reset_run_url_hook_for_testing()
        assert TrackingServiceClient._log_url is orig

    @pytest.mark.parametrize("scenario", ["retry", "peer_wins", "exhausted"])
    def test_install_run_url_hook_cas_races(
        self, scenario: str, monkeypatch: _Mp, caplog: _LogCap
    ) -> None:
        tc_cls: Any = TrackingServiceClient
        if scenario == "retry":
            second = _SigHookLogUrl(lambda: None)
            first = _SigHookLogUrl(lambda: setattr(tc_cls, "_log_url", second))
            monkeypatch.setattr(tc_cls, "_log_url", first)
            install_run_url_hook()
            assert first.lock_states == [False] and second.lock_states == [False]
            assert (
                is_log_url_patched(tc_cls._log_url)
                and getattr(tc_cls._log_url, "__wrapped__", None) is second
            )
        elif scenario == "peer_wins":
            monkeypatch.setattr(tc_cls, "_log_url", lambda self, run_id: None)
            install_run_url_hook()
            winner = tc_cls._log_url
            reset_run_url_hook_for_testing()
            raced = _SigHookLogUrl(lambda: setattr(tc_cls, "_log_url", winner))
            monkeypatch.setattr(tc_cls, "_log_url", raced)
            install_run_url_hook()
            assert len(raced.lock_states) == 1 and tc_cls._log_url is winner
        else:
            attempts = 0

            def _swap() -> None:
                nonlocal attempts
                attempts += 1
                tc_cls._log_url = _SigHookLogUrl(_swap)

            monkeypatch.setattr(tc_cls, "_log_url", _SigHookLogUrl(_swap))
            with caplog.at_level(logging.DEBUG, logger=_LOGGER):
                install_run_url_hook()
            assert (
                attempts == run_url_hook._MAX_INSTALL_ATTEMPTS
                and not is_log_url_patched(tc_cls._log_url)
            )
            _assert_log(caplog, logging.DEBUG, "concurrent replacement attempts")

    def test_install_run_url_hook_fails_open_when_log_url_missing_or_non_callable(
        self, monkeypatch: _Mp
    ) -> None:
        tc_cls: Any = TrackingServiceClient
        monkeypatch.setattr(tc_cls, "_log_url", "not-callable")
        install_run_url_hook()
        assert tc_cls._log_url == "not-callable" and not is_log_url_patched(
            tc_cls._log_url
        )
        monkeypatch.delattr(tc_cls, "_log_url")
        install_run_url_hook()
        assert not hasattr(tc_cls, "_log_url")

    @pytest.mark.parametrize("mode", ["unimportable_client", "unexpected_error"])
    def test_install_run_url_hook_fails_open_on_import_or_unexpected_error(
        self, mode: str, monkeypatch: _Mp, caplog: _LogCap
    ) -> None:
        if mode == "unimportable_client":
            monkeypatch.setitem(
                sys.modules, "mlflow.tracking._tracking_service.client", None
            )
            exc_type: type[BaseException] = ImportError
        else:
            monkeypatch.setattr(
                TrackingServiceClient, "_log_url", _SigHookLogUrl(RuntimeError("crash"))
            )
            exc_type = RuntimeError
        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            install_run_url_hook()
        assert not is_log_url_patched(TrackingServiceClient._log_url)
        _assert_log(caplog, logging.DEBUG, "unexpected error", exc_type=exc_type)

    def test_reset_run_url_hook_for_testing_restores_original_and_clobber_guard(
        self, monkeypatch: _Mp
    ) -> None:
        tc_cls: Any = TrackingServiceClient
        orig = tc_cls._log_url
        install_run_url_hook()
        assert is_log_url_patched(tc_cls._log_url)
        reset_run_url_hook_for_testing()
        assert tc_cls._log_url is orig

        @functools.wraps(orig)
        def custom_fn(self: Any, *args: Any, **kwargs: Any) -> Any:
            return orig(self, *args, **kwargs)

        monkeypatch.setattr(tc_cls, "_log_url", custom_fn)
        assert not is_log_url_patched(custom_fn)
        reset_run_url_hook_for_testing()
        assert tc_cls._log_url is custom_fn

    def test_third_party_wraps_outer_wrapper_not_clobbered_or_double_wrapped(
        self, monkeypatch: _Mp, capsys: _Cap
    ) -> None:
        install_run_url_hook()
        patched: Any = TrackingServiceClient._log_url
        outer_calls = 0

        @functools.wraps(patched)
        def outer(self: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal outer_calls
            outer_calls += 1
            return patched(self, *args, **kwargs)

        monkeypatch.setattr(TrackingServiceClient, "_log_url", outer)
        assert not is_log_url_patched(outer)
        install_run_url_hook()
        tracking_store.build_tracking_store(_GCP_URI)
        assert TrackingServiceClient._log_url is outer
        with _stub_gcp(_fake_run("wrapped", "71")) as (c, _, m_u):
            c.set_terminated("w-1")
        assert outer_calls == 1 and m_u.call_count == 1
        _assert_summary(capsys.readouterr().out, "w-1", "wrapped", "71")
        reset_run_url_hook_for_testing()
        assert TrackingServiceClient._log_url is outer

    @pytest.mark.parametrize("case", ["self_cycle", "two_node_cycle", "over_max_depth"])
    def test_install_run_url_hook_guards_wrapper_cycles_and_max_depth(
        self, case: str, monkeypatch: _Mp
    ) -> None:
        if case == "self_cycle":
            head: Any = lambda self, run_id: None  # noqa: E731
            head.__wrapped__ = head
        elif case == "two_node_cycle":
            head = lambda self, run_id: None  # noqa: E731
            node_b: Any = lambda self, run_id: None  # noqa: E731
            head.__wrapped__, node_b.__wrapped__ = node_b, head
        else:
            install_run_url_hook()
            head = TrackingServiceClient._log_url
            for _ in range(_MAX_WRAPPER_CHAIN_DEPTH):
                prev = head

                @functools.wraps(prev)
                def _layer(
                    self: Any, *args: Any, _prev: Any = prev, **kwargs: Any
                ) -> Any:
                    return _prev(self, *args, **kwargs)

                head = _layer
        monkeypatch.setattr(TrackingServiceClient, "_log_url", head)
        install_run_url_hook()
        assert is_log_url_patched(TrackingServiceClient._log_url)
        assert getattr(TrackingServiceClient._log_url, "__wrapped__", None) is head

    def test_store_cache_invalidation_reinstalls_hook_after_reset(
        self, capsys: _Cap
    ) -> None:
        import mlflow.tracking._tracking_service.utils as tr_utils

        with _rest_backend(_runs(("c1", "19", "n1"), ("c2", "19", "n2"))):
            MlflowClient(tracking_uri=_GCP_URI).set_terminated("c1")
            _assert_summary(capsys.readouterr().out, "c1", "n1", "19")
            reset_run_url_hook_for_testing()
            assert not is_log_url_patched(TrackingServiceClient._log_url)
            tr_utils._tracking_store_registry._get_store_with_resolved_uri.cache_clear()
            MlflowClient(tracking_uri=_GCP_URI).set_terminated("c2")
            assert is_log_url_patched(TrackingServiceClient._log_url)
            _assert_summary(capsys.readouterr().out, "c2", "n2", "19")

    def test_reset_tracking_store_cache_keeps_cached_client_patched(
        self, monkeypatch: _Mp, capsys: _Cap
    ) -> None:
        monkeypatch.setattr(
            tracking_store, "_TRACKING_STORE_CLS", tracking_store._TRACKING_STORE_CLS
        )
        with _stub_gcp(_fake_run("cached", "27")) as (c, _, m_u):
            assert is_log_url_patched(TrackingServiceClient._log_url)
            tracking_store.reset_tracking_store_cache()
            assert is_log_url_patched(TrackingServiceClient._log_url)
            c.set_terminated("cr-1")
        _assert_summary(capsys.readouterr().out, "cr-1", "cached", "27")
        m_u.assert_called_once()

    def test_is_gcp_tracking_store_recognizes_instance_after_cache_reset(
        self, monkeypatch: _Mp
    ) -> None:
        monkeypatch.setattr(
            tracking_store, "_TRACKING_STORE_CLS", tracking_store._TRACKING_STORE_CLS
        )
        store = tracking_store.build_tracking_store(_GCP_URI)
        assert isinstance(store, RestStore) and _is_gcp_tracking_store(store) is True
        tracking_store.reset_tracking_store_cache()
        assert (
            _is_gcp_tracking_store(store) is True
            and _is_gcp_tracking_store(None) is False
            and _is_gcp_tracking_store(mock.MagicMock()) is False
        )

    def test_databricks_probe_error_fails_open(self, capsys: _Cap) -> None:
        with (
            mock.patch(
                "mlflow.utils.databricks_utils.is_in_databricks_notebook",
                autospec=True,
                side_effect=RuntimeError("err"),
            ),
            _stub_gcp(_fake_run("dbx", "3")) as (c, _, m_u),
        ):
            c.set_terminated("dbx-1")
        _assert_summary(capsys.readouterr().out, "dbx-1", "dbx", "3")
        m_u.assert_called_once()

    def test_non_mapping_run_tags_fail_open(self, capsys: _Cap) -> None:
        with _stub_gcp(_fake_run("tags", "4", tags=None)) as (c, _, m_u):
            c.set_terminated("tags-1")
        _assert_summary(capsys.readouterr().out, "tags-1", "tags", "4")
        m_u.assert_called_once()
