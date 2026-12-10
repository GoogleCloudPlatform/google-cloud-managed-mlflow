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

import contextlib
import functools
import io
import json
import os
import subprocess
import sys
import threading
import types
import unittest.mock
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import pytest
import requests
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.store.tracking.rest_store import RestStore
from mlflow.tracking._tracking_service.client import TrackingServiceClient

from google_cloud_managed_mlflow._run_url_hook import (
    _is_gcp_tracking_store,
    _is_genai_evaluate_run,
    _should_suppress_run_url,
    install_run_url_hook,
    is_log_url_patched,
    reset_run_url_hook_for_testing,
)
from google_cloud_managed_mlflow.tracking_store import (
    GcpTrackingRestStore,
    build_tracking_store,
    ensure_tracking_store_registered,
    reset_tracking_store_cache,
)

_GCP_TRACKING_URI = (
    "https://mlflow.googleapis.com/v1/projects/my-project"
    "/locations/us-central1/namespaces/my-namespace"
)
_DAK_HINT = "View it in Data Agent Kit: Data Science > Experiments."
_FORBIDDEN_URL_TOKENS = (
    "googleapis.com",
    "http://",
    "https://",
    "#/experiments/",
    "View run",
    "View experiment",
)


@pytest.fixture(autouse=True)
def _isolate_run_url_hook_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", raising=False)
    monkeypatch.delenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", raising=False)

    import mlflow.tracking._tracking_service.utils as tr_utils

    monkeypatch.setattr(tr_utils, "_tracking_uri", None, raising=False)


def _make_mock_response(
    status_code: int = 200,
    json_data: dict[str, Any] | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = json.dumps(json_data if json_data is not None else {}).encode(
        "utf-8"
    )
    resp.headers["Content-Type"] = "application/json"
    return resp


def _make_run_payload(
    run_id: str = "run-abc-123",
    experiment_id: str | None = "42",
    run_name: str | None = "training-run",
    status: str = "RUNNING",
    tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a REST API run payload suitable for CreateRun / GetRun mocks."""
    info: dict[str, Any] = {
        "run_id": run_id,
        "run_uuid": run_id,
        "status": status,
        "start_time": 1700000000000,
        "lifecycle_stage": "active",
        "artifact_uri": f"gs://bucket/experiments/{experiment_id or '0'}/runs/{run_id}",
        "user_id": "tester",
    }
    if experiment_id is not None:
        info["experiment_id"] = experiment_id
    if run_name is not None:
        info["run_name"] = run_name
    tag_list = [{"key": k, "value": v} for k, v in (tags or {}).items()]
    return {"run": {"info": info, "data": {"tags": tag_list}}}


def _assert_single_line_dak_summary(
    stdout: str,
    *,
    run_id: str,
    run_name: str | None = None,
    experiment_id: str | None = None,
) -> None:
    """Assert stdout is a single-line Data Agent Kit summary with no dead URLs."""
    lines = stdout.splitlines()
    assert len(lines) == 1, f"Expected single-line summary, got: {stdout!r}"
    assert stdout.endswith("\n")
    line = lines[0]
    for token in _FORBIDDEN_URL_TOKENS:
        assert token not in line, f"Unexpected token {token!r} in summary: {line!r}"
    assert _DAK_HINT in line
    assert f"run_id={run_id}" in line
    if run_name:
        assert f"Run {run_name} (" in line
    else:
        assert "Run (" in line
    if experiment_id:
        assert f"experiment_id={experiment_id}" in line
    else:
        assert "experiment_id=" not in line


@contextlib.contextmanager
def _stubbed_gcp_client(
    *,
    run: Any = None,
    get_run_side_effect: Any = None,
) -> Iterator[tuple[MlflowClient, Any, Any]]:
    ensure_tracking_store_registered()
    client = MlflowClient(tracking_uri=_GCP_TRACKING_URI)
    get_kwargs: dict[str, Any] = {"autospec": True}
    if get_run_side_effect is not None:
        get_kwargs["side_effect"] = get_run_side_effect
    else:
        get_kwargs["return_value"] = run

    with (
        unittest.mock.patch.object(
            client._tracking_client.store, "get_run", **get_kwargs
        ) as m_get,
        unittest.mock.patch.object(
            client._tracking_client.store, "update_run_info", autospec=True
        ) as m_update,
    ):
        yield client, m_get, m_update


class _FakeRestBackend:
    """In-memory fake HTTP dispatcher for CreateRun, GetRun, and UpdateRun."""

    def __init__(self, runs: dict[str, dict[str, Any]] | None = None) -> None:
        self._lock = threading.Lock()
        self.runs: dict[str, dict[str, Any]] = dict(runs or {})
        self.get_run_calls: list[str] = []
        self.update_run_calls: list[dict[str, Any]] = []
        self._counter = 0

    def handle_http_request(self, *args: Any, **kwargs: Any) -> requests.Response:
        endpoint = str(kwargs.get("endpoint", ""))
        params = kwargs.get("params") or {}
        body = kwargs.get("json") or {}

        if endpoint.endswith("/runs/create"):
            with self._lock:
                self._counter += 1
                run_id = f"run-created-{self._counter}"
                exp_id = str(body.get("experiment_id", "0"))
                run_name = body.get("run_name") or f"auto-run-{self._counter}"
                tags = {
                    t["key"]: t["value"]
                    for t in body.get("tags", [])
                    if isinstance(t, dict) and "key" in t and "value" in t
                }
                payload = _make_run_payload(
                    run_id=run_id,
                    experiment_id=exp_id,
                    run_name=run_name,
                    status="RUNNING",
                    tags=tags,
                )
                self.runs[run_id] = payload
            return _make_mock_response(200, payload)

        if endpoint.endswith("/runs/get"):
            run_id = str(params.get("run_id") or body.get("run_id") or "")
            with self._lock:
                self.get_run_calls.append(run_id)
                payload = self.runs[run_id]
            return _make_mock_response(200, payload)

        if endpoint.endswith("/runs/update"):
            run_id = str(body.get("run_id", ""))
            status = str(body.get("status", "FINISHED"))
            end_time = body.get("end_time", 1700000001000)
            with self._lock:
                self.update_run_calls.append(dict(body))
                existing = self.runs.get(run_id)
                if existing is not None:
                    info = dict(existing["run"]["info"])
                else:
                    info = _make_run_payload(run_id=run_id)["run"]["info"]
                info["status"] = status
                info["end_time"] = end_time
                if existing is not None:
                    existing["run"]["info"] = info
            return _make_mock_response(200, {"run_info": info})

        if endpoint.endswith("/experiments/get"):
            exp_id = str(params.get("experiment_id", "0"))
            return _make_mock_response(
                200,
                {
                    "experiment": {
                        "experiment_id": exp_id,
                        "name": f"exp-{exp_id}",
                        "artifact_location": f"gs://bucket/experiments/{exp_id}",
                        "lifecycle_stage": "active",
                    }
                },
            )

        return _make_mock_response(200, {})


@pytest.mark.parametrize(
    ("tracking_uri", "endpoint_override"),
    [
        (
            "https://mlflow.googleapis.com/v1/projects/my-project"
            "/locations/us-central1/namespaces/my-namespace",
            None,
        ),
        (
            "https://us-central1-mlflow.googleapis.com/v1/projects/my-project"
            "/locations/us-central1/namespaces/my-namespace",
            None,
        ),
        (
            "https://custom.sub.googleapis.com/v1alpha/projects/my-project"
            "/locations/us-central1/namespaces/my-namespace",
            None,
        ),
        (
            "https://custom-mlflow-gateway.example.com:8443/v1/projects/my-project"
            "/locations/us-central1/namespaces/my-namespace",
            "https://custom-mlflow-gateway.example.com:8443",
        ),
    ],
    ids=["global", "regional", "multi_label_googleapis", "endpoint_override"],
)
def test_with_start_run_prints_dak_summary_across_hosts(
    tracking_uri: str,
    endpoint_override: str | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if endpoint_override is not None:
        monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", endpoint_override)

    backend = _FakeRestBackend()
    ensure_tracking_store_registered()
    mlflow.set_tracking_uri(tracking_uri)

    with (
        unittest.mock.patch(
            "mlflow.utils.rest_utils.http_request",
            side_effect=backend.handle_http_request,
        ),
        unittest.mock.patch("mlflow.tracking.fluent._active_experiment_id", "42"),
    ):
        with mlflow.start_run(experiment_id="42", run_name="model-train") as run:
            run_id = run.info.run_id

    out = capsys.readouterr().out
    _assert_single_line_dak_summary(
        out,
        run_id=run_id,
        run_name="model-train",
        experiment_id="42",
    )
    assert (
        out == f"🏃 Run model-train (run_id={run_id}, experiment_id=42). {_DAK_HINT}\n"
    )


def test_explicit_start_run_and_end_run_prints_dak_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = _FakeRestBackend()
    ensure_tracking_store_registered()
    mlflow.set_tracking_uri(_GCP_TRACKING_URI)

    with (
        unittest.mock.patch(
            "mlflow.utils.rest_utils.http_request",
            side_effect=backend.handle_http_request,
        ),
        unittest.mock.patch("mlflow.tracking.fluent._active_experiment_id", "42"),
    ):
        explicit_run = mlflow.start_run(experiment_id="42", run_name="explicit-run")
        mlflow.end_run()

    out = capsys.readouterr().out
    _assert_single_line_dak_summary(
        out,
        run_id=explicit_run.info.run_id,
        run_name="explicit-run",
        experiment_id="42",
    )


def test_mlflow_client_set_terminated_prints_dak_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = _FakeRestBackend(
        runs={
            "direct-run-1": _make_run_payload(
                run_id="direct-run-1",
                experiment_id="77",
                run_name="client-run",
            )
        }
    )
    ensure_tracking_store_registered()

    with unittest.mock.patch(
        "mlflow.utils.rest_utils.http_request",
        side_effect=backend.handle_http_request,
    ):
        client = MlflowClient(tracking_uri=_GCP_TRACKING_URI)
        client.set_terminated("direct-run-1")

    out = capsys.readouterr().out
    _assert_single_line_dak_summary(
        out,
        run_id="direct-run-1",
        run_name="client-run",
        experiment_id="77",
    )


def test_loopback_override_store_prints_dak_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Loopback MLFLOW_GCP_ENDPOINT_OVERRIDE built via build_tracking_store works."""
    override_origin = "http://127.0.0.1:8080"
    loopback_uri = (
        f"{override_origin}/v1/projects/my-project"
        "/locations/us-central1/namespaces/my-namespace"
    )
    monkeypatch.setenv("MLFLOW_GCP_ENDPOINT_OVERRIDE", override_origin)

    backend = _FakeRestBackend(
        runs={
            "loopback-run-1": _make_run_payload(
                run_id="loopback-run-1",
                experiment_id="5",
                run_name="local-emu-run",
            )
        }
    )
    store = build_tracking_store(loopback_uri)
    assert isinstance(store, GcpTrackingRestStore)

    with (
        unittest.mock.patch(
            "mlflow.tracking._tracking_service.utils._get_store",
            return_value=store,
        ),
        unittest.mock.patch(
            "mlflow.utils.rest_utils.http_request",
            side_effect=backend.handle_http_request,
        ),
    ):
        client = MlflowClient(tracking_uri=loopback_uri)
        client.set_terminated("loopback-run-1")

    out = capsys.readouterr().out
    _assert_single_line_dak_summary(
        out,
        run_id="loopback-run-1",
        run_name="local-emu-run",
        experiment_id="5",
    )


@pytest.mark.parametrize("status", ["FINISHED", "FAILED", "KILLED"])
def test_termination_statuses_print_dak_summary(
    status: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = _FakeRestBackend(
        runs={
            "status-run-1": _make_run_payload(
                run_id="status-run-1",
                experiment_id="12",
                run_name=f"run-{status.lower()}",
            )
        }
    )
    ensure_tracking_store_registered()

    with unittest.mock.patch(
        "mlflow.utils.rest_utils.http_request",
        side_effect=backend.handle_http_request,
    ):
        client = MlflowClient(tracking_uri=_GCP_TRACKING_URI)
        client.set_terminated("status-run-1", status=status)

    out = capsys.readouterr().out
    _assert_single_line_dak_summary(
        out,
        run_id="status-run-1",
        run_name=f"run-{status.lower()}",
        experiment_id="12",
    )
    assert backend.update_run_calls[-1]["status"] == status


def test_context_manager_exception_marks_failed_and_prints_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = _FakeRestBackend()
    ensure_tracking_store_registered()
    mlflow.set_tracking_uri(_GCP_TRACKING_URI)

    with (
        unittest.mock.patch(
            "mlflow.utils.rest_utils.http_request",
            side_effect=backend.handle_http_request,
        ),
        unittest.mock.patch("mlflow.tracking.fluent._active_experiment_id", "9"),
    ):
        run_id = ""
        with pytest.raises(RuntimeError, match="boom"):
            with mlflow.start_run(experiment_id="9", run_name="failing-run") as run:
                run_id = run.info.run_id
                raise RuntimeError("boom")

    out = capsys.readouterr().out
    _assert_single_line_dak_summary(
        out,
        run_id=run_id,
        run_name="failing-run",
        experiment_id="9",
    )
    assert backend.update_run_calls[-1]["status"] == "FAILED"


def test_nested_runs_print_summary_for_child_and_parent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = _FakeRestBackend()
    ensure_tracking_store_registered()
    mlflow.set_tracking_uri(_GCP_TRACKING_URI)

    with (
        unittest.mock.patch(
            "mlflow.utils.rest_utils.http_request",
            side_effect=backend.handle_http_request,
        ),
        unittest.mock.patch("mlflow.tracking.fluent._active_experiment_id", "10"),
    ):
        with mlflow.start_run(experiment_id="10", run_name="parent-run") as parent:
            with mlflow.start_run(
                experiment_id="10", run_name="child-run", nested=True
            ) as child:
                child_id = child.info.run_id
            parent_id = parent.info.run_id

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    _assert_single_line_dak_summary(
        lines[0] + "\n",
        run_id=child_id,
        run_name="child-run",
        experiment_id="10",
    )
    _assert_single_line_dak_summary(
        lines[1] + "\n",
        run_id=parent_id,
        run_name="parent-run",
        experiment_id="10",
    )


@pytest.mark.parametrize(
    ("run_name", "experiment_id", "expected_line"),
    [
        (
            None,
            "42",
            f"🏃 Run (run_id=r-edge, experiment_id=42). {_DAK_HINT}\n",
        ),
        (
            "",
            "42",
            f"🏃 Run (run_id=r-edge, experiment_id=42). {_DAK_HINT}\n",
        ),
        (
            "named-run",
            None,
            f"🏃 Run named-run (run_id=r-edge). {_DAK_HINT}\n",
        ),
        (
            "named-run",
            "",
            f"🏃 Run named-run (run_id=r-edge). {_DAK_HINT}\n",
        ),
        (
            None,
            None,
            f"🏃 Run (run_id=r-edge). {_DAK_HINT}\n",
        ),
        (
            "default-exp-run",
            "0",
            f"🏃 Run default-exp-run (run_id=r-edge, experiment_id=0). {_DAK_HINT}\n",
        ),
        (
            None,
            "0",
            f"🏃 Run (run_id=r-edge, experiment_id=0). {_DAK_HINT}\n",
        ),
    ],
    ids=[
        "none_name",
        "empty_name",
        "none_exp",
        "empty_exp",
        "both_none",
        "exp_zero_named",
        "exp_zero_unnamed",
    ],
)
def test_run_summary_field_edge_cases(
    run_name: str | None,
    experiment_id: str | None,
    expected_line: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_run = types.SimpleNamespace(
        info=types.SimpleNamespace(
            run_name=run_name,
            experiment_id=experiment_id,
        ),
        data=types.SimpleNamespace(tags={}),
    )
    with _stubbed_gcp_client(run=fake_run) as (client, _, m_update):
        client.set_terminated("r-edge")

    assert capsys.readouterr().out == expected_line
    m_update.assert_called_once()


def test_multi_backend_coexistence_sequential(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ensure_tracking_store_registered()

    backend = _FakeRestBackend(
        runs={
            "gcp-run-1": _make_run_payload(
                run_id="gcp-run-1",
                experiment_id="101",
                run_name="gcp-seq-1",
            ),
            "http-oss-run": _make_run_payload(
                run_id="http-oss-run",
                experiment_id="202",
                run_name="oss-local",
            ),
            "https-oss-run": _make_run_payload(
                run_id="https-oss-run",
                experiment_id="303",
                run_name="oss-remote",
            ),
            "gcp-run-2": _make_run_payload(
                run_id="gcp-run-2",
                experiment_id="104",
                run_name="gcp-seq-2",
            ),
        }
    )

    with unittest.mock.patch(
        "mlflow.utils.rest_utils.http_request",
        side_effect=backend.handle_http_request,
    ):
        # 1. Managed MLflow -> Data Agent Kit summary only
        gcp_client = MlflowClient(tracking_uri=_GCP_TRACKING_URI)
        gcp_client.set_terminated("gcp-run-1")
        out_gcp1 = capsys.readouterr().out
        _assert_single_line_dak_summary(
            out_gcp1,
            run_id="gcp-run-1",
            run_name="gcp-seq-1",
            experiment_id="101",
        )

        # 2. Non-Google HTTP RestStore -> stock MLflow links
        http_client = MlflowClient(tracking_uri="http://localhost:5000")
        http_client.set_terminated("http-oss-run")
        out_http = capsys.readouterr().out
        assert (
            "View run oss-local at: "
            "http://localhost:5000/#/experiments/202/runs/http-oss-run"
        ) in out_http
        assert "View experiment at: http://localhost:5000/#/experiments/202" in out_http
        assert _DAK_HINT not in out_http

        # 3. Non-Google HTTPS RestStore -> stock MLflow links
        https_client = MlflowClient(tracking_uri="https://oss-mlflow.example.com")
        https_client.set_terminated("https-oss-run")
        out_https = capsys.readouterr().out
        assert (
            "View run oss-remote at: "
            "https://oss-mlflow.example.com/#/experiments/303/runs/https-oss-run"
        ) in out_https
        assert (
            "View experiment at: https://oss-mlflow.example.com/#/experiments/303"
            in out_https
        )
        assert _DAK_HINT not in out_https

        # 4. Non-REST store (SQLite) -> silent
        sqlite_uri = f"sqlite:///{tmp_path / 'mlruns.db'}"
        local_client = MlflowClient(tracking_uri=sqlite_uri)
        local_run = local_client.create_run(experiment_id="0", run_name="local-sqlite")
        capsys.readouterr()  # Clear any migration noise before set_terminated
        local_client.set_terminated(local_run.info.run_id)
        assert capsys.readouterr().out == ""

        # 5. Managed MLflow again -> still prints Data Agent Kit summary
        gcp_client.set_terminated("gcp-run-2")
        out_gcp2 = capsys.readouterr().out
        _assert_single_line_dak_summary(
            out_gcp2,
            run_id="gcp-run-2",
            run_name="gcp-seq-2",
            experiment_id="104",
        )


def test_multi_backend_coexistence_concurrent_threads(tmp_path: Path) -> None:
    ensure_tracking_store_registered()

    num_per_kind = 4
    runs: dict[str, dict[str, Any]] = {}
    for idx in range(num_per_kind):
        runs[f"gcp-t-{idx}"] = _make_run_payload(
            run_id=f"gcp-t-{idx}",
            experiment_id=f"1{idx}",
            run_name=f"gcp-thread-{idx}",
        )
        runs[f"http-t-{idx}"] = _make_run_payload(
            run_id=f"http-t-{idx}",
            experiment_id=f"2{idx}",
            run_name=f"http-thread-{idx}",
        )
        runs[f"https-t-{idx}"] = _make_run_payload(
            run_id=f"https-t-{idx}",
            experiment_id=f"3{idx}",
            run_name=f"https-thread-{idx}",
        )

    backend = _FakeRestBackend(runs=runs)

    # Create non-REST runs ahead of time so SQLite isn't racing across threads.
    sqlite_uri = f"sqlite:///{tmp_path / 'concurrent.db'}"
    local_client = MlflowClient(tracking_uri=sqlite_uri)
    local_run = local_client.create_run(experiment_id="0", run_name="sqlite-thread-0")
    local_run_id = local_run.info.run_id

    written_lines: list[str] = []
    write_lock = threading.Lock()

    class _ThreadSafeCaptureStream:
        encoding = "utf-8"

        def write(self, text: str) -> int:
            with write_lock:
                written_lines.append(text)
            return len(text)

        def flush(self) -> None:
            pass

    total_workers = num_per_kind * 3 + 1
    barrier = threading.Barrier(total_workers)
    errors: list[BaseException] = []
    error_lock = threading.Lock()

    def _run_worker(uri: str, run_id: str) -> None:
        try:
            client = MlflowClient(tracking_uri=uri)
            barrier.wait(timeout=10)
            client.set_terminated(run_id)
        except BaseException as exc:
            with error_lock:
                errors.append(exc)

    def _local_worker() -> None:
        try:
            barrier.wait(timeout=10)
            local_client.set_terminated(local_run_id)
        except BaseException as exc:
            with error_lock:
                errors.append(exc)

    threads: list[threading.Thread] = []
    for idx in range(num_per_kind):
        threads.append(
            threading.Thread(
                target=_run_worker, args=(_GCP_TRACKING_URI, f"gcp-t-{idx}")
            )
        )
        threads.append(
            threading.Thread(
                target=_run_worker,
                args=("http://localhost:5000", f"http-t-{idx}"),
            )
        )
        threads.append(
            threading.Thread(
                target=_run_worker,
                args=("https://oss-mlflow.example.com", f"https-t-{idx}"),
            )
        )
    threads.append(threading.Thread(target=_local_worker))

    with (
        unittest.mock.patch(
            "mlflow.utils.rest_utils.http_request",
            side_effect=backend.handle_http_request,
        ),
        unittest.mock.patch.object(sys, "stdout", _ThreadSafeCaptureStream()),
    ):
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

    assert not any(t.is_alive() for t in threads), "Worker thread timed out"
    assert not errors, f"Worker threads failed: {errors!r}"
    combined = "".join(written_lines)
    all_lines = combined.splitlines()

    assert "googleapis.com" not in combined
    assert local_run_id not in combined

    for idx in range(num_per_kind):
        gcp_lines = [line for line in all_lines if f"gcp-t-{idx}" in line]
        assert len(gcp_lines) == 1
        _assert_single_line_dak_summary(
            gcp_lines[0] + "\n",
            run_id=f"gcp-t-{idx}",
            run_name=f"gcp-thread-{idx}",
            experiment_id=f"1{idx}",
        )

        http_lines = [line for line in all_lines if f"http-t-{idx}" in line]
        assert len(http_lines) == 1
        assert (
            f"View run http-thread-{idx} at: "
            f"http://localhost:5000/#/experiments/2{idx}/runs/http-t-{idx}"
        ) in http_lines[0]

        https_lines = [line for line in all_lines if f"https-t-{idx}" in line]
        assert len(https_lines) == 1
        assert (
            f"View run https-thread-{idx} at: "
            f"https://oss-mlflow.example.com/#/experiments/3{idx}/runs/https-t-{idx}"
        ) in https_lines[0]


def test_non_google_only_never_patches_log_url_in_process(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reset_run_url_hook_for_testing()
    client_cls: Any = TrackingServiceClient
    orig_log_url: Any = client_cls._log_url
    assert not is_log_url_patched(orig_log_url)

    ensure_tracking_store_registered()
    assert TrackingServiceClient._log_url is orig_log_url
    assert not is_log_url_patched(TrackingServiceClient._log_url)

    backend = _FakeRestBackend(
        runs={
            "oss-only-http": _make_run_payload(
                run_id="oss-only-http", experiment_id="1", run_name="oss-http"
            ),
            "oss-only-https": _make_run_payload(
                run_id="oss-only-https", experiment_id="2", run_name="oss-https"
            ),
        }
    )

    with unittest.mock.patch(
        "mlflow.utils.rest_utils.http_request",
        side_effect=backend.handle_http_request,
    ):
        for uri, run_id in (
            ("http://localhost:5000", "oss-only-http"),
            ("https://oss-mlflow.example.com", "oss-only-https"),
        ):
            mlflow.set_tracking_uri(uri)
            client = MlflowClient(tracking_uri=uri)
            client.set_terminated(run_id)

        sqlite_client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'non_g.db'}")
        r = sqlite_client.create_run(experiment_id="0")
        sqlite_client.set_terminated(r.info.run_id)

    assert TrackingServiceClient._log_url is orig_log_url
    assert not is_log_url_patched(TrackingServiceClient._log_url)
    out = capsys.readouterr().out
    assert "http://localhost:5000/#/experiments/1/runs/oss-only-http" in out
    assert "https://oss-mlflow.example.com/#/experiments/2/runs/oss-only-https" in out
    assert _DAK_HINT not in out


def test_non_google_only_never_patches_log_url_fresh_subprocess() -> None:
    code = (
        "from mlflow.tracking._tracking_service.client import TrackingServiceClient\n"
        "orig = TrackingServiceClient._log_url\n"
        "import google_cloud_managed_mlflow.tracking_store as ts\n"
        "from google_cloud_managed_mlflow._run_url_hook import is_log_url_patched\n"
        "assert TrackingServiceClient._log_url is orig\n"
        "assert ts.ensure_tracking_store_registered() is True\n"
        "assert TrackingServiceClient._log_url is orig\n"
        "store = ts.build_tracking_store('https://oss-mlflow.example.com')\n"
        "assert TrackingServiceClient._log_url is orig\n"
        "assert not is_log_url_patched(TrackingServiceClient._log_url)\n"
        "print('OK')\n"
    )
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = os.environ.get("PYTHONPATH", "")
    pythonpath = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    env = {**os.environ, "PYTHONPATH": pythonpath}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env=env,
    )
    assert result.returncode == 0, f"Error: {result.stderr}"
    assert "OK" in result.stdout


@pytest.mark.parametrize("env_value", ["true", "TRUE", "1"])
def test_suppression_parity_env_var_skips_output_and_get_run(
    env_value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", env_value)
    with _stubbed_gcp_client() as (client, m_get, m_update):
        assert is_log_url_patched(TrackingServiceClient._log_url)
        client.set_terminated("suppressed-env-run")

    assert capsys.readouterr().out == ""
    m_get.assert_not_called()
    m_update.assert_called_once()


@pytest.mark.parametrize("env_value", ["false", "0"])
def test_explicit_falsy_suppress_env_var_prints_dak_summary(
    env_value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", env_value)
    fake_run = types.SimpleNamespace(
        info=types.SimpleNamespace(run_name="explicit-false-run", experiment_id="15"),
        data=types.SimpleNamespace(tags={}),
    )
    with _stubbed_gcp_client(run=fake_run) as (client, _, m_update):
        client.set_terminated("run-falsy-env")

    out = capsys.readouterr().out
    _assert_single_line_dak_summary(
        out,
        run_id="run-falsy-env",
        run_name="explicit-false-run",
        experiment_id="15",
    )
    m_update.assert_called_once()


@pytest.mark.parametrize(
    ("env_value", "expected_suppressed"),
    [
        ("", False),
        ("invalid", False),
        ("yes", True),
    ],
    ids=["empty", "invalid", "yes"],
)
def test_malformed_suppress_env_var_never_aborts_set_terminated(
    env_value: str,
    expected_suppressed: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", env_value)
    fake_run = types.SimpleNamespace(
        info=types.SimpleNamespace(run_name="malformed-env-run", experiment_id="21"),
        data=types.SimpleNamespace(tags={}),
    )
    with _stubbed_gcp_client(run=fake_run) as (client, m_get, m_update):
        client.set_terminated("malformed-env-1")

    out = capsys.readouterr().out
    if expected_suppressed:
        assert out == ""
        m_get.assert_not_called()
    else:
        _assert_single_line_dak_summary(
            out,
            run_id="malformed-env-1",
            run_name="malformed-env-run",
            experiment_id="21",
        )
        m_get.assert_called_once()
    m_update.assert_called_once()


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        ("true", True),
        ("1", True),
        ("false", False),
        ("0", False),
        (None, False),
    ],
)
@pytest.mark.parametrize("failure_mode", ["import_error", "attribute_error"])
def test_should_suppress_run_url_import_error_fallback(
    failure_mode: str,
    env_value: str | None,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if env_value is None:
        monkeypatch.delenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", env_value)

    if failure_mode == "import_error":
        monkeypatch.setitem(sys.modules, "mlflow.environment_variables", None)
    else:
        monkeypatch.setitem(
            sys.modules,
            "mlflow.environment_variables",
            types.ModuleType("mlflow.environment_variables"),
        )

    assert _should_suppress_run_url() is expected


def test_suppression_parity_databricks_notebook_skips_output_and_get_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (
        unittest.mock.patch(
            "mlflow.utils.databricks_utils.is_in_databricks_notebook",
            return_value=True,
        ),
        _stubbed_gcp_client() as (client, m_get, m_update),
    ):
        assert is_log_url_patched(TrackingServiceClient._log_url)
        client.set_terminated("suppressed-dbx-run")

    assert capsys.readouterr().out == ""
    m_get.assert_not_called()
    m_update.assert_called_once()


def test_suppression_parity_genai_evaluate_run_tag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from mlflow.utils.mlflow_tags import (
        MLFLOW_RUN_TYPE,
        MLFLOW_RUN_TYPE_GENAI_EVALUATE,
    )

    ensure_tracking_store_registered()
    backend = _FakeRestBackend(
        runs={
            "eval-run": _make_run_payload(
                run_id="eval-run",
                experiment_id="88",
                run_name="genai-eval",
                tags={MLFLOW_RUN_TYPE: MLFLOW_RUN_TYPE_GENAI_EVALUATE},
            ),
            "normal-tagged-run": _make_run_payload(
                run_id="normal-tagged-run",
                experiment_id="88",
                run_name="regular-run",
                tags={MLFLOW_RUN_TYPE: "custom_other"},
            ),
        }
    )

    with unittest.mock.patch(
        "mlflow.utils.rest_utils.http_request",
        side_effect=backend.handle_http_request,
    ):
        client = MlflowClient(tracking_uri=_GCP_TRACKING_URI)
        assert is_log_url_patched(TrackingServiceClient._log_url)
        client.set_terminated("eval-run")
        assert capsys.readouterr().out == ""
        assert backend.update_run_calls[-1]["run_id"] == "eval-run"

        client.set_terminated("normal-tagged-run")
        out = capsys.readouterr().out
        _assert_single_line_dak_summary(
            out,
            run_id="normal-tagged-run",
            run_name="regular-run",
            experiment_id="88",
        )


@pytest.mark.parametrize("failure_mode", ["import_error", "attribute_error"])
def test_is_genai_evaluate_run_import_error_fallback(
    failure_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if failure_mode == "import_error":
        monkeypatch.setitem(sys.modules, "mlflow.utils.mlflow_tags", None)
    else:
        monkeypatch.setitem(
            sys.modules,
            "mlflow.utils.mlflow_tags",
            types.ModuleType("mlflow.utils.mlflow_tags"),
        )

    eval_run = types.SimpleNamespace(
        data=types.SimpleNamespace(tags={"mlflow.runType": "genai_evaluate"})
    )
    other_run = types.SimpleNamespace(
        data=types.SimpleNamespace(tags={"mlflow.runType": "other"})
    )
    assert _is_genai_evaluate_run(eval_run) is True
    assert _is_genai_evaluate_run(other_run) is False


def test_get_run_failure_prints_minimal_summary_and_updates_run_info(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _stubbed_gcp_client(
        get_run_side_effect=MlflowException("backend unavailable")
    ) as (client, _, m_update):
        client.set_terminated("resilient-run-99", status="FINISHED", end_time=123456)

    out = capsys.readouterr().out
    assert out == f"🏃 Run (run_id=resilient-run-99). {_DAK_HINT}\n"
    _assert_single_line_dak_summary(out, run_id="resilient-run-99")
    m_update.assert_called_once()
    args, kwargs = m_update.call_args
    assert args[0] == "resilient-run-99"
    assert kwargs["end_time"] == 123456


@pytest.mark.parametrize(
    ("run_name", "expected_name_fragment"),
    [
        ("plain-ascii-run", "Run plain-ascii-run (run_id=ascii-1, experiment_id=7)."),
        ("café-🚀-run", "Run caf?-?-run (run_id=ascii-1, experiment_id=7)."),
    ],
    ids=["emoji_prefix_only", "non_ascii_run_name"],
)
def test_unicode_encode_error_falls_back_to_ascii_stdout(
    run_name: str,
    expected_name_fragment: str,
) -> None:
    fake_run = types.SimpleNamespace(
        info=types.SimpleNamespace(run_name=run_name, experiment_id="7"),
        data=types.SimpleNamespace(tags={}),
    )
    raw_buf = io.BytesIO()
    ascii_stdout = io.TextIOWrapper(raw_buf, encoding="ascii")

    with (
        _stubbed_gcp_client(run=fake_run) as (client, _, m_update),
        unittest.mock.patch.object(sys, "stdout", ascii_stdout),
    ):
        client.set_terminated("ascii-1")
        ascii_stdout.flush()

    written = raw_buf.getvalue().decode("ascii")
    assert written == f"{expected_name_fragment} {_DAK_HINT}\n"
    assert "🏃" not in written
    for token in _FORBIDDEN_URL_TOKENS:
        assert token not in written
    m_update.assert_called_once()


@pytest.mark.parametrize(
    "stream_encoding",
    ["unknown-codec-xyz", "utf-8", object()],
    ids=["unknown_codec", "misleading_utf8_ascii_only", "non_string_encoding"],
)
def test_stdout_encoding_fallback_streams(stream_encoding: Any) -> None:
    fake_run = types.SimpleNamespace(
        info=types.SimpleNamespace(run_name="café-run", experiment_id="4"),
        data=types.SimpleNamespace(tags={}),
    )
    written: list[str] = []

    class _AsciiEnforcingStdout:
        encoding = stream_encoding

        def write(self, text: str) -> int:
            text.encode("ascii")
            written.append(text)
            return len(text)

    with (
        _stubbed_gcp_client(run=fake_run) as (client, _, m_update),
        unittest.mock.patch.object(sys, "stdout", _AsciiEnforcingStdout()),
    ):
        client.set_terminated("enc-1")

    assert written == [f"Run caf?-run (run_id=enc-1, experiment_id=4). {_DAK_HINT}\n"]
    m_update.assert_called_once()


def _make_stdout_broken_pipe_initial() -> Any:
    class _BrokenPipeStdout:
        encoding = "utf-8"

        def write(self, text: str) -> int:
            raise BrokenPipeError("stdout closed")

    return _BrokenPipeStdout()


def _make_stdout_broken_pipe_after_unicode_error() -> Any:
    class _BrokenPipeOnFallbackStdout:
        encoding = "ascii"

        def __init__(self) -> None:
            self._calls = 0

        def write(self, text: str) -> int:
            self._calls += 1
            if self._calls == 1:
                text.encode("ascii")
            raise BrokenPipeError("stdout closed on fallback")

    return _BrokenPipeOnFallbackStdout()


@pytest.mark.parametrize(
    "stdout_factory",
    [
        lambda: None,
        _make_stdout_broken_pipe_initial,
        _make_stdout_broken_pipe_after_unicode_error,
    ],
    ids=["stdout_none", "broken_pipe_initial", "broken_pipe_after_unicode_error"],
)
def test_stdout_resilience_updates_run_info(stdout_factory: Any) -> None:
    fake_run = types.SimpleNamespace(
        info=types.SimpleNamespace(run_name="resilient-stdout", experiment_id="8"),
        data=types.SimpleNamespace(tags={}),
    )

    with (
        _stubbed_gcp_client(run=fake_run) as (client, _, m_update),
        unittest.mock.patch.object(sys, "stdout", stdout_factory()),
    ):
        client.set_terminated("pipe-1")

    m_update.assert_called_once()


@pytest.mark.parametrize("bad_run_id", ["", None, 123])
def test_empty_and_non_string_run_id_on_gcp_store_returns_none_without_dead_url(
    bad_run_id: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _stubbed_gcp_client() as (client, m_get, _):
        assert is_log_url_patched(TrackingServiceClient._log_url)
        tracking_client: Any = client._tracking_client
        result = tracking_client._log_url(bad_run_id)

    assert result is None
    assert capsys.readouterr().out == ""
    m_get.assert_not_called()


@pytest.mark.parametrize(
    ("call_args", "call_kwargs"),
    [
        ((), {}),
        (("run-1", "run-2"), {}),
        (("run-1",), {"run_id": "run-1"}),
        ((), {"run_id": "run-1", "extra": 1}),
    ],
    ids=["missing_arg", "too_many_positional", "duplicate_run_id", "unexpected_kwarg"],
)
def test_malformed_arity_preserves_stock_type_error(
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
) -> None:
    ensure_tracking_store_registered()
    client = MlflowClient(tracking_uri=_GCP_TRACKING_URI)
    tracking_client: Any = client._tracking_client

    with pytest.raises(TypeError):
        tracking_client._log_url(*call_args, **call_kwargs)


def test_upstream_log_url_with_extra_optional_param_intercepted(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reset_run_url_hook_for_testing()

    def _future_log_url(self: Any, run_id: str, run: Any = None) -> None:
        raise AssertionError(f"Stock _log_url leaked for {run_id!r}")

    monkeypatch.setattr(TrackingServiceClient, "_log_url", _future_log_url)

    fake_run = types.SimpleNamespace(
        info=types.SimpleNamespace(run_name="opt-param-run", experiment_id="33"),
        data=types.SimpleNamespace(tags={}),
    )
    with _stubbed_gcp_client(run=fake_run) as (client, _, _):
        assert is_log_url_patched(TrackingServiceClient._log_url)
        tracking_client: Any = client._tracking_client
        tracking_client._log_url("run-opt-1", run=None)
        tracking_client._log_url(run_id="run-opt-1", run=fake_run)

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    for line in lines:
        _assert_single_line_dak_summary(
            line + "\n",
            run_id="run-opt-1",
            run_name="opt-param-run",
            experiment_id="33",
        )


def test_install_run_url_hook_idempotent_and_thread_safe() -> None:
    reset_run_url_hook_for_testing()
    client_cls: Any = TrackingServiceClient
    orig_log_url: Any = client_cls._log_url
    assert not is_log_url_patched(orig_log_url)

    worker_count = 16
    barrier = threading.Barrier(worker_count)
    errors: list[BaseException] = []
    error_lock = threading.Lock()

    def _installer() -> None:
        try:
            barrier.wait(timeout=10)
            install_run_url_hook()
        except BaseException as exc:
            with error_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_installer) for _ in range(worker_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not any(t.is_alive() for t in threads)
    assert not errors
    patched = TrackingServiceClient._log_url
    assert is_log_url_patched(patched)
    assert getattr(patched, "__wrapped__", None) is orig_log_url

    # Subsequent calls are idempotent and do not re-wrap.
    install_run_url_hook()
    assert TrackingServiceClient._log_url is patched
    assert getattr(TrackingServiceClient._log_url, "__wrapped__", None) is orig_log_url

    reset_run_url_hook_for_testing()
    assert TrackingServiceClient._log_url is orig_log_url


def test_install_run_url_hook_fails_open_when_log_url_missing_or_non_callable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_run_url_hook_for_testing()

    # Case 1: _log_url is non-callable
    monkeypatch.setattr(TrackingServiceClient, "_log_url", "not-callable")
    install_run_url_hook()
    client_cls: Any = TrackingServiceClient
    assert client_cls._log_url == "not-callable"
    assert not is_log_url_patched(client_cls._log_url)

    # Case 2: _log_url attribute is missing
    monkeypatch.delattr(TrackingServiceClient, "_log_url")
    install_run_url_hook()
    assert not hasattr(TrackingServiceClient, "_log_url")


def test_install_run_url_hook_fails_open_when_client_module_unimportable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_run_url_hook_for_testing()
    monkeypatch.setitem(sys.modules, "mlflow.tracking._tracking_service.client", None)
    install_run_url_hook()


def test_log_url_keyword_argument_invocation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ensure_tracking_store_registered()

    backend = _FakeRestBackend(
        runs={
            "kw-gcp-run": _make_run_payload(
                run_id="kw-gcp-run",
                experiment_id="55",
                run_name="kwarg-gcp",
            ),
            "kw-oss-run": _make_run_payload(
                run_id="kw-oss-run",
                experiment_id="66",
                run_name="kwarg-oss",
            ),
        }
    )

    with unittest.mock.patch(
        "mlflow.utils.rest_utils.http_request",
        side_effect=backend.handle_http_request,
    ):
        gcp_client = MlflowClient(tracking_uri=_GCP_TRACKING_URI)
        gcp_client._tracking_client._log_url(run_id="kw-gcp-run")
        out_gcp = capsys.readouterr().out
        _assert_single_line_dak_summary(
            out_gcp,
            run_id="kw-gcp-run",
            run_name="kwarg-gcp",
            experiment_id="55",
        )

        oss_client = MlflowClient(tracking_uri="http://localhost:5000")
        oss_client._tracking_client._log_url(run_id="kw-oss-run")
        out_oss = capsys.readouterr().out
        assert (
            "View run kwarg-oss at: "
            "http://localhost:5000/#/experiments/66/runs/kw-oss-run"
        ) in out_oss


def test_reset_run_url_hook_for_testing_restores_original_and_clobber_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_run_url_hook_for_testing()
    client_cls: Any = TrackingServiceClient
    orig_log_url: Any = client_cls._log_url
    assert not is_log_url_patched(orig_log_url)

    # Normal install + reset cycle
    install_run_url_hook()
    assert is_log_url_patched(client_cls._log_url)
    reset_run_url_hook_for_testing()
    assert client_cls._log_url is orig_log_url

    # Does not clobber an unrelated monkeypatched _log_url wrapping orig_log_url
    @functools.wraps(orig_log_url)
    def custom_fn(self: Any, *args: Any, **kwargs: Any) -> Any:
        return orig_log_url(self, *args, **kwargs)

    monkeypatch.setattr(TrackingServiceClient, "_log_url", custom_fn)
    assert not is_log_url_patched(custom_fn)
    reset_run_url_hook_for_testing()
    assert client_cls._log_url is custom_fn


def test_third_party_wraps_outer_wrapper_not_clobbered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_run_url_hook_for_testing()
    install_run_url_hook()
    patched: Any = TrackingServiceClient._log_url
    assert is_log_url_patched(patched)

    @functools.wraps(patched)
    def outer(self: Any, *args: Any, **kwargs: Any) -> Any:
        return patched(self, *args, **kwargs)

    monkeypatch.setattr(TrackingServiceClient, "_log_url", outer)
    assert is_log_url_patched(outer) is False

    reset_run_url_hook_for_testing()
    assert TrackingServiceClient._log_url is outer


def test_store_cache_invalidation_reinstalls_hook_after_reset(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import mlflow.tracking._tracking_service.utils as tr_utils

    ensure_tracking_store_registered()
    backend = _FakeRestBackend(
        runs={
            "cache-run-1": _make_run_payload(
                run_id="cache-run-1",
                experiment_id="19",
                run_name="cached-1",
            ),
            "cache-run-2": _make_run_payload(
                run_id="cache-run-2",
                experiment_id="19",
                run_name="cached-2",
            ),
        }
    )

    with unittest.mock.patch(
        "mlflow.utils.rest_utils.http_request",
        side_effect=backend.handle_http_request,
    ):
        client1 = MlflowClient(tracking_uri=_GCP_TRACKING_URI)
        assert is_log_url_patched(TrackingServiceClient._log_url)
        client1.set_terminated("cache-run-1")
        _assert_single_line_dak_summary(
            capsys.readouterr().out,
            run_id="cache-run-1",
            run_name="cached-1",
            experiment_id="19",
        )

        # Simulate inter-test reset: unpatch hook and clear MLflow's store LRU cache.
        reset_run_url_hook_for_testing()
        assert not is_log_url_patched(TrackingServiceClient._log_url)
        tr_utils._tracking_store_registry._get_store_with_resolved_uri.cache_clear()

        # Reusing the exact same Managed MLflow URI reconstructs GcpTrackingRestStore
        # and re-installs the hook.
        client2 = MlflowClient(tracking_uri=_GCP_TRACKING_URI)
        assert is_log_url_patched(TrackingServiceClient._log_url)
        client2.set_terminated("cache-run-2")
        _assert_single_line_dak_summary(
            capsys.readouterr().out,
            run_id="cache-run-2",
            run_name="cached-2",
            experiment_id="19",
        )


def test_reset_tracking_store_cache_keeps_cached_client_patched(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_run = types.SimpleNamespace(
        info=types.SimpleNamespace(run_name="cached-after-reset", experiment_id="27"),
        data=types.SimpleNamespace(tags={}),
    )
    with _stubbed_gcp_client(run=fake_run) as (client, _, m_update):
        assert is_log_url_patched(TrackingServiceClient._log_url)
        reset_tracking_store_cache()
        assert is_log_url_patched(TrackingServiceClient._log_url)
        client.set_terminated("cached-reset-1")

    _assert_single_line_dak_summary(
        capsys.readouterr().out,
        run_id="cached-reset-1",
        run_name="cached-after-reset",
        experiment_id="27",
    )
    m_update.assert_called_once()


def test_is_gcp_tracking_store_recognizes_instance_after_cache_reset() -> None:
    store = build_tracking_store(_GCP_TRACKING_URI)
    assert isinstance(store, RestStore)
    assert _is_gcp_tracking_store(store) is True
    reset_tracking_store_cache()
    assert _is_gcp_tracking_store(store) is True
    assert _is_gcp_tracking_store(None) is False
    assert _is_gcp_tracking_store(unittest.mock.MagicMock()) is False


def test_databricks_probe_error_and_non_mapping_tags_fail_open(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_run = types.SimpleNamespace(
        info=types.SimpleNamespace(run_name="fallback-run", experiment_id="3"),
        data=types.SimpleNamespace(tags=None),
    )
    with (
        unittest.mock.patch(
            "mlflow.utils.databricks_utils.is_in_databricks_notebook",
            side_effect=RuntimeError("databricks probe error"),
        ),
        _stubbed_gcp_client(run=fake_run) as (client, _, m_update),
    ):
        client.set_terminated("fallback-id-1")

    out = capsys.readouterr().out
    _assert_single_line_dak_summary(
        out,
        run_id="fallback-id-1",
        run_name="fallback-run",
        experiment_id="3",
    )
    m_update.assert_called_once()
