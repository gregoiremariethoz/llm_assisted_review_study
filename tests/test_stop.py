"""Stopping analyses: running and queued runs keep saved work; unknown runs are refused."""

import asyncio
import io
import json
import threading
import time
import zipfile
from datetime import date

from fastapi.testclient import TestClient

from papercheck.api import create_app
from papercheck.models import RunConfig, RunState
from papercheck.pipeline import NoveltyChecker
from papercheck.providers.factory import create_model
from papercheck.storage import Store


def wait_for_state(client, run_id, predicate):
    for _ in range(100):
        state = client.get(f"/api/runs/{run_id}").json()
        if predicate(state):
            return state
        time.sleep(0.03)
    raise AssertionError(f"Run did not reach expected state: {state['status']}, {state['stage']}")


def test_stop_running_and_queued_preserves_work_and_queue_survives(settings, paper, monkeypatch):
    store = Store(settings.data_dir)
    store.save_paper(paper)
    original_run = NoveltyChecker._run
    entered, cancelled = [], []
    closing = threading.Event()
    release = asyncio.Event()
    closed = []

    class SlowCloseModel:
        async def close(self):
            closing.set()
            await release.wait()
            closed.append(True)

    def model_factory(settings, store, run_id, mode, provider):
        return SlowCloseModel() if not entered else create_model(settings, store, run_id, mode, provider)

    async def controlled_run(self, paper):
        entered.append(self.state.run_id)
        if len(entered) > 1:
            return await original_run(self, paper)
        self.progress("falsification", 0.5, "Reviewing two claims")
        self.save("completed_claim", {"claim_id": "C1", "retained": True})

        async def blocked(name):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(name)

        await asyncio.gather(blocked("C2"), blocked("C3"))
        self.save("should_not_run", {})

    monkeypatch.setattr("papercheck.pipeline.NoveltyChecker._run", controlled_run)
    monkeypatch.setattr("papercheck.pipeline.create_model", model_factory)
    app = create_app(settings)
    with TestClient(app) as client:
        config = {"paper_id": paper.paper_id, "cutoff": "2020-01-01", "mode": "demo"}
        first = client.post("/api/runs", json=config).json()["run_id"]
        wait_for_state(client, first, lambda s: s["stage"] == "falsification")
        queued = client.post("/api/runs", json=config).json()["run_id"]
        next_run = client.post("/api/runs", json=config).json()["run_id"]
        queued_stop = client.post(f"/api/runs/{queued}/stop")
        assert queued_stop.status_code == 200
        before_start = queued_stop.json()
        assert before_start["status"] == "interrupted" and before_start["stop_requested_at"]
        assert before_start["started_at"] is None and before_start["elapsed_seconds"] == 0
        assert before_start["queue_seconds"] >= 0
        try:
            assert client.post(f"/api/runs/{first}/stop").status_code == 202
            assert closing.wait(3)
            stopping = client.get(f"/api/runs/{first}").json()
            assert stopping["status"] == "running" and stopping["stop_requested_at"]
            repeated = client.post(f"/api/runs/{first}/stop")
            assert repeated.status_code == 202
            assert repeated.json()["stop_requested_at"] == stopping["stop_requested_at"]
            assert not closed  # A repeated Stop must not cancel resource cleanup.
            cleared = client.delete("/api/history").json()
            assert cleared["deleted_ids"] == [queued]
            assert set(cleared["retained_active_ids"]) == {first, next_run}
        finally:
            client.portal.call(release.set)
        stopped = wait_for_state(client, first, lambda s: s["status"] == "interrupted")
        assert stopped["stop_requested_at"] and stopped["finished_at"] >= stopped["started_at"]
        assert stopped["elapsed_seconds"] >= 0 and stopped["queue_seconds"] >= 0
        assert "Stopped by user" in stopped["message"] and stopped["error"] is None
        assert stopped["stage"] == "falsification" and stopped["progress"] == 0.5
        assert set(cancelled) == {"C2", "C3"} and closed == [True]
        finished = wait_for_state(client, next_run, lambda s: s["status"] == "completed")
        assert entered == [first, next_run]
        assert client.get(f"/api/runs/{queued}").status_code == 404
        assert not store.run_dir(queued).exists()
        assert not (store.run_dir(first) / "should_not_run.json").exists()
        with zipfile.ZipFile(io.BytesIO(client.get(f"/api/runs/{first}/artifacts").content)) as archive:
            assert json.loads(archive.read("completed_claim.json"))["retained"]
            timings = json.loads(archive.read("timings.json"))
            assert timings["falsification"] >= 0 and timings["total"] >= 0
        assert client.get(f"/api/runs/{first}/report").status_code == 409
        assert client.post(f"/api/runs/{first}/stop").json() == stopped
        report = client.get(f"/api/runs/{next_run}/report").content
        assert client.post(f"/api/runs/{next_run}/stop").json() == finished
        assert client.get(f"/api/runs/{next_run}/report").content == report
        assert client.get("/api/history").json()["active_count"] == 0


def test_stop_before_executor_starts_and_unknown_or_unowned_runs(settings, paper, monkeypatch):
    store = Store(settings.data_dir)
    store.save_paper(paper)
    entered = threading.Event()

    async def delayed_execute(*args):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr("papercheck.api.execute_run", delayed_execute)
    with TestClient(create_app(settings)) as client:
        run = client.post(
            "/api/runs", json={"paper_id": paper.paper_id, "cutoff": "2020-01-01", "mode": "demo"}
        ).json()
        assert entered.wait(3)
        assert client.post(f"/api/runs/{run['run_id']}/stop").status_code == 202
        state = wait_for_state(client, run["run_id"], lambda s: s["status"] == "interrupted")
        assert state["started_at"] is None and state["elapsed_seconds"] == 0
        assert state["queue_seconds"] >= 0 and "Stopped by user" in state["message"]
        assert client.post("/api/runs/missing/stop").status_code == 404
        foreign = RunState(
            run_id="unowned",
            status="running",
            config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1)),
        )
        store.save_run(foreign)
        assert client.post("/api/runs/unowned/stop").status_code == 409
        assert store.run("unowned").status == "running"
