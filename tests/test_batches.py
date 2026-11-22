"""Batch API: validation, idempotency, reports, deleted history and interruption after restart."""

import time

from fastapi.testclient import TestClient

from papercheck.api import create_app
from papercheck.storage import Store


def test_batch_validation_idempotency_reports_and_deleted_history(settings, paper):
    store = Store(settings.data_dir)
    store.save_paper(paper)
    config = {"paper_id": paper.paper_id, "cutoff": "2020-06-15", "mode": "demo"}
    with TestClient(create_app(settings)) as client:
        invalid = client.post("/api/batches", json={"analyses": [config, {**config, "paper_id": "missing"}]})
        assert invalid.status_code == 404
        assert client.get("/api/history").json()["total"] == 0
        request = {"request_id": "repeat-safe", "analyses": [config, config]}
        response = client.post("/api/batches", json=request)
        assert response.status_code == 202
        batch = response.json()
        assert len(batch["run_ids"]) == 2
        assert client.post("/api/batches", json=request).json()["run_ids"] == batch["run_ids"]
        assert client.get("/api/history").json()["total"] == 2
        assert client.post("/api/batches", json={**request, "analyses": [config]}).status_code == 409
        for _ in range(100):
            batch = client.get("/api/batches/repeat-safe").json()
            if batch["finished"]:
                break
            time.sleep(0.1)
        assert batch["counts"] == {"completed": 2}
        reports = client.get("/api/batches/repeat-safe/reports").json()
        assert len(reports["reports"]) == 2 and reports["unavailable"] == []
        client.delete("/api/history")
        assert client.get("/api/batches/repeat-safe").json()["counts"] == {"deleted": 2}
        assert len(client.get("/api/batches/repeat-safe/reports").json()["unavailable"]) == 2
        assert client.get("/api/batches/nonexistent").status_code == 404


def test_batch_restart_exposes_interruption(settings, paper):
    from datetime import date

    from papercheck.models import RunConfig

    store = Store(settings.data_dir)
    store.save_paper(paper)
    store.create_batch(
        "interrupted-batch", "hash", [RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1))]
    )
    with TestClient(create_app(settings)) as client:
        batch = client.get("/api/batches/interrupted-batch").json()
        assert batch["finished"] and batch["counts"] == {"interrupted": 1}
