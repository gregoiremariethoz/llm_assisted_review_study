"""FastAPI backend: upload, demo run, report and audit archive, restarts, private credentials."""

import io
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from papercheck.api import create_app


def test_upload_demo_progress_report_and_artifact_archive(settings, pdf_bytes):
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/papers",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"enrich": "false"},
        )
        assert response.status_code == 201, response.text
        paper = response.json()
        response = client.post(
            "/api/runs", json={"paper_id": paper["paper_id"], "cutoff": "2020-06-15", "mode": "demo"}
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        for _ in range(100):
            state = client.get(f"/api/runs/{run_id}").json()
            if state["status"] not in {"queued", "running"}:
                break
            time.sleep(0.1)
        assert state["status"] == "completed", state
        report = client.get(f"/api/runs/{run_id}/report").json()
        assert len(report["result"]["assessments"]) >= 3
        assert all(
            a["classification"] == "Insufficient evidence to determine"
            for a in report["result"]["assessments"]
        )
        assert "DEMO ONLY" in report["result"]["limitations"][0]
        assert report["result"]["checker"] == "falsification_v2"
        assert report["run"]["started_at"] and report["run"]["finished_at"]
        assert report["run"]["elapsed_seconds"] == report["result"]["timings"]["total"]
        history = client.get("/api/history").json()
        assert history["total"] == 1 and history["items"][0]["report_ready"]
        pdf = client.post("/api/exports/pdf", json={"run_ids": [run_id], "include_publication": True})
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
        assert client.get(f"/api/papers/{paper['paper_id']}/pages/1").content.startswith(b"\x89PNG")
        archive = client.get(f"/api/runs/{run_id}/artifacts")
        with zipfile.ZipFile(io.BytesIO(archive.content)) as files:
            assert {"manifest.json", "queries.json", "rankings.json", "report.json"}.issubset(
                files.namelist()
            )
        cleared = client.delete("/api/history").json()
        assert cleared["deleted_ids"] == [run_id]
        assert client.get("/api/history").json()["total"] == 0
        assert client.get(f"/api/papers/{paper['paper_id']}/pdf").status_code == 200
        assert client.get(f"/api/runs/{run_id}").status_code == 404


def test_live_requires_configured_provider_and_invalid_upload_rejected(settings, pdf_bytes):
    with TestClient(create_app(settings)) as client:
        assert (
            client.post("/api/papers", files={"file": ("x.pdf", b"invalid", "application/pdf")}).status_code
            == 400
        )
        paper = client.post(
            "/api/papers",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"enrich": "false"},
        ).json()
        response = client.post(
            "/api/runs",
            json={
                "paper_id": paper["paper_id"],
                "cutoff": "2020-06-15",
                "mode": "live",
                "provider": "openai",
            },
        )
        assert response.status_code == 409
        assert "openai" in response.json()["detail"]
        assert client.get("/api/papers/unknown").status_code == 404


def test_restart_marks_unfinished_runs_interrupted(settings, paper):
    from datetime import date

    from papercheck.models import RunConfig, RunState
    from papercheck.storage import Store

    store = Store(settings.data_dir)
    store.save_run(
        RunState(run_id="pending", config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1)))
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/runs/pending").json()["status"] == "interrupted"


@pytest.mark.parametrize("cancelled", [False, True])
async def test_failed_and_interrupted_runs_keep_processing_and_queue_times(
    settings, paper, monkeypatch, cancelled
):
    import asyncio
    from datetime import date, timedelta

    from papercheck.models import RunConfig, RunState, utcnow
    from papercheck.pipeline import execute_run
    from papercheck.storage import Store

    store = Store(settings.data_dir)
    store.save_paper(paper)
    state = RunState(
        run_id="timed",
        config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1)),
        created_at=utcnow() - timedelta(seconds=15),
    )

    class Checker:
        def __init__(self, *args):
            pass

        async def run(self, paper):
            store.artifact(state.run_id, "saved_stage", {"retained": True})
            if cancelled:
                raise asyncio.CancelledError()
            raise ValueError("Simulated stage failure")

    monkeypatch.setattr("papercheck.pipeline.NoveltyChecker", Checker)
    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            await execute_run(settings, store, state, None)
    else:
        await execute_run(settings, store, state, None)
    result = store.run(state.run_id)
    assert result.status == ("interrupted" if cancelled else "failed")
    assert result.started_at <= result.finished_at
    assert result.queue_seconds >= 15 and result.elapsed_seconds >= 0
    assert (store.run_dir(state.run_id) / "saved_stage.json").is_file()


def test_literature_email_and_openalex_key_are_saved_and_kept_private(settings, monkeypatch):
    written = {}
    monkeypatch.setattr("papercheck.api.set_key", lambda path, name, value: written.update({name: value}))
    headers = {"X-PaperChecker-Settings": "local-ui"}
    with TestClient(create_app(settings), client=("127.0.0.1", 50000)) as client:
        assert client.post("/api/literature/configure", json={"email": "not-an-email"}).status_code == 422
        saved = client.post(
            "/api/literature/configure",
            json={"email": "reviewer@example.org", "openalex_api_key": "oa-secret", "remember": True},
        )
        assert saved.status_code == 200 and "oa-secret" not in saved.text
        assert written == {"CROSSREF_MAILTO": "reviewer@example.org", "OPENALEX_API_KEY": "oa-secret"}
        # Blank fields keep the saved values.
        assert client.post("/api/literature/configure", json={"remember": False}).status_code == 200
        health = client.get("/api/health")
        assert health.json()["crossref_email_configured"] and health.json()["openalex_key_configured"]
        assert "oa-secret" not in health.text and "reviewer@example.org" not in health.text
        assert client.post("/api/literature/credentials").status_code == 403
        stored = client.post("/api/literature/credentials", headers=headers).json()
        assert stored == {"email": "reviewer@example.org", "openalex_api_key": "oa-secret"}
    assert settings.crossref_mailto == "reviewer@example.org"


def test_saved_credentials_available_only_to_local_settings_ui(settings):
    settings.gemini_api_key = "private-test-key"
    path = "/api/providers/gemini/credential"
    headers = {"X-PaperChecker-Settings": "local-ui"}
    app = create_app(settings)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        assert client.post(path).status_code == 403
        assert client.post(path, headers={**headers, "Origin": "https://example.com"}).status_code == 403
        assert client.get(path, headers=headers).status_code == 405
        assert client.post("/api/providers/unknown/credential", headers=headers).status_code == 404
        response = client.post(path, headers=headers)
        assert response.json()["api_key"] == "private-test-key"
        assert "credential" not in client.get("/openapi.json").text
    with TestClient(app, client=("192.0.2.1", 50000)) as client:
        response = client.post(path, headers=headers)
        assert response.status_code == 403
        assert "private-test-key" not in response.text
