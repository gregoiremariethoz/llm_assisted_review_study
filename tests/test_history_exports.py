"""Previous analyses and PDF export: deletion, export modes, originals, legacy reports."""

import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from papercheck.api import create_app
from papercheck.exports import export_pdf
from papercheck.models import CheckResult, RunConfig, RunReport, RunState
from papercheck.storage import Store


def saved_report(store, paper, pdf_bytes, run_id="saved", legacy=False):
    store.save_document(pdf_bytes)
    store.save_paper(paper)
    state = RunState(
        run_id=run_id,
        config=RunConfig(paper_id=paper.paper_id, cutoff=date(2010, 9, 1)),
        status="completed",
        elapsed_seconds=150.2,
    )
    report = RunReport(
        schema_version="1.0" if legacy else "2.0",
        run=state,
        paper=paper,
        result=CheckResult(
            checker="novelty_v1" if legacy else "falsification_v2",
            assessments=[],
            candidates=[],
            sources=[],
            summary="A scoped review of statistical equivalence: α, β and Grégoire.",
            counts={},
            limitations=["Bounded evidence"],
            timings={"total": 150.2},
        ),
    )
    store.complete_report(report)
    return report


def test_selected_deletion_and_current_analysis_preserve_unselected_and_active(settings, paper, pdf_bytes):
    store = Store(settings.data_dir)
    saved_report(store, paper, pdf_bytes, "keep")
    saved_report(store, paper, pdf_bytes, "delete")
    with TestClient(create_app(settings)) as client:
        for status in ("failed", "running", "queued"):
            store.save_run(
                RunState(
                    run_id=status,
                    config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1)),
                    status=status,
                )
            )
        assert client.get("/api/current-analysis").json()["run_id"] == "running"
        response = client.request(
            "DELETE", "/api/history", json={"run_ids": ["delete", "failed", "running", "missing"]}
        )
        assert response.status_code == 200
        result = response.json()
        assert set(result["deleted_ids"]) == {"delete", "failed"}
        assert result["retained_active_ids"] == ["running"]
        assert result["failures"] == [{"run_id": "missing", "error": "Analysis no longer exists."}]
        assert {r.run_id for r in store.runs()} == {"keep", "running", "queued"}
        assert store.document_path(paper.sha256).read_bytes() == pdf_bytes
        assert client.request("DELETE", "/api/history", json={"run_ids": []}).status_code == 422
        bad = client.request("DELETE", "/api/history", json={"run_ids": ["../papers"]})
        assert bad.status_code == 400
        assert store.paper(paper.paper_id)


def test_current_analysis_uses_creation_date_when_old_report_is_updated(settings, paper, pdf_bytes):
    store = Store(settings.data_dir)
    assert store.current_analysis() is None
    first = saved_report(store, paper, pdf_bytes, "first")
    latest = saved_report(store, paper, pdf_bytes, "latest")
    # Equal wall-clock timestamps can occur on Windows; updating an earlier run must
    # preserve its original insertion order rather than making it the newest run.
    latest.run.created_at = first.run.created_at
    store.save_run(latest.run)
    store.save_run(first.run)
    assert store.current_analysis().run_id == "latest"


def test_history_exposes_missing_original_without_disabling_saved_report(settings, paper, pdf_bytes):
    store = Store(settings.data_dir)
    saved_report(store, paper, pdf_bytes)
    assert store.history()["items"][0]["publication_available"]
    store.document_path(paper.sha256).unlink()
    item = store.history()["items"][0]
    assert item["report_ready"] and not item["publication_available"]
    assert export_pdf(store, ["saved"])[0].startswith(b"%PDF")


def test_clear_all_history_including_more_than_100_and_preserve_shared_data(settings, paper, pdf_bytes):
    store = Store(settings.data_dir)
    saved_report(store, paper, pdf_bytes)
    for i in range(105):
        store.save_run(
            RunState(
                run_id=f"old{i}",
                config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1)),
                status="failed",
            )
        )
    for status in ("queued", "running"):
        store.save_run(
            RunState(
                run_id=status,
                config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1)),
                status=status,
            )
        )
    store.cache_put("fixture", "shared", {"keep": True})
    assert store.history(25, 100)["total"] == 108
    assert store.history(25, 100)["clearable_count"] == 106
    cleared = store.clear_history()
    assert len(cleared["deleted_ids"]) == 106
    assert not cleared["failures"]
    assert set(cleared["retained_active_ids"]) == {"queued", "running"}
    assert store.paper(paper.paper_id).sha256 == paper.sha256
    assert store.document_path(paper.sha256).read_bytes() == pdf_bytes
    assert store.cache_get("fixture", "shared") == {"keep": True}
    assert store.history()["total"] == 2


def test_clear_reports_failure_without_deleting_index_or_external_folder(
    settings, paper, pdf_bytes, tmp_path, monkeypatch
):
    store = Store(settings.data_dir)
    saved_report(store, paper, pdf_bytes)
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("keep")
    monkeypatch.setattr(store, "run_dir", lambda _: outside)
    result = store.clear_history()
    assert result["failures"] and not result["deleted_ids"]
    assert marker.read_text() == "keep"
    assert store.run("saved").status == "completed"


def test_pdf_modes_zip_unicode_bookmarks_and_original_preserved(settings, paper, pdf_bytes):
    store = Store(settings.data_dir)
    paper.authors = ["Grégoire Mariéthoz", "α β"]  # Unicode must survive the PDF font
    saved_report(store, paper, pdf_bytes)
    original = store.document_path(paper.sha256)
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    content, kind, name = export_pdf(store, ["saved"])
    assert kind == "application/pdf" and name.endswith(".pdf")
    report = PdfReader(io.BytesIO(content))
    assert "Grégoire" in " ".join(p.extract_text() for p in report.pages)
    assert "2m 30s" in " ".join(p.extract_text() for p in report.pages)
    combined, _, _ = export_pdf(store, ["saved"], True)
    merged = PdfReader(io.BytesIO(combined))
    source = PdfReader(io.BytesIO(pdf_bytes))
    assert len(merged.pages) == len(report.pages) + len(source.pages)
    for i, page in enumerate(source.pages):
        assert merged.pages[len(report.pages) + i].extract_text() == page.extract_text()
    assert len(merged.outline) >= 2
    assert hashlib.sha256(original.read_bytes()).hexdigest() == digest
    saved_report(store, paper, pdf_bytes, "legacy", True)
    bundle, kind, _ = export_pdf(store, ["saved", "legacy"], True)
    assert kind == "application/zip"
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        assert len(archive.namelist()) == 2
        legacy = next(n for n in archive.namelist() if "legacy" in n)
        text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(archive.read(legacy))).pages)
        assert "LEGACY REPORT" in text


def test_missing_original_still_allows_report_only(settings, paper, pdf_bytes):
    store = Store(settings.data_dir)
    saved_report(store, paper, pdf_bytes)
    store.document_path(paper.sha256).unlink()
    with pytest.raises(ValueError, match="Original publication missing"):
        export_pdf(store, ["saved"], True)
    assert export_pdf(store, ["saved"])[0].startswith(b"%PDF")


def test_saved_manual_cutoff_is_preserved_in_export_and_index(settings, paper, pdf_bytes):
    store = Store(settings.data_dir)
    saved_report(store, paper, pdf_bytes)
    assert store.report("saved").run.config.cutoff == date(2010, 9, 1)
    assert store.history()["items"][0]["elapsed_seconds"] == 150.2


def test_cleanup_reports_permission_failure_and_retains_the_run(settings, paper, pdf_bytes, monkeypatch):
    store = Store(settings.data_dir)
    saved_report(store, paper, pdf_bytes)

    def denied(path):
        assert path.parent == settings.data_dir.resolve() / "runs"
        raise PermissionError("Report is locked by another application")

    monkeypatch.setattr("papercheck.storage.shutil.rmtree", denied)
    result = store.clear_history()
    assert result["deleted_ids"] == []
    assert "locked" in result["failures"][0]["error"]
    assert store.report("saved").run.status == "completed"


def test_concurrent_cache_writers_leave_a_complete_record(settings):
    first, second = Store(settings.data_dir), Store(settings.data_dir)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(s.cache_put, "shared", "same", {"value": i})
            for i, s in enumerate([first, second] * 10)
        ]
        for future in futures:
            future.result()
    assert first.cache_get("shared", "same")["value"] in range(20)
    assert not list((settings.data_dir / "cache").rglob("*.tmp"))


def test_startup_preserves_legacy_abstract_only_report(settings, paper, pdf_bytes):
    store = Store(settings.data_dir)
    report = saved_report(store, paper, pdf_bytes, "legacy_abstract_only")
    report.run.config.analysis_depth = "abstract_only"
    report.result.review_scope = "abstracts_only"
    store.complete_report(report)
    path = store.run_dir(report.run.run_id) / "report.json"
    original = path.read_bytes()
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/health").status_code == 200
        history = client.get("/api/history")
        assert history.status_code == 200
        assert history.json()["items"][0]["run"]["config"]["analysis_depth"] == "abstract_only"
        saved = client.get(f"/api/runs/{report.run.run_id}/report")
        assert saved.status_code == 200
        assert saved.json()["result"]["review_scope"] == "abstracts_only"
        exported = client.post(
            "/api/exports/pdf", json={"run_ids": [report.run.run_id], "include_publication": False}
        )
        assert exported.status_code == 200 and exported.content.startswith(b"%PDF")
    assert path.read_bytes() == original


def test_archived_assessment_fields_remain_readable(settings, paper, pdf_bytes, claim):
    from papercheck.models import ClaimAssessment, Coverage
    from papercheck.services.comparison import assess_claim

    store = Store(settings.data_dir)
    report = saved_report(store, paper, pdf_bytes, "archived_fields")
    item = assess_claim(claim, [], Coverage(), {}, {}).model_dump(mode="json")
    item["likelihood"] = {"score": 50, "status": "unassessed", "meaning": "Historical estimate"}
    item["demonstration"] = {
        "status": "incomplete",
        "finding": None,
        "error": "Historical evidence unavailable",
    }
    report.result.assessments = [ClaimAssessment.model_validate(item)]
    store.complete_report(report)
    original = (store.run_dir(report.run.run_id) / "report.json").read_bytes()
    with TestClient(create_app(settings)) as client:
        response = client.get(f"/api/runs/{report.run.run_id}/report")
        assert response.status_code == 200
        loaded = response.json()["result"]["assessments"][0]
        assert loaded["likelihood"] == item["likelihood"]
        assert loaded["demonstration"] == item["demonstration"]
    assert (store.run_dir(report.run.run_id) / "report.json").read_bytes() == original


def test_reports_from_retired_providers_still_open_but_new_runs_are_refused(settings, paper, pdf_bytes):
    store = Store(settings.data_dir)
    report = saved_report(store, paper, pdf_bytes, "retired_provider")
    report.run.config.provider = "openrouter_free"
    store.complete_report(report)
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/runs/retired_provider/report").json()["run"]["config"]["provider"] == "openrouter_free"
        refused = client.post(
            "/api/runs",
            json={"paper_id": paper.paper_id, "cutoff": "2020-01-01", "provider": "openrouter_free", "model": "x"},
        )
        assert refused.status_code == 422 and "no longer offered" in refused.text
