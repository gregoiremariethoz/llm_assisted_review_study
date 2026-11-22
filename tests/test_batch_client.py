"""Batch command-line client: idempotent submission, downloads and resuming without re-upload."""

import argparse
import hashlib
import json

import httpx
import respx

from papercheck.batch import process


def test_client_submits_idempotently_downloads_and_resumes_without_reupload(tmp_path, pdf_bytes):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(pdf_bytes)
    args = argparse.Namespace(
        manifest=str(tmp_path / "manifest.json"),
        pdfs=[str(pdf)],
        api="http://papercheck.test",
        provider="gemini",
        depth="fast",
        cutoff=None,
        undated_cutoff="2026-09-14",
        output=str(tmp_path / "reports"),
        pdf=True,
        include_publication=True,
        no_wait=True,
        poll=1,
    )
    state = {
        "batch_id": "batch1",
        "run_ids": ["run1"],
        "counts": {"completed": 1},
        "finished": True,
        "items": [
            {"run_id": "run1", "status": "completed", "report_ready": True, "assessment_status": "incomplete"}
        ],
    }
    with respx.mock(base_url=args.api) as router:
        upload = router.post("/api/papers").mock(
            return_value=httpx.Response(201, json={"paper_id": "paper1", "suggested_cutoff": None})
        )
        batch = router.post("/api/batches").mock(return_value=httpx.Response(202, json=state))
        router.get("/api/batches/batch1").mock(return_value=httpx.Response(200, json=state))
        report = router.get("/api/runs/run1/report").mock(
            return_value=httpx.Response(200, json={"result": {"assessment_status": "incomplete"}})
        )
        export = router.post("/api/exports/pdf").mock(return_value=httpx.Response(200, content=b"%PDF-test"))
        result = process(args)
        assert result["finished"] and result["items"][0]["assessment_status"] == "incomplete"
        payload = json.loads(batch.calls[0].request.content)
        assert payload["request_id"] and payload["analyses"][0]["cutoff"] == "2026-09-14"
        assert "publication date unknown" in payload["analyses"][0]["cutoff_basis"]
        assert json.loads(export.calls[0].request.content)["include_publication"] is True
        args.pdfs = []
        process(args)
        assert upload.call_count == batch.call_count == report.call_count == export.call_count == 1
    saved = json.loads((tmp_path / "manifest.json").read_text("utf-8"))
    assert saved["papers"][0]["sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
    assert "api_key" not in json.dumps(saved)
    assert (tmp_path / "reports" / "run1-combined.pdf").read_bytes() == b"%PDF-test"
