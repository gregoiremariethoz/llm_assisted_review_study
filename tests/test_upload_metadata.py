"""Upload: a metadata timeout keeps the readable paper; PDFs parse in a separate worker."""

import asyncio

from fastapi.testclient import TestClient

from papercheck.api import create_app
from papercheck.providers.scholarly import enrich_paper_bounded


async def test_metadata_timeout_retains_readable_paper(paper, monkeypatch):
    async def stalled(*args):
        await asyncio.sleep(60)

    monkeypatch.setattr("papercheck.providers.scholarly.enrich_paper", stalled)
    result = await enrich_paper_bounded(paper, None, timeout=0.01)
    assert result.chunks and result.paper_id == paper.paper_id
    assert any("timed out" in w for w in result.warnings)


def test_upload_uses_independent_pdf_worker(settings, pdf_bytes):
    with TestClient(create_app(settings)) as client:
        assert client.app.state.upload_pool is not client.app.state.pool
        response = client.post(
            "/api/papers",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"enrich": "false"},
        )
        assert response.status_code == 201
        assert response.json()["chunks"]
