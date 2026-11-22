"""Full-text retrieval: PDF provenance, later versions excluded, local PDFs reused."""

from concurrent.futures import ProcessPoolExecutor
from datetime import date
from unittest.mock import AsyncMock

from papercheck.providers.scholarly import AuditedHTTP
from papercheck.services.evidence import fetch_fulltext
from papercheck.storage import Store


async def test_fulltext_preserves_pdf_source_and_excludes_later_version(
    settings, candidate, paper, pdf_bytes, monkeypatch
):
    candidate.title = paper.title
    candidate.oa_pdf_urls = ["https://example.org/fixture.pdf"]
    candidate.doi = None
    store = Store(settings.data_dir)
    http = AuditedHTTP(settings, store, "fulltext_test")
    monkeypatch.setattr(
        "papercheck.services.evidence.download_pdf",
        AsyncMock(return_value=(pdf_bytes, candidate.oa_pdf_urls[0])),
    )
    try:
        with ProcessPoolExecutor(max_workers=1) as pool:
            sources, _ = await fetch_fulltext(candidate, http, store, pool, date(2021, 1, 1))
            assert sources
            assert all(
                s.document_id and s.location.page == 1 and s.date_status == "verified" for s in sources
            )
            assert store.document_path(sources[0].document_id).exists()
            sources, warnings = await fetch_fulltext(candidate, http, store, pool, date(2020, 1, 1))
            assert not sources
            assert any("on or after" in message for message in warnings)
            sources, _ = await fetch_fulltext(
                candidate, http, store, pool, date(2020, 1, 1), allow_later=True
            )
            assert sources and all(not s.prior_eligible for s in sources)
            candidate.title = "An unrelated paper about medieval ceramic classification"
            sources, warnings = await fetch_fulltext(candidate, http, store, pool, date(2021, 1, 1))
            assert not sources
            assert any("matched" in message for message in warnings)
    finally:
        await http.close()


async def test_local_pdf_is_used_without_download(settings, candidate, paper, pdf_bytes, monkeypatch):
    store = Store(settings.data_dir)
    store.save_document(pdf_bytes)
    candidate.doi = paper.doi
    candidate.title = paper.title
    candidate.oa_pdf_urls = []
    download = AsyncMock(side_effect=AssertionError("Must use the supplied PDF"))
    monkeypatch.setattr("papercheck.services.evidence.download_pdf", download)
    http = AuditedHTTP(settings, store, "local")
    try:
        sources, _ = await fetch_fulltext(
            candidate, http, store, None, date(2021, 1, 1), local_papers=[paper]
        )
        assert sources and sources[0].document_id == paper.sha256
        download.assert_not_called()
    finally:
        await http.close()
