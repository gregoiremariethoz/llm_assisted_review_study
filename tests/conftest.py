"""Shared offline fixtures: credential-free settings, the demo PDF, a parsed paper, a claim, a candidate."""

import sys

import pytest

from papercheck.demo_document import demo_pdf
from papercheck.models import Candidate, Claim, ClaimComponents, Location
from papercheck.parser import parse_pdf
from papercheck.settings import Settings
from papercheck.text import date_parts


@pytest.fixture
def settings(tmp_path):
    # Never let developer credentials leak into offline tests.
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        OPENAI_API_KEY="",
        GEMINI_API_KEY="",
        OPENALEX_API_KEY="",
        CROSSREF_MAILTO="",
        UNPAYWALL_EMAIL="",
    )


@pytest.fixture(autouse=True)
def never_write_project_env(monkeypatch):
    # "Remember on this computer" writes to the project's real .env; a test must never overwrite
    # the user's saved keys (a mis-targeted checkbox once replaced a real Mistral key).
    written = []
    monkeypatch.setattr("papercheck.api.set_key", lambda path, name, value: written.append((name, value)))
    return written


@pytest.fixture(autouse=True)
def restore_main_module():
    # Streamlit's AppTest leaves its temporary script as __main__. A worker process started later
    # (spawn, as for PDF parsing) re-runs __main__, so it ran a UI script outside the test's mocks and
    # called the live app on 127.0.0.1:8001; an error there killed the worker.
    main = sys.modules["__main__"]
    path = getattr(main, "__file__", None)
    yield
    sys.modules["__main__"] = main
    if path is None:
        main.__dict__.pop("__file__", None)
    else:
        main.__file__ = path


@pytest.fixture
def pdf_bytes():
    return demo_pdf()


@pytest.fixture
def paper(tmp_path, pdf_bytes):
    path = tmp_path / "fixture.pdf"
    path.write_bytes(pdf_bytes)
    return parse_pdf(str(path))


@pytest.fixture
def claim():
    return Claim(
        claim_id="C1",
        chunk_id="p001_b001",
        verbatim_text="We introduce conditional image simulation.",
        normalized_claim="Conditional image simulation using patch quilting for geological structures",
        claim_type="method",
        explicit_or_implicit="explicit",
        components=ClaimComponents(
            object="image quilting",
            task="conditional simulation",
            data_source="training image",
            domain="geological structures",
            novelty_scope="method adaptation",
            keywords=["patch synthesis", "geostatistics"],
        ),
        location=Location(page=1, section="Abstract", paragraph_id="p001_b001", bbox=(1, 2, 30, 40)),
    )


@pytest.fixture
def candidate():
    return Candidate(
        candidate_id="P1",
        title="Conditional image simulation from training images",
        authors=["A. Author"],
        doi="10.1234/earlier",
        year=2015,
        publication_date=date_parts([2015, 5, 4], "fixture"),
        abstract="We introduce conditional image simulation using patch quilting for geological structures.",
        url="https://doi.org/10.1234/earlier",
        eligibility="prior",
    )
