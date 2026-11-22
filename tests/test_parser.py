"""PDF parsing: claim locations, dates, abstract and sections, DOI, columns, references, bad PDFs."""

from pathlib import Path

import pymupdf
import pytest

from papercheck.parser import ParseError, merge_paragraph_lines, parse_pdf, submission_line_numbers
from papercheck.providers.demo import DemoModel
from papercheck.services.claim_inventory import extract_inventory


async def selected_claims(paper, model, limit, demo=False):
    """The claims selected for assessment and the inventory warnings (as the pipeline uses them)."""
    inventory = await extract_inventory(paper, model, limit, demo=demo, debug=limit == 1)
    return [c for c in inventory.claims if c.claim_id in inventory.selected_ids], inventory.warnings



def test_pdf_preserves_claim_locations_and_dates(paper):
    assert paper.page_count == 1
    assert paper.title == "PaperCheck demonstration manuscript"
    assert str(paper.suggested_cutoff) == "2020-06-15"
    assert paper.references_complete
    assert len(paper.references) == 3
    assert paper.abstract
    assert all(chunk.raw_text and chunk.location.page == 1 for chunk in paper.chunks)


async def test_extracted_claims_are_real_spans(paper):
    claims, _ = await selected_claims(paper, DemoModel(), 10, demo=True)
    assert 3 <= len(claims) <= 10
    by_id = {c.chunk_id: c for c in paper.chunks}
    for claim in claims:
        assert by_id[claim.chunk_id].text[claim.location.start : claim.location.end] == claim.verbatim_text


@pytest.mark.parametrize("content", [b"not a pdf", b"%PDF-broken"])
def test_rejects_invalid_pdf(tmp_path, content):
    path = tmp_path / "bad.pdf"
    path.write_bytes(content)
    with pytest.raises(ParseError):
        parse_pdf(str(path))


def test_scanned_pdf_explains_ocr_requirement(tmp_path):
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(path)
    with pytest.raises(ParseError, match="OCR"):
        parse_pdf(str(path))


@pytest.mark.pilot
@pytest.mark.parametrize(
    "filename,pages",
    [
        ("mahmud2014.pdf", 20),
        ("mariethoz2010g.pdf", 14),
        ("straubhaar2011.pdf", 24),
        ("strebelle2002.pdf", 21),
    ],
)
def test_pilot_text_and_reference_mapping(filename, pages):
    path = Path(__file__).resolve().parents[1] / "Papers_pdf" / filename
    if not path.exists():
        pytest.skip("Local pilot PDF not present")
    paper = parse_pdf(str(path))
    assert paper.page_count == pages
    assert len(paper.title) > 30
    assert not paper.title.startswith("10.")
    assert "All Rights Reserved" not in paper.title
    if filename == "mahmud2014.pdf":
        assert paper.title == "Simulation of Earth textures by conditional image quilting"
    assert paper.abstract, "Abstract was not recognized"
    assert paper.references, "Reference section was not recognized"
    assert any("conclusion" in section.name.lower() for section in paper.sections)
    assert all(1 <= chunk.location.page <= pages for chunk in paper.chunks)


def test_submission_line_numbers_do_not_remove_measurements_or_equations():
    def line(text, x, y, size=5):
        box = (x, y, x + 8, y + size)
        return {"bbox": box, "spans": [{"text": text, "size": size, "bbox": box}]}

    lines = [line(str(i), 65, i * 12) for i in range(1, 12)]
    lines += [line("500", 300, 180), line("90", 300, 200), line("(1)", 480, 220)]
    assert submission_line_numbers([{"lines": lines}], 595) == {(0, i, 0) for i in range(11)}
    assert not submission_line_numbers([{"lines": [line(str(i * 10), 65, i * 12) for i in range(11)]}], 595)


def test_line_numbers_every_fifth_line_and_in_body_size_are_removed():
    # Copernicus discussion preprints number every fifth line, in a font close to the body size.
    def line(text, x, y, size=9.7):
        box = (x, y, x + 10, y + 10)
        return {"bbox": box, "spans": [{"text": text, "size": size, "bbox": box}]}

    lines = [line(str(80 + 5 * i), 100, i * 60) for i in range(6)]
    assert submission_line_numbers([{"lines": lines}], 595) == {(0, i, 0) for i in range(6)}
    # A number may also be a separate span at the start of a text line.
    text = {"text": "the catchment response", "size": 9.7, "bbox": (130, 0, 400, 10)}
    joined = [{"bbox": (100, 60 * i, 400, 60 * i + 10), "spans": [line(str(80 + 5 * i), 100, 60 * i)["spans"][0], text]}
              for i in range(6)]
    assert submission_line_numbers([{"lines": joined}], 595) == {(0, i, 0) for i in range(6)}


def test_double_spaced_lines_rejoin_into_paragraphs_but_not_across_indents_or_headings():
    def block(text, x, y, font=10.0, bold=False):
        return {
            "text": text, "raw": text, "bbox": (x, y, 500, y + 11), "font": font, "bold": bold,
            "main_font": font, "all_bold": bold, "index": y,
        }

    blocks = [
        block("2 Methods", 97, 0, bold=True),
        block("The paired-catchment method is based on pair-", 110, 24),
        block("ing a control with a treated catchment.", 97, 48),
        block("A new paragraph starts indented here.", 110, 72),
    ]
    merged = merge_paragraph_lines(blocks)
    assert [b["text"] for b in merged] == [
        "2 Methods",
        "The paired-catchment method is based on pairing a control with a treated catchment.",
        "A new paragraph starts indented here.",
    ]


@pytest.mark.pilot
def test_submission_title_extreme_definition_and_split_survive_extraction():
    path = Path(__file__).resolve().parents[1] / "Papers_pdf" / "1064721_0_merged_1770743587.pdf"
    if not path.exists():
        pytest.skip("Local review baseline not present")
    paper = parse_pdf(str(path))
    assert (
        paper.title
        == "Non-linear influence of urban areas on European precipitation extremes identified through interpretable machine learning"
    )
    text = " ".join(c.text for c in paper.chunks if c.role == "body")
    assert "90th percentile" in text and "500 mm" in text
    assert "80/20 train-test split" in text
    assert any("2.3 Definition of Extreme Events" == c.text for c in paper.chunks)


def test_heading_roman_and_word_not_prefix():
    from papercheck.parser import heading

    assert heading("I. INTRODUCTION") == "Introduction"
    assert heading("Introduction") == "Introduction"
    assert heading("IV. RESULTS") == "Results"


def test_legacy_unbounded_abstract_is_not_body_text(paper):
    from papercheck.parser import abstract_text

    body = next(
        c for c in paper.chunks if c.location.section != "Abstract" and c.role == "body" and len(c.text) > 30
    )
    paper.abstract.append(body.chunk_id)
    # A known body section terminates the abstract even in old saved records.
    assert body.text not in (abstract_text(paper) or "")


@pytest.mark.pilot
@pytest.mark.parametrize("filename", ["kirchner2006.pdf", "wilson2003.pdf", "mariethoz2010g.pdf"])
def test_actual_abstract_boundaries(filename):
    from papercheck.parser import abstract_text

    path = Path(__file__).resolve().parents[1] / "Papers_pdf" / filename
    if not path.exists():
        pytest.skip("Local paper unavailable")
    paper = parse_pdf(str(path))
    text = abstract_text(paper)
    assert text and 300 < len(text) < 3000
    assert "I. INTRODUCTION" not in text
    assert "[2]" not in text
    assert "Citation:" not in text
    assert max(c.location.page for c in paper.chunks if c.chunk_id in paper.abstract) == 1


def test_publisher_cover_uses_article_header_doi(tmp_path):
    path = tmp_path / "cover.pdf"
    with pymupdf.open() as doc:
        cover = doc.new_page()
        cover.insert_text((50, 60), "The future is in the past? A flexible resampling approach", fontsize=16)
        cover.insert_text((50, 100), "View the article online for updates and enhancements.")
        cover.insert_text((50, 140), "Publisher cover sheet. This is an open access scientific article.")
        article = doc.new_page()
        article.insert_text((50, 50), "https://doi.org/10.1088/1748-9326/ae51af")
        article.insert_text((50, 260), "Earlier work: https://doi.org/10.1234/unrelated")
        doc.save(path)
    assert parse_pdf(str(path)).doi == "10.1088/1748-9326/ae51af"


def test_no_cover_does_not_take_second_page_reference_doi(tmp_path):
    path = tmp_path / "manuscript.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 60), "A manuscript without a registered publication identifier", fontsize=16)
        page.insert_text((50, 100), "This study describes observations and methods for a scientific investigation.")
        page = doc.new_page()
        page.insert_text((50, 50), "Previous research https://doi.org/10.1234/unrelated")
        page.insert_text((50, 100), "Further discussion of the earlier findings and their implications.")
        doc.save(path)
    assert parse_pdf(str(path)).doi is None


def test_column_order_ignores_centered_footer():
    from papercheck.parser import ordered_blocks

    left = {"bbox": (119, 61, 330, 159), "text": "conclusion"}
    acknowledgement = {"bbox": (119, 201, 330, 312), "text": "acknowledgement"}
    heading = {"bbox": (342, 60, 395, 72), "text": "References"}
    reference = {"bbox": (342, 85, 552, 124), "text": "reference"}
    footer = {"bbox": (293, 808, 302, 818), "text": "11"}
    result = ordered_blocks([heading, reference, left, acknowledgement, footer], 595)
    assert result.index(left) < result.index(acknowledgement) < result.index(heading) < result.index(reference)


@pytest.mark.pilot
def test_rivoire_journal_doi_and_reference_section():
    path = Path(__file__).resolve().parents[1] / "Papers_pdf" / "Rivoire2026.pdf"
    if not path.exists():
        pytest.skip("Local paper unavailable")
    paper = parse_pdf(str(path))
    assert paper.doi == "10.1088/1748-9326/ae51af"
    # Crossref lists 26 bibliography entries for this article.
    assert len(paper.references) == 26
    authors = {r.author for r in paper.references}
    assert {"Abe", "Vogel", "Najibi", "Pfleiderer", "CH2018", "MeteoSwiss"} <= authors
    assert not {"Steinschneider", "Vignotto"} & authors  # wrapped co-authors, not first authors
    assert not any("approach preserves spatial dependence" in r.raw_text for r in paper.references)
