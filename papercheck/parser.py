"""PDF extraction that keeps positions: located text blocks, sections, abstract, DOI, dates, bibliography.

First step of every analysis (report section 0) and also used for full-text evidence PDFs. Callers run
parse_pdf and render_page in a separate worker process, so MuPDF never blocks the server's event loop.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pymupdf

from .models import Location, ParsedPaper, Section, TextChunk
from .text import date_parts, normalize, normalize_doi


class ParseError(ValueError):
    """Why a PDF cannot be analysed, worded for the user (the API returns it as HTTP 422)."""

    pass


# Recognized section headings (lower case, numbering removed) -> canonical section name.
HEADINGS = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "background": "Introduction",
    "methods": "Methods",
    "materials and methods": "Methods",
    "methodology": "Methods",
    "results": "Results",
    "discussion": "Discussion",
    "results and discussion": "Results and discussion",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "summary": "Conclusion",
    "summary and conclusions": "Conclusion",
    "preliminary conclusions": "Conclusion",
    "discussion and conclusion": "Conclusion",
    "discussion and conclusions": "Conclusion",
    "references": "References",
    "bibliography": "References",
    "acknowledgments": "Acknowledgments",
    "acknowledgements": "Acknowledgments",
    "key points": "Key points",
}


def heading(text: str) -> str | None:
    """Canonical section name when `text` is a known heading (numbering ignored), else None."""
    clean = re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s*|[IVX]+[.)]?\s+)", "", text).strip().rstrip(":").lower()
    return HEADINGS.get(clean)


def abstract_text(paper: ParsedPaper) -> str | None:
    """Read only bounded abstract blocks, including safely handling old parsed records.

    Returns the abstract text, or None when its boundary is uncertain.
    """
    chunks = [c for c in paper.chunks if c.chunk_id in paper.abstract and c.role == "body"]
    if not chunks:
        return None
    # Old parser versions let an unlabelled opening paragraph consume the whole paper.
    # Only recover it when the following block explicitly marks its end.
    first = chunks[0]
    index = paper.chunks.index(first)
    explicit = bool(re.match(r"^Abstract\b", first.text, re.I)) or any(
        c.role == "heading" and c.location.section == "Abstract"
        for c in paper.chunks[max(0, index - 2) : index]
    )
    if not explicit:
        following = [c for c in paper.chunks[index + 1 :] if c.role != "margin"]
        if not following or not abstract_boundary(following[0].text):
            return None
        chunks = [first]
    else:
        selected = []
        for chunk in chunks:
            if chunk is not first and (abstract_boundary(chunk.text) or chunk.location.section != "Abstract"):
                break
            if chunk.location.page > first.location.page + 1:
                return None
            selected.append(chunk)
        chunks = selected
    text = " ".join(c.text for c in chunks)
    # Reject an uncertain boundary instead of silently relabeling body text an abstract.
    return text if len(text) <= 8000 and len(text.split()) <= 1200 else None


def abstract_boundary(text: str) -> bool:
    """True when a block marks the end of the abstract: another heading or a front-matter line."""
    return bool(
        (heading(text) and heading(text) != "Abstract")
        or re.match(r"^(?:Citation:|DOI:|PACS\b|Key\s*words\b|Index terms\b|Copyright\b|\[2\])", text, re.I)
    )


def ordered_blocks(blocks: list[dict], width: float) -> list[dict]:
    """Split column bands around full-width text, preserving top-to-bottom order in each column."""
    # Estimate column edges from substantial text blocks: a centered page
    # number or a short heading must not move the gutter into the left column.
    substantial = [b for b in blocks if b["bbox"][2] - b["bbox"][0] >= width * 0.20]
    left = [b for b in substantial if b["bbox"][2] < width * 0.59]
    right = [b for b in substantial if b["bbox"][0] > width * 0.43]
    if not left or not right:
        return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    split = (max(b["bbox"][2] for b in left) + min(b["bbox"][0] for b in right)) / 2
    spanning = sorted(
        [b for b in blocks if b["bbox"][0] < split - 12 and b["bbox"][2] > split + 12],
        key=lambda b: b["bbox"][1],
    )
    remaining = [b for b in blocks if b not in spanning]
    output = []
    for band_end in [*spanning, None]:
        y = band_end["bbox"][1] if band_end else float("inf")
        band = [b for b in remaining if b["bbox"][1] < y]
        output.extend(sorted(band, key=lambda b: (b["bbox"][0] >= split, b["bbox"][1])))
        remaining = [b for b in remaining if b not in band]
        if band_end:
            output.append(band_end)
    return output


def submission_line_numbers(
    blocks: list[dict], width: float, columns: set | None = None
) -> set[tuple[int, int, int]]:
    """Identify small, sequential line numbers in a margin, preserving scientific numbers.

    Returns (block, line, span) indices: a number may be a line of its own or a separate span at the
    start or end of a text line (as in Copernicus discussion preprints). `columns`, shared across a
    document's pages, collects the margin columns that qualify on a full page; numbers increasing down
    such a column are then removed even on pages with only a few numbered lines (equations, figures).
    """
    groups = defaultdict(list)
    for block_index, block in enumerate(blocks):
        for line_index, line in enumerate(block.get("lines", [])):
            for span_index, span in enumerate(line["spans"]):
                text = span["text"].strip()
                # Any font size: the sequential, fixed-column test below protects scientific numbers.
                if not re.fullmatch(r"\d{1,4}", text) or span["size"] > 12:
                    continue
                x0, y0, x1, _ = span["bbox"]
                side = "left" if x1 < width * 0.22 else "right" if x0 > width * 0.78 else None
                if side:
                    groups[(side, round((x1 if side == "left" else x0) / 3))].append(
                        (y0, int(text), block_index, line_index, span_index)
                    )
    removed = set()
    for key, group in groups.items():
        group.sort()
        # Every line numbered (step 1, at least 8 per page) or every fifth line (step 5, at least 5),
        # read top to bottom in one column; other columns of numbers (measurements) are kept.
        qualifies = False
        for step, minimum in ((1, 8), (5, 5)):
            sequential = sum(b[1] == a[1] + step for a, b in zip(group, group[1:], strict=False))
            qualifies |= len(group) >= minimum and sequential >= max(minimum - 1, 0.75 * (len(group) - 1))
        if qualifies and columns is not None:
            columns.add(key)
        increasing = all(b[1] > a[1] for a, b in zip(group, group[1:], strict=False))
        if qualifies or (columns is not None and key in columns and increasing):
            removed.update((item[2], item[3], item[4]) for item in group)
    return removed


def main_font(lines) -> float:
    """The font size that most of the text's characters use."""
    sizes = Counter()
    for line in lines:
        for span in line["spans"]:
            sizes[round(span["size"], 1)] += len(span["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 0.0


def continues(above: dict, below: dict) -> bool:
    """Whether `below` is the next line of the paragraph in `above`: same font, not indented, not a
    heading and separated by at most double line spacing (up to 2.2 line heights for small fonts)."""
    line_height = below["bbox"][3] - below["bbox"][1]
    gap = below["bbox"][1] - above["bbox"][3]
    # The font most of each line is set in, and whole-line bold: one bold word or a larger math
    # symbol does not make a line a heading.
    return (
        abs(above["main_font"] - below["main_font"]) < 0.5
        and not above["all_bold"]
        and not below["all_bold"]
        and below["bbox"][0] <= above["bbox"][0] + 4
        and -4 <= gap <= 2.2 * line_height
        and not heading(above["text"])
        and not heading(below["text"])
        and not re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z]", below["text"])
    )


def merge_paragraph_lines(blocks: list[dict], height: float | None = None) -> list[dict]:
    """Rejoin paragraphs that a double-spaced, line-numbered submission splits into one block per line,
    so a quotation spanning two lines can still be located. Used only on pages with line numbers.
    Blocks in the top or bottom page margin (running headers, footers) are never joined."""

    def in_margin(block):
        return bool(height) and (block["bbox"][1] < height * 0.10 or block["bbox"][3] > height * 0.92)

    merged = []
    for block in blocks:
        if merged and not in_margin(merged[-1]) and not in_margin(block) and continues(merged[-1], block):
            above = merged[-1]
            raw = above["raw"] + "\n" + block["raw"]
            box = (
                min(above["bbox"][0], block["bbox"][0]),
                above["bbox"][1],
                max(above["bbox"][2], block["bbox"][2]),
                block["bbox"][3],
            )
            merged[-1] = {**above, "raw": raw, "text": normalize(raw), "bbox": box}
        else:
            merged.append(block)
    return merged


def parse_pdf(path: str, filename: str | None = None, max_pages: int = 150) -> ParsedPaper:
    """Parse a PDF file into a ParsedPaper (no network). Raises ParseError for non-PDFs, encrypted or
    over-long files and PDFs without a text layer (no OCR)."""
    content = Path(path).read_bytes()
    if not content.startswith(b"%PDF-"):
        raise ParseError("This file is not a PDF.")
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise ParseError("The PDF could not be opened. It may be corrupt.") from exc
    with doc:
        if doc.needs_pass:
            raise ParseError("Password-protected PDFs are not supported. Upload an unlocked copy.")
        if not 1 <= len(doc) <= max_pages:
            raise ParseError(f"Upload a PDF with between 1 and {max_pages} pages.")
        page_blocks = []
        margin_counts = Counter()
        page_sizes = []
        removed_line_numbers = 0
        # Line-number columns are found on full pages first, then also cleaned on sparse pages.
        extracted_pages = [page.get_text("dict")["blocks"] for page in doc]
        columns = set()
        for page, extracted in zip(doc, extracted_pages, strict=True):
            submission_line_numbers(extracted, page.rect.width, columns)
        for page, extracted in zip(doc, extracted_pages, strict=True):
            blocks = []
            page_sizes.append((page.rect.width, page.rect.height))
            line_numbers = submission_line_numbers(extracted, page.rect.width, columns)
            removed_line_numbers += len(line_numbers)
            for index, block in enumerate(extracted):
                if block["type"] != 0:
                    continue
                # Drop line-number spans, then lines left without text.
                lines, trimmed = [], False
                for line_index, line in enumerate(block["lines"]):
                    spans = [
                        span
                        for span_index, span in enumerate(line["spans"])
                        if (index, line_index, span_index) not in line_numbers
                    ]
                    if len(spans) < len(line["spans"]):
                        trimmed = True
                        if not "".join(s["text"] for s in spans).strip():
                            continue
                        line = {**line, "spans": spans, "bbox": tuple(
                            f(s["bbox"][i] for s in spans) for i, f in enumerate((min, min, max, max))
                        )}
                    lines.append(line)
                raw = "\n".join("".join(span["text"] for span in line["spans"]) for line in lines)
                if not raw.strip():
                    continue
                fonts = [span["size"] for line in lines for span in line["spans"]]
                # The box of the kept lines, so a removed line number does not widen it.
                boxes = [line["bbox"] for line in lines]
                item = {
                    "text": normalize(raw),
                    "raw": raw,
                    "bbox": (
                        min(b[0] for b in boxes),
                        min(b[1] for b in boxes),
                        max(b[2] for b in boxes),
                        max(b[3] for b in boxes),
                    )
                    if trimmed
                    else tuple(block["bbox"]),
                    "font": max(fonts),
                    "index": index,
                    "bold": any(span.get("flags", 0) & 16 for line in lines for span in line["spans"]),
                    # Used only to rejoin the lines of line-numbered manuscripts (merge_paragraph_lines).
                    "all_bold": all(
                        span.get("flags", 0) & 16
                        for line in lines
                        for span in line["spans"]
                        if span["text"].strip()
                    ),
                    "main_font": main_font(lines),
                }
                blocks.append(item)
                # Count text near the page top or bottom (digits masked) to detect running headers
                # and footers, which become margin blocks below.
                if block["bbox"][1] < page.rect.height * 0.10 or block["bbox"][3] > page.rect.height * 0.92:
                    margin_counts[re.sub(r"\d+", "#", item["text"])] += 1
            ordered = ordered_blocks(blocks, page.rect.width)
            page_blocks.append(merge_paragraph_lines(ordered, page.rect.height) if line_numbers else ordered)
        page_characters = [sum(len(b["text"]) for b in blocks) for blocks in page_blocks]
        if sum(page_characters) < 200:
            raise ParseError(
                "No usable text layer was found. OCR is not included in v1; upload a searchable PDF."
            )
        warnings = []
        if removed_line_numbers:
            warnings.append(
                f"Removed {removed_line_numbers} sequential submission line numbers from the text; source page coordinates are retained."
            )
        sparse = [i + 1 for i, count in enumerate(page_characters) if count < 100]
        if sparse:
            warnings.append(
                f"Very little text on pages {sparse}; figures or scans may need human inspection."
            )
        first = page_blocks[0]
        # Title: the largest-font blocks on page 1 (DOIs removed, journal banners skipped).
        title_candidates = [
            {**b, "text": normalize(re.sub(r"\b10\.\d{4,9}/[^\s]+", "", b["text"]))} for b in first
        ]
        title_blocks = [
            b
            for b in title_candidates
            if 20 < len(b["text"]) < 350
            and not re.match(
                r"^(abstract|received|water resources research|mathematical geology)",
                b["text"],
                re.I,
            )
        ]
        biggest = max((b["font"] for b in title_blocks), default=0)
        titles = [b for b in title_blocks if b["font"] >= biggest - 0.25]
        title = (
            " ".join(b["text"] for b in titles[:2])
            or doc.metadata.get("title")
            or filename
            or "Untitled paper"
        )
        # Drop a trailing footnote marker, e.g. "Title1".
        title = re.sub(r"(?<=[A-Za-z])[12]$", "", title)
        title_bottom = max((b["bbox"][3] for b in titles[:2]), default=0)
        # Authors: the byline just below the title; affiliation numbers are removed before splitting.
        author_blocks = [
            b
            for b in first
            if title_bottom - 2 <= b["bbox"][1] <= title_bottom + 65
            and 8 < len(b["text"]) < 300
            and not re.match(r"^(received|abstract|published|accepted|doi|key points)", b["text"], re.I)
        ]
        authors = []
        if author_blocks:
            byline = re.sub(r"\d+(?:,\d+)*", "", author_blocks[0]["text"])
            authors = [
                name.strip(" ,.")
                for name in re.split(r"\s*[·;]\s*|\s*,\s*(?:and\s+)?|\s+and\s+", byline)
                if len(name.strip(" ,.")) >= 3
            ]
        first_text = "\n".join(b["raw"] for b in first)
        doi = normalize_doi(first_text)
        # Publisher cover sheets precede the actual article front page. Only
        # inspect the next page's header, never arbitrary body/reference DOIs.
        publisher_cover = "view the article online for updates" in first_text.lower()
        if not doi and publisher_cover and len(page_blocks) > 1:
            header = "\n".join(
                b["raw"] for b in page_blocks[1]
                if b["bbox"][1] < page_sizes[1][1] * 0.25
            )
            doi = normalize_doi(header)
        # Exact dates printed on page 1, e.g. "Published online: 15 June 2020".
        dates = []
        for match in re.finditer(
            r"(published(?:\s+online)?|accepted\s+article\s+online)[\s:]+(\d{1,2}\s+[A-Za-z]+\s+\d{4})",
            first_text,
            re.I,
        ):
            for fmt in ("%d %B %Y", "%d %b %Y"):
                try:
                    value = datetime.strptime(match[2], fmt).date()
                    dates.append(
                        date_parts([value.year, value.month, value.day], f"PDF page 1: {match[0]}", match[1])
                    )
                    break
                except ValueError:
                    continue
        current = "Front matter"
        chunks = []
        abstract_ids = []
        references_found = False
        inferred_abstract = False
        # Walk the blocks in reading order, tracking the current section; each becomes one TextChunk.
        for page_index, blocks in enumerate(page_blocks):
            for b in blocks:
                text = b["text"]
                chunk_id = f"p{page_index + 1:03d}_b{b['index']:03d}"
                role = "body"
                known_heading = heading(text)
                _, height = page_sizes[page_index]
                repeated = margin_counts[re.sub(r"\d+", "#", text)] >= max(2, len(doc) // 3)
                is_margin = repeated and (b["bbox"][1] < height * 0.10 or b["bbox"][3] > height * 0.92)
                if current == "Abstract" and (
                    abstract_boundary(text) or (inferred_abstract and abstract_ids)
                ):
                    current = "Body"
                if is_margin:
                    role = "margin"
                elif known_heading:
                    current = known_heading
                    role = "heading"
                    references_found |= current == "References"
                elif re.match(r"^Abstract\b", text, re.I):
                    current = "Abstract"
                    inferred_abstract = False
                # An unlabelled long paragraph on page 1 is taken as the abstract; it ends at the next block.
                elif current == "Front matter" and page_index == 0 and len(text) > 400:
                    current = "Abstract"
                    inferred_abstract = True
                # Short numbered lines such as "2.1 Study area" start a new section; years do not.
                elif (
                    current != "References"
                    and len(text) < 120
                    and (b["bold"] or not text.endswith((".", ":", ";")))
                    and re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z]", text)
                    and not re.match(r"^\d{4}\b", text)
                ):
                    current = text
                    role = "heading"
                if current == "References" and role == "body":
                    role = "reference"
                chunk = TextChunk(
                    chunk_id=chunk_id,
                    text=text,
                    raw_text=b["raw"],
                    location=Location(
                        page=page_index + 1,
                        section=current,
                        paragraph_id=chunk_id,
                        bbox=b["bbox"],
                        end=len(text),
                    ),
                    role=role,
                )
                chunks.append(chunk)
                if current == "Abstract" and role == "body":
                    abstract_ids.append(chunk_id)
        from .services.references import extract_references

        references = extract_references(chunks)
        if not references:
            warnings.append(
                "Reference section could not be identified reliably; uncited-work status will be unknown."
            )
        groups = defaultdict(list)
        for chunk in chunks:
            groups[chunk.location.section].append(chunk.chunk_id)
        digest = hashlib.sha256(content).hexdigest()
        # Provisional values; reconcile_dates below recomputes the publication date and cutoff.
        earliest = min((d for d in dates if d), key=lambda d: d.earliest, default=None)
        from .dates import reconcile_dates

        paper = reconcile_dates(
            ParsedPaper(
                paper_id=digest[:20],
                sha256=digest,
                filename=filename or Path(path).name,
                title=title,
                authors=authors,
                doi=doi,
                page_count=len(doc),
                chunks=chunks,
                abstract=abstract_ids,
                sections=[Section(name=k, paragraph_ids=v) for k, v in groups.items()],
                references=references,
                dates=[d for d in dates if d],
                suggested_cutoff=earliest.earliest if earliest else None,
                cutoff_basis=earliest.source if earliest else None,
                warnings=warnings,
                references_complete=references_found and len(references) >= 3,
            )
        )
        if not abstract_text(paper):
            paper.abstract = []
            paper.warnings.append("A bounded abstract could not be identified reliably in this PDF.")
        return paper


def render_page(path: str, page: int, bbox: tuple | None = None) -> bytes:
    """Render one PDF page as PNG at 1.4x zoom, optionally highlighting a block rectangle.
    Used for page previews in the UI and page images in the falsification review."""
    with pymupdf.open(path) as doc:
        if not 1 <= page <= len(doc):
            raise ValueError("Page outside document")
        source = doc[page - 1]
        if bbox:
            annotation = source.add_rect_annot(pymupdf.Rect(bbox))
            annotation.set_colors(stroke=(0.08, 0.5, 0.7), fill=(0.7, 0.9, 1))
            annotation.set_opacity(0.25)
            annotation.update()
        return source.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4)).tobytes("png")


# Part of the cache key of parsed evidence PDFs. Bump whenever extraction or location semantics change.
PARSER_VERSION = "2026-10-08.3"
