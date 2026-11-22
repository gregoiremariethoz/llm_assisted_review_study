"""Reconstruct bibliography entries and locate their uses in the manuscript (no network or model calls).

extract_references is called by parser.py, pipeline.py and review.py; locate_citations by review.py
(reference relevance) and citation_support.py (a claim's own cited references).
"""

import re

from ..models import CitationContext, Reference
from ..text import normalize, normalize_doi

# Publication year with an optional disambiguation letter ('2019b').
YEAR = re.compile(r"\b((?:18|19|20)\d{2})([a-z]?)\b")
# Numbered entry prefix: '[12] ' or '12. ' or '12) '.
NUMBER = re.compile(r"^\s*(?:\[(\d{1,4})\]|(\d{1,4})[.)])\s+")
# Line patterns that open a new author-year entry: 'Surname, A.', 'Surname AB' (no punctuation),
# or an upper-case corporate author followed by '(year'.
AUTHOR_START = re.compile(
    # PDF accent marks may be separate control/encoding glyphs; preserve them in the surname.
    r"^(?P<surname>[^\W\d_][^,;\d()\[\]]{0,60}?),\s*[A-Z](?:\.|[A-Z]?(?=\s|,))"
)
UNPUNCTUATED_AUTHOR = re.compile(r"^(?P<surname>[^\W\d_][\w’'\- ]{1,45}?)\s+[A-Z]{1,3}[,\s(]")
CORPORATE_AUTHOR = re.compile(r"^(?P<surname>[A-Z][A-Z\d-]{2,})\s*\((?:18|19|20)\d{2}")
# Unparenthesized organisational author ending in its short name, e.g.
# 'Federal Office of Meteorology and Climatology MeteoSwiss 2025 Open data documentation'.
ORGANIZATION = re.compile(
    r"^(?:(?:[A-Z\d][\w&’'-]*|of|and|for|the|on|&)\s+){0,10}"
    r"(?P<surname>[A-Z][\w-]*)\s+(?:18|19|20)\d{2}[a-z]?(?=\s+[A-Z]|\s*$)"
)
# A line ending in a comma or 'and' wraps an author list onto the next line.
CONTINUES = re.compile(r"(?:,|\band|&)\s*$")


def author_start(text):
    """Match an author-year entry opening at the start of text; the match exposes group 'surname'."""
    return AUTHOR_START.match(text) or CORPORATE_AUTHOR.match(text) or UNPUNCTUATED_AUTHOR.match(text)


def finished(entry):
    """An entry with its year and a title-length tail is complete: what follows starts anew."""
    text = " ".join(entry)
    year = YEAR.search(text)
    return bool(year and len(text) - year.end() >= 40)


def extract_references(chunks):
    """Split the reference-role chunks into bibliography entries and parse each into a Reference.

    Entries are delimited line by line (numbered prefix, author-year opening or organisational author);
    each Reference gets an ID (R1, R2, ...), DOI, year, first author, title and the chunk IDs it spans.
    If no entry boundary is found, each reference chunk becomes one entry.
    """
    lines = [
        (line.strip(), c.chunk_id)
        for c in chunks
        if c.role == "reference"
        for line in c.raw_text.splitlines()
        if line.strip()
    ]
    entries, current, ids = [], [], []

    def finish():
        if current:
            entries.append((normalize("\n".join(current)), list(dict.fromkeys(ids))))

    for index, (line, chunk_id) in enumerate(lines):
        previous = lines[index - 1][0] if index else ""
        numbered = NUMBER.match(line)
        author = author_start(line) and not CONTINUES.search(previous)
        # An author list can wrap over multiple lines before its publication year, which some
        # styles (e.g. Copernicus) place at the end of the entry.
        following, last = [], line
        for value, _ in lines[index + 1 : index + 5]:
            if NUMBER.match(value) or (author_start(value) and not CONTINUES.search(last)):
                break
            following.append(value)
            last = value
        nearby = " ".join([line, *following])[:350]
        # An organisational author can only start an entry once the previous entry looks complete.
        organization = (
            not author
            and re.search(r"[\d)]$", previous)
            and finished(current)
            and ORGANIZATION.match(line)
        )
        start = bool(numbered or (author and YEAR.search(nearby)) or organization)
        if start:
            finish()
            current, ids = [], []
        # Lines before the first recognised entry (e.g. a 'References' heading) are dropped.
        if current or start:
            current.append(line)
            ids.append(chunk_id)
    finish()
    if not entries:
        entries = [(c.text, [c.chunk_id]) for c in chunks if c.role == "reference"]
    references = []
    for raw, ids in entries:
        number = NUMBER.match(raw)
        # Ignore 'accessed <date>' notes so an access year is not read as the publication year.
        bibliographic = re.split(r"\b(?:accessed|retrieved|last visited)\b", raw, maxsplit=1, flags=re.I)[0]
        undated = re.search(r"\(n\.\s*d\.\)", bibliographic, re.I)
        # Year-like digits inside DOIs/URLs (e.g. 'S0168-1923(01)') are not publication years;
        # blank them at equal length so match offsets still index the original text.
        dated = re.sub(r"https?://\S+|\b10\.\d{4,9}/\S+", lambda m: " " * len(m[0]), bibliographic)
        year = None if undated else YEAR.search(dated)
        content = raw[number.end() :] if number else raw
        surname = author_start(content) or ORGANIZATION.match(content)
        title = None
        # Title heuristic: the first sentence after the year, if long enough and not a URL.
        if year or undated:
            tail = bibliographic[(year or undated).end() :].lstrip(" ).,:;")
            first_sentence = re.split(r"\.\s+(?=[A-Z])", tail, maxsplit=1)[0]
            if len(first_sentence) >= 15 and not first_sentence.startswith(("http://", "https://")):
                title = first_sentence.strip().rstrip(".")
        references.append(
            Reference(
                reference_id=f"R{len(references) + 1}",
                raw_text=raw,
                doi=normalize_doi(raw),
                year=int(year[1]) if year else None,
                year_suffix=year[2] if year else "",
                author=surname["surname"].strip() if surname else None,
                title=title,
                label=(number[1] or number[2]) if number else None,
                chunk_ids=ids,
            )
        )
    return references


def _numeric_members(marker):
    """Expand a numbered citation marker such as '[3, 5-7]' into the labels {'3', '5', '6', '7'}."""
    values = set()
    for item in marker.strip("[]()").split(","):
        bounds = re.fullmatch(r"\s*(\d+)\s*[-–]\s*(\d+)\s*", item)
        # Reversed ranges or ranges wider than 100 are not expanded (implausible as citation ranges).
        if bounds and 0 <= int(bounds[2]) - int(bounds[1]) <= 100:
            values.update(str(n) for n in range(int(bounds[1]), int(bounds[2]) + 1))
        elif item.strip().isdigit():
            values.add(str(int(item)))
    return values


def citing_sentence(text, start, end):
    """Return the exact sentence containing the marker, without adjacent citation purposes."""
    boundaries = [0]
    for boundary in re.finditer(r"(?<=[.!?])\s+(?=[A-Z\[])", text):
        prefix = text[: boundary.start()]
        # Not a sentence end after an initial, 'et al.', 'Fig.', 'Eq.', 'e.g.' or 'i.e.'.
        if re.search(r"(?:\b[A-Z]|\bet al|\bFig|\bFigs|\bEq|\be\.g|\bi\.e)\.$", prefix):
            continue
        boundaries.append(boundary.end())
    boundaries.append(len(text))
    left = max(b for b in boundaries if b <= start)
    right = next((b for b in boundaries if b >= end), len(text))
    return text[left:right].strip()


def locate_citations(reference, chunks):
    """Find every in-text citation of a reference in the body text; return CitationContexts.

    Matches numbered markers via the reference label and author-year citations via surname and year.
    Each context keeps a window of about 450 characters before and 650 after the marker, its exact
    offsets, and the citing sentence.
    """
    contexts = []
    for chunk in chunks:
        if chunk.role != "body" or chunk.location.section in {"References", "Front matter"}:
            continue
        matches = []
        if reference.label:
            for match in re.finditer(r"[\[(]\d[\d,\s–-]*[\])]", chunk.text):
                if reference.label in _numeric_members(match[0]):
                    matches.append((match, "numbered citation"))
        if reference.author and reference.year:
            suffix = re.escape(reference.year_suffix)
            pattern = rf"\b{re.escape(reference.author)}\b.{{0,100}}?\b{reference.year}{suffix}\b"
            for match in re.finditer(pattern, chunk.text, re.I):
                between = match[0][len(reference.author) :]
                # Do not associate a surname with another author's later citation.
                if ";" in between or len(YEAR.findall(between)) > 1:
                    continue
                if re.search(r"\b(?:and|&)\s*$", chunk.text[max(0, match.start() - 15) : match.start()]):
                    # 'Journel and Zhang (2006)' is a Journel reference, not Zhang et al. (2006).
                    continue
                matches.append((match, "author and year"))
        for match, method in sorted(matches, key=lambda item: item[0].start()):
            start = max(0, match.start() - 450)
            end = min(len(chunk.text), match.end() + 650)
            # Keep the exact source substring and its offset, including complete short paragraphs.
            quote = chunk.text[start:end]
            contexts.append(
                CitationContext(
                    context_id=f"{reference.reference_id}_use{len(contexts) + 1}",
                    chunk_id=chunk.chunk_id,
                    location=chunk.location.model_copy(update={"start": start, "end": end}),
                    marker=match[0],
                    text=quote,
                    match_method=method,
                    citing_sentence=citing_sentence(chunk.text, match.start(), match.end()),
                )
            )
    return contexts
