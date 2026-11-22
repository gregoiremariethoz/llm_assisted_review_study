"""Check that quotations returned by the model appear verbatim in the supplied source passages.

Used by falsification.py, citation_support.py and methods.py before a model finding is
accepted; only typographic near-misses are corrected, never approximate semantic matches.
"""

from rapidfuzz import fuzz

from ..text import normalize

# A quotation scoring at least this against a window of its own source differs only by spacing,
# hyphenation or punctuation; it is replaced by that exact source text instead of costing a repair.
SNAP_SCORE = 97

# Curly quotes and Unicode hyphens are compared as their ASCII forms; each maps to a single character,
# so string lengths (and thus slice indices) are unchanged.
TYPOGRAPHY = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-", "\u2011": "-"}
)


def locate_quote(quote, text):
    """Return the source's own text for an exact (whitespace-, case- and typography-tolerant) quotation.

    Returns None when the quotation is not contained in the text or is shorter than 12 characters
    (too short to be meaningful evidence).
    """
    source = normalize(text)
    needle = normalize(quote)
    # Case-insensitive containment: a quote's evidentiary validity does not depend on matching
    # the source's original capitalization (e.g. a mid-sentence quote capitalized as a standalone
    # sentence). `.lower()` (not `.casefold()`) is used because it preserves string length for the
    # ASCII/Latin text this deals with, keeping the index valid for slicing the untranslated `source`.
    index = source.translate(TYPOGRAPHY).lower().find(needle.translate(TYPOGRAPHY).lower())
    if len(needle) < 12 or index < 0:
        return None
    return source[index : index + len(needle)]


def snap_quote(quote, text):
    """Return the exact source passage a near-identical quotation was meant to copy, or None.

    Models often reproduce a sentence with a different space, dash or quotation mark. About 60% of the
    quotations that triggered a repair call were such near-misses. Only long quotations (30+ characters),
    a very high similarity and an almost equal length are accepted, so a paraphrase is never "snapped".
    """
    source, needle = normalize(text), normalize(quote)
    if len(needle) < 30 or not source:
        return None
    if len(needle) >= len(source):
        # The quotation covers the whole passage (and may be a character longer): compare it whole.
        if fuzz.ratio(needle, source) < SNAP_SCORE:
            return None
        found = source
    else:
        alignment = fuzz.partial_ratio_alignment(needle, source)
        if alignment is None or alignment.score < SNAP_SCORE:
            return None
        found = source[alignment.dest_start : alignment.dest_end]
    # A length difference above 10% means words were added or dropped, so this is not a near-copy.
    if abs(len(found) - len(needle)) > 0.1 * len(needle):
        return None
    return found


def validate_quotes(quotes, allowed):
    """Check each quotation against `allowed` ({source_id: text}); return a list of problem messages.

    Modifies the quotations in place: a valid quotation's text is replaced by the exact source text,
    and a quotation attributed to the wrong source ID is reassigned when exactly one source contains it.
    """
    problems = []
    for q in quotes:
        located = locate_quote(q.source_text, allowed.get(q.source_id, ""))
        if located is None:
            # Wrong source ID: accept the quotation only if it occurs in exactly one supplied source.
            matches = [
                (sid, found)
                for sid, source in allowed.items()
                if (found := locate_quote(q.source_text, source))
            ]
            if len(matches) == 1:
                q.source_id, located = matches[0]
        if located is None and q.source_id in allowed:
            # Last resort: snap a typographic near-miss to its exact source text (no repair call needed).
            located = snap_quote(q.source_text, allowed[q.source_id])
        if located is None:
            problems.append(f"Invalid exact quotation or source: {q.source_id}.")
        else:
            q.source_text = located
    return problems
