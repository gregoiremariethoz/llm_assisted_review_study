"""Detect numerical criteria in a falsification plan that the manuscript's quoted text does not contain.

Used by claim_inventory.py to reject falsifiers that invent thresholds; numbers are compared after
conservative normalisation (number words, scientific notation, simple unit conversion), never by guessing.
"""

import re
from decimal import Decimal

# Number words up to ninety-nine are converted to digits so 'five' matches '5'.
WORDS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
        range(20),
        strict=True,
    )
)
WORDS.update(
    dict(
        zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10), strict=True)
    )
)
# Unit -> (dimension, factor to a base unit), so '500 ms' equals '0.5 s' and '5%' equals '0.05'.
UNITS = {
    "%": ("ratio", ".01"),
    "percent": ("ratio", ".01"),
    "percentage": ("ratio", ".01"),
    "ms": ("time", ".001"),
    "millisecond": ("time", ".001"),
    "milliseconds": ("time", ".001"),
    "s": ("time", "1"),
    "second": ("time", "1"),
    "seconds": ("time", "1"),
    "min": ("time", "60"),
    "minute": ("time", "60"),
    "minutes": ("time", "60"),
    "h": ("time", "3600"),
    "hour": ("time", "3600"),
    "hours": ("time", "3600"),
    "mm": ("length", ".001"),
    "cm": ("length", ".01"),
    "m": ("length", "1"),
    "km": ("length", "1000"),
}
for spelling, symbol in (
    ("metre", "m"),
    ("meter", "m"),
    ("millimetre", "mm"),
    ("millimeter", "mm"),
    ("centimetre", "cm"),
    ("centimeter", "cm"),
    ("kilometre", "km"),
    ("kilometer", "km"),
):
    UNITS[spelling] = UNITS[spelling + "s"] = UNITS[symbol]

# Ordinary cardinal counting ("two variables", "three examples") names how many objects a
# falsifier discusses; it is not an invented statistical threshold and must not require a
# literal matching digit in the manuscript's own quoted text. Restricted to nouns that
# describe logical/conceptual counting rather than a measured sample size (which can still
# be a genuine, checkable methodological criterion).
CARDINAL_NOUNS = (
    "variable",
    "variables",
    "quantity",
    "quantities",
    "claim",
    "claims",
    "assertion",
    "assertions",
    "statement",
    "statements",
    "example",
    "examples",
    "instance",
    "instances",
    "witness",
    "witnesses",
    "category",
    "categories",
    "class",
    "classes",
    "scenario",
    "scenarios",
    "counterexample",
    "counterexamples",
)
# A number preceded by one of these is describing a genuine bound, not merely counting; keep
# it eligible for the unsupported-criteria check even when a cardinal noun follows.
COMPARATOR_PHRASES = (
    "at least",
    "at most",
    "no fewer than",
    "no less than",
    "no more than",
    "more than",
    "fewer than",
    "less than",
    "greater than",
    "over",
    "under",
    "exceeding",
    "exceeds",
    "above",
    "below",
    "up to",
)
EXAMPLE_MARKERS = ("e.g.", "eg.", "for example", "for instance", "such as")


def _drop_illustrative_numbers(text):
    """Exempt worked-example assignments (`x = 2`) and short example clauses from the check."""
    text = re.sub(r"\b[a-z]\w?\s*=\s*[-+]?\d+(?:\.\d+)?\b", " ", text)
    markers = "|".join(re.escape(m) for m in EXAMPLE_MARKERS)
    return re.sub(rf"(?:{markers})[^.;]*", " ", text)


def _drop_cardinal_counts(text):
    """Exempt a bare count of named objects (`2 variables`) unless a comparator precedes it."""
    nouns = "|".join(CARDINAL_NOUNS)
    pattern = re.compile(rf"(?P<prefix>(?:\S+\s+){{0,4}})(?P<num>\d+)(?=\s+(?:{nouns})\b)")

    def repl(match):
        prefix = match.group("prefix").rstrip()
        if any(prefix.endswith(phrase) for phrase in COMPARATOR_PHRASES):
            return match.group(0)
        return match.group("prefix")

    return pattern.sub(repl, text)


def quantities(text, *, implicit_counts=False, exempt_incidental=False):
    """Return the set of (dimension, value) pairs stated in text; dimension is None for bare numbers.

    implicit_counts (used for the manuscript side) also counts 'X and Y' and 'pair of' as the number 2.
    exempt_incidental (used for the falsifier side) ignores worked examples and bare object counts.
    """
    if implicit_counts and re.search(r"\b[A-Z]\s+and\s+[A-Z]\b", text):
        text += " (two named quantities)"
    text = text.lower().replace("\u2212", "-")
    if implicit_counts:
        text = re.sub(r"\ba pair of\b|\bpair of\b", "2", text)
    if exempt_incidental:
        text = _drop_illustrative_numbers(text)
    # 'one counterexample' is the logical form of a falsification test, not a numerical threshold.
    text = re.sub(
        r"\b(?:at least )?one (?:counterexample|example|instance|case|witness)\b", "a witness", text
    )
    # Scientific notation ('3 x 10^5', '10^-3') becomes e-notation so it parses as one number.
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:x|times|\u00d7)\s*10\s*\^\s*([-+]?\d+)", r"\1e\2", text)
    text = re.sub(r"\b10\s*\^\s*([-+]?\d+)\b", r"1e\1", text)
    # A caret exponent on a named symbol (sigma^2, e_i^2, R^2) or a closing bracket
    # ((y_i - y_bar)^2) is mathematical notation for a power, not an independent quantity;
    # drop it so its digit is never treated as a free-floating invented threshold. Scientific
    # notation ("10^n") is already handled above and is unaffected, since a bare digit never
    # matches this lookbehind.
    text = re.sub(r"(?<=[a-z_)\]])\s*\^\s*\d+(?:\.\d+)?", "", text)
    text = re.sub(r"(?<!\d)\.(\d+)", r"0.\1", text)
    # Spelled-out numbers: 'twenty-five' -> 25, then single words, 'N hundred/thousand',
    # '300 and 5' -> 305 and 'N point M' -> N.M.
    names = "|".join(WORDS)
    text = re.sub(
        rf"\b({names})[- ]({names})\b",
        lambda m: str(WORDS[m[1]] + WORDS[m[2]]) if WORDS[m[1]] >= 20 and WORDS[m[2]] < 10 else m[0],
        text,
    )
    text = re.sub(rf"\b({names})\b", lambda m: str(WORDS[m[0]]), text)
    for word, scale in (("hundred", 100), ("thousand", 1000)):
        text = re.sub(rf"\b(\d+)\s+{word}\b", lambda m, factor=scale: str(int(m[1]) * factor), text)
    text = re.sub(r"\b(\d{3,}) and (\d{1,2})\b", lambda m: str(int(m[1]) + int(m[2])), text)
    text = re.sub(r"\b(\d+) point (\d+)\b", r"\1.\2", text)
    if exempt_incidental:
        text = _drop_cardinal_counts(text)
    # Each number (with optional thousands separators and exponent) and the word right after it;
    # a recognised unit converts it to its base unit, anything else leaves it dimensionless.
    values = set()
    for match in re.finditer(
        r"(?<![\w.])([-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?)(?:\s*(%|[a-z]+))?", text
    ):
        value = Decimal(match[1].replace(",", ""))
        unit = UNITS.get(match[2])
        values.add((unit[0], value * Decimal(unit[1])) if unit else (None, value))
    return values


def unsupported_criteria(falsifier, source):
    """List the falsifier's quantities (e.g. '0.05 ratio') that do not occur in the source text.

    An empty list means every numerical criterion in the falsifier is grounded in the manuscript.
    """
    available = quantities(source, implicit_counts=True)
    missing = []
    for dimension, value in quantities(falsifier, exempt_incidental=True):
        if (dimension, value) in available:
            continue
        # A bare number and an equal ratio are interchangeable (e.g. '0.05' and '5%').
        if dimension in (None, "ratio") and any(v == value and d in (None, "ratio") for d, v in available):
            continue
        missing.append(f"{value} {dimension or ''}".strip())
    return sorted(missing)
