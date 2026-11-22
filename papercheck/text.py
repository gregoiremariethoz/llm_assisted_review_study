"""Text helpers shared across the app: normalization, tokens and overlap, DOIs, ids and dates.

Pure functions with no I/O; used by the parser, providers, services and pipeline.
"""

import calendar
import hashlib
import re
import unicodedata
from datetime import date

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .models import PublicationDate


def normalize(text: str) -> str:
    """Unicode-normalize text, rejoin words hyphenated across lines and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"(?<=\w)[-\u2010]\s*\n\s*(?=\w)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> set[str]:
    """Lower-case alphanumeric tokens of two or more characters."""
    return set(re.findall(r"[a-z0-9]{2,}", normalize(text).lower()))


def meaningful_tokens(text: str) -> set[str]:
    """Tokens with common English stop words removed.

    Raw ``tokens()`` treats "the", "of", "is", and similar function words as matches, which
    inflates topical-overlap scores between unrelated passages that merely share ordinary
    prose. Use this wherever an overlap score gates which candidate/lead gets a retrieval
    attempt, so shared generic vocabulary cannot substitute for shared subject matter.
    """
    return tokens(text) - ENGLISH_STOP_WORDS


def overlap_ratio(a: set[str], b: set[str]) -> float:
    """Symmetric Jaccard overlap; 0 when either side is empty."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def canonical_title(text: str) -> str:
    """Lower-case title words without accents or punctuation, for fuzzy title matching."""
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKD", text).lower()))


def normalize_doi(value: str | None) -> str | None:
    """The first DOI found in `value`, lower-cased and without trailing punctuation, or None."""
    if not value:
        return None
    found = re.search(r"10\.\d{4,9}/[^\s<>\"]+", value, re.I)
    return found.group().rstrip(".,;)]}").lower() if found else None


def stable_id(text: str, prefix: str = "P") -> str:
    """A short deterministic id from a hash of `text` (same input, same id across runs)."""
    return prefix + hashlib.sha256(text.encode()).hexdigest()[:16]


def date_parts(parts: list[int], source: str, kind: str = "publication") -> PublicationDate | None:
    """A PublicationDate from [year], [year, month] or [year, month, day]: a missing month or day
    widens the range instead of inventing a value. None for empty or invalid parts."""
    if not parts:
        return None
    try:
        year = parts[0]
        month = parts[1] if len(parts) > 1 else 1
        day = parts[2] if len(parts) > 2 else 1
        end_month = month if len(parts) > 1 else 12
        end_day = day if len(parts) > 2 else calendar.monthrange(year, end_month)[1]
        return PublicationDate(
            earliest=date(year, month, day),
            latest=date(year, end_month, end_day),
            precision=("day" if len(parts) > 2 else "month" if len(parts) > 1 else "year"),
            source=source,
            kind=kind,
        )
    except (ValueError, TypeError):
        return None
