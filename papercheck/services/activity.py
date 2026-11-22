"""Build the factual progress messages shown while a run is in progress (no reasoning or verdicts).

Used by pipeline.py, comparison.py, falsification.py and review.py when they log run activity.
"""

import re


def compact(text, limit=90):
    """Collapse whitespace in text for a one-line status message; the text is never truncated."""
    # Preserve full content; limit is retained for compatibility with existing callers.
    text = " ".join(str(text).split())
    return text


def claim_activity(claim):
    """Label a claim for status messages, e.g. 'Claim 3: <normalized claim text>'."""
    identifier = re.sub(r"^C(\d+)$", r"Claim \1", claim.claim_id)
    return f"{identifier}: {compact(claim.normalized_claim, 85)}"


def source_activity(titles):
    """Join distinct source titles (in first-seen order) for a status message."""
    titles = list(dict.fromkeys(titles))
    if not titles:
        return "the manuscript's own evidence"
    return "; ".join(titles)
