"""Colours and concern scores for verdict labels, shared by the Streamlit UI (ui.py) and the PDF export.

Keeps scientific findings visually distinct from missing or incomplete assessments.
"""

# Colour names usable in Streamlit markdown (":green[...]"), with matching hex values for the PDF.

COLORS = {
    "green": "#16803c",
    "red": "#dc2626",
    "violet": "#7c3aed",
    "orange": "#b77900",
    "blue": "#2563eb",
    "gray": "#64748b",
}
CONCERN_LEGEND = "Observed concern category: 0 = no counterevidence found; 1 = overstated; 2 = contradicted (published citation or established principle, see color). Unresolved or incomplete claims are not scored. These categories are not probabilities, and 0 does not establish truth."


def concern_level(label):
    """Return the concern score (0, 1 or 2) for a falsification verdict, or None if it is not scored."""
    return {
        "Contradicted": 2,
        "Contradicted by established principle": 2,
        "Overstated": 1,
        "No counterevidence found in evidence examined": 0,
        # Older wording kept so saved reports still get a score.
        "No counterevidence found": 0,
    }.get(label)


def status_color(label, count=None):
    """Return the COLORS name for a verdict or status label (gray when unrecognised).

    `count` is the number of items behind a summary label; a count of 0 for a negative label is green.
    """
    label = label.lower().replace("_", " ")
    if count == 0 and any(word in label for word in ("contradicted", "overstat", "incomplete")):
        return "green"
    if "established principle" in label:
        # Distinct from a citation-verified contradiction: no external published counterevidence
        # was located, so this rests on a named general principle rather than a specific source.
        return "violet"
    if "contradicted" in label:
        return "red"
    if "overstat" in label:
        return "orange"
    if "no counterevidence" in label or "further testing" in label:
        return "blue"
    if label == "demonstrated":
        return "green"
    if "does not support" in label:
        return "red"
    if "supports the claim" in label:
        return "green"
    return "gray"
