"""Reconcile public dates without turning a coarse date into a fictitious day."""

from .models import ParsedPaper


def reconcile_dates(paper: ParsedPaper) -> ParsedPaper:
    """Deduplicate the paper's dates, then set its publication date, suggested cutoff (only from an
    exact day) and date conflicts. Modifies and returns `paper`; called by the parser and enrichment."""
    dates = list({(d.earliest, d.latest, d.source, d.kind): d for d in paper.dates}.values())
    paper.dates = dates
    # Submission and record-keeping dates are not public release dates.
    public = [d for d in dates if d.kind.lower() not in {"received", "accepted", "created", "deposited"}]
    # Dates of linked versions (e.g. a preprint) can set the cutoff but not the paper's own date.
    own = [d for d in public if not d.kind.startswith("linked_version:")]

    def refined(records):
        """Drop coarse dates (year or month) that enclose a more precise day-level date."""
        # An enclosing year/month does not compete with the more precise observation.
        return [
            d
            for d in records
            if not any(
                e.precision == "day" and d.precision != "day" and d.earliest <= e.earliest <= d.latest
                for e in records
            )
        ]

    own = refined(own)
    paper.publication_date = min(own, key=lambda d: (d.earliest, d.latest), default=None)
    first = min(refined(public), key=lambda d: (d.earliest, d.latest), default=None)
    paper.suggested_cutoff = first.earliest if first and first.precision == "day" else None
    paper.cutoff_basis = (
        first.source + (" (date is imprecise; choose a cutoff)" if first.precision != "day" else "")
        if first
        else None
    )
    # Online and print dates may legitimately differ. Conflict requires the same event kind.
    paper.date_conflicts = []
    for i, left in enumerate(public):
        for right in public[i + 1 :]:
            if left.kind.casefold() == right.kind.casefold() and (
                left.latest < right.earliest or right.latest < left.earliest
            ):
                paper.date_conflicts.append(
                    f"Conflicting {left.kind} dates: {left.source} ({left.earliest}) and {right.source} ({right.earliest})."
                )
    return paper
