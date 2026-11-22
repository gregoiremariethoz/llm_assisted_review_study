"""Small, explicitly synthetic input for a reproducible offline walkthrough.

Used by `cli.py demo` when no PDF is given; demo runs use synthetic literature and no model.
"""

import pymupdf


def demo_pdf() -> bytes:
    """Build a one-page synthetic manuscript PDF in memory (title, dated abstract, references)."""
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((55, 65), "PaperCheck demonstration manuscript", fontsize=18)
        page.insert_text((55, 90), "Synthetic example authors", fontsize=11)
        page.insert_text((55, 110), "Published online: 15 June 2020", fontsize=10)
        page.insert_text((55, 145), "Abstract", fontsize=14)
        text = (
            "We introduce a new conditional simulation workflow using training images for geological modeling. "
            "We propose a parallel implementation that distributes independent image comparisons across workers. "
            "We present a new application of image synthesis to a synthetic aquifer example. "
            "This entire manuscript is an invented software demonstration. It contains no research findings."
        )
        page.insert_textbox(pymupdf.Rect(55, 160, 540, 340), text, fontsize=11)
        page.insert_text((55, 370), "1. Introduction", fontsize=14)
        page.insert_textbox(
            pymupdf.Rect(55, 390, 540, 460),
            "This fixture exists only to test PDF extraction, evidence links, stage progress and report display. "
            "Do not use the resulting demonstration as a scientific assessment.",
            fontsize=11,
        )
        page.insert_text((55, 495), "References", fontsize=14)
        for y, value in [
            (520, "Example Author (2015). Synthetic reference A. Demonstration Journal."),
            (550, "Another Author (2016). Synthetic reference B. Demonstration Journal."),
            (580, "Fixture Author (2017). Synthetic reference C. Demonstration Journal."),
        ]:
            page.insert_text((55, y), value, fontsize=10)
        return doc.tobytes()
