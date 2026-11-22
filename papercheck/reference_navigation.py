"""Escaped, reciprocal anchors for the reference index and its detailed entries.

Builds the HTML of the reference table in report section 2 and the links between each table row
and its detailed entry; used by ui.py. All text is HTML-escaped.
"""

import hashlib
from html import escape


def reference_anchors(run_id: str, reference_id: str) -> tuple[str, str]:
    """Row and detail anchor ids for one reference, hashed so they are unique per run and safe in HTML."""
    digest = hashlib.sha256(f"{run_id}:{reference_id}".encode()).hexdigest()[:20]
    return f"reference-row-{digest}", f"reference-detail-{digest}"


def reference_table(rows: list[dict], run_id: str) -> str:
    """HTML table of the reference rows (column order from the first row); each Reference cell links
    to its detailed entry. Includes its own CSS, which highlights the targeted row."""
    headings = list(rows[0]) if rows else []
    content = ['<div class="reference-index" tabindex="0"><table><thead><tr>']
    content.extend(f'<th scope="col">{escape(label)}</th>' for label in headings)
    content.append("</tr></thead><tbody>")
    for row in rows:
        row_id, detail_id = reference_anchors(run_id, str(row["Reference"]))
        content.append("<tr>")
        for label, value in row.items():
            text = escape(str(value))
            if label == "Reference":
                text = f'<span id="{row_id}" class="reference-row-anchor" tabindex="-1"><a href="#{detail_id}" target="_self" aria-label="Go to {text} details">{text}</a></span>'
            content.append(f"<td>{text}</td>")
        content.append("</tr>")
    content.append("</tbody></table></div>")
    return """<style>
.reference-index {max-height:28rem;overflow:auto;border:1px solid #94a3b8;border-radius:6px}
.reference-index table {border-collapse:collapse;width:100%;font-size:.875rem}
.reference-index td,.reference-index th {padding:.55rem;text-align:left;vertical-align:top;border-bottom:1px solid #94a3b8}
.reference-index th {position:sticky;top:0;background:var(--background-color,#fff);color:var(--text-color,#111)}
.reference-index tr:has(.reference-row-anchor:target) {background:#fef3c7;color:#111827;outline:2px solid #b45309}
.reference-row-anchor {display:block;scroll-margin-top:6rem}
.reference-index a {color:#1673a0;text-decoration:underline}
.reference-detail-anchor:target {border-left:4px solid #b45309;padding-left:.6rem}
.reference-detail-anchor {scroll-margin-top:5rem}
</style>""" + "".join(content)


def reference_detail_anchor(run_id: str, reference_id: str) -> str:
    """HTML anchor placed before a reference's detailed entry, the target of its table link."""
    _, detail_id = reference_anchors(run_id, reference_id)
    return f'<div class="reference-detail-anchor" id="{detail_id}" tabindex="-1"><strong>{escape(reference_id)} details</strong></div>'


def reference_backlink(run_id: str, reference_id: str) -> str:
    """HTML link from a detailed entry back to its row in the reference table."""
    row_id, _ = reference_anchors(run_id, reference_id)
    return f'<a href="#{row_id}" target="_self">Back to {escape(reference_id)} in the table</a>'
