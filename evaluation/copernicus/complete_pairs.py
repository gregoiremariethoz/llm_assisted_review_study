"""Give the two rejected development set papers that shared a comparison paper their own one (no AI calls).

gmd-2021-p4798 and hess-2021-p0543 had been matched to comparison papers already used by another rejected
paper, so the development set had 48 accepted papers for 50 rejected ones. This script records the next
most similar unused accepted preprint of the same journal (chosen with the same rules as the others:
title and abstract similarity, no shared author, no near-identical title) in labels.json, downloads its
PDF, computes its cutoff and withheld works as prepare_pilot.py does, and appends it to full.json.
The methods then run on the two new papers only, since every script skips papers already done.
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/complete_pairs.py
"""

import json
import time
from pathlib import Path

from prepare_pilot import EXCLUDE_DIR, LABELS, PAUSE, citing, client, crossref

NEW = {"gmd-2021-p4798": "gmd-2021-p3511", "hess-2021-p0543": "hess-2022-p9867"}
FULL = Path("evaluation/copernicus/full.json")

rows = {r["id"]: r for r in json.loads(Path("tmp/copernicus/crossref_2016_2023.json").read_text(encoding="utf-8"))}
labels = json.loads(LABELS.read_text(encoding="utf-8"))
entries = json.loads(FULL.read_text(encoding="utf-8"))
present = {e["id"] for e in entries}
for rejected, control in NEW.items():
    row = rows[control]
    for o in labels["preprints"]:
        if o["id"] == rejected:
            o["control"] = {
                "doi": row["doi"],
                "title": row["title"],
                "pdf": f"https://{row['journal']}.copernicus.org/preprints/{control}/{control}.pdf",
                "topic_similarity": None,
                "note": "second choice: the first choice was already the comparison paper of another rejected preprint",
            }
    if control in present:
        print(control, "already in full.json")
        continue
    posted, finals = crossref(row["doi"])
    withheld = sorted({*finals, *citing(row["doi"]), *(c for f in finals for c in citing(f))})
    (EXCLUDE_DIR / f"{control}.exclude.txt").write_text("\n".join(withheld) + "\n", encoding="utf-8")
    pdf = Path(f"Papers_pdf/copernicus/accepted/{control}.pdf")
    if not pdf.exists():
        response = client.get(f"https://{row['journal']}.copernicus.org/preprints/{control}/{control}.pdf")
        time.sleep(PAUSE)
        assert response.status_code == 200 and response.content.startswith(b"%PDF"), control
        pdf.write_bytes(response.content)
    entries.append({"id": control, "group": "accepted", "pair": rejected, "label": None, "agreed_label": None,
                    "pdf": pdf.as_posix(), "cutoff": posted, "withheld_dois": len(withheld), "runs": {}})
    print(f"accepted {control:15} pair {rejected}  cutoff {posted}  withheld {len(withheld)}")
LABELS.write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
FULL.write_text(json.dumps(entries, indent=1), encoding="utf-8")
print(len(entries), "entries in full.json")
