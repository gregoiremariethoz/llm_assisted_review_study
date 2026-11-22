"""Prepare method A (PaperChecker) on the first 50 pairs of the extended corpus (no AI calls).

As for the pilot: each preprint's posting date is its cutoff, and the DOIs that could reveal the outcome
are withheld (possible resubmissions of a rejected paper, the final paper of an accepted one, and every
work citing the preprint or that final paper). Writes evaluation/copernicus/large_a.json, run with
.venv/Scripts/python.exe evaluation/copernicus/run_pilot.py mistral-large-latest large_a
"""

import json
from pathlib import Path

import build_candidates as bc
from prepare_pilot import EXCLUDE_DIR, citing, crossref
from rapidfuzz import fuzz

PAIRS = 50

entries = json.loads(Path("evaluation/copernicus/large.json").read_text(encoding="utf-8"))
keep = list(dict.fromkeys(e["pair"] for e in entries))[:PAIRS]
rows = {r["id"]: r for r in json.loads(Path("tmp/copernicus/crossref_2016_2023.json").read_text(encoding="utf-8"))}
accepted = [r for r in rows.values() if r["accepted"]]
vectors = dict(zip([r["id"] for r in accepted + [rows[e["id"]] for e in entries if e["group"] == "rejected"]],
                   bc.tfidf([r["title"] + " " + r["abstract"] for r in accepted + [rows[e["id"]] for e in entries if e["group"] == "rejected"]]),
                   strict=True))
out = []
EXCLUDE_DIR.mkdir(parents=True, exist_ok=True)
for e in entries:
    if e["pair"] not in keep:
        continue
    row = rows[e["id"]]
    extra = []
    if e["group"] == "rejected":
        # Possible resubmissions: near-identical title, or shared authors on a similar topic.
        extra = [a["doi"] for a in accepted
                 if fuzz.token_set_ratio(a["title"], row["title"]) >= 90
                 or (set(a["authors"]) & set(row["authors"]) and bc.cosine(vectors[a["id"]], vectors[row["id"]]) >= 0.4)]
    posted, finals = crossref(row["doi"])
    withheld = sorted({*extra, *finals, *citing(row["doi"]), *(c for f in finals for c in citing(f))})
    (EXCLUDE_DIR / f"{e['id']}.exclude.txt").write_text("\n".join(withheld) + "\n", encoding="utf-8")
    out.append({**{k: e[k] for k in ("id", "group", "pair", "pdf")}, "cutoff": posted, "withheld_dois": len(withheld), "runs": {}})
    print(f"{e['group']:8} {e['id']:15} cutoff {posted} withheld {len(withheld)}", flush=True)
Path("evaluation/copernicus/large_a.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"{len(out)} papers in evaluation/copernicus/large_a.json")
