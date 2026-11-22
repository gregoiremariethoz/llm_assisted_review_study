"""Build the extended corpus: 500 rejected and 500 accepted Copernicus preprints, 2016-2023 (no AI calls).

All journal preprints (EGUsphere excluded: its pages do not state the decision) posted 2016-2023 are
listed from Crossref. Every preprint without a final paper has its page status checked; those "not
accepted" (or whose "revision was not accepted") are rejections after public review. Papers of the
pilot set (full.json) are excluded, so the extended corpus is an independent replication.
500 rejections are drawn at random (fixed seed); each gets one accepted control from the same journal
and year, with the most similar title and abstract, no shared author, not a possible resubmission,
and not used for another rejection. PDFs are downloaded to Papers_pdf/copernicus_large/.
Outputs: evaluation/copernicus/large.json (and cached pages in tmp/copernicus/pages).
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/build_large.py
"""

import json
import random
import re
import time
from pathlib import Path

import build_candidates as bc
from rapidfuzz import fuzz

YEARS = range(2016, 2024)
SAMPLE = 500
SEED = 2026
OUT = Path("evaluation/copernicus/large.json")
PDF_DIR = Path("Papers_pdf/copernicus_large")


def all_preprints():
    """Every journal preprint posted in YEARS (Crossref), with title, abstract, authors and final-paper link."""
    cache = Path("tmp/copernicus/crossref_2016_2023.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    rows = []
    for year in YEARS:
        items, cursor = [], "*"
        while True:
            r = bc.get("https://api.crossref.org/prefixes/10.5194/works", params={
                "filter": f"type:posted-content,from-posted-date:{year}-01-01,until-posted-date:{year}-12-31",
                "rows": 1000, "cursor": cursor, "select": "DOI,title,abstract,author,relation,posted"})
            message = r.json()["message"]
            items += message["items"]
            cursor = message.get("next-cursor")
            time.sleep(bc.PAUSE)
            if len(message["items"]) < 1000:
                break
        for item in items:
            doi = item["DOI"].lower()
            match = re.fullmatch(r"10\.5194/([a-z]+)-(\d{4})-\d+", doi)
            if not match or match[1] == "egusphere":
                continue
            rows.append({
                "doi": doi, "id": doi.split("/")[1], "journal": match[1], "year": year,
                "title": " ".join(item.get("title") or [""]), "abstract": bc.text(item.get("abstract") or ""),
                "authors": sorted({a["family"].lower() for a in item.get("author") or [] if a.get("family")}),
                "accepted": "is-preprint-of" in (item.get("relation") or {}),
            })
        print(f"{year}: {sum(r['year'] == year for r in rows)} journal preprints", flush=True)
    cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def download(entry):
    path = PDF_DIR / f"{entry['id']}.pdf"
    if path.exists():
        return path
    r = bc.get(f"https://{entry['journal']}.copernicus.org/preprints/{entry['id']}/{entry['id']}.pdf")
    time.sleep(bc.PAUSE)
    if r.status_code != 200 or not r.content.startswith(b"%PDF"):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return path


def main():
    rows = all_preprints()
    pilot = {e["id"] for e in json.loads(Path("evaluation/copernicus/full.json").read_text(encoding="utf-8"))}
    candidates = [r for r in rows if not r["accepted"] and r["id"] not in pilot]
    print(f"{len(rows)} journal preprints 2016-2023; {len(candidates)} without a final paper to check", flush=True)
    rejected = []
    for i, row in enumerate(candidates, 1):
        status = bc.page(row)["status"]
        if bc.outcome(status) == "rejected":
            rejected.append(row)
        if i % 200 == 0:
            print(f"  checked {i}/{len(candidates)}; rejected so far {len(rejected)}", flush=True)
    print(f"rejected after public review: {len(rejected)}", flush=True)

    random.Random(SEED).shuffle(rejected)
    accepted = [r for r in rows if r["accepted"] and r["id"] not in pilot]
    texts = [r["title"] + " " + r["abstract"] for r in rejected + accepted]
    vectors = dict(zip([r["doi"] for r in rejected + accepted], bc.tfidf(texts), strict=True))
    used, entries = set(), []
    for row in rejected:
        if sum(e["group"] == "rejected" for e in entries) >= SAMPLE:
            break
        pool = [
            a for a in accepted
            if a["journal"] == row["journal"] and a["year"] == row["year"] and a["doi"] not in used
            and not set(a["authors"]) & set(row["authors"])
            and fuzz.token_set_ratio(a["title"], row["title"]) < 90
        ]
        if not pool:
            continue
        control = max(pool, key=lambda a: bc.cosine(vectors[a["doi"]], vectors[row["doi"]]))
        pdfs = [download(row), download(control)]
        if not all(pdfs):
            continue
        used.add(control["doi"])
        for group, r, pdf in (("rejected", row, pdfs[0]), ("accepted", control, pdfs[1])):
            entries.append({"id": r["id"], "group": group, "journal": r["journal"], "year": r["year"],
                            "pair": row["id"], "pdf": pdf.as_posix(), "title": r["title"],
                            "topic_similarity": round(bc.cosine(vectors[control["doi"]], vectors[row["doi"]]), 2)})
        OUT.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
        if len(entries) % 50 == 0:
            print(f"  pairs ready: {len(entries) // 2}", flush=True)
    print(f"done: {len(entries) // 2} pairs in {OUT}", flush=True)


if __name__ == "__main__":
    main()
