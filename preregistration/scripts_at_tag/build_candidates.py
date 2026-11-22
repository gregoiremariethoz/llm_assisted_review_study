"""Build a candidate corpus of rejected and accepted Copernicus preprints (evaluator-only).

Copernicus journals publish every submission as a discussion preprint; rejected ones stay online with
their referee (RC) and editor (EC) comments. Crossref links an accepted preprint to its final paper
("is-preprint-of"); the others are checked on their page, whose status line says whether the
manuscript was rejected or withdrawn.

Outputs (never send them to a review model; they hold the reviewers' verdicts):
- tmp/copernicus/pages/<id>.json: cached page data (status, title, comments).
- evaluation/copernicus/candidates.json: rejected preprints ranked by falsification cues in the
  referee/editor comments, each with a same-journal accepted control of similar topic (title and abstract).

No AI calls. Crossref and Copernicus are queried politely (about one request per 1.5 s).
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/build_candidates.py
"""

import html
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import httpx
from rapidfuzz import fuzz

JOURNALS = ("hess", "nhess", "gmd")
YEARS = (2021, 2022)
CACHE = Path("tmp/copernicus/pages")
OUTPUT = Path("evaluation/copernicus/candidates.json")
PAUSE = 1.5

# Phrases a referee or editor uses when a claim, derivation or result is shown to be wrong or
# unsupported (the "falsification" rejections we want), versus rejections for other reasons.
FALSIFICATION = re.compile(
    r"\b(?:incorrect|not correct|wrong|erroneous|flawed|invalid|not valid|mistake|error in|"
    r"errors in|does not support|do not support|not supported|unsupported|unjustified|"
    r"not justified|contradict\w*|inconsistent|violat\w*|physically (?:implausible|impossible)|"
    r"not (?:physically )?meaningful|overstat\w*|overinterpret\w*|circular)\b",
    re.I,
)
OTHER = re.compile(
    r"\b(?:out of scope|outside the scope|better suited|novelty|not novel|not new|"
    r"language|poorly written|English|incremental|lack of originality)\b",
    re.I,
)

client = httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "PaperChecker-eval"})


def get(url, **kwargs):
    """GET with three attempts; a dropped connection waits 10 s, then 20 s, before retrying."""
    for attempt in range(3):
        try:
            return client.get(url, **kwargs)
        except httpx.TransportError:
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))


def crossref_preprints(year):
    """All Copernicus preprints posted in `year`: DOI, title and whether a final paper exists."""
    items, cursor = [], "*"
    while True:
        r = get(
            "https://api.crossref.org/prefixes/10.5194/works",
            params={
                "filter": f"type:posted-content,from-posted-date:{year}-01-01,until-posted-date:{year}-12-31",
                "rows": 1000,
                "cursor": cursor,
                "select": "DOI,title,abstract,author,relation,posted",
            },
        )
        message = r.json()["message"]
        items += message["items"]
        cursor = message.get("next-cursor")
        time.sleep(PAUSE)
        if len(message["items"]) < 1000:
            break
    rows = []
    for item in items:
        doi = item["DOI"].lower()
        match = re.fullmatch(r"10\.5194/([a-z]+)-(\d{4})-\d+", doi)
        if not match or match[1] not in JOURNALS:
            continue
        rows.append(
            {
                "doi": doi,
                "id": doi.split("/")[1],
                "journal": match[1],
                "year": year,
                "title": " ".join(item.get("title") or [""]),
                "abstract": text(item.get("abstract") or ""),
                "authors": sorted({a["family"].lower() for a in item.get("author") or [] if a.get("family")}),
                "accepted": "is-preprint-of" in (item.get("relation") or {}),
            }
        )
    return rows


def text(fragment):
    """Plain text of an HTML fragment."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def page(row):
    """Status line and RC/EC/AC/CC comments of one preprint page (cached)."""
    path = CACHE / f"{row['id']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    url = f"https://{row['journal']}.copernicus.org/preprints/{row['id']}/"
    source = get(url).text
    time.sleep(PAUSE)
    status = re.search(r"<strong>Status</strong>\s*:(.{0,600}?)</div>", source, re.S)
    comments = {}
    anchors = list(re.finditer(r'id="((?:RC|EC|CC|AC)\d+)"', source))
    for index, anchor in enumerate(anchors):
        end = anchors[index + 1].start() if index + 1 < len(anchors) else anchor.start() + 60000
        comments.setdefault(anchor[1], text(source[anchor.end() : end])[:20000])
    data = {
        "url": url,
        "pdf": f"{url}{row['id']}.pdf",
        "status": text(status[1]) if status else "",
        "comments": comments,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


WORD = re.compile(r"[a-z][a-z-]{3,}")


def tfidf(docs):
    """Unit-length TF-IDF vectors (dicts) for a list of texts."""
    counts = [Counter(WORD.findall(d.lower())) for d in docs]
    df = Counter(w for c in counts for w in c)
    vectors = []
    for c in counts:
        v = {w: n * math.log(len(docs) / df[w]) for w, n in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        vectors.append({w: x / norm for w, x in v.items()})
    return vectors


def cosine(a, b):
    return sum(x * b.get(w, 0) for w, x in a.items())


def outcome(status):
    """rejected, withdrawn, accepted_elsewhere-in-journal or unclear, from the page's status line."""
    s = status.lower()
    if "withdrawn" in s:
        return "withdrawn"
    if "not accepted" in s or "rejected" in s:
        return "rejected"
    if "final revised paper" in s or "accepted for" in s:
        return "accepted"
    return "unclear"


def cue_snippets(comments):
    """Falsification and other-reason cue counts in referee/editor comments, with example sentences."""
    reviews = " ".join(v for k, v in comments.items() if k.startswith(("RC", "EC")))
    sentences = re.split(r"(?<=[.!?])\s+", reviews)
    hits = [s for s in sentences if FALSIFICATION.search(s)]
    return {
        "falsification_cues": len(hits),
        "other_cues": sum(bool(OTHER.search(s)) for s in sentences),
        "review_characters": len(reviews),
        "examples": [s[:300] for s in hits[:4]],
    }


def main():
    rows = [r for year in YEARS for r in crossref_preprints(year)]
    accepted = [r for r in rows if r["accepted"]]
    vectors = dict(zip((r["doi"] for r in rows), tfidf([r["title"] + " " + r["abstract"] for r in rows]), strict=True))
    candidates = []
    for row in (r for r in rows if not r["accepted"]):
        data = page(row)
        result = outcome(data["status"])
        if result != "rejected":
            continue
        cues = cue_snippets(data["comments"])
        # The same work resubmitted (near-identical title, or shared authors and a similar topic) is
        # flagged; no work sharing an author is used as a control.
        shared = {a["doi"] for a in accepted if set(a["authors"]) & set(row["authors"])}
        resubmitted = [
            a["doi"]
            for a in accepted
            if fuzz.token_set_ratio(a["title"], row["title"]) >= 90
            or (a["doi"] in shared and cosine(vectors[a["doi"]], vectors[row["doi"]]) >= 0.4)
        ]
        # Control: the accepted preprint of the same journal (2021-2022) with the most similar title and
        # abstract (TF-IDF cosine), excluding resubmissions and works by the same authors.
        pool = [
            a
            for a in accepted
            if a["journal"] == row["journal"] and a["doi"] not in resubmitted and a["doi"] not in shared
        ]
        control = max(pool, key=lambda a: cosine(vectors[a["doi"]], vectors[row["doi"]]), default=None)
        candidates.append(
            {
                **{k: row[k] for k in ("doi", "journal", "year", "title")},
                "url": data["url"],
                "pdf": data["pdf"],
                "status": data["status"],
                "comments": sorted(k for k in data["comments"] if k.startswith(("RC", "EC"))),
                "resubmitted_as": resubmitted,
                **cues,
                "control": control
                and {
                    "doi": control["doi"],
                    "title": control["title"],
                    "pdf": f"https://{control['journal']}.copernicus.org/preprints/{control['id']}/{control['id']}.pdf",
                    "topic_similarity": round(cosine(vectors[control["doi"]], vectors[row["doi"]]), 2),
                },
                "label": None,  # to be set by a human: falsification / other / unclear
            }
        )
    candidates.sort(key=lambda c: (-c["falsification_cues"], c["other_cues"]))
    summary = {
        "journals": JOURNALS,
        "years": YEARS,
        "preprints": len(rows),
        "accepted": len(accepted),
        "not_accepted_checked": len(rows) - len(accepted),
        "rejected": len(candidates),
        "evaluator_only": True,
        "instructions": "Never send this file or the cached comments to the reviewed model.",
    }
    OUTPUT.write_text(
        json.dumps({"summary": summary, "candidates": candidates}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
