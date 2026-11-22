"""Single-referee ceiling: how well does one human referee's recommendation predict the decision?

For each paper of the chosen set (COPERNICUS_SET, as in holistic.py), the public referee comments (RC) of the discussion stage are read from
the preprint page (cached in tmp/copernicus/pages), and a model extracts each referee's recommendation
(accept / minor / major / reject, explicit or inferred). This is evaluator-only data: it is never part
of any PaperChecker or judgement run. Reports:
- AUROC of a single referee's recommendation, and of the referees' mean, against the editorial decision
  (an upper reference: the editor decides with these reports, so they are not independent of it);
- agreement between two referees of the same paper (independent of the editor), the noise level.
Results: referees.json for the pilot (development) set, referees_<set>.json otherwise.
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/referees.py [score]
"""

import itertools
import json
import re
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pymupdf
from build_candidates import PAUSE, get, page, text
from holistic import SET, corpus
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from papercheck.settings import Settings

MODEL = "mistral-large-latest"
OUT = Path(f"evaluation/copernicus/referees{'' if SET == 'full' else '_' + SET}.json")
ORDER = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}
PROMPT = """Below is one referee report from the public discussion of a manuscript submitted to a Copernicus
journal. What recommendation does this referee make to the editor? Return JSON only:
"recommendation": one of "accept", "minor revision", "major revision", "reject";
"explicit": true if the referee states a recommendation, false if you infer it from the tone and severity;
"confidence": 0-1."""


def comment_pdf(url):
    """Text of a comment posted as a PDF file (pages before about 2021 post every comment this way)."""
    response = get(url)
    time.sleep(PAUSE)
    response.raise_for_status()
    with pymupdf.open(stream=response.content, filetype="pdf") as doc:
        return "\n".join(p.get_text() for p in doc)


def comments(entry):
    """Referee and other comments of a preprint. For accepted papers they are on the published
    article's discussion page, linked from the preprint page; on older pages each comment is a PDF
    (cached as <id>.discussion.json)."""
    pid = entry["id"]
    data = page({"id": pid, "journal": pid.split("-")[0]})
    if any(k.startswith("RC") for k in data["comments"]):
        return data["comments"]
    cache = Path(f"tmp/copernicus/pages/{pid}.discussion.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    source = get(data["url"]).text
    time.sleep(PAUSE)
    link = re.search(r'href="([^"]*-discussion\.html)"', source)
    if link:
        source = get(link[1]).text
        time.sleep(PAUSE)
    found = {}
    anchors = list(re.finditer(r'id="((?:RC|EC|CC|AC)\d+)"', source))
    for i, anchor in enumerate(anchors):
        end = anchors[i + 1].start() if i + 1 < len(anchors) else anchor.start() + 60000
        found.setdefault(anchor[1], text(source[anchor.end() : end])[:20000])
    if not any(k.startswith("RC") for k in found):
        # Older layout: links to <id>-RC1.pdf (not -print.pdf or -supplement.pdf) instead of page text.
        for url, name in dict.fromkeys(re.findall(r'href="([^"]*-(RC\d+)\.pdf)"', source)):
            found[name] = comment_pdf(url)[:20000]
    cache.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    return found


def extract(client, key, text):
    for attempt in range(6):
        r = client.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": MODEL, "temperature": 0, "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text[:30000]}]},
            timeout=300,
        )
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])
    raise RuntimeError("Mistral kept refusing the request.")


def run():
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    key = Settings().extra_providers["mistral"]["api_key"]
    entries = corpus()
    with httpx.Client() as client:
        for e in entries:
            if e["id"] in results and results[e["id"]]["referees"]:
                continue
            referees = {}
            for name, text in sorted(comments(e).items()):
                if not name.startswith("RC"):
                    continue
                if len(text) < 400:  # report only as an attached PDF, not readable here
                    referees[name] = {"recommendation": None, "note": "report not in page text"}
                    continue
                try:
                    referees[name] = extract(client, key, text)
                except (httpx.HTTPError, json.JSONDecodeError, KeyError, RuntimeError) as exc:
                    referees[name] = {"recommendation": None, "note": f"{type(exc).__name__}"}
            results[e["id"]] = {"group": e["group"], "label": e.get("agreed_label"), "referees": referees}
            OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{e['group']:8} {e['id']:15} {[r.get('recommendation') for r in referees.values()]}", flush=True)


def score():
    results = json.loads(OUT.read_text(encoding="utf-8"))
    singles, means, pairs, explicit_singles = [], [], [], []
    explicit = total = unreadable = 0
    for r in results.values():
        y = int(r["group"] == "accepted")
        recs = []
        for ref in r["referees"].values():
            rec = ORDER.get(ref.get("recommendation"))
            if rec is None:
                unreadable += 1
                continue
            total += 1
            explicit += bool(ref.get("explicit"))
            recs.append(rec)
            singles.append((y, rec))
            explicit_singles.append((y, rec, bool(ref.get("explicit"))))
        if recs:
            means.append((y, float(np.mean(recs))))
        pairs += list(itertools.combinations(recs, 2))
    print(f"papers {len(results)}; referee reports read {total} ({explicit} explicit recommendations); unreadable {unreadable}")
    for group in ("rejected", "accepted"):
        recs = [rec for y, rec in singles if y == (group == "accepted")]
        counts = {k: sum(rec == v for rec in recs) for k, v in ORDER.items()}
        print(f"  {group:8} referee recommendations {counts}")
    print(f"  AUROC, one referee's recommendation: {roc_auc_score([y for y, _ in singles], [s for _, s in singles]):.3f}")
    print(f"  AUROC, mean of the paper's referees: {roc_auc_score([y for y, _ in means], [m for _, m in means]):.3f}")
    stated = [(y, rec) for y, rec, said in explicit_singles if said]
    print(f"  AUROC, explicit recommendations only: {roc_auc_score([y for y, _ in stated], [s for _, s in stated]):.3f} ({len(stated)} reports)")
    if pairs:
        a, b = zip(*pairs, strict=True)
        exact = np.mean([x == z for x, z in pairs])
        print(f"  agreement between two referees of the same paper: Spearman {spearmanr(a, b).correlation:.2f}, identical recommendation {exact:.0%} ({len(pairs)} pairs)")


if __name__ == "__main__":
    score() if len(sys.argv) > 1 and sys.argv[1] == "score" else run()
