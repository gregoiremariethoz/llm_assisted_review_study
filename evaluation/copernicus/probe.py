"""Contamination probe: does the model recognise a preprint and know whether it was published?

Language models were trained on web text that may include these preprints, their published versions
or their public reviews. The model sees only the title and abstract and says whether it recognises the
manuscript and whether it was published in a peer-reviewed journal. If it knows the fate of the papers,
judgement scores could reflect memory rather than assessment. Run from the repository root:
.venv/Scripts/python.exe evaluation/copernicus/probe.py MODEL [pilot|large] [score]
"""

import json
import sys
from pathlib import Path

import httpx
import numpy as np
from flaws import ask_for
from holistic import PAIRS, auroc

from papercheck.parser import abstract_text, parse_pdf

PROMPT = """Below are the title and abstract of a manuscript posted as a discussion preprint in a Copernicus
journal. Answer from your own knowledge only. Return JSON only:
"recognised": true if you recognise this specific manuscript, false otherwise;
"published": "yes" if you know it was later published as a peer-reviewed article, "no" if you know it was
not, "unknown" otherwise;
"publication_probability": your estimate (0-100) that it was eventually published;
"what_you_remember": one sentence, or "" if nothing."""


def run(model, which):
    entries = json.loads(Path(f"evaluation/copernicus/{'full' if which == 'pilot' else which}.json").read_text(encoding="utf-8"))
    if PAIRS:  # the first N pairs only, as in holistic.corpus()
        keep = list(dict.fromkeys(e["pair"] for e in entries))[:PAIRS]
        entries = [e for e in entries if e["pair"] in keep]
    out = Path(f"evaluation/copernicus/probe_{which}_{model}.json")
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    ask = ask_for(model)
    with httpx.Client() as client:
        for e in entries:
            if e["id"] in results:
                continue
            paper = parse_pdf(e["pdf"])
            text = f"Title: {paper.title}\n\nAbstract: {abstract_text(paper) or ''}"
            try:
                answer = ask(client, model, PROMPT, text)
            except (httpx.HTTPError, json.JSONDecodeError, KeyError, IndexError, RuntimeError) as exc:
                print(f"  {e['id']}: {type(exc).__name__}", flush=True)
                continue
            results[e["id"]] = {"group": e["group"], **{k: answer.get(k) for k in ("recognised", "published", "publication_probability", "what_you_remember")}}
            out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{e['group']:8} {e['id']:15} {results[e['id']]['recognised']} {results[e['id']]['published']} {results[e['id']]['publication_probability']}", flush=True)


def score(model, which):
    results = json.loads(Path(f"evaluation/copernicus/probe_{which}_{model}.json").read_text(encoding="utf-8"))
    rows = list(results.values())
    print(f"papers {len(rows)}; recognised {sum(bool(r['recognised']) for r in rows)}")
    for group in ("rejected", "accepted"):
        g = [r for r in rows if r["group"] == group]
        print(f"  {group:8} claims to know: published {sum(r['published'] == 'yes' for r in g)}, not published {sum(r['published'] == 'no' for r in g)}, unknown {sum(r['published'] == 'unknown' for r in g)} of {len(g)}")
    prob = lambda g: [r["publication_probability"] if isinstance(r["publication_probability"], (int, float)) else 50 for r in rows if r["group"] == g]  # noqa: E731
    print(f"  AUROC of the remembered publication probability (title and abstract only): {auroc(prob('rejected'), prob('accepted'))}")
    print(f"  mean probability: rejected {np.mean(prob('rejected')):.1f}, accepted {np.mean(prob('accepted')):.1f}")


if __name__ == "__main__":
    model, which = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "score" else "pilot")
    score(model, which) if sys.argv[-1] == "score" else run(model, which)
