"""Method E: structured assessments of the full Copernicus set.

Each paper is assessed on six aspects, taken from what the reviewers actually objected to (methods,
derivations, validation, support of conclusions, data) plus presentation. Every aspect is a separate
call that sees only its own question, so one impression cannot colour the others. Each call first quotes
the most relevant passages, then lists specific problems, then rates the aspect as a percentile relative
to papers usually submitted to the journal (50 = a typical paper the journal accepts after revision).
A final call sees only the six assessments, not the paper, and gives an overall judgement; it is compared
with a fixed rule (the mean percentile). No reviews, labels or literature search are used.
Results: evaluation/copernicus/structured_<MODEL>.json. Run from the repository root:
.venv/Scripts/python.exe evaluation/copernicus/structured.py MODEL [REPEATS] [score]
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
from flaws import ask_gemini, ask_mistral
from holistic import JOURNALS, auroc, corpus, manuscript_text, result_path
from rapidfuzz import fuzz

from papercheck.text import normalize

ASPECTS = {
    "methods": "Are the methods appropriate for the question and the data, and correctly applied?",
    "derivations": "Are the equations, derivations and physical reasoning correct, and consistent with "
    "established principles such as conservation of mass and energy?",
    "validation": "Are the results tested against independent data, benchmarks or alternative approaches, "
    "without circularity (for example the same data used both to calibrate and to evaluate)?",
    "support": "Do the results support the conclusions, without generalising beyond what was actually tested?",
    "data": "Are the data suitable, correctly handled and sufficient for the conclusions drawn?",
    "presentation": "Is the manuscript clear, complete and well organised?",
}
ASPECT_PROMPT = """You assess ONE aspect of a manuscript submitted to {journal}: {question}
Judge only this aspect, nothing else.
1. Quote up to 5 short passages of the manuscript that matter most for this aspect, copied exactly.
2. List the specific problems with this aspect, if any, each naming the section, equation, figure or
   quoted passage concerned, with a severity: "fatal" (invalidates a main conclusion), "major" or "minor".
3. Rate this aspect relative to the papers usually submitted to {journal}, as a percentile from 0 to 100:
   50 = a typical paper the journal accepts after normal revision, 90 = among the best 10% of
   submissions, 10 = among the weakest 10% of submissions.
Return JSON only: {{"evidence": [string], "problems": [{{"problem": string, "severity": string}}],
"percentile": number}}"""
FINAL_PROMPT = """Below are six independent assessments of one manuscript submitted to {journal}, one per aspect,
each with its problems and a percentile relative to typical submissions to the journal. You have not read
the manuscript itself. Weigh the assessments and judge the manuscript overall.
Return JSON only: {{"recommendation": "accept" | "minor revision" | "major revision" | "reject",
"acceptance_probability": number from 0 to 100, "reason": one sentence}}"""

lock = threading.Lock()


def assess(entry, model, repeat):
    """One full structured assessment of one paper (six aspect calls and one final call)."""
    ask = ask_gemini if model.startswith("gemini") else ask_mistral
    title, text = manuscript_text(entry["pdf"])
    journal = JOURNALS[entry["id"].split("-")[0]]
    source = normalize(text)
    aspects = {}
    with httpx.Client() as client:
        for name, question in ASPECTS.items():
            result = ask(client, model, ASPECT_PROMPT.format(journal=journal, question=question), f"Title: {title}\n\n{text}")
            # Quotation marks stripped; a quote counts as found if it matches the text at 90% or more
            # (extracted equations and joined lines differ slightly from what the model reproduces).
            quotes = [normalize(q).strip("\"'“” ") for q in result.get("evidence", []) if isinstance(q, str)]
            result["evidence_verified"] = sum(len(q) > 15 and fuzz.partial_ratio(q, source) >= 90 for q in quotes)
            result["evidence_total"] = len(quotes)
            aspects[name] = result
        profile = {
            name: {"percentile": a.get("percentile"), "problems": a.get("problems", [])} for name, a in aspects.items()
        }
        final = ask(client, model, FINAL_PROMPT.format(journal=journal), json.dumps({"title": title, "assessments": profile}, ensure_ascii=False))
    return {"repeat": repeat, "aspects": aspects, "final": final}


def run(model, repeats):
    out = result_path("structured", model)
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    entries = corpus()
    jobs = []
    for e in entries:
        done = results.setdefault(e["id"], {"group": e["group"], "label": e.get("agreed_label"), "runs": []})
        jobs += [(e, r) for r in range(len(done["runs"]), repeats)]

    def work(job):
        entry, repeat = job
        try:
            run_result = assess(entry, model, repeat)
        except (httpx.HTTPError, json.JSONDecodeError, KeyError, IndexError, RuntimeError) as exc:
            print(f"  {entry['id']} run {repeat}: {type(exc).__name__}: {exc}", flush=True)
            return
        with lock:
            results[entry["id"]]["runs"].append(run_result)
            out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        scores = [run_result["aspects"][a].get("percentile") for a in ASPECTS]
        print(f"{entry['group']:8} {entry['id']:15} run {repeat} percentiles {scores} final {run_result['final'].get('acceptance_probability')}", flush=True)

    # Gemini's free tier allows few requests per minute: one paper at a time.
    with ThreadPoolExecutor(1 if model.startswith("gemini") else 3) as pool:
        list(pool.map(work, jobs))


def number(x, default=50.0):
    return float(x) if isinstance(x, (int, float)) else default


def score(models):
    """AUROC of each aspect, the fixed rule and the final judgement; models are averaged if several."""
    data = {m: json.loads(result_path("structured", m).read_text(encoding="utf-8")) for m in models}
    ids = sorted(set.intersection(*(set(k for k, v in d.items() if v["runs"]) for d in data.values())))
    rows = []
    for pid in ids:
        runs = [r for d in data.values() for r in d[pid]["runs"]]
        row = {a: np.mean([number(r["aspects"][a].get("percentile")) for r in runs]) for a in ASPECTS}
        row["rule_all"] = np.mean([row[a] for a in ASPECTS])
        row["rule_science"] = np.mean([row[a] for a in ASPECTS if a != "presentation"])
        row["final"] = np.mean([number(r["final"].get("acceptance_probability")) for r in runs])
        row["group"], row["label"] = data[models[0]][pid]["group"], data[models[0]][pid]["label"]
        row["pair"] = [number(r["final"].get("acceptance_probability")) for r in runs][:2]
        rows.append(row)
    rej = [r for r in rows if r["group"] == "rejected"]
    acc = [r for r in rows if r["group"] == "accepted"]
    print(f"models {models}; papers {len(rows)} ({len(acc)} accepted)")
    for field in [*ASPECTS, "rule_science", "rule_all", "final"]:
        print(f"  {field:14} mean rejected {np.mean([r[field] for r in rej]):5.1f}  accepted {np.mean([r[field] for r in acc]):5.1f}  AUROC, p {auroc([r[field] for r in rej], [r[field] for r in acc])}")
    for label in sorted({r["label"] for r in rej if r["label"]}):
        sub = [r["rule_all"] for r in rej if r["label"] == label]
        print(f"  rejected '{label}' ({len(sub)}): fixed rule AUROC vs accepted {auroc(sub, [r['rule_all'] for r in acc])}")
    verified = sum(a.get("evidence_verified", 0) for d in data.values() for v in d.values() for r in v["runs"] for a in r["aspects"].values())
    total = sum(a.get("evidence_total", 0) for d in data.values() for v in d.values() for r in v["runs"] for a in r["aspects"].values())
    print(f"  quoted evidence found verbatim in the manuscript: {verified}/{total}")
    pairs = [r["pair"] for r in rows if len(r["pair"]) == 2]
    if pairs:
        print(f"  consistency of the final judgement between two runs: mean absolute difference {np.mean([abs(a - b) for a, b in pairs]):.1f} points")


if __name__ == "__main__":
    if sys.argv[-1] == "score":
        score([m for m in sys.argv[1:-1]])
    else:
        run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
