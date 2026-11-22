"""Severity-of-testing assessment of the full Copernicus set (a Popper/Mayo-style check, not fact-checking).

For the paper's main conclusions the model states which test could have refuted each one, whether the
authors ran it, and how severely each conclusion was tested. Significance, novelty and presentation are
deliberately left out. Same text, model, repeats and blinding as holistic.py; no literature search.
Results: evaluation/copernicus/severity_<MODEL>.json. Run from the repository root:
.venv/Scripts/python.exe evaluation/copernicus/severity.py [MODEL] [score]
"""

import json
import sys

import httpx
import numpy as np
from holistic import JOURNALS, REPEATS, auroc, corpus, judge, manuscript_text, result_path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from papercheck.settings import Settings

PROMPT = """You are a referee for {journal} assessing only how severely the manuscript below tests its own
conclusions. A conclusion is severely tested when the authors ran a test that could have failed if the
conclusion were wrong (independent validation data, comparison with alternatives or benchmarks,
sensitivity or robustness analysis, checks of key assumptions, adequate statistics and uncertainty).
Do not judge significance, novelty or writing.
Identify the 3 to 5 main conclusions and return JSON only:
"conclusions": a list of objects with
  "conclusion": one sentence,
  "authors_test": the evidence the authors give for it (one sentence),
  "could_have_failed": true if that test could realistically have produced a refuting outcome,
  "missing_decisive_tests": short strings naming tests that would be needed but were not run (empty if none),
  "untested_assumptions": short strings naming key assumptions the conclusion depends on that are not checked,
  "severity": integer 1-5 (1 = asserted without a test, 3 = tested but weakly, 5 = severe test that could have failed);
"overall_severity": integer 1-5 for how well the paper's main conclusions are tested overall."""


def run(model):
    out = result_path("severity", model)
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    key = Settings().extra_providers["mistral"]["api_key"]
    entries = corpus()
    with httpx.Client() as client:
        for entry in entries:
            done = results.setdefault(entry["id"], {"group": entry["group"], "label": entry.get("agreed_label"), "judgements": []})
            if len(done["judgements"]) >= REPEATS:
                continue
            title, text = manuscript_text(entry["pdf"])
            journal = JOURNALS[entry["id"].split("-")[0]]
            for _ in range(REPEATS + 2):  # two spare attempts for malformed answers
                if len(done["judgements"]) >= REPEATS:
                    break
                try:
                    done["judgements"].append(judge(client, key, model, journal, title, text, PROMPT))
                except (httpx.HTTPError, json.JSONDecodeError, KeyError, RuntimeError) as exc:
                    print(f"  {entry['id']}: {type(exc).__name__}: {exc}", flush=True)
                out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{entry['group']:8} {entry['id']:15} {[j.get('overall_severity') for j in done['judgements']]}", flush=True)


def features(judgement):
    """Per-paper numbers from one judgement."""
    cs = [c for c in judgement.get("conclusions", []) if isinstance(c.get("severity"), (int, float))]
    sev = [c["severity"] for c in cs] or [3]
    return {
        "overall": judgement.get("overall_severity") if isinstance(judgement.get("overall_severity"), (int, float)) else np.mean(sev),
        "mean": float(np.mean(sev)),
        "min": float(min(sev)),
        "could_fail_share": float(np.mean([bool(c.get("could_have_failed")) for c in cs])) if cs else 0.5,
        "missing_tests": float(np.mean([len(c.get("missing_decisive_tests") or []) for c in cs])) if cs else 0,
        "untested_assumptions": float(np.mean([len(c.get("untested_assumptions") or []) for c in cs])) if cs else 0,
    }


def score(model):
    results = json.loads(result_path("severity", model).read_text(encoding="utf-8"))
    holistic = json.loads(result_path("holistic", model).read_text(encoding="utf-8"))
    rows = []
    for pid, r in results.items():
        fs = [features(j) for j in r["judgements"]]
        if not fs or pid not in holistic or not holistic[pid]["judgements"]:
            continue
        row = {k: float(np.mean([f[k] for f in fs])) for k in fs[0]}
        hj = holistic[pid]["judgements"]
        row["soundness"] = float(np.mean([j["scores"].get("soundness", 3) for j in hj]))
        row["presentation"] = float(np.mean([j["scores"].get("presentation", 3) for j in hj]))
        row.update(y=int(r["group"] == "accepted"), label=r["label"], pair=[f["overall"] for f in fs])
        rows.append(row)
    y = np.array([r["y"] for r in rows])
    print(f"papers: {len(rows)} ({y.sum()} accepted)")
    # Higher = better tested; for counts of missing tests or assumptions, fewer = better.
    for field, sign in (("overall", 1), ("mean", 1), ("min", 1), ("could_fail_share", 1), ("missing_tests", -1), ("untested_assumptions", -1)):
        rej = [sign * r[field] for r in rows if not r["y"]]
        acc = [sign * r[field] for r in rows if r["y"]]
        print(f"  severity {field:22} mean rejected {np.mean([r[field] for r in rows if not r['y']]):5.2f}  accepted {np.mean([r[field] for r in rows if r['y']]):5.2f}  AUROC, p {auroc(rej, acc)}")
    for label in sorted({r["label"] for r in rows if r["label"]}):
        sub = [r["overall"] for r in rows if r["label"] == label]
        print(f"  rejected '{label}' ({len(sub)}): AUROC vs accepted {auroc(sub, [r['overall'] for r in rows if r['y']])}")
    pairs = [r["pair"] for r in rows if len(r["pair"]) == 2]
    print(f"  consistency: identical overall severity in both judgements for {sum(a == b for a, b in pairs)}/{len(pairs)} papers")
    print(f"  correlation of overall severity with holistic soundness: {np.corrcoef([r['overall'] for r in rows], [r['soundness'] for r in rows])[0, 1]:.2f}")
    for name, cols in (
        ("severity (overall, mean, min, missing, assumptions)", ["overall", "mean", "min", "missing_tests", "untested_assumptions"]),
        ("holistic soundness + presentation", ["soundness", "presentation"]),
        ("severity + holistic soundness + presentation", ["overall", "mean", "min", "missing_tests", "untested_assumptions", "soundness", "presentation"]),
    ):
        X = np.array([[r[c] for c in cols] for r in rows])
        aucs = [
            roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1])
            for s in range(20)
        ]
        print(f"  cross-validated AUROC, {name:52} {np.mean(aucs):.3f}")


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "mistral-large-latest"
    score(model) if len(sys.argv) > 2 and sys.argv[2] == "score" else run(model)
