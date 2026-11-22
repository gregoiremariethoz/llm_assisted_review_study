"""Collect the per-paper scores behind Figures 3-5 into paper/figure_data.json (project environment).

Every score is oriented so that a higher value means "more likely accepted". Pilot AUROCs come with 95%
bootstrap intervals (2,000 resamples of papers). Extended-corpus results are read from
evaluation/copernicus/analysis_large.json, written by the preregistered analysis (analyse_large.py; run it first).
Run: .venv/Scripts/python.exe paper/figure_data.py
"""

import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

E = Path("evaluation/copernicus")
ORDER = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}
rng = np.random.default_rng(0)


def load(name):
    path = E / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def mean_of(values, default=None):
    values = [v for v in values if isinstance(v, (int, float))]
    return float(np.mean(values)) if values else default


groups = {e["id"]: e["group"] for e in load("full.json")}
scores = defaultdict(dict)  # method -> paper -> score

for p in load("full_scores_mistral-large-latest.json")["papers"]:
    scores["A. Falsification of claims"][p["id"]] = -(p["negative"] / p["judged"]) if p["judged"] else 0.0
for pid, r in load("holistic_mistral-large-latest.json").items():
    if r["judgements"]:
        scores["B. Overall judgement"][pid] = mean_of(j.get("acceptance_probability") for j in r["judgements"])
for pid, r in load("severity_mistral-large-latest.json").items():
    if r["judgements"]:
        scores["C. Severity of testing"][pid] = mean_of(j.get("overall_severity") for j in r["judgements"])
structured = load("structured_mistral-large-latest.json")
if structured:
    for pid, r in structured.items():
        if r["runs"]:
            pct = [a.get("percentile") for run in r["runs"] for a in run["aspects"].values()]
            scores["E. Structured assessments"][pid] = mean_of(pct)
for model, label in (("mistral-large-4", "D. Serious flaws, Large 4"), ("gemini-3.8-flash", "D. Serious flaws, Gemini")):
    flaws = load(f"flaws_{model}.json") or {}
    for pid, r in flaws.items():
        if r.get("judgement"):
            scores[label][pid] = mean_of([r["judgement"].get("acceptance_probability")], 50.0)

probe = load("probe_pilot_mistral-large-latest.json")
scores["Title and abstract only"] = {pid: mean_of([r.get("publication_probability")], 50.0) for pid, r in probe.items()}

# Text features: cross-validated predictions of a logistic regression.
surface = load("surface_features.json")
features = [k for k in surface[0] if k not in ("id", "group")]
X = np.array([[row[k] for k in features] for row in surface])
y = np.array([row["group"] == "accepted" for row in surface], dtype=int)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
# Averaged over 20 random splits: a single split makes this small-sample estimate unstable.
predicted = np.mean([
    cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]
    for s in range(20)
], axis=0)
scores["Text features"] = {row["id"]: float(v) for row, v in zip(surface, predicted, strict=True)}

referees = load("referees.json")
single = []  # (group, recommendation) per report
for pid, r in referees.items():
    recs = [ORDER[v["recommendation"]] for v in r["referees"].values() if v.get("recommendation") in ORDER]
    single += [(r["group"], rec) for rec in recs]
    if recs:
        scores["Referees, mean of a paper's reports"][pid] = float(np.mean(recs))


def summarise(pairs):
    """AUROC, bootstrap interval and ROC points for (group, score) pairs."""
    yy = np.array([g == "accepted" for g, _ in pairs], dtype=int)
    ss = np.array([s for _, s in pairs], dtype=float)
    auc = roc_auc_score(yy, ss)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(yy), len(yy))
        if yy[idx].min() != yy[idx].max():
            boots.append(roc_auc_score(yy[idx], ss[idx]))
    fpr, tpr, _ = roc_curve(yy, ss)
    return {"n": len(yy), "auroc": round(float(auc), 3), "ci": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
            "fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()}


roc = {name: summarise([(groups[pid], s) for pid, s in values.items() if pid in groups]) for name, values in scores.items() if values}
roc["Referees, one report"] = summarise(single)

# Figure 3: objections through the structured agent.
funnel = defaultdict(Counter)
traced_papers = set()
# The 26 papers traced in batches in October (lists) and the 24 traced one by one in November (one paper per file). The claims
# whose quotation was not located are not in the reports of the second group, so "dropped" joins "not_extracted": the objection
# never entered the list of claims that P1 works with.
traces = sorted(glob.glob("tmp/copernicus/why/trace_batch*.json")) + sorted(glob.glob("tmp/copernicus/why/trace8_*.json"))
for path in traces:
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    for paper in (loaded if isinstance(loaded, list) else [loaded]):
        traced_papers.add(paper["paper"])
        for o in paper["objections"]:
            if o.get("kind") == "second reading":
                continue
            stage = o["stage"] if o["stage"] != "assessed" else f"tested: {o['verdict_agrees']}"
            if stage == "dropped":
                stage = "not_extracted"
            funnel[o["kind"]][stage] += 1
funnel_papers = len(traced_papers)

# Figure 5: scores of the overall judgement, and concern types by group.
criteria = defaultdict(lambda: defaultdict(list))
for r in load("holistic_mistral-large-latest.json").values():
    for j in r["judgements"]:
        for k, v in (j.get("scores") or {}).items():
            if isinstance(v, (int, float)):
                criteria[k][r["group"]].append(v)
criteria_large = defaultdict(lambda: defaultdict(list))
for r in load("holistic_large_mistral-large-latest.json").values():
    for j in r["judgements"]:
        for k, v in (j.get("scores") or {}).items():
            if isinstance(v, (int, float)):
                criteria_large[k][r["group"]].append(v)
concern_types = defaultdict(Counter)
key = {x["item"]: x["group"] for x in json.loads(Path("tmp/copernicus/concerns/concerns_key.json").read_text(encoding="utf-8"))}
for x in json.loads(Path("tmp/copernicus/concerns/concerns_sample_classified.json").read_text(encoding="utf-8")):
    concern_types[key[x["item"]]][x["type"]] += 1

data = {
    "roc": roc,
    "funnel": {k: dict(v) for k, v in funnel.items()},
    "funnel_papers": funnel_papers,
    "criteria": {k: {g: [float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))] for g, v in d.items()} for k, d in criteria.items()},
    "criteria_large": {k: {g: [float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))] for g, v in d.items()} for k, d in criteria_large.items()},
    "large": load("analysis_large.json"),
    "concern_types": {g: dict(c) for g, c in concern_types.items()},
}
Path("paper/figure_data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
for name, r in sorted(roc.items(), key=lambda kv: kv[1]["auroc"]):
    print(f"{name:40} n={r['n']:3}  AUROC {r['auroc']:.3f}  95% CI {r['ci']}")
