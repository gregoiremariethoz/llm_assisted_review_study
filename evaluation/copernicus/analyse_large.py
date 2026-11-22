"""Preregistered analysis of the extended corpus (paper/Preregistration_extended_corpus.docx).

AUROC of each score against the editorial decision, with 95% intervals from 2,000 bootstrap resamples
of pairs (each rejected paper stays with its comparison paper); differences between methods are computed
on the same resamples. Hypotheses whose data are not complete yet are reported as pending.
Method letters follow the preregistration; the paper calls this corpus the test set and labels the methods
A = S1, E = S2, C = J1, D = J2, B = J3.
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/analyse_large.py
Exploratory, not preregistered: COPERNICUS_JOURNALS=hess,nhess,gmd restricts the analysis to the pairs of
those journals (to compare with the pilot, which has only these three); results are then not saved.
"""

import itertools
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from score_pilot import JUDGED, NEGATIVE
from severity import features
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from structured import ASPECTS

from papercheck.models import RunReport
from papercheck.report_digest import verdict

E = Path("evaluation/copernicus")
MODEL = "mistral-large-latest"
rng = np.random.default_rng(2026)


def load(name):
    path = E / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def num(x, default):
    return float(x) if isinstance(x, (int, float)) else default


JOURNALS = [j for j in os.environ.get("COPERNICUS_JOURNALS", "").split(",") if j]
entries = [e for e in load("large.json") if not JOURNALS or e["id"].split("-")[0] in JOURNALS]
group = {e["id"]: e["group"] for e in entries}
pair = {e["id"]: e["pair"] for e in entries}
scores = {}

# Per-paper scores defined as in the pilot scripts (holistic.py, severity.py, structured.py, probe.py, score_pilot.py).
holistic = load(f"holistic_large_{MODEL}.json") or {}
for key, field in (("B", None), ("B soundness", "soundness"), ("B presentation", "presentation")):
    scores[key] = {}
    for pid, r in holistic.items():
        js = [j for j in r["judgements"] if isinstance(j.get("acceptance_probability"), (int, float))]
        if js:
            scores[key][pid] = np.mean([j["acceptance_probability"] if field is None else num((j.get("scores") or {}).get(field), 3) for j in js])
severity = load(f"severity_large_{MODEL}.json") or {}
scores["C"] = {pid: np.mean([features(j)["overall"] for j in r["judgements"]]) for pid, r in severity.items() if r["judgements"]}
# E: the fixed rule, the mean percentile of the six aspects (the score preregistered for H4).
structured = load(f"structured_large_{MODEL}.json") or {}
scores["E"] = {pid: np.mean([num(run["aspects"][a].get("percentile"), 50) for run in r["runs"] for a in ASPECTS]) for pid, r in structured.items() if r["runs"]}
probe = load(f"probe_large_{MODEL}.json") or {}
scores["Title and abstract only"] = {pid: num(r.get("publication_probability"), 50) for pid, r in probe.items()}
# D (Mistral Large 4, first 50 pairs): the stated probability of acceptance, as in flaws.py.
flaws = load("flaws_large_mistral-large-4.json") or {}
scores["D"] = {pid: num(r["judgement"].get("acceptance_probability"), 50) for pid, r in flaws.items() if r.get("judgement")}

# A: share of judged claims with a negative verdict, sign reversed so that higher = more likely accepted.
scores["A"] = {}
released = load("p1_verdicts_large.json") or {}  # the public copy has the verdicts but not the reports, which quote the papers
for e in load("large_a.json") or []:
    run_id = e["runs"].get(MODEL)
    report = Path(f".papercheck/runs/{run_id}/report.json") if run_id else None
    if report and report.exists():
        verdicts = [verdict(a) for a in RunReport.model_validate_json(report.read_text(encoding="utf-8")).result.assessments]
    elif MODEL in released.get(e["id"], {}):
        verdicts = released[e["id"]][MODEL]
    else:
        continue
    judged = [v for v in verdicts if v in NEGATIVE or v in JUDGED]
    scores["A"][e["id"]] = -(sum(v in NEGATIVE for v in judged) / len(judged)) if judged else 0.0

surface = load("surface_features_large.json")
if surface:
    names = [k for k in surface[0] if k not in ("id", "group")]
    X = np.array([[row[k] for k in names] for row in surface])
    y = np.array([row["group"] == "accepted" for row in surface], dtype=int)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
    predicted = np.mean([cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1] for s in range(20)], axis=0)
    scores["Text features"] = {row["id"]: float(v) for row, v in zip(surface, predicted, strict=True)}


def complete_pairs(*keys):
    """Pairs in which both papers have every requested score."""
    pairs = {}
    for pid, p in pair.items():
        pairs.setdefault(p, []).append(pid)
    return [ids for ids in pairs.values() if len(ids) == 2 and all(pid in scores[k] for k in keys for pid in ids)]


def auroc_on(pairs, key):
    ids = [pid for ids in pairs for pid in ids]
    y = [group[pid] == "accepted" for pid in ids]
    return roc_auc_score(y, [scores[key][pid] for pid in ids])


def bootstrap(pairs, *keys, n=2000):
    """AUROC per key on 2,000 resamples of pairs (same resamples for every key)."""
    out = {k: [] for k in keys}
    for _ in range(n):
        sample = [pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]
        for k in keys:
            out[k].append(auroc_on(sample, k))
    return {k: np.array(v) for k, v in out.items()}


def describe(key):
    pairs = complete_pairs(key)
    if len(pairs) < 20:
        return None, f"{key}: pending ({len(pairs)} complete pairs)"
    b = bootstrap(pairs, key)[key]
    est = auroc_on(pairs, key)
    return (pairs, est, b), f"{key:24} pairs {len(pairs):3}  AUROC {est:.3f}  95% CI [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"


def difference(a, b):
    pairs = complete_pairs(a, b)
    if len(pairs) < 20:
        return None, f"{a} minus {b}: pending"
    boot = bootstrap(pairs, a, b)
    d = boot[a] - boot[b]
    est = auroc_on(pairs, a) - auroc_on(pairs, b)
    return (est, d), f"{a} minus {b}: {est:+.3f}  95% CI [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]  (pairs {len(pairs)}; share of resamples <= 0: {np.mean(d <= 0):.3f})"


# Each method is bootstrapped once; the hypotheses below use these same results. They are also written to
# analysis_large.json (with ROC points) for the figures of the paper.
print("Separation of rejected and accepted papers (extended corpus)")
described, saved = {}, {}
for key in ("A", "B", "C", "D", "E", "B soundness", "B presentation", "Text features", "Title and abstract only"):
    described[key], text = describe(key)
    print(" ", text)
    if described[key]:
        pairs, est, b = described[key]
        ids = [pid for ids in pairs for pid in ids]
        fpr, tpr, _ = roc_curve([group[pid] == "accepted" for pid in ids], [scores[key][pid] for pid in ids])
        saved[key] = {"pairs": len(pairs), "auroc": round(float(est), 3), "ci": [round(float(np.percentile(b, q)), 3) for q in (2.5, 97.5)],
                      "fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()}

# Exploratory, not preregistered: the referees' recommendations (referees.py), an upper reference since the
# editor decides with these reports. Its own random generator leaves the preregistered results unchanged.
ORDER = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}
reports = {pid: [(ORDER[x["recommendation"]], bool(x.get("explicit"))) for x in r["referees"].values() if x.get("recommendation") in ORDER]
           for pid, r in (load("referees_large.json") or {}).items() if pid in group}
referee_pairs = [ids for ids in complete_pairs() if all(reports.get(pid) for pid in ids)]


def referee_points(sample, kind):
    """(accepted, recommendation) for each report ("one"), each explicit report ("explicit") or each paper ("mean")."""
    y, s = [], []
    for pid in (pid for ids in sample for pid in ids):
        values = [np.mean([r for r, _ in reports[pid]])] if kind == "mean" else [r for r, said in reports[pid] if kind == "one" or said]
        y += [group[pid] == "accepted"] * len(values)
        s += values
    return y, s


if len(referee_pairs) >= 20:
    print("\nExploratory: referees' recommendations")
    gen = np.random.default_rng(2027)
    for kind, name in (("one", "Referees, one report"), ("mean", "Referees, mean of a paper's reports"), ("explicit", "Referees, explicit recommendations")):
        est = roc_auc_score(*referee_points(referee_pairs, kind))
        b = [roc_auc_score(*referee_points([referee_pairs[i] for i in gen.integers(0, len(referee_pairs), len(referee_pairs))], kind)) for _ in range(2000)]
        fpr, tpr, _ = roc_curve(*referee_points(referee_pairs, kind))
        saved[name] = {"pairs": len(referee_pairs), "reports": len(referee_points(referee_pairs, kind)[0]), "auroc": round(float(est), 3),
                       "ci": [round(float(np.percentile(b, q)), 3) for q in (2.5, 97.5)], "fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()}
        print(f"  {name:36} pairs {len(referee_pairs)}  scores {saved[name]['reports']:4}  AUROC {est:.3f}  95% CI {saved[name]['ci']}")
    two = [(a[0], b[0]) for pid in reports for a, b in itertools.combinations(reports[pid], 2)]
    print(f"  two referees of the same paper: Spearman {spearmanr(*zip(*two, strict=True)).correlation:.2f}, "
          f"identical recommendation {np.mean([a == b for a, b in two]):.0%} ({len(two)} pairs of reports)")
if not JOURNALS:
    (E / "analysis_large.json").write_text(json.dumps(saved, indent=1), encoding="utf-8")

print("\nPreregistered hypotheses")
r = described["A"]
print(f"  H1 (A at most 0.60): {'pending' if r is None else ('supported' if r[1] <= 0.60 else 'not supported') + f' (AUROC {r[1]:.3f})'}")
r = described["B"]
print(f"  H2 (B above chance): {'pending' if r is None else ('supported' if np.mean(r[2] <= 0.5) < 0.05 else 'not supported') + f' (AUROC {r[1]:.3f}, one-sided bootstrap p = {np.mean(r[2] <= 0.5):.4f})'}")
r = described["C"]
print(f"  H3 (C at most 0.60): {'pending' if r is None else ('supported' if r[1] <= 0.60 else 'not supported') + f' (AUROC {r[1]:.3f})'}")
d, text = difference("E", "B")
print(f"  H4 (E not better than B): {'pending' if d is None else ('supported' if np.percentile(d[1], 2.5) <= 0 else 'not supported')}; {text}")
d, text = difference("B", "Text features")
print(f"  H5 (B better than text features): {'pending' if d is None else ('supported' if np.mean(d[1] <= 0) < 0.05 else 'not supported')}; {text}")
d, text = difference("B presentation", "B soundness")
print(f"  H6 (presentation as good as soundness): {'pending' if d is None else ('supported' if np.percentile(d[1], 2.5) <= 0 <= np.percentile(d[1], 97.5) else 'not supported')}; {text}")
if probe:
    recognised = [pid for pid, r in probe.items() if r.get("recognised") and pid in group]
    checked = [pid for pid in probe if pid in group]
    # A recognised paper's fate is stated correctly when "published" is "yes" for accepted and "no" for rejected.
    correct = sum(probe[pid].get("published") == ("yes" if group[pid] == "accepted" else "no") for pid in recognised)
    print(f"  H7 (fewer than 5% recognised): {'supported' if len(recognised) / len(checked) < 0.05 else 'not supported'} "
          f"({len(recognised)} of {len(checked)} recognised so far; fate stated correctly for {correct} of them)")
    if recognised:
        print("  Repeated without the recognised papers (their pairs removed):")
        for key in scores:
            scores[key] = {pid: v for pid, v in scores[key].items() if pair.get(pid) not in {pair[r] for r in recognised}}
        for key in ("A", "B", "C", "D", "E", "Text features"):
            print("   ", describe(key)[1])
else:
    print("  H7: pending")
