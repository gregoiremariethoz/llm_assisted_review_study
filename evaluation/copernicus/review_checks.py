"""Checks asked for by the fresh-reader review of version 11 (docs/review-v11-fresh-reader-2026-11-12.md), all from result files
already in the repository, no LLM call:
  memory      J3 and B2 with Claude Opus 5.5 on the test set pairs it was run on, split by what the memory check says: both papers
              with a fate stated (remembered), neither (the memory free pairs and a few others), or one of the two.
  j3_minus_b2 the paired difference J3 minus B2 with Mistral on all its test set pairs (the 100 pair values are in memory_free_checks.json).
  j2_large4   J2 with Mistral Large 4 pooled on every test set paper it was run on, with the share of papers given a fatal flaw.
  concordance the share of pairs in which the accepted paper scores higher than the rejected one (ties half), next to the AUROC.
  j3_subscores the five scores of J3 with each LLM on the memory free pairs, each as an AUROC.
  prevalence  the predictive values of a rejection verdict at the rejection rate of the journals, from the verdict shares of Table 1.
  referees    the recommendations of the referee reports by group on the test set.
Writes review_checks.json. Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/review_checks.py"""

import json
import os
import sys
from pathlib import Path

import numpy as np

E = Path("evaluation/copernicus")
os.environ.setdefault("COPERNICUS_SET", "large")
sys.path.insert(0, str(E))
from severity import features  # noqa: E402

SEED, BOOTS = 2042, 2000
entries = {e["id"]: e for e in json.loads((E / "large.json").read_text(encoding="utf-8"))}
group = {pid: e["group"] for pid, e in entries.items()}
ORDER = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}


def load(name):
    return json.loads((E / name).read_text(encoding="utf-8"))


def merged(*names):
    out = {}
    for name in names:
        out.update(load(name))
    return out


def num(value, default=50.0):
    return float(value) if isinstance(value, (int, float)) else default


def j3(*names):
    out = {}
    for pid, r in merged(*names).items():
        js = [j["acceptance_probability"] for j in r["judgements"] if isinstance(j.get("acceptance_probability"), (int, float))]
        if js:
            out[pid] = float(np.mean(js))
    return out


def pairs_of(papers):
    by = {}
    for pid in papers:
        by.setdefault(entries[pid]["pair"], []).append(pid)
    return [sorted(v, key=lambda p: group[p]) for v in by.values() if len(v) == 2 and {group[p] for p in v} == {"rejected", "accepted"}]


def auc(sample, score):
    rej = np.array([score[p] for ids in sample for p in ids if group[p] == "rejected"])
    acc = np.array([score[p] for ids in sample for p in ids if group[p] == "accepted"])
    return float((acc[:, None] > rej[None, :]).mean() + 0.5 * (acc[:, None] == rej[None, :]).mean())


def boots(pairs):
    rng = np.random.default_rng(SEED)
    return [[pairs[i] for i in rng.integers(0, len(pairs), len(pairs))] for _ in range(BOOTS)]


def ci(values):
    return [round(float(np.percentile(values, q)), 3) for q in (2.5, 97.5)]


def summary(pairs, score, bs=None):
    bs = bs or boots(pairs)
    return {"pairs": len(pairs), "auroc": round(auc(pairs, score), 3), "ci": ci([auc(b, score) for b in bs])}


def concordance(pairs, score):
    """Share of pairs in which the accepted paper scores above the rejected one, ties counted half."""
    acc = [score[p] for ids in pairs for p in ids if group[p] == "accepted"]
    rej = [score[p] for ids in pairs for p in ids if group[p] == "rejected"]
    return round(float(np.mean([(a > r) + 0.5 * (a == r) for a, r in zip(acc, rej)])), 3)


out = {"seed": SEED, "resamples": BOOTS}

# 1. Memory: Claude Opus 5.5 J3 and B2 on every pair it judged, by what the memory check says of the two papers.
probe = merged("probe_large_claude-opus-5-5.json", "probe_large_claude-code.json")
fate = {p: bool(r.get("recognised")) and r.get("published") in ("yes", "no") for p, r in probe.items()}
recognised = {p: bool(r.get("recognised")) for p, r in probe.items()}
j3_opus = j3("holistic_large_claude-opus-5-5.json", "holistic_large_claude-code.json")
b2_opus = {p: num(r.get("publication_probability")) for p, r in probe.items()}
judged = pairs_of([p for p in j3_opus if p in probe])
subsets = {"both fates stated": [q for q in judged if all(fate[p] for p in q)],
           "one fate stated": [q for q in judged if sum(fate[p] for p in q) == 1],
           "neither fate stated": [q for q in judged if not any(fate[p] for p in q)],
           "neither recognised": [q for q in judged if not any(recognised[p] for p in q)],
           "all judged pairs": judged}
out["memory"] = {"description": "J3 and B2 with Claude Opus 5.5 on the complete test set pairs it judged, split by the memory check (fate stated = recognised and published yes or no)",
                 "fate_stated_correct": {g: {"stated": sum(1 for p in probe if fate[p] and group[p] == g),
                                             "correct": sum(1 for p in probe if fate[p] and group[p] == g and (probe[p]["published"] == "yes") == (g == "accepted"))} for g in ("rejected", "accepted")}}
for name, sub in subsets.items():
    if len(sub) >= 5:
        bs = boots(sub)
        out["memory"][name] = {"J3 Claude": summary(sub, j3_opus, bs), "B2 Claude": summary(sub, b2_opus, bs),
                               "J3 Claude minus B2 Claude": {"difference": round(auc(sub, j3_opus) - auc(sub, b2_opus), 3),
                                                             "ci": ci([auc(b, j3_opus) - auc(b, b2_opus) for b in bs])}}
d = [auc(b, j3_opus) for b in boots(subsets["both fates stated"])]
d2 = [auc(b, j3_opus) for b in boots(subsets["neither fate stated"])]
out["memory"]["J3 Claude, both fates stated minus neither"] = {"difference": round(auc(subsets["both fates stated"], j3_opus) - auc(subsets["neither fate stated"], j3_opus), 3),
                                                                "ci": ci(np.array(d) - np.array(d2)), "note": "independent resamples of the two subsets"}

# 2. J3 minus B2 with Mistral on all its test set pairs.
j3_m = j3("holistic_large_mistral-large-latest.json")
b2_m = {p: num(r.get("publication_probability")) for p, r in load("probe_large_mistral-large-latest.json").items()}
all_pairs = pairs_of([p for p in j3_m if p in b2_m])
bs = boots(all_pairs)
out["j3_minus_b2"] = {"Mistral, all test set pairs": {"pairs": len(all_pairs), "J3": summary(all_pairs, j3_m, bs), "B2": summary(all_pairs, b2_m, bs),
                                                      "difference": round(auc(all_pairs, j3_m) - auc(all_pairs, b2_m), 3), "ci": ci([auc(b, j3_m) - auc(b, b2_m) for b in bs])}}

# 3. J2 with Mistral Large 4 pooled on every test set paper it was run on.
fl = load("flaws_large_mistral-large-4.json")
j2_m = {p: num(r["judgement"].get("acceptance_probability")) for p, r in fl.items() if r.get("judgement")}
j2_pairs = pairs_of(j2_m)
fatal = {g: {"papers": sum(1 for p in fl if group[p] == g),
             "fatal": sum(1 for p in fl if group[p] == g and any(x.get("severity") == "fatal" for x in fl[p]["judgement"].get("problems", [])))} for g in ("rejected", "accepted")}
pair_order = list(dict.fromkeys(e["pair"] for e in entries.values()))  # test set order; the first 50 pairs are the 100 papers of Section 3.4
first100 = [q for q in j2_pairs if entries[q[0]]["pair"] in pair_order[:50]]
out["j2_large4"] = {"papers": len(fl), "pairs": len(j2_pairs), "auroc": summary(j2_pairs, j2_m), "fatal": fatal}
if first100:
    out["j2_large4"]["first 50 pairs"] = summary(first100, j2_m)
    rest = [q for q in j2_pairs if q not in first100]
    out["j2_large4"]["other pairs"] = summary(rest, j2_m)

# 4. Concordance within pairs, next to the AUROC, for the scores of Table S3 (Mistral, all its pairs) and Table S5 (both LLMs, 100 pairs).
j1_m = {p: float(np.mean([features(j)["overall"] for j in r["judgements"]])) for p, r in load("severity_large_mistral-large-latest.json").items() if r.get("judgements")}
st = load("structured_large_mistral-large-latest.json")
p2_m = {p: float(np.mean([np.mean([a["percentile"] for a in run["aspects"].values()]) for run in r["runs"]])) for p, r in st.items()}
ref = load("referees_large.json")
ref_mean = {p: float(np.mean([ORDER[x["recommendation"]] for x in r["referees"].values() if x.get("recommendation") in ORDER]))
            for p, r in ref.items() if any(x.get("recommendation") in ORDER for x in r["referees"].values())}
conc = {}
for name, sc in (("J3 Mistral", j3_m), ("J1 Mistral", j1_m), ("P2 Mistral", p2_m), ("B2 Mistral", b2_m), ("Referees, mean of a paper's reports", ref_mean)):
    pr = pairs_of(sc)
    conc[name] = {"pairs": len(pr), "auroc": round(auc(pr, sc), 3), "concordance": concordance(pr, sc)}
free = pairs_of(load("referees_large_claude-code.json"))
refc = load("referees_large_claude-code.json")
ref_mean_c = {p: float(np.mean([ORDER[x["recommendation"]] for x in r["referees"].values() if x.get("recommendation") in ORDER]))
              for p, r in refc.items() if any(x.get("recommendation") in ORDER for x in r["referees"].values())}
j1_c = {p: float(np.mean([features(j)["overall"] for j in r["judgements"]])) for p, r in merged("severity_large_claude-opus-5-5.json", "severity_large_claude-code.json").items() if r.get("judgements")}
j2_c = {p: num(r["judgement"].get("acceptance_probability")) for p, r in merged("flaws_large_claude-opus-5-5.json", "flaws_large_claude-code.json").items() if r.get("judgement")}
conc_free = {}
for name, sc in (("J3 Claude", j3_opus), ("J3 Mistral", j3_m), ("J1 Claude", j1_c), ("J1 Mistral", j1_m), ("J2 Claude", j2_c), ("J2 Mistral Large 4", j2_m),
                 ("B2 Claude", b2_opus), ("B2 Mistral", b2_m), ("Referees, mean of a paper's reports (Claude reading)", ref_mean_c)):
    pr = [q for q in free if all(p in sc for p in q)]
    conc_free[name] = {"pairs": len(pr), "auroc": round(auc(pr, sc), 3), "concordance": concordance(pr, sc)}
out["concordance"] = {"Mistral on all its test set pairs": conc, "memory free pairs": conc_free}

# 4b. The five scores of J3 with each LLM on the memory free pairs, each as an AUROC (the Mistral values on the whole test set are in Table S3).
SUBS = ["soundness", "support_of_conclusions", "significance", "novelty", "presentation"]


def subscores(*names):
    out_ = {s: {} for s in SUBS}
    for pid, r in merged(*names).items():
        for s in SUBS:
            vals = [j["scores"][s] for j in r["judgements"] if isinstance(j.get("scores"), dict) and isinstance(j["scores"].get(s), (int, float))]
            if vals:
                out_[s][pid] = float(np.mean(vals))
    return out_


out["j3_subscores"] = {}
for llm, names in (("Claude", ("holistic_large_claude-opus-5-5.json", "holistic_large_claude-code.json")), ("Mistral", ("holistic_large_mistral-large-latest.json",))):
    sc = subscores(*names)
    out["j3_subscores"][llm] = {s: summary([q for q in free if all(p in sc[s] for p in q)], sc[s]) for s in SUBS}

# 5. Predictive values at the rejection rate of the journals, from the verdict shares of Table 1.
posted, never_article, rejected_after_review = 29012, 3035, 1808
reviewed = posted - never_article + rejected_after_review
prev = rejected_after_review / reviewed
verd = load("memory_free_checks.json")["combined"]["reread_by_claude"]["verdicts"]
pv = {"rejected_after_review": rejected_after_review, "reviewed_preprints": reviewed, "rejection_rate": round(prev, 3)}
for name in ("J3 Claude recommendation", "Referees, one report", "Referees, any report"):
    sens, fpr = verd[name]["reject_share_rejected"], verd[name]["reject_share_accepted"]
    ppv = sens * prev / (sens * prev + fpr * (1 - prev)) if sens * prev + fpr * (1 - prev) > 0 else None
    npv = (1 - fpr) * (1 - prev) / ((1 - fpr) * (1 - prev) + (1 - sens) * prev)
    pv[name] = {"sensitivity": sens, "false_positive_rate": fpr, "ppv_at_journal_rate": round(ppv, 3) if ppv is not None else None, "npv_at_journal_rate": round(npv, 3),
                "rejections_flagged_per_true_rejection": round(1 / ppv, 1) if ppv else None}
out["prevalence"] = pv

# 6. The recommendations of the referee reports by group on the test set.
counts = {g: {k: 0 for k in ORDER} for g in ("rejected", "accepted")}
explicit = {g: {k: 0 for k in ORDER} for g in ("rejected", "accepted")}
for p, r in ref.items():
    for x in r["referees"].values():
        if x.get("recommendation") in ORDER:
            counts[group[p]][x["recommendation"]] += 1
            if x.get("explicit"):
                explicit[group[p]][x["recommendation"]] += 1
out["referees"] = {"all readable reports": counts, "explicit recommendations": explicit,
                   "share_below_minor_revision": {g: round((c["reject"] + c["major revision"]) / max(1, sum(c.values())), 3) for g, c in counts.items()}}

(E / "review_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
m = out["memory"]
print("memory: J3 Claude on", {k: (v["J3 Claude"]["pairs"], v["J3 Claude"]["auroc"], v["J3 Claude"]["ci"]) for k, v in m.items() if isinstance(v, dict) and "J3 Claude" in v})
print("  B2 Claude on", {k: (v["B2 Claude"]["auroc"]) for k, v in m.items() if isinstance(v, dict) and "B2 Claude" in v})
print("  both minus neither", m["J3 Claude, both fates stated minus neither"], "| fate stated correct", m["fate_stated_correct"])
print("J3 minus B2, Mistral all pairs:", out["j3_minus_b2"])
print("J2 Large 4:", {k: v for k, v in out["j2_large4"].items()})
print("concordance:", json.dumps(out["concordance"]))
print("prevalence:", json.dumps(out["prevalence"]))
print("referees:", json.dumps(out["referees"]))
