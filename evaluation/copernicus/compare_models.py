"""Mistral and Claude side by side on the test set (exploratory, added after the preregistration).

For every method run with both families, the AUROC of each LLM is computed on the same pairs, with 95%
intervals from 2,000 resamples of pairs and the paired difference on the same resamples. The Claude runs
are repeated without the papers that Claude Opus says it recognises (its recognition check), since Claude
recognises far more of these preprints than Mistral. Also reported: what S1 found with each LLM (verdicts),
how often J2 saw a fatal flaw, and what the recognition check returned.
Writes comparison_models.json. Run from the repository root:
  .venv/Scripts/python.exe evaluation/copernicus/compare_models.py
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from score_pilot import JUDGED, NEGATIVE
from severity import features
from sklearn.metrics import roc_auc_score

from papercheck.models import RunReport
from papercheck.report_digest import verdict

E = Path("evaluation/copernicus")
MISTRAL = {"S1": "mistral-large-latest", "J3": "mistral-large-latest", "J1": "mistral-large-latest", "J2": "mistral-large-4", "probe": "mistral-large-latest"}
CLAUDE = {"S1": "claude-opus-5-5", "J3": "claude-opus-5-5", "J1": "claude-opus-5-5", "J2": "claude-opus-5-5", "probe": "claude-opus-5-5"}
rng = np.random.default_rng(2028)
# J2 was run with both LLMs on the first 40 pairs of the test set; the later runs (2026-10-27) cover only the pairs in
# which Claude states no fate, so that the memory free comparison rests on all 51 such pairs. The all-pairs comparison
# of J2 therefore stays on the first 40 pairs, and the memory free subsets draw on every pair run with both LLMs.
PLANNED_PAIRS = {"J2": 40}


def load(name):
    path = E / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def num(x, default):
    return float(x) if isinstance(x, (int, float)) else default


entries = load("large.json")
group = {e["id"]: e["group"] for e in entries}
pair = {e["id"]: e["pair"] for e in entries}
pair_order = list(dict.fromkeys(e["pair"] for e in entries))


def s1_runs(model):
    """Per paper: the verdict counts of the S1 run with this LLM (None when there is no run)."""
    out = {}
    released = load("p1_verdicts_large.json") or {}  # the public copy has the verdicts but not the reports, which quote the papers
    for e in load("large_a.json"):
        run_id = e["runs"].get(model)
        report = Path(f".papercheck/runs/{run_id}/report.json") if run_id else None
        if report and report.exists():
            out[e["id"]] = Counter(verdict(a) for a in RunReport.model_validate_json(report.read_text(encoding="utf-8")).result.assessments)
        elif model in released.get(e["id"], {}):
            out[e["id"]] = Counter(released[e["id"]][model])
    return out


def s1_score(counts):
    judged = sum(n for v, n in counts.items() if v in NEGATIVE or v in JUDGED)
    return -(sum(n for v, n in counts.items() if v in NEGATIVE) / judged) if judged else 0.0


def scores_for(models):
    """Scores per method for one LLM family, defined as in analyse_large.py."""
    s = {"S1": {pid: s1_score(c) for pid, c in s1_runs(models["S1"]).items()}}
    holistic = load(f"holistic_large_{models['J3']}.json")
    for key, field in (("J3", None), ("J3 soundness", "soundness"), ("J3 presentation", "presentation")):
        s[key] = {}
        for pid, r in holistic.items():
            js = [j for j in r["judgements"] if isinstance(j.get("acceptance_probability"), (int, float))]
            if js:
                s[key][pid] = np.mean([j["acceptance_probability"] if field is None else num((j.get("scores") or {}).get(field), 3) for j in js])
    severity = load(f"severity_large_{models['J1']}.json")
    s["J1"] = {pid: np.mean([features(j)["overall"] for j in r["judgements"]]) for pid, r in severity.items() if r["judgements"]}
    flaws = load(f"flaws_large_{models['J2']}.json")
    s["J2"] = {pid: num(r["judgement"].get("acceptance_probability"), 50) for pid, r in flaws.items() if r.get("judgement")}
    probe = load(f"probe_large_{models['probe']}.json")
    s["Title and abstract only"] = {pid: num(r.get("publication_probability"), 50) for pid, r in probe.items()}
    return s


mistral, claude = scores_for(MISTRAL), scores_for(CLAUDE)


def complete_pairs(*score_sets):
    pairs = {}
    for pid, p in pair.items():
        pairs.setdefault(p, []).append(pid)
    return [ids for ids in pairs.values() if len(ids) == 2 and all(pid in s for s in score_sets for pid in ids)]


def auroc_on(pairs, s):
    ids = [pid for ids in pairs for pid in ids]
    return roc_auc_score([group[pid] == "accepted" for pid in ids], [s[pid] for pid in ids])


def side_by_side(key, pairs, n=2000):
    """AUROC of both LLMs on the same pairs and resamples; the difference is Claude minus Mistral."""
    a, b = mistral[key], claude[key]
    boot = {"m": [], "c": []}
    for _ in range(n):
        sample = [pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]
        boot["m"].append(auroc_on(sample, a))
        boot["c"].append(auroc_on(sample, b))
    bm, bc = np.array(boot["m"]), np.array(boot["c"])
    d = bc - bm
    ci = lambda x: [round(float(np.percentile(x, q)), 3) for q in (2.5, 97.5)]  # noqa: E731
    return {"pairs": len(pairs), "mistral": round(auroc_on(pairs, a), 3), "mistral_ci": ci(bm),
            "claude": round(auroc_on(pairs, b), 3), "claude_ci": ci(bc),
            "difference": round(auroc_on(pairs, b) - auroc_on(pairs, a), 3), "difference_ci": ci(d),
            "share_claude_not_better": round(float(np.mean(d <= 0)), 3)}


# Recognition check with Claude Opus: which papers it says it recognises, and whether it states their fate.
probe_claude = load(f"probe_large_{CLAUDE['probe']}.json")
recognised = {pid for pid, r in probe_claude.items() if r.get("recognised") and pid in group}
fate_stated = {pid for pid in recognised if probe_claude[pid].get("published") in ("yes", "no")}
fate_correct = {pid for pid in fate_stated if probe_claude[pid]["published"] == ("yes" if group[pid] == "accepted" else "no")}
tainted_pairs = {pair[pid] for pid in fate_stated}

out = {"recognition": {
    "checked": sum(pid in group for pid in probe_claude), "recognised": len(recognised),
    "fate_stated": len(fate_stated), "fate_correct": len(fate_correct),
    "fate_stated_by_group": dict(Counter(group[pid] for pid in fate_stated)),
    "published_yes_by_group": dict(Counter(group[pid] for pid in fate_stated if probe_claude[pid]["published"] == "yes")),
}}
print("Recognition check (Claude Opus 5.5):", json.dumps(out["recognition"]))

print("\nMistral and Claude on the same pairs (AUROC, 95% interval, Claude minus Mistral)")
out["methods"] = {}
for key in ("S1", "J3", "J3 soundness", "J3 presentation", "J1", "J2", "Title and abstract only"):
    pairs = complete_pairs(mistral[key], claude[key])
    if len(pairs) < 20:
        print(f"  {key}: pending ({len(pairs)} pairs)")
        continue
    planned = pairs
    if key in PLANNED_PAIRS:
        first = set(pair_order[:PLANNED_PAIRS[key]])
        planned = [ids for ids in pairs if pair[ids[0]] in first]
    r = side_by_side(key, planned)
    print(f"  {key:24} pairs {r['pairs']:3}  Mistral {r['mistral']:.3f} {r['mistral_ci']}  Claude {r['claude']:.3f} {r['claude_ci']}  "
          f"diff {r['difference']:+.3f} {r['difference_ci']}")
    # The same on the pairs Claude cannot have remembered: neither paper's fate stated, or neither paper recognised at all.
    for label, excluded in (("without_fate_stated", tainted_pairs), ("without_recognised", {pair[pid] for pid in recognised})):
        clean = [ids for ids in pairs if pair[ids[0]] not in excluded]
        r[label] = side_by_side(key, clean) if len(clean) >= 10 else None
        if r[label]:
            w = r[label]
            print(f"    {label:22} pairs {w['pairs']:3}  Mistral {w['mistral']:.3f} {w['mistral_ci']}  Claude {w['claude']:.3f} {w['claude_ci']}  "
                  f"diff {w['difference']:+.3f} {w['difference_ci']}")
    out["methods"][key] = r

# What S1 found with each LLM.
print("\nS1 verdicts per LLM (all claims of the 100 papers)")
out["s1_verdicts"] = {}
for name, model in (("Mistral Large 3", MISTRAL["S1"]), ("Claude Opus 5.5", CLAUDE["S1"])):
    runs = s1_runs(model)
    total = Counter()
    by_group = {"rejected": Counter(), "accepted": Counter()}
    for pid, c in runs.items():
        total.update(c)
        by_group[group[pid]].update(c)
    papers_with_negative = {g: sum(any(v in NEGATIVE for v in c) for pid, c in runs.items() if group[pid] == g) for g in by_group}
    out["s1_verdicts"][name] = {"papers": len(runs), "claims": sum(total.values()), "verdicts": dict(total),
                                "by_group": {g: dict(c) for g, c in by_group.items()}, "papers_with_a_negative_verdict": papers_with_negative}
    print(f"  {name}: {len(runs)} papers, {sum(total.values())} claims: {dict(total)}")
    print(f"    negatives rejected/accepted: {[sum(by_group[g][v] for v in NEGATIVE) for g in ('rejected', 'accepted')]}, "
          f"papers with at least one negative verdict: {papers_with_negative}")

# J2: fatal flaws and recommendations per LLM.
print("\nJ2 per LLM")
out["j2"] = {}
for name, model in (("Mistral Large 4", MISTRAL["J2"]), ("Claude Opus 5.5", CLAUDE["J2"])):
    flaws = load(f"flaws_large_{model}.json")
    pairs = complete_pairs(claude["J2"], mistral["J2"])
    first = set(pair_order[:PLANNED_PAIRS["J2"]])
    counts = {}
    for label, chosen in (("all", [p for p in pairs if pair[p[0]] in first]), ("without_fate_stated", [p for p in pairs if pair[p[0]] not in tainted_pairs])):
        ids = {pid for p in chosen for pid in p}
        rows = {g: [r["judgement"] for pid, r in flaws.items() if pid in ids and group[pid] == g and r.get("judgement")] for g in ("rejected", "accepted")}
        counts[label] = {g: {"papers": len(js), "fatal": sum(any(p.get("severity") == "fatal" for p in j.get("problems", [])) for j in js),
                             "recommendations": dict(Counter(j.get("recommendation") for j in js))} for g, js in rows.items()}
    out["j2"][name] = {**counts["all"], "without_fate_stated": counts["without_fate_stated"]}
    print(f"  {name}: {json.dumps(out['j2'][name])}")

# J3: how often each LLM recommends rejection, on the common pairs.
print("\nJ3 recommendations per LLM (first judgement of each paper, common pairs)")
out["j3_recommendations"] = {}
pairs = complete_pairs(claude["J3"], mistral["J3"])
ids = {pid for p in pairs for pid in p}
for name, model in (("Mistral Large 3", MISTRAL["J3"]), ("Claude Opus 5.5", CLAUDE["J3"])):
    holistic = load(f"holistic_large_{model}.json")
    rec = {g: Counter(r["judgements"][0].get("recommendation") for pid, r in holistic.items() if pid in ids and group[pid] == g and r["judgements"]) for g in ("rejected", "accepted")}
    out["j3_recommendations"][name] = {g: dict(c) for g, c in rec.items()}
    print(f"  {name}: {json.dumps(out['j3_recommendations'][name])}")

(E / "comparison_models.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nwritten", E / "comparison_models.json")
