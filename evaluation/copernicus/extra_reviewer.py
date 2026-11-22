"""Claude J3 as one more referee on the memory-free pairs (exploratory, added on 6 November 2026 for Section 4 of the paper):
what changes in the pooled recommendation and under simple editorial rules when the recommendation of J3 is added to those of
the referees (reread by Claude Opus 5.5 in Claude Code, referees_large_claude-code.json). Writes extra_reviewer.json.
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/extra_reviewer.py"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

E = Path("evaluation/copernicus")
ORDER = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}
N = 2000


def load(name):
    return json.loads((E / name).read_text(encoding="utf-8"))


large = {e["id"]: e for e in load("large.json")}
ref = load("referees_large_claude-code.json")
papers = sorted(ref)
by_pair = {}
for pid in papers:
    by_pair.setdefault(large[pid]["pair"], []).append(pid)
pairs = [ids for ids in by_pair.values() if len(ids) == 2]
group = {pid: large[pid]["group"] for pid in papers}
reports = {pid: [ORDER[x["recommendation"]] for x in ref[pid]["referees"].values() if x.get("recommendation") in ORDER] for pid in papers}


def j3(name):
    out = {}
    for pid, r in load(name).items():
        js = [j for j in r["judgements"] if j.get("recommendation") in ORDER]
        if pid in group and js:
            out[pid] = float(np.mean([ORDER[j["recommendation"]] for j in js]))
    return out


claude = {**j3("holistic_large_claude-opus-5-5.json"), **j3("holistic_large_claude-code.json")}
mistral = j3("holistic_large_mistral-large-latest.json")
assert all(pid in claude and pid in mistral for pid in papers), "J3 missing for some papers"
rng = np.random.default_rng(2043)
boots = [[pairs[i] for i in rng.integers(0, len(pairs), len(pairs))] for _ in range(N)]


def auc(sample, score):
    return roc_auc_score([group[p] == "accepted" for ids in sample for p in ids], [score[p] for ids in sample for p in ids])


def ci(v):
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


scores = {"referees": {p: float(np.mean(reports[p])) for p in papers},
          "referees + Claude": {p: float(np.mean(reports[p] + [claude[p]])) for p in papers},
          "referees + Mistral": {p: float(np.mean(reports[p] + [mistral[p]])) for p in papers},
          "Claude alone": {p: claude[p] for p in papers}}
boot = {k: np.array([auc(b, s) for b in boots]) for k, s in scores.items()}
out = {"pairs": len(pairs), "papers": len(papers), "reports": sum(len(reports[p]) for p in papers),
       "claude_recommendations": {name: sum(int(round(claude[p])) == v for p in papers) for name, v in ORDER.items()},
       "referee_recommendations": {name: sum(r == v for p in papers for r in reports[p]) for name, v in ORDER.items()},
       "auroc": {k: {"auroc": round(auc(pairs, s), 3), "ci": ci(boot[k])} for k, s in scores.items()},
       "differences": {f"{a} minus referees": {"difference": round(auc(pairs, scores[a]) - auc(pairs, scores["referees"]), 3), "ci": ci(boot[a] - boot["referees"])}
                       for a in ("referees + Claude", "referees + Mistral")}}

# Editorial rules applied to the opinions of a paper (its referees, with or without J3 as one more opinion).
RULES = {"any opinion is reject": lambda op: any(o == 0 for o in op),
         "mean of opinions below major revision": lambda op: float(np.mean(op)) < 1,
         "majority of opinions is reject": lambda op: sum(o == 0 for o in op) * 2 > len(op)}
out["rules"] = {}
for label, rule in RULES.items():
    out["rules"][label] = {}
    base = {p: rule(reports[p]) for p in papers}
    for who, extra in (("referees", lambda p: []), ("referees + Claude", lambda p: [int(round(claude[p]))]), ("referees + Mistral", lambda p: [int(round(mistral[p]))])):
        flags = {p: rule(reports[p] + extra(p)) for p in papers}
        s = float(np.mean([flags[p] for p in papers if group[p] == "rejected"]))
        f = float(np.mean([flags[p] for p in papers if group[p] == "accepted"]))
        entry = {"flagged_rejected": round(s, 3), "flagged_accepted": round(f, 3), "balanced_accuracy": round((s + 1 - f) / 2, 3)}
        if who != "referees":
            entry["flips"] = {"rejected_newly_flagged": sum(flags[p] and not base[p] for p in papers if group[p] == "rejected"),
                              "rejected_unflagged": sum(not flags[p] and base[p] for p in papers if group[p] == "rejected"),
                              "accepted_newly_flagged": sum(flags[p] and not base[p] for p in papers if group[p] == "accepted"),
                              "accepted_unflagged": sum(not flags[p] and base[p] for p in papers if group[p] == "accepted")}
        out["rules"][label][who] = entry

split = [p for p in papers if any(o == 0 for o in reports[p]) and not all(o == 0 for o in reports[p])]
single = [p for p in papers if len(reports[p]) == 1]
none = [p for p in papers if all(o > 0 for o in reports[p])]
out["split_referees"] = {g: {"papers": sum(group[p] == g for p in split), "claude_reject": sum(int(round(claude[p])) == 0 for p in split if group[p] == g)} for g in ("rejected", "accepted")}
out["single_referee"] = {g: {"papers": sum(group[p] == g for p in single), "claude_agrees": sum(int(round(claude[p])) == reports[p][0] for p in single if group[p] == g),
                             "claude_harsher": sum(int(round(claude[p])) < reports[p][0] for p in single if group[p] == g)} for g in ("rejected", "accepted")}
out["no_referee_reject"] = {g: {"papers": sum(group[p] == g for p in none), "claude_reject": sum(int(round(claude[p])) == 0 for p in none if group[p] == g)} for g in ("rejected", "accepted")}
(E / "extra_reviewer.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("auroc", "differences", "split_referees", "single_referee", "no_referee_reject")}, indent=1))
for label, r in out["rules"].items():
    print(label, {k: (v["balanced_accuracy"], v.get("flips")) for k, v in r.items()})
print("written", E / "extra_reviewer.json")
