"""Claude J3 replacing one referee instead of coming in addition (exploratory, 6 November 2026, the user's question): on the
memory-free pairs, the pooled recommendation and the simple editorial rules of extra_reviewer.py when one referee of each paper,
chosen at random, is replaced by the recommendation of J3, against the referees alone, the referees minus one and the referees
plus J3. The referee to replace is drawn at random (point estimates averaged over 200 draws, intervals from 2,000 pair resamples
with a fresh draw each); the harshest and the most lenient referee replaced give the two bounds. Opus 5.5 on the 100 pairs, then
Fable 5.1 on the pairs it judged, with Opus on the same pairs, and Mistral Large 3 on the 100 pairs (added on 18 November 2026
for the single figure of Section 4.8; the other blocks are unchanged). Writes replace_reviewer.json.
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/replace_reviewer.py"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

E = Path("evaluation/copernicus")
ORDER = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}
N_BOOT, N_DRAWS = 2000, 200
RULES = {"any opinion is reject": lambda op: any(o == 0 for o in op),
         "mean of opinions below major revision": lambda op: float(np.mean(op)) < 1,
         "majority of opinions is reject": lambda op: sum(o == 0 for o in op) * 2 > len(op)}
RANDOM = ("one referee fewer", "one referee replaced by LLM", "one referee alone")


def load(name):
    return json.loads((E / name).read_text(encoding="utf-8"))


large = {e["id"]: e for e in load("large.json")}
ref = load("referees_large_claude-code.json")
group = {pid: large[pid]["group"] for pid in ref}
reports = {pid: [ORDER[x["recommendation"]] for x in ref[pid]["referees"].values() if x.get("recommendation") in ORDER] for pid in ref}


def j3(*names):
    """The recommendation of J3 on the 0 to 3 scale (mean over a paper's judgements), from one or more files."""
    out = {}
    for name in names:
        for pid, r in load(name).items():
            js = [j for j in r["judgements"] if j.get("recommendation") in ORDER]
            if pid in group and js:
                out[pid] = float(np.mean([ORDER[j["recommendation"]] for j in js]))
    return out


def pairs_of(papers):
    by_pair = {}
    for pid in papers:
        by_pair.setdefault(large[pid]["pair"], []).append(pid)
    return [ids for ids in by_pair.values() if len(ids) == 2]


def opinions(p, llm, scenario, draw):
    """The opinions pooled for paper p under a scenario; draw[p] is the referee chosen at random."""
    r = reports[p]
    i = draw[p]
    if scenario == "referees":
        return r
    if scenario == "referees + LLM":
        return r + [llm[p]]
    if scenario == "LLM alone":
        return [llm[p]]
    if scenario == "one referee alone":
        return [r[i]]
    if scenario == "one referee fewer":
        return r[:i] + r[i + 1:]
    if scenario == "one referee replaced by LLM":
        return r[:i] + r[i + 1:] + [llm[p]]
    if scenario == "harshest referee replaced by LLM":
        j = int(np.argmin(r))
        return r[:j] + r[j + 1:] + [llm[p]]
    if scenario == "most lenient referee replaced by LLM":
        j = int(np.argmax(r))
        return r[:j] + r[j + 1:] + [llm[p]]
    raise ValueError(scenario)


def analyse(pairs, llm, seed):
    """Every scenario on these pairs. 'one referee fewer' needs two reports per paper, so it is computed on the pairs whose
    two papers have at least two reports, with the other scenarios repeated on that subset for comparison."""
    rng = np.random.default_rng(seed)
    papers = [p for ids in pairs for p in ids]
    multi = [ids for ids in pairs if all(len(reports[p]) >= 2 for p in ids)]

    def new_draw():
        return {p: int(rng.integers(0, len(reports[p]))) for p in papers}

    def auc(sample, scenario, draw):
        ys = [group[p] == "accepted" for ids in sample for p in ids]
        ss = [float(np.mean(opinions(p, llm, scenario, draw))) for ids in sample for p in ids]
        return float(roc_auc_score(ys, ss))

    def ci(v):
        return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]

    def block(sample, scenarios):
        draws = [new_draw() for _ in range(N_DRAWS)]
        point = {s: float(np.mean([auc(sample, s, d) for d in (draws if s in RANDOM else draws[:1])])) for s in scenarios}
        boots = []
        for _ in range(N_BOOT):
            resample = [sample[i] for i in rng.integers(0, len(sample), len(sample))]
            d = new_draw()
            boots.append({s: auc(resample, s, d) for s in scenarios})
        b = {s: np.array([x[s] for x in boots]) for s in scenarios}
        out = {"pairs": len(sample),
               "auroc": {s: {"auroc": round(point[s], 3), "ci": ci(b[s])} for s in scenarios},
               "differences": {f"{s} minus referees": {"difference": round(point[s] - point["referees"], 3), "ci": ci(b[s] - b["referees"])}
                               for s in scenarios if s != "referees"}}
        # Editorial rules: the fraction of papers flagged in each group (averaged over the draws for the random scenarios).
        out["rules"] = {}
        for label, rule in RULES.items():
            out["rules"][label] = {}
            for s in scenarios:
                if s in ("one referee alone", "LLM alone"):
                    continue
                flagged = {g: [] for g in ("rejected", "accepted")}
                for d in (draws if s in RANDOM else draws[:1]):
                    for g in flagged:
                        flagged[g].append(float(np.mean([rule([int(round(o)) for o in opinions(p, llm, s, d)]) for ids in sample for p in ids if group[p] == g])))
                fr, fa = float(np.mean(flagged["rejected"])), float(np.mean(flagged["accepted"]))
                out["rules"][label][s] = {"flagged_rejected": round(fr, 3), "flagged_accepted": round(fa, 3), "balanced_accuracy": round((fr + 1 - fa) / 2, 3)}
        return out

    main = ["referees", "referees + LLM", "one referee replaced by LLM", "harshest referee replaced by LLM", "most lenient referee replaced by LLM",
            "one referee alone", "LLM alone"]
    return {"papers": len(papers), "reports": sum(len(reports[p]) for p in papers),
            "papers_with_one_report": sum(len(reports[p]) == 1 for p in papers),
            "all_pairs": block(pairs, main),
            "pairs_with_two_or_more_reports_per_paper": block(multi, ["referees", "one referee fewer", "one referee replaced by LLM", "referees + LLM"])}


def show(title, res):
    print(f"\n{title}: {res['papers']} papers, {res['reports']} reports, {res['papers_with_one_report']} papers with one report")
    for name, b in (("all pairs", res["all_pairs"]), ("pairs with two or more reports per paper", res["pairs_with_two_or_more_reports_per_paper"])):
        print(f"  [{name}: {b['pairs']} pairs]")
        for s, v in b["auroc"].items():
            d = b["differences"].get(f"{s} minus referees")
            print(f"    {s:38} AUROC {v['auroc']:.3f} {v['ci']}" + (f"   vs referees {d['difference']:+.3f} {d['ci']}" if d else ""))
        for label, r in b["rules"].items():
            print(f"    {label}: " + ", ".join(f"{s} {v['balanced_accuracy']:.3f} (flagged {v['flagged_rejected']:.2f}/{v['flagged_accepted']:.2f})" for s, v in r.items()))


opus = j3("holistic_large_claude-opus-5-5.json", "holistic_large_claude-code.json")
fable = j3("holistic_large_claude-fable-5-1.json")
mistral = j3("holistic_large_mistral-large-latest.json")
pairs100 = pairs_of([p for p in ref if p in opus])
pairs_fable = pairs_of([p for p in ref if p in fable])
out = {"opus_100_pairs": analyse(pairs100, opus, 2047),
       "fable_on_its_pairs": analyse(pairs_fable, fable, 2049),
       "opus_on_fable_pairs": analyse(pairs_fable, opus, 2049),
       "mistral_100_pairs": analyse(pairs100, mistral, 2047)}
(E / "replace_reviewer.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
show("Opus 5.5 on the 100 memory-free pairs", out["opus_100_pairs"])
show("Fable 5.1 on the pairs it judged", out["fable_on_its_pairs"])
show("Opus 5.5 on the same pairs", out["opus_on_fable_pairs"])
show("Mistral Large 3 on the 100 memory-free pairs", out["mistral_100_pairs"])
print("written", E / "replace_reviewer.json")
