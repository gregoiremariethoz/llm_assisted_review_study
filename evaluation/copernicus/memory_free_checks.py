"""The references without LLM judgement on the pairs in which Claude states the fate of neither paper (exploratory,
added after the comparison of the two LLMs): the text features and the referees' recommendations on the same pairs
as J3 with both LLMs, the paired differences, and the agreement of each LLM's J3 with the referees.
When referees_large_claude-code.json exists (the reports of these papers reread by Claude Opus 5.5 in Claude Code,
claude_code_runs.py), the referee references and the agreement are computed with that reading as well.
Writes memory_free_checks.json. Run from the repository root:
  .venv/Scripts/python.exe evaluation/copernicus/memory_free_checks.py
"""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

E = Path("evaluation/copernicus")
N = 2000
ORDER = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}


def load(name):
    return json.loads((E / name).read_text(encoding="utf-8"))


entries = load("large.json")
group = {e["id"]: e["group"] for e in entries}
pair = {e["id"]: e["pair"] for e in entries}


def j3(model):
    out = {}
    for pid, r in load(f"holistic_large_{model}.json").items():
        js = [j for j in r["judgements"] if isinstance(j.get("acceptance_probability"), (int, float))]
        if js:
            out[pid] = float(np.mean([j["acceptance_probability"] for j in js]))
    return out


scores = {"J3 Mistral": j3("mistral-large-latest"), "J3 Claude": j3("claude-opus-5-5")}

# The other methods run with both LLMs on these pairs, scored as in compare_models.py: J1 by the overall severity, J2 and B2 by
# the stated probability of publication. The Claude runs made in Claude Code (claude_code_runs.py) complete the API runs.
from severity import features  # noqa: E402


def merged(*names):
    out = {}
    for name in names:
        if (E / name).exists():
            out.update(load(name))
    return out


def num(value, default):
    return float(value) if isinstance(value, (int, float)) else default


def j1(*names):
    return {pid: float(np.mean([features(j)["overall"] for j in r["judgements"]])) for pid, r in merged(*names).items() if r.get("judgements")}


def j2(*names):
    return {pid: num(r["judgement"].get("acceptance_probability"), 50.0) for pid, r in merged(*names).items() if r.get("judgement")}


def b2(*names):
    return {pid: num(r.get("publication_probability"), 50.0) for pid, r in merged(*names).items() if pid in group}


FLAWS = {"J2 Mistral": ("flaws_large_mistral-large-4.json",), "J2 Claude": ("flaws_large_claude-opus-5-5.json", "flaws_large_claude-code.json")}
scores.update({"J1 Mistral": j1("severity_large_mistral-large-latest.json"), "J1 Claude": j1("severity_large_claude-opus-5-5.json", "severity_large_claude-code.json"),
               "J2 Mistral": j2(*FLAWS["J2 Mistral"]), "J2 Claude": j2(*FLAWS["J2 Claude"]),
               "B2 Mistral": b2("probe_large_mistral-large-latest.json"), "B2 Claude": b2("probe_large_claude-opus-5-5.json", "probe_large_claude-code.json")})
# Whether J2 reported a fatal flaw, for the counts by group on these pairs.
fatal = {key: {pid: any(p.get("severity") == "fatal" for p in r["judgement"].get("problems") or []) for pid, r in merged(*names).items() if r.get("judgement")}
         for key, names in FLAWS.items()}

# Text features, as in analyse_large.py: fitted by cross validation within the test set (the preregistered baseline)
# and, as also reported in the paper, trained on the development set and applied to the test set.
test, dev = load("surface_features_large.json"), load("surface_features.json")
names = [k for k in test[0] if k not in ("id", "group")]
X = np.array([[row[k] for k in names] for row in test])
y = np.array([row["group"] == "accepted" for row in test], dtype=int)
regression = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))  # noqa: E731
predicted = np.mean([cross_val_predict(regression(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]
                     for s in range(20)], axis=0)
scores["Text features"] = {row["id"]: float(v) for row, v in zip(test, predicted, strict=True)}
Xd = np.array([[row[k] for k in names] for row in dev])
yd = np.array([row["group"] == "accepted" for row in dev], dtype=int)
scores["Text features, trained on the development set"] = {row["id"]: float(v) for row, v in zip(test, regression().fit(Xd, yd).predict_proba(X)[:, 1], strict=True)}


def read_reports(name):
    """The referees' recommendations of one reading (referees.py or claude_code_runs.py), one value per readable report."""
    found = {pid: [(ORDER[x["recommendation"]], bool(x.get("explicit"))) for x in r["referees"].values() if x.get("recommendation") in ORDER]
             for pid, r in load(name).items() if pid in group}
    return {pid: v for pid, v in found.items() if v}


reports = read_reports("referees_large.json")

# The recommendation of J3 (first judgement of each paper) on the referees' scale, for the like for like agreement reported in
# the paper (Section 4.6); the agreement of the stated probability is given as well.
for name, model in (("J3 Claude", "claude-opus-5-5"), ("J3 Mistral", "mistral-large-latest")):
    scores[f"{name} recommendation"] = {pid: ORDER[r["judgements"][0]["recommendation"]] for pid, r in load(f"holistic_large_{model}.json").items()
                                        if r["judgements"] and r["judgements"][0].get("recommendation") in ORDER}

# The pairs: J3 run with both LLMs and Claude states the fate of neither paper (the recognition check, as in compare_models.py).
probe = load("probe_large_claude-opus-5-5.json")
fate_stated = {pid for pid, r in probe.items() if pid in group and r.get("recognised") and r.get("published") in ("yes", "no")}
tainted = {pair[pid] for pid in fate_stated}
by_pair = {}
for pid, p in pair.items():
    by_pair.setdefault(p, []).append(pid)
clean = [ids for p, ids in by_pair.items() if len(ids) == 2 and p not in tainted and all(pid in scores["J3 Mistral"] and pid in scores["J3 Claude"] for pid in ids)]
pairs = [ids for ids in clean if all(pid in reports and pid in scores["Text features"] for pid in ids)]
print(f"{len(clean)} pairs in which Claude states the fate of neither paper and J3 ran with both LLMs, {len(pairs)} with referee reports for both papers")

KEYS = ["J3 Claude", "J3 Mistral", "J1 Claude", "J1 Mistral", "J2 Claude", "J2 Mistral", "B2 Claude", "B2 Mistral",
        "Text features", "Text features, trained on the development set",
        "Referees, one report", "Referees, mean of a paper's reports", "Referees, explicit recommendations"]
# The verdict as given (the recommendation "reject"), for J3 and for the referees of the same reading.
VERDICT_KEYS = ["J3 Claude recommendation", "J3 Mistral recommendation", "Referees, one report", "Referees, any report"]
VERDICT_DIFFERENCES = (("J3 Claude recommendation", "Referees, one report"), ("J3 Claude recommendation", "Referees, any report"))
DIFFERENCES = (("J3 Claude", "Text features"), ("J3 Claude", "Text features, trained on the development set"), ("J3 Claude", "Referees, one report"),
               ("J3 Claude", "Referees, mean of a paper's reports"), ("J3 Mistral", "Text features"), ("J3 Mistral", "Referees, one report"),
               ("J3 Claude", "J3 Mistral"), ("J1 Claude", "J1 Mistral"), ("J2 Claude", "J2 Mistral"), ("B2 Claude", "B2 Mistral"),
               ("J3 Claude", "B2 Claude"), ("J3 Mistral", "B2 Mistral"), ("J3 Claude", "J2 Claude"), ("J2 Claude", "Referees, one report"),
               ("J1 Claude", "Text features"), ("J2 Claude", "Text features"), ("B2 Claude", "Text features"))
ci = lambda x: [round(float(np.nanpercentile(x, q)), 3) for q in (2.5, 97.5)]  # noqa: E731


def evaluate(pairs, reports, seed):
    """AUROC of every reference and of J3 on these pairs, the paired differences, and the agreement with the referees of this reading."""
    rng = np.random.default_rng(seed)
    mean_report = {pid: float(np.mean([r for r, _ in v])) for pid, v in reports.items()}

    def points(sample, key):
        ys, ss = [], []
        for pid in (pid for ids in sample for pid in ids):
            if key == "Referees, one report":
                values = [r for r, _ in reports[pid]]
            elif key == "Referees, explicit recommendations":
                values = [r for r, said in reports[pid] if said]
            elif key == "Referees, mean of a paper's reports":
                values = [mean_report[pid]]
            else:
                values = [scores[key][pid]] if pid in scores[key] else []  # a method not run on this paper adds no point
            ys += [group[pid] == "accepted"] * len(values)
            ss += values
        return ys, ss

    def auc(sample, key):
        ys, ss = points(sample, key)
        return roc_auc_score(ys, ss) if len(set(ys)) == 2 else np.nan

    est = {k: auc(pairs, k) for k in KEYS}
    boot = {k: [] for k in KEYS}
    for _ in range(N):
        sample = [pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]
        for k in KEYS:
            boot[k].append(auc(sample, k))
    boot = {k: np.array(v) for k, v in boot.items()}
    out = {"auroc": {}, "differences": {}, "agreement": {}}
    print("\nAUROC on these pairs (95% interval from resampled pairs)")
    for k in KEYS:
        n = len(points(pairs, k)[0])
        out["auroc"][k] = {"auroc": round(float(est[k]), 3), "ci": ci(boot[k]), "scores": n}
        print(f"  {k:48} {est[k]:.3f} {ci(boot[k])}  (scores {n})")
    # J2: the papers of these pairs in which a fatal flaw was reported, by group.
    out["fatal_flaws"] = {}
    for key, flags in fatal.items():
        counts = {g: {"papers": sum(1 for ids in pairs for pid in ids if group[pid] == g and pid in flags),
                      "fatal": sum(1 for ids in pairs for pid in ids if group[pid] == g and flags.get(pid))} for g in ("rejected", "accepted")}
        out["fatal_flaws"][key] = counts
        print(f"  {key} fatal flaw reported: " + ", ".join(f"{g} {c['fatal']} of {c['papers']}" for g, c in counts.items()))
    print("\nPaired differences on the same resamples")
    for a, b in DIFFERENCES:
        d = boot[a] - boot[b]
        out["differences"][f"{a} minus {b}"] = {"difference": round(float(est[a] - est[b]), 3), "ci": ci(d), "share_not_better": round(float(np.nanmean(d <= 0)), 3)}
        print(f"  {a} minus {b}: {est[a] - est[b]:+.3f} {ci(d)}  share <= 0: {np.nanmean(d <= 0):.3f}")

    def agreement(papers, key):
        """Rank correlation between a J3 score and each referee's recommendation (one point per report)."""
        xs, ys = zip(*[(scores[key][pid], r) for pid in papers if pid in scores[key] for r, _ in reports[pid]], strict=True)
        return float(spearmanr(xs, ys).correlation), len(xs)

    def two_referees(papers):
        pts = [(a[0], b[0]) for pid in papers for a, b in itertools.combinations(reports[pid], 2)]
        return float(spearmanr(*zip(*pts, strict=True)).correlation), len(pts)

    papers = [pid for ids in pairs for pid in ids]
    print("\nAgreement with the referees (Spearman rank correlation, one point per report)")
    for label, chosen in (("memory free pairs", papers), ("all test set papers with the score", None)):
        out["agreement"][label] = {}
        for key in ("J3 Claude recommendation", "J3 Mistral recommendation", "J3 Claude", "J3 Mistral"):
            ps = chosen if chosen is not None else [pid for pid in reports if pid in scores[key]]
            rho, n = agreement(ps, key)
            out["agreement"][label][key] = {"rho": round(rho, 3), "reports": n, "papers": len(ps)}
            if chosen is not None:
                b = [agreement([pid for i in rng.integers(0, len(pairs), len(pairs)) for pid in pairs[i]], key)[0] for _ in range(N)]
                out["agreement"][label][key]["ci"] = ci(np.array(b))
            print(f"  {label:38} {key:28} rho {rho:.3f} over {n} reports of {len(ps)} papers {out['agreement'][label][key].get('ci', '')}")
        ps = chosen if chosen is not None else list(reports)
        rho, n = two_referees(ps)
        out["agreement"][label]["two referees"] = {"rho": round(rho, 3), "pairs_of_reports": n, "papers": len(ps)}
        print(f"  {label:38} two referees  rho {rho:.3f} over {n} pairs of reports")

    # The verdict as given, which the AUROC and the rank correlation do not measure: the share of rejected and of accepted papers
    # that receive "reject" (one point per report for a single referee, one per paper otherwise), and the balanced accuracy, the
    # mean of the two correct shares (0.5 for no information). Computed last so that the earlier bootstrap draws are unchanged.
    def verdict_points(sample, key):
        rej, acc = [], []
        for pid in (pid for ids in sample for pid in ids):
            if key == "Referees, one report":
                values = [r == 0 for r, _ in reports[pid]]
            elif key == "Referees, any report":
                values = [any(r == 0 for r, _ in reports[pid])]
            else:
                values = [scores[key][pid] == 0] if pid in scores[key] else []
            (rej if group[pid] == "rejected" else acc).extend(values)
        return rej, acc

    def verdict(sample, key):
        rej, acc = verdict_points(sample, key)
        s, f = float(np.mean(rej)), float(np.mean(acc))
        return s, f, (s + 1 - f) / 2

    out["verdicts"] = {}
    bv = {}
    print("\nThe verdict as given: share of rejected / accepted papers recommended for rejection, and balanced accuracy")
    for key in VERDICT_KEYS:
        e = verdict(pairs, key)
        bv[key] = np.array([verdict([pairs[i] for i in rng.integers(0, len(pairs), len(pairs))], key) for _ in range(N)])
        rej, acc = verdict_points(pairs, key)
        out["verdicts"][key] = {"reject_share_rejected": round(e[0], 3), "ci_rejected": ci(bv[key][:, 0]),
                                "reject_share_accepted": round(e[1], 3), "ci_accepted": ci(bv[key][:, 1]),
                                "balanced_accuracy": round(e[2], 3), "ci_balanced": ci(bv[key][:, 2]), "n_rejected": len(rej), "n_accepted": len(acc)}
        print(f"  {key:30} rejected {e[0]:.2f} {ci(bv[key][:, 0])}  accepted {e[1]:.2f} {ci(bv[key][:, 1])}  balanced {e[2]:.2f} {ci(bv[key][:, 2])}  (n {len(rej)}, {len(acc)})")
    out["verdicts"]["differences"] = {}
    for a, b in VERDICT_DIFFERENCES:
        d = bv[a][:, 2] - bv[b][:, 2]
        est_d = out["verdicts"][a]["balanced_accuracy"] - out["verdicts"][b]["balanced_accuracy"]
        out["verdicts"]["differences"][f"{a} minus {b}"] = {"difference": round(float(est_d), 3), "ci": ci(d)}
        print(f"  balanced accuracy, {a} minus {b}: {est_d:+.3f} {ci(d)}")
    return out


out = {"pairs": len(pairs), "pairs_before_the_referee_condition": len(clean), **evaluate(pairs, reports, 2029)}

reread = E / "referees_large_claude-code.json"
if reread.exists():
    print("\n=== The same with the referee reports reread by Claude Opus 5.5 in Claude Code")
    alt = read_reports(reread.name)
    if all(pid in alt for ids in pairs for pid in ids):
        out["reread_by_claude"] = evaluate(pairs, alt, 2031)
        same = sum(ORDER[x["recommendation"]] == r for pid in alt for r, (x) in [])  # placeholder, replaced below
        a, b = load("referees_large.json"), load(reread.name)
        pairs_of_readings = [(ORDER[a[pid]["referees"][name]["recommendation"]], ORDER[b[pid]["referees"][name]["recommendation"]])
                             for pid in b for name in b[pid]["referees"] if a[pid]["referees"].get(name, {}).get("recommendation") in ORDER]
        out["reread_by_claude"]["readers"] = {"reports": len(pairs_of_readings), "same_recommendation": sum(x == y for x, y in pairs_of_readings),
                                              "within_one_step": sum(abs(x - y) <= 1 for x, y in pairs_of_readings),
                                              "spearman": round(float(spearmanr(*zip(*pairs_of_readings, strict=True)).correlation), 3)}
        print("  the two readings:", out["reread_by_claude"]["readers"])
    else:
        print("  not every paper of the pairs has a reread report; skipped")

# The pairs judged by Claude Opus 5.5 in Claude Code (claude_code_runs.py): the other half of the test set, its own recognition
# check, J3 on the pairs in which it states the fate of neither paper. Reported alone and combined with the API pairs above.
code = E / "holistic_large_claude-code.json"
if code.exists() and (E / "probe_large_claude-code.json").exists():
    print("\n=== The pairs judged in Claude Code, and the two sets combined")
    probe2 = load("probe_large_claude-code.json")
    stated2 = {pid for pid, r in probe2.items() if pid in group and r.get("recognised") and r.get("published") in ("yes", "no")}
    tainted2 = {pair[pid] for pid in stated2}
    j3code = j3("claude-code")
    rec_code = {pid: ORDER[r["judgements"][0]["recommendation"]] for pid, r in load("holistic_large_claude-code.json").items()
                if r["judgements"] and r["judgements"][0].get("recommendation") in ORDER}
    pairs2 = [ids for p, ids in by_pair.items() if len(ids) == 2 and p not in tainted2
              and all(pid in j3code and pid in scores["J3 Mistral"] and pid in reports and pid in scores["Text features"] for pid in ids)]
    assert not (set(j3code) & set(scores["J3 Claude"])), "the two Claude runs must cover different papers"
    saved = scores["J3 Claude"], scores["J3 Claude recommendation"]
    scores["J3 Claude"] = {**saved[0], **j3code}
    scores["J3 Claude recommendation"] = {**saved[1], **rec_code}
    print(f"{len(pairs2)} pairs judged in Claude Code in which it states the fate of neither paper, with referee reports and text features")
    out["claude_code_pairs"] = {"pairs": len(pairs2), **evaluate(pairs2, reports, 2033)}
    print(f"\n--- combined: {len(pairs) + len(pairs2)} pairs")
    out["combined"] = {"pairs": len(pairs) + len(pairs2), "api_pairs": len(pairs), "claude_code_pairs": len(pairs2), **evaluate(pairs + pairs2, reports, 2035)}
    if reread.exists():
        alt = read_reports(reread.name)
        if all(pid in alt for ids in pairs + pairs2 for pid in ids):
            print("\n--- the Claude Code pairs and the combined pairs with the referee reports reread by Claude")
            out["claude_code_pairs"]["reread_by_claude"] = evaluate(pairs2, alt, 2037)
            print(f"\n--- combined, reread: {len(pairs) + len(pairs2)} pairs")
            out["combined"]["reread_by_claude"] = evaluate(pairs + pairs2, alt, 2039)
        else:
            print("  the reread does not cover every paper of the Claude Code pairs; skipped")
    scores["J3 Claude"], scores["J3 Claude recommendation"] = saved

(E / "memory_free_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nwritten", E / "memory_free_checks.json")
