"""Leakage test by anonymised re-judgement (6 November 2026, the user's question "a small test to make sure there was no memory
leakage with the Claude models"): J3 with Claude Fable 5.1 through Claude Code subagents on 10 memory-free pairs (the fate of
neither paper stated by Fable) and, as a positive control, on 10 pairs whose two fates Fable stated correctly, each paper read
once as submitted and once anonymised (title and front matter withheld, back matter cut, author-year citations replaced by
"(ref.)", emails and URLs removed). If the judgement rests on the content, the memory-free papers barely move; the remembered
pairs show what memory does to a judgement, and the test is informative only if it detects that. Raw readings in
claude_code/item11 (papers.json, j3_orig/, j3_anon/); the as-submitted readings of the memory-free papers are those of
holistic_large_claude-fable-5-1.json. Writes anonymised_check.json.
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/anonymised_check.py"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

E = Path("evaluation/copernicus")
RAW = E / "claude_code" / "item11"
ORDER = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}
N = 2000


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


large = {e["id"]: e for e in load(E / "large.json")}
papers = load(RAW / "papers.json")
api = load(E / "holistic_large_claude-fable-5-1.json")


def reading(pid, which):
    if which == "original" and not (RAW / "j3_orig" / f"j3_{pid}.json").exists():
        return api[pid]["judgements"][0]
    return load(RAW / ("j3_orig" if which == "original" else "j3_anon") / f"j3_{pid}.json")


out = {"papers": len(papers), "design": "10 memory-free pairs and 10 remembered pairs, each paper read as submitted and anonymised, Fable 5.1 subagents"}
for which_set in ("clean", "remembered"):
    ids = [m["id"] for m in papers if m["set"] == which_set]
    by_pair = {}
    for pid in ids:
        by_pair.setdefault(large[pid]["pair"], []).append(pid)
    pairs = [p for p in by_pair.values() if len(p) == 2]
    group = {pid: large[pid]["group"] for pid in ids}
    prob = {w: {pid: float(reading(pid, w)["acceptance_probability"]) for pid in ids} for w in ("original", "anonymised")}
    rec = {w: {pid: reading(pid, w)["recommendation"] for pid in ids} for w in ("original", "anonymised")}

    def auc(sample, w, group=group, prob=prob):
        return float(roc_auc_score([group[p] == "accepted" for q in sample for p in q], [prob[w][p] for q in sample for p in q]))

    rng = np.random.default_rng(2057)
    boots = [[pairs[i] for i in rng.integers(0, len(pairs), len(pairs))] for _ in range(N)]
    b = {w: np.array([auc(s, w) for s in boots]) for w in prob}
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]  # noqa: E731
    ordered = {w: sum(prob[w][a] < prob[w][c] if group[a] == "rejected" else prob[w][c] < prob[w][a] for a, c in pairs) for w in prob}
    shifts = [prob["anonymised"][p] - prob["original"][p] for p in ids]
    block = {"pairs": len(pairs), "papers": len(ids),
             "auroc": {w: {"auroc": round(auc(pairs, w), 3), "ci": ci(b[w])} for w in prob},
             "auroc_difference_anonymised_minus_original": {"difference": round(auc(pairs, "anonymised") - auc(pairs, "original"), 3), "ci": ci(b["anonymised"] - b["original"])},
             "pairs_ordered_right": ordered,
             "mean_acceptance_probability": {w: {g: round(float(np.mean([prob[w][p] for p in ids if group[p] == g])), 1) for g in ("rejected", "accepted")} for w in prob},
             "shift_per_paper": {"mean": round(float(np.mean(shifts)), 1), "mean_absolute": round(float(np.mean(np.abs(shifts))), 1), "max_absolute": round(float(np.max(np.abs(shifts))), 1)},
             "spearman_original_vs_anonymised": round(float(spearmanr([prob["original"][p] for p in ids], [prob["anonymised"][p] for p in ids]).correlation), 3),
             "recommendation_changed": sum(rec["original"][p] != rec["anonymised"][p] for p in ids),
             "recommendations": {w: {r: sum(rec[w][p] == r for p in ids) for r in ORDER} for w in rec}}
    out[which_set] = block
(E / "anonymised_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for which_set in ("clean", "remembered"):
    b = out[which_set]
    print(f"{which_set}: {b['pairs']} pairs")
    for w in ("original", "anonymised"):
        print(f"  {w:10} AUROC {b['auroc'][w]['auroc']:.3f} {b['auroc'][w]['ci']}  ordered right {b['pairs_ordered_right'][w]}/{b['pairs']}  "
              f"mean probability rejected {b['mean_acceptance_probability'][w]['rejected']} accepted {b['mean_acceptance_probability'][w]['accepted']}  "
              f"recommendations {b['recommendations'][w]}")
    print(f"  anonymised minus original {b['auroc_difference_anonymised_minus_original']['difference']:+.3f} {b['auroc_difference_anonymised_minus_original']['ci']}; "
          f"shift per paper mean {b['shift_per_paper']['mean']:+.1f}, absolute {b['shift_per_paper']['mean_absolute']}, max {b['shift_per_paper']['max_absolute']}; "
          f"Spearman {b['spearman_original_vs_anonymised']}; recommendation changed for {b['recommendation_changed']} papers")
print("written", E / "anonymised_check.json")
