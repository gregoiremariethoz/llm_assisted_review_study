"""The main concerns of J3 with both LLMs on the papers of the memory free pairs (Figure 6 of the paper), and their five scores.

"sample": draws the same number of concerns from each LLM on the 200 papers of the 100 memory free pairs (the API pairs and the
pairs judged in Claude Code, as in memory_free_checks.py), shuffles them and writes batches for a reader that is told neither
the LLM nor the decision, plus the manifest that maps the items back.
"score": reads the classification (evaluation/copernicus/claude_code/item6/out_XX.json), counts the types and the specificity by
LLM and by group, computes the five scores by LLM and by group on the same papers, and writes concerns_memory_free.json.
Run from the repository root:
  .venv/Scripts/python.exe evaluation/copernicus/concerns_memory_free.py sample <folder for the batches>
  .venv/Scripts/python.exe evaluation/copernicus/concerns_memory_free.py score
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

E = Path("evaluation/copernicus")
RAW = E / "claude_code" / "item6"
ORDER = {"reject", "major revision", "minor revision", "accept"}
TYPES = ["assumptions", "method_or_derivation_error", "data", "validation_or_evaluation", "generalisation_or_scope",
         "uncertainty_or_statistics", "novelty_or_significance", "presentation"]
CRITERIA = {"soundness": ["assumptions", "method_or_derivation_error", "data", "validation_or_evaluation"],
            "support of conclusions": ["generalisation_or_scope", "uncertainty_or_statistics"],
            "significance, novelty": ["novelty_or_significance"], "presentation": ["presentation"]}
SCORES = ["soundness", "support_of_conclusions", "significance", "novelty", "presentation"]
PER_LLM = 200
BATCH = 25


def load(name):
    return json.loads((E / name).read_text(encoding="utf-8"))


def memory_free_papers():
    """The papers of the 100 memory free pairs, with the Claude judgement of each (API or Claude Code)."""
    entries = load("large.json")
    group = {e["id"]: e["group"] for e in entries}
    pair = {e["id"]: e["pair"] for e in entries}
    by_pair = {}
    for pid, p in pair.items():
        by_pair.setdefault(p, []).append(pid)
    mistral = {pid: r for pid, r in load("holistic_large_mistral-large-latest.json").items()
               if any(isinstance(j.get("acceptance_probability"), (int, float)) for j in r["judgements"])}
    reports = {pid for pid, r in load("referees_large.json").items() if any(x.get("recommendation") in ORDER for x in r["referees"].values())}
    surface = {row["id"] for row in load("surface_features_large.json")}
    claude = {}
    for probe_name, holistic_name in (("probe_large_claude-opus-5-5.json", "holistic_large_claude-opus-5-5.json"),
                                      ("probe_large_claude-code.json", "holistic_large_claude-code.json")):
        probe, hol = load(probe_name), load(holistic_name)
        hol = {pid: r for pid, r in hol.items() if any(isinstance(j.get("acceptance_probability"), (int, float)) for j in r["judgements"])}
        stated = {pid for pid, r in probe.items() if pid in group and r.get("recognised") and r.get("published") in ("yes", "no")}
        tainted = {pair[pid] for pid in stated}
        for p, ids in by_pair.items():
            if len(ids) == 2 and p not in tainted and all(pid in hol and pid in mistral and pid in reports and pid in surface for pid in ids):
                for pid in ids:
                    claude[pid] = hol[pid]
    return group, mistral, claude


def concerns_of(record):
    """The main concerns of the first judgement, as short strings."""
    js = record["judgements"]
    return [str(c).strip() for c in (js[0].get("main_concerns") or []) if str(c).strip()] if js else []


def sample(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    group, mistral, claude = memory_free_papers()
    rng = random.Random(2041)
    items = []
    for llm, source in (("Mistral Large 3", mistral), ("Claude Opus 5.5", claude)):
        pool = [(llm, pid, k, c) for pid in sorted(claude) for k, c in enumerate(concerns_of(source[pid]))]
        chosen = rng.sample(pool, PER_LLM)
        print(f"{llm}: {len(pool)} concerns on {len(claude)} papers, {len(chosen)} sampled")
        items += chosen
    rng.shuffle(items)
    manifest = []
    for b in range(0, len(items), BATCH):
        batch = items[b:b + BATCH]
        lines = [f"=== Item {b + k + 1} ===\n{text}\n" for k, (_, _, _, text) in enumerate(batch)]
        (folder / f"batch_{b // BATCH + 1:02d}.txt").write_text("\n".join(lines), encoding="utf-8")
        manifest += [{"item": b + k + 1, "batch": b // BATCH + 1, "llm": llm, "paper": pid, "concern": kk} for k, (llm, pid, kk, _) in enumerate(batch)]
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(items)} items in {(len(items) + BATCH - 1) // BATCH} batches -> {folder}")


def score():
    group, mistral, claude = memory_free_papers()
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    by_item = {m["item"]: m for m in manifest}
    classified = {}
    for b in sorted({m["batch"] for m in manifest}):
        raw = (RAW / f"out_{b:02d}.json").read_text(encoding="utf-8-sig").strip()
        raw = raw.strip("`").removeprefix("json").strip()
        for a in json.loads(raw):
            classified[int(a["item"])] = a
    assert len(classified) == len(manifest), (len(classified), len(manifest))
    out = {"papers": len(claude), "sampled_per_llm": PER_LLM, "concerns": {}, "scores": {}}
    for llm in ("Mistral Large 3", "Claude Opus 5.5"):
        out["concerns"][llm] = {}
        for g in ("rejected", "accepted"):
            rows = [classified[m["item"]] for m in manifest if m["llm"] == llm and group[m["paper"]] == g]
            types = Counter(r.get("type") for r in rows)
            bad = sum(1 for t in types if t not in TYPES)
            n = len(rows)
            out["concerns"][llm][g] = {"n": n, "types": {t: types.get(t, 0) for t in TYPES}, "unknown_type": bad,
                                      "criteria": {c: sum(types.get(t, 0) for t in ts) for c, ts in CRITERIA.items()},
                                      "specific": sum(1 for r in rows if r.get("specificity") == "specific")}
            print(f"{llm:16} {g:8} n {n:3} specific {out['concerns'][llm][g]['specific']:3} criteria {out['concerns'][llm][g]['criteria']}")
    for llm, source in (("Mistral Large 3", mistral), ("Claude Opus 5.5", claude)):
        out["scores"][llm] = {}
        for s in SCORES:
            out["scores"][llm][s] = {}
            for g in ("rejected", "accepted"):
                vals = [float(v) for pid in claude if group[pid] == g for j in source[pid]["judgements"][:1]
                        for v in [(j.get("scores") or {}).get(s)] if isinstance(v, (int, float))]
                out["scores"][llm][s][g] = [round(float(np.mean(vals)), 3), round(float(np.std(vals) / np.sqrt(len(vals))), 4), len(vals)]
        print(f"{llm:16} scores rejected/accepted: " + ", ".join(f"{s} {out['scores'][llm][s]['rejected'][0]:.2f}/{out['scores'][llm][s]['accepted'][0]:.2f}" for s in SCORES))
    (E / "concerns_memory_free.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", E / "concerns_memory_free.json")


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(sys.argv[2])
    else:
        score()
