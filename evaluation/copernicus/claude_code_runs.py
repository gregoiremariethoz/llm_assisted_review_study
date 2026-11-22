"""Runs made with Claude Opus 5.5 inside Claude Code (subagents, 28 October 2026) instead of the API, after the Claude API budget
was spent. Each subagent read one batch file (reports, or titles and abstracts, or one manuscript) and wrote JSON; the raw answers
and the manifests that map them back to papers are kept in evaluation/copernicus/claude_code/. This script turns them into the
usual result files, with "-code" in the name so that they are never mixed with the API runs by accident:
  referees_large_claude-code.json   the referee reports of the papers in the memory free pairs, reread (item 4)
  probe_large_claude-code.json      the recognition check on the test set papers not run with Claude through the API (item 1)
  holistic_large_claude-code.json   J3 on the pairs of those papers in which Claude states the fate of neither (item 1)
  probe_claude-code.json, flaws_claude-code.json   the recognition check and J2 on the Table 1 papers of the development set (item 3)
  severity_large_claude-code.json, flaws_large_claude-code.json   J1 and J2 on the memory free pairs of the second half (item 8)
  structured_large_claude-code.json   P2 on the 48 memory free pairs that have P2 with Mistral (item 9, 6 and 7 November 2026)
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/claude_code_runs.py
"""

import json
import re
from pathlib import Path

E = Path("evaluation/copernicus")
RAW = E / "claude_code"
READER = "claude-opus-5-5 (Claude Code subagent)"
READER_FABLE = "claude-fable-5-1 (Claude Code subagent)"
ORDER = {"reject", "major revision", "minor revision", "accept"}


def load(path):
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", Path(path).read_text(encoding="utf-8-sig").strip())
    return json.loads(raw)


def groups(name):
    return {e["id"]: e["group"] for e in json.loads((E / name).read_text(encoding="utf-8"))}


def item4():
    """The referee reports reread: one answer per report, in the order of the manifests (item4: the papers of the API memory
    free pairs; item4b: the papers of the pairs judged in Claude Code)."""
    group = groups("large.json")
    out = {}
    for name in ("item4", "item4b"):
        folder = RAW / name
        if not (folder / "manifest.json").exists():
            continue
        manifest = load(folder / "manifest.json")
        per_batch = {}
        for m in manifest:
            per_batch.setdefault(m["batch"], []).append(m)
        for b, items in sorted(per_batch.items()):
            answers = load(folder / f"out_{b:02d}.json")
            assert len(answers) == len(items), (name, b, len(answers), len(items))
            for a, m in zip(answers, items, strict=True):
                assert a["recommendation"] in ORDER, (name, b, a)
                paper = out.setdefault(m["paper"], {"group": group[m["paper"]], "reader": READER, "referees": {}})
                paper["referees"][m["name"]] = {"recommendation": a["recommendation"], "explicit": bool(a.get("explicit")), "confidence": a.get("confidence")}
    (E / "referees_large_claude-code.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"item 4: {sum(len(p['referees']) for p in out.values())} reports of {len(out)} papers -> referees_large_claude-code.json")


def probe(folder, manifest_name, pattern, group, out_name):
    manifest = load(folder / manifest_name)
    out = {}
    per_batch = {}
    for m in manifest:
        per_batch.setdefault(m.get("batch", 1), []).append(m)
    for b, items in sorted(per_batch.items()):
        answers = load(folder / pattern.format(b=b))
        assert len(answers) == len(items), (b, len(answers), len(items))
        for a, m in zip(answers, items, strict=True):
            assert int(a["paper"]) == int(m["paper"]), (b, a["paper"], m["paper"])
            out[m["id"]] = {"group": group[m["id"]], "reader": READER,
                            **{k: a.get(k) for k in ("recognised", "published", "publication_probability", "what_you_remember")}}
    (E / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    stated = sum(r["recognised"] and r["published"] in ("yes", "no") for r in out.values())
    print(f"{out_name}: {len(out)} papers, {sum(bool(r['recognised']) for r in out.values())} recognised, fate stated for {stated}")
    return out


def item1():
    folder = RAW / "item1"
    group = groups("large.json")
    if (folder / "probe_manifest.json").exists():
        probe(folder, "probe_manifest.json", "probe_out_{b:02d}.json", group, "probe_large_claude-code.json")
    # J3: one judgement per paper, j3_<id>.json, holistic format (one judgement per paper, no repeat)
    files = sorted(f for f in folder.glob("j3_*.json") if f.name != "j3_papers.json")  # j3_papers.json lists the papers and journals
    if files:
        out = {}
        for f in files:
            pid = f.stem[3:]
            j = load(f)
            assert j.get("recommendation") in ORDER and isinstance(j.get("acceptance_probability"), (int, float)), (pid, j)
            out[pid] = {"group": group[pid], "label": None, "reader": READER, "judgements": [j]}
        (E / "holistic_large_claude-code.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"item 1: J3 for {len(out)} papers -> holistic_large_claude-code.json")


def item3():
    folder = RAW / "item3"
    group = groups("full.json")
    probe(folder, "probe_manifest.json", "probe_out.json", group, "probe_claude-code.json")
    out = {}
    for f in sorted(folder.glob("j2_*.json")):
        pid = f.stem[3:]
        j = load(f)
        assert isinstance(j.get("problems"), list) and j.get("recommendation") in ORDER, (pid, j)
        out[pid] = {"group": group[pid], "reader": READER, "judgement": j}
    (E / "flaws_claude-code.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    fatal = {g: sum(any(p.get("severity") == "fatal" for p in r["judgement"]["problems"]) for r in out.values() if r["group"] == g) for g in ("rejected", "accepted")}
    print(f"item 3: J2 for {len(out)} papers -> flaws_claude-code.json; papers with a fatal flaw {fatal}")


def item8():
    """J1 and J2 on the 106 papers of the memory free pairs found in the second half of the test set (one subagent per paper and
    method, the same prompts as severity.py and flaws.py): severity_large_claude-code.json and flaws_large_claude-code.json."""
    folder = RAW / "item8"
    group = groups("large.json")
    sev, fl = {}, {}
    for f in sorted((folder / "j1").glob("*.json")):
        j = load(f)
        assert isinstance(j.get("conclusions"), list) and isinstance(j.get("overall_severity"), (int, float)), (f.name, list(j))
        sev[f.stem] = {"group": group[f.stem], "label": None, "reader": READER, "judgements": [j]}
    for f in sorted((folder / "j2").glob("*.json")):
        j = load(f)
        assert isinstance(j.get("problems"), list) and j.get("recommendation") in ORDER and isinstance(j.get("acceptance_probability"), (int, float)), (f.name, list(j))
        fl[f.stem] = {"group": group[f.stem], "reader": READER, "judgement": j}
    (E / "severity_large_claude-code.json").write_text(json.dumps(sev, ensure_ascii=False, indent=1), encoding="utf-8")
    (E / "flaws_large_claude-code.json").write_text(json.dumps(fl, ensure_ascii=False, indent=1), encoding="utf-8")
    fatal = {g: sum(any(p.get("severity") == "fatal" for p in r["judgement"]["problems"]) for r in fl.values() if r["group"] == g) for g in ("rejected", "accepted")}
    print(f"item 8: J1 for {len(sev)} papers -> severity_large_claude-code.json; J2 for {len(fl)} papers -> flaws_large_claude-code.json, fatal flaw {fatal}")


def item9():
    """P2 (structured assessments) on the memory free pairs whose two papers have P2 with Mistral: the first twenty five such pairs of the
    test set, in its order (6 November 2026; ten pairs first, then five more, then ten more), then the other twenty three (7 November
    2026), forty eight pairs in all. Six subagents per paper, one per aspect, with the aspect prompt of
    structured.py, then one subagent per paper that saw only the six assessments (profile/<id>.json) with the final prompt.
    Quoted evidence is checked against the manuscript text as in structured.py. Writes structured_large_claude-code.json in the
    layout of the API results (one run per paper) and compares the batch with Mistral on the same pairs."""
    import os
    import sys

    import numpy as np
    from rapidfuzz import fuzz

    os.environ["COPERNICUS_SET"] = "large"
    sys.path.insert(0, str(E))
    from holistic import manuscript_text  # noqa: E402

    from papercheck.text import normalize  # noqa: E402

    folder = RAW / "item9"
    aspects = ["methods", "derivations", "validation", "support", "data", "presentation"]
    entries = {e["id"]: e for e in json.loads((E / "large.json").read_text(encoding="utf-8"))}
    pairs = load(folder / "pairs.json")
    out = {}
    for m in load(folder / "manifest.json"):
        pid = m["id"]
        _, text = manuscript_text(entries[pid]["pdf"])
        source = normalize(text)
        run = {"repeat": 0, "aspects": {}, "final": load(folder / "final" / f"{pid}.json")}
        assert run["final"].get("recommendation") in ORDER and isinstance(run["final"].get("acceptance_probability"), (int, float)), (pid, run["final"])
        for a in aspects:
            r = load(folder / "p2" / f"{pid}__{a}.json")
            assert isinstance(r.get("evidence"), list) and isinstance(r.get("problems"), list) and isinstance(r.get("percentile"), (int, float)), (pid, a, list(r))
            quotes = [normalize(q).strip("\"'“” ") for q in r["evidence"] if isinstance(q, str)]
            r["evidence_verified"] = sum(len(q) > 15 and fuzz.partial_ratio(q, source) >= 90 for q in quotes)
            r["evidence_total"] = len(quotes)
            run["aspects"][a] = r
        out[pid] = {"group": entries[pid]["group"], "label": None, "reader": "Claude Opus 5.5 in Claude Code", "runs": [run]}
    (E / "structured_large_claude-code.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    mistral = json.loads((E / "structured_large_mistral-large-latest.json").read_text(encoding="utf-8"))

    def rule(run):
        return float(np.mean([run["aspects"][a]["percentile"] for a in aspects]))

    def auc(sample, score):
        rej = np.array([score[p] for ids in sample for p in ids if out[p]["group"] == "rejected"])
        acc = np.array([score[p] for ids in sample for p in ids if out[p]["group"] == "accepted"])
        return float((acc[:, None] > rej[None, :]).mean() + 0.5 * (acc[:, None] == rej[None, :]).mean())

    scores = {"P2 rule, Claude": {p: rule(out[p]["runs"][0]) for p in out},
              "P2 rule, Mistral": {p: float(np.mean([rule(r) for r in mistral[p]["runs"]])) for p in out},
              "P2 final judgement, Claude": {p: float(out[p]["runs"][0]["final"]["acceptance_probability"]) for p in out},
              "P2 final judgement, Mistral": {p: float(np.mean([r["final"].get("acceptance_probability", 50) for r in mistral[p]["runs"]])) for p in out}}
    rng = np.random.default_rng(2041)
    boots = [[pairs[i] for i in rng.integers(0, len(pairs), len(pairs))] for _ in range(2000)]
    ver = sum(a["evidence_verified"] for p in out for a in out[p]["runs"][0]["aspects"].values())
    tot = sum(a["evidence_total"] for p in out for a in out[p]["runs"][0]["aspects"].values())
    print(f"item 9: P2 for {len(out)} papers ({len(pairs)} pairs) -> structured_large_claude-code.json; quoted evidence found in the text {ver}/{tot}")
    summary = {"pairs": len(pairs), "papers": len(out), "evidence_found": ver, "evidence_quoted": tot, "auroc": {}, "differences": {}}
    bs = {}
    for name, sc in scores.items():
        bs[name] = np.array([auc(b, sc) for b in boots])
        summary["auroc"][name] = {"auroc": round(auc(pairs, sc), 3), "ci": [round(float(np.percentile(bs[name], q)), 3) for q in (2.5, 97.5)]}
        print(f"  {name:28} AUROC {auc(pairs, sc):.3f} [{np.percentile(bs[name], 2.5):.3f}, {np.percentile(bs[name], 97.5):.3f}]")
    for a, b in (("P2 rule, Claude", "P2 rule, Mistral"), ("P2 final judgement, Claude", "P2 final judgement, Mistral")):
        d = bs[a] - bs[b]
        summary["differences"][f"{a} minus {b}"] = {"difference": round(auc(pairs, scores[a]) - auc(pairs, scores[b]), 3), "ci": [round(float(np.percentile(d, q)), 3) for q in (2.5, 97.5)]}
    # The references on the same pairs: J3 with Claude Opus 5.5 (API and Claude Code files, mean over a paper's judgements) and the
    # referees from the reports reread for the memory free pairs (reject 0 to accept 3; the mean of a paper's reports, and one
    # point per report), with the paired differences of P2 on the same resamples.
    j3 = {}
    for name in ("holistic_large_claude-opus-5-5.json", "holistic_large_claude-code.json"):
        for pid, r in json.loads((E / name).read_text(encoding="utf-8")).items():
            ps = [j["acceptance_probability"] for j in r["judgements"] if isinstance(j.get("acceptance_probability"), (int, float))]
            if pid in out and ps:
                j3.setdefault(pid, []).extend(ps)
    scale = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}
    referees = json.loads((E / "referees_large_claude-code.json").read_text(encoding="utf-8"))
    reports = {p: [scale[x["recommendation"]] for x in referees.get(p, {}).get("referees", {}).values() if x.get("recommendation") in scale] for p in out}
    assert all(j3.get(p) for p in out) and all(reports[p] for p in out), "J3 or referee reports missing on the P2 pairs"
    refs = {"J3, Claude": {p: float(np.mean(v)) for p, v in j3.items()},
            "Referees, mean of a paper's reports": {p: float(np.mean(v)) for p, v in reports.items()}}

    def auc_reports(sample):
        rej = np.array([v for ids in sample for p in ids if out[p]["group"] == "rejected" for v in reports[p]])
        acc = np.array([v for ids in sample for p in ids if out[p]["group"] == "accepted" for v in reports[p]])
        return float((acc[:, None] > rej[None, :]).mean() + 0.5 * (acc[:, None] == rej[None, :]).mean())

    summary["same_pairs"] = {}
    for name, sc in refs.items():
        bs[name] = np.array([auc(b, sc) for b in boots])
        summary["same_pairs"][name] = {"auroc": round(auc(pairs, sc), 3), "ci": [round(float(np.percentile(bs[name], q)), 3) for q in (2.5, 97.5)]}
    one = np.array([auc_reports(b) for b in boots])
    summary["same_pairs"]["Referees, one report"] = {"auroc": round(auc_reports(pairs), 3), "ci": [round(float(np.percentile(one, q)), 3) for q in (2.5, 97.5)]}
    for a in ("P2 rule, Claude", "P2 final judgement, Claude"):
        for b in ("J3, Claude", "Referees, mean of a paper's reports"):
            d = bs[a] - bs[b]
            summary["differences"][f"{a} minus {b}"] = {"difference": round(auc(pairs, scores[a]) - auc(pairs, refs[b]), 3), "ci": [round(float(np.percentile(d, q)), 3) for q in (2.5, 97.5)]}
    for name, v in summary["same_pairs"].items():
        print(f"  {name:28} AUROC {v['auroc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] (same pairs)")
    fatal = lambda data, g: sum(any(p.get("severity") == "fatal" for r in data[k]["runs"] for a in aspects for p in r["aspects"][a]["problems"]) for k in out if out[k]["group"] == g)  # noqa: E731
    summary["fatal_problem"] = {"Claude": {g: fatal(out, g) for g in ("rejected", "accepted")}, "Mistral": {g: fatal(mistral, g) for g in ("rejected", "accepted")}}
    summary["mean_percentile"] = {llm: {g: round(float(np.mean([scores[f"P2 rule, {llm}"][p] for p in out if out[p]["group"] == g])), 1) for g in ("rejected", "accepted")} for llm in ("Claude", "Mistral")}
    summary["recommendations"] = {}
    for p in out:
        r = out[p]["runs"][0]["final"]["recommendation"]
        summary["recommendations"][r] = summary["recommendations"].get(r, 0) + 1
    (E / "structured_claude_code.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("  summary ->", E / "structured_claude_code.json")


def item10():
    """Claude Fable 5.1 through Claude Code subagents on the test set papers outside the 100 memory free pairs of Opus (6 November
    2026), complementing fable_j3.py (the Batch API runs on the 200 papers of those pairs): the memory check (B2) on the 800 other
    papers in batches of 25 numbered titles and abstracts (probe_manifest.json, probe_out_<b>.json), then J3 on the pairs in which
    Fable states the fate of neither paper, one subagent per paper with the prompt of holistic.py (j3_<id>.json). The subagents
    saw titles, abstracts and manuscript texts only, never ids or groups. Writes probe_large_claude-fable-code.json and
    holistic_large_claude-fable-code.json in the layout of the API files."""
    folder = RAW / "item10"
    group = groups("large.json")
    if (folder / "probe_manifest.json").exists():
        out = probe(folder, "probe_manifest.json", "probe_out_{b:02d}.json", group, "probe_large_claude-fable-code.json")
        for r in out.values():
            r["reader"] = READER_FABLE
        (E / "probe_large_claude-fable-code.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    files = sorted(f for f in folder.glob("j3_*.json") if f.name != "j3_papers.json")
    if files:
        out = {}
        for f in files:
            pid = f.stem[3:]
            j = load(f)
            assert j.get("recommendation") in ORDER and isinstance(j.get("acceptance_probability"), (int, float)), (pid, j)
            out[pid] = {"group": group[pid], "label": None, "reader": READER_FABLE, "judgements": [j]}
        (E / "holistic_large_claude-fable-code.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"item 10: J3 with Fable for {len(out)} papers -> holistic_large_claude-fable-code.json")


if __name__ == "__main__":
    for name, fn in (("item4", item4), ("item1", item1), ("item3", item3), ("item8", item8), ("item9", item9), ("item10", item10)):
        if (RAW / name).exists():
            fn()
