"""The reviewers' objections against the 100 rejected papers of the memory free pairs, and how many of them the main concerns
of J3 raise, with both LLMs (recall), and how many of the concerns a reviewer also raised (precision).

Three steps, the two readings done by Claude Code subagents that see one file each and neither the identifiers nor the LLM:
  sample <folder>   batches of PER_BATCH rejected papers with their referee and editor comments (from the page cache), plus a
                    manifest; the reader lists the objections of each paper
  match <folder>    batches with the objections read in step 1 and the main concerns of both LLMs, shuffled and unlabelled,
                    plus a manifest that maps each concern back to its LLM; the reader matches objections and concerns
  score             reads the two readings (evaluation/copernicus/claude_code/item7/) and writes objections_memory_free.json
Run from the repository root with .venv/Scripts/python.exe.
"""

import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "evaluation/copernicus")
os.environ.setdefault("COPERNICUS_SET", "full")
from concerns_memory_free import concerns_of, load, memory_free_papers  # noqa: E402

E = Path("evaluation/copernicus")
RAW = E / "claude_code" / "item7"
LLMS = ("Mistral Large 3", "Claude Opus 5.5")
PER_BATCH = 4
N = 2000
IDENT = re.compile(r"\b[a-z]{2,6}-20\d\d-\d{1,4}(-[A-Z]C\d+)?\b")  # preprint identifiers in the headers of the comments


def rejected_papers():
    group, mistral, claude = memory_free_papers()
    return sorted(p for p in claude if group[p] == "rejected"), mistral, claude


def batches(items):
    return [items[i:i + PER_BATCH] for i in range(0, len(items), PER_BATCH)]


def sample(folder):
    from referees import comments  # noqa: E402  (page cache of the referee and editor comments)

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rej, _, _ = rejected_papers()
    entry = {e["id"]: e for e in load("large.json")}
    manifest, sizes = [], []
    texts = {}
    for k, pid in enumerate(rej, 1):
        found = comments(entry[pid])
        reports = {name: IDENT.sub("[preprint]", text).strip() for name, text in sorted(found.items()) if name.startswith(("RC", "EC")) and len(text) >= 200}
        assert reports, pid
        texts[k] = "\n\n".join(f"=== Comment {name} ===\n{text}" for name, text in reports.items())
        manifest.append({"item": k, "paper": pid, "batch": (k - 1) // PER_BATCH + 1, "reports": list(reports)})
    for b, group_items in enumerate(batches(list(texts)), 1):
        body = "\n\n".join(f"##### Paper {k} #####\n{texts[k]}" for k in group_items)
        (folder / f"batch_{b:02d}.txt").write_text(body, encoding="utf-8")
        sizes.append(len(body))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(rej)} papers, {sum(len(m['reports']) for m in manifest)} comments, {len(sizes)} batches, median {int(np.median(sizes))} characters -> {folder}")


def parse(path):
    raw = path.read_text(encoding="utf-8-sig").strip().strip("`").removeprefix("json").strip()
    return json.loads(raw)


def read_objections():
    """The objections read in step 1, by item."""
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for b in sorted({m["batch"] for m in manifest}):
        for k, objs in parse(RAW / f"obj_{b:02d}.json").items():
            out[int(k)] = [o for o in objs if isinstance(o, dict) and o.get("objection")]
    assert all(m["item"] in out for m in manifest), "objections missing for some papers"
    return manifest, out


def match(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rej, mistral, claude = rejected_papers()
    manifest, objections = read_objections()
    rng = random.Random(2043)
    mmap, sections = [], {}
    for m in manifest:
        pid, it = m["paper"], m["item"]
        items = [(llm, k, c) for llm, src in zip(LLMS, (mistral, claude), strict=True) for k, c in enumerate(concerns_of(src[pid]))]
        rng.shuffle(items)
        lines = [f"##### Paper {it} #####", "Objections of the reviewers:"]
        lines += [f"O{j + 1}. {o['objection']}" for j, o in enumerate(objections[it])]
        lines += ["", "Concerns listed by automated assessments:"]
        lines += [f"C{j + 1}. {c}" for j, (_, _, c) in enumerate(items)]
        sections[it] = "\n".join(lines)
        mmap.append({"item": it, "paper": pid, "batch": m["batch"], "objections": len(objections[it]),
                     "concerns": [{"n": j + 1, "llm": llm, "concern": k} for j, (llm, k, _) in enumerate(items)]})
    for b, group_items in enumerate(batches(list(sections)), 1):
        (folder / f"match_{b:02d}.txt").write_text("\n\n".join(sections[k] for k in group_items) + "\n", encoding="utf-8")
    (folder / "match_manifest.json").write_text(json.dumps(mmap, indent=1), encoding="utf-8")
    print(f"{len(mmap)} papers, {sum(x['objections'] for x in mmap)} objections, {sum(len(x['concerns']) for x in mmap)} concerns, "
          f"{len(batches(list(sections)))} batches -> {folder}")


def score():
    manifest, objections = read_objections()
    mmap = {x["item"]: x for x in json.loads((RAW / "match_manifest.json").read_text(encoding="utf-8"))}
    readings = {}
    for b in sorted({m["batch"] for m in manifest}):
        readings.update({int(k): v for k, v in parse(RAW / f"match_{b:02d}.json").items()})
    per_paper, kinds = [], {}
    num = lambda s: int(re.sub(r"\D", "", str(s)) or 0)  # noqa: E731
    for m in manifest:
        it = m["item"]
        r = readings[it]
        llm_of = {c["n"]: c["llm"] for c in mmap[it]["concerns"]}
        row = {"paper": m["paper"], "objections": len(objections[it]), "found": {llm: {"specific": 0, "general": 0} for llm in LLMS},
               "concerns": {llm: 0 for llm in LLMS}, "matched": {llm: {"specific": 0, "general": 0} for llm in LLMS}}
        for o in objections[it]:
            kinds[o.get("kind")] = kinds.get(o.get("kind"), 0) + 1
        seen = set()
        for obj in r.get("objections", []):  # each objection: the best match among the concerns of each LLM
            on = num(obj.get("objection"))
            if on in seen or not 1 <= on <= len(objections[it]):
                continue
            seen.add(on)
            best = {llm: "none" for llm in LLMS}
            for mt in obj.get("matches", []) or []:
                llm, lvl = llm_of.get(num(mt.get("concern"))), mt.get("level")
                if llm and lvl in ("specific", "general") and (best[llm] == "none" or lvl == "specific"):
                    best[llm] = lvl
            for llm in LLMS:
                if best[llm] != "none":
                    row["found"][llm][best[llm]] += 1
        seen = set()
        for c in r.get("concerns", []):
            n = num(c.get("concern"))
            llm = llm_of.get(n)
            if not llm or n in seen:
                continue
            seen.add(n)
            row["concerns"][llm] += 1
            if c.get("level") in ("specific", "general"):
                row["matched"][llm][c["level"]] += 1
        per_paper.append(row)
    rng = np.random.default_rng(2045)

    def rates(rows):
        res = {}
        nobj = sum(r["objections"] for r in rows)
        for llm in LLMS:
            ncon = sum(r["concerns"][llm] for r in rows)
            fs, fg = sum(r["found"][llm]["specific"] for r in rows), sum(r["found"][llm]["general"] for r in rows)
            ms, mg = sum(r["matched"][llm]["specific"] for r in rows), sum(r["matched"][llm]["general"] for r in rows)
            res[llm] = (fs / nobj, (fs + fg) / nobj, ms / ncon if ncon else np.nan, (ms + mg) / ncon if ncon else np.nan)
        return res

    est = rates(per_paper)
    boot = [rates([per_paper[i] for i in rng.integers(0, len(per_paper), len(per_paper))]) for _ in range(N)]
    out = {"papers": len(per_paper), "objections": sum(r["objections"] for r in per_paper), "objection_kinds": kinds, "per_llm": {}}
    for llm in LLMS:
        b = np.array([x[llm] for x in boot])
        ci = lambda j: [round(float(np.nanpercentile(b[:, j], q)), 3) for q in (2.5, 97.5)]  # noqa: E731
        out["per_llm"][llm] = {"concerns": sum(r["concerns"][llm] for r in per_paper),
                               "objections_found_specific": sum(r["found"][llm]["specific"] for r in per_paper),
                               "objections_found_general": sum(r["found"][llm]["general"] for r in per_paper),
                               "concerns_matched_specific": sum(r["matched"][llm]["specific"] for r in per_paper),
                               "concerns_matched_general": sum(r["matched"][llm]["general"] for r in per_paper),
                               "recall_specific": round(est[llm][0], 3), "recall_specific_ci": ci(0),
                               "recall_specific_or_general": round(est[llm][1], 3), "recall_specific_or_general_ci": ci(1),
                               "precision_specific": round(est[llm][2], 3), "precision_specific_ci": ci(2),
                               "precision_specific_or_general": round(est[llm][3], 3), "precision_specific_or_general_ci": ci(3),
                               "papers_with_a_specific_match": sum(r["found"][llm]["specific"] > 0 for r in per_paper)}
        print(f"{llm:16} recall specific {est[llm][0]:.2f} {ci(0)}, specific or general {est[llm][1]:.2f} {ci(1)}; "
              f"precision specific {est[llm][2]:.2f} {ci(2)}, specific or general {est[llm][3]:.2f} {ci(3)}; "
              f"papers with a specific match {out['per_llm'][llm]['papers_with_a_specific_match']}")
    for name, j in (("recall_specific", 0), ("precision_specific", 2)):
        d = np.array([x[LLMS[1]][j] - x[LLMS[0]][j] for x in boot])
        out[f"difference_{name}"] = {"difference": round(est[LLMS[1]][j] - est[LLMS[0]][j], 3), "ci": [round(float(np.nanpercentile(d, q)), 3) for q in (2.5, 97.5)]}
        print(f"Claude minus Mistral, {name}:", out[f"difference_{name}"])
    print("objections:", out["objections"], "kinds:", kinds)
    (E / "objections_memory_free.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", E / "objections_memory_free.json")


if __name__ == "__main__":
    {"sample": lambda: sample(sys.argv[2]), "match": lambda: match(sys.argv[2]), "score": score}[sys.argv[1]]()
