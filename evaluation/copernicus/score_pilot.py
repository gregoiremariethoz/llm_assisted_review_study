"""Score the pilot runs against the editorial decision (evaluator-only, no AI calls).

Primary: does PaperChecker report more negative verdicts (Contradicted, Contradicted by established
principle, Overstated) in rejected preprints than in their accepted controls?
Secondary (unverified): for each objection the reviewers raised, the most similar PaperChecker claim
and its verdict, to judge whether flagged claims match the reasons for rejection.

Per group: papers with a negative verdict, the share of judged claims (those with a verdict) that are
negative, and one-sided tests that rejected preprints score higher (Mann-Whitney on per-paper shares,
Fisher on claims). Rejected preprints are also broken down by the reviewers' reason (agreed_label).
Writes evaluation/copernicus/<set>_scores_<MODEL>.json and prints a summary. Run from the repository root:
.venv/Scripts/python.exe evaluation/copernicus/score_pilot.py [MODEL] [pilot|full]
"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from scipy.stats import fisher_exact, mannwhitneyu

from papercheck.models import RunReport
from papercheck.report_digest import verdict

LABELS = Path("evaluation/copernicus/labels.json")
NEGATIVE = {"Contradicted", "Contradicted by established principle", "Overstated"}
JUDGED = {"No counterevidence found in evidence examined", "Further testing required"}
WORD = re.compile(r"[a-z][a-z-]{3,}")


def vector(text):
    """Unit-length bag of words (no IDF: only a handful of texts are compared at a time)."""
    counts = Counter(WORD.findall(text.lower()))
    norm = math.sqrt(sum(n * n for n in counts.values())) or 1
    return {w: n / norm for w, n in counts.items()}


def similarity(a, b):
    va, vb = vector(a), vector(b)
    return sum(x * vb.get(w, 0) for w, x in va.items())


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "mistral-small-latest"
    which = sys.argv[2] if len(sys.argv) > 2 else "pilot"
    output = Path(f"evaluation/copernicus/{which}_scores_{model}.json")
    pilot = json.loads(Path(f"evaluation/copernicus/{which}.json").read_text(encoding="utf-8"))
    labels = {o["id"]: o for o in json.loads(LABELS.read_text(encoding="utf-8"))["preprints"]}
    papers = []
    for entry in pilot:
        run_id = entry["runs"].get(model)
        if not run_id:
            continue
        report = RunReport.model_validate_json(
            Path(f".papercheck/runs/{run_id}/report.json").read_text(encoding="utf-8")
        )
        claims = [
            {"claim_id": a.claim.claim_id, "claim": a.claim.normalized_claim, "verdict": verdict(a)}
            for a in report.result.assessments
        ]
        counts = Counter(c["verdict"] for c in claims)
        row = {
            "id": entry["id"],
            "group": entry["group"],
            "run_id": run_id,
            "claims": claims,
            "verdicts": dict(counts),
            "negative": sum(counts[v] for v in NEGATIVE),
            "further_testing": counts["Further testing required"],
            # Claims with a verdict (not untestable, unclear or incomplete).
            "judged": sum(n for v, n in counts.items() if v in NEGATIVE or v in JUDGED),
            "agreed_label": entry.get("agreed_label") or (labels.get(entry["id"]) or {}).get("agreed_label"),
        }
        if entry["group"] == "rejected":
            label = labels[entry["id"]]
            objections = [p["manuscript_claim"] for p in label["falsified_points"]]
            if label.get("second_reading") and label["second_reading"].get("main_point"):
                objections.append(label["second_reading"]["main_point"]["manuscript_claim"])
            row["objections"] = []
            for objection in objections:
                best = max(claims, key=lambda c: similarity(objection, c["claim"]), default=None)
                row["objections"].append(
                    {
                        "reviewers_objected_to": objection,
                        "closest_claim": best and best["claim"],
                        "closest_verdict": best and best["verdict"],
                        "similarity": best and round(similarity(objection, best["claim"]), 2),
                    }
                )
        papers.append(row)
    def describe(rows):
        judged = sum(p["judged"] for p in rows)
        return {
            "papers": len(rows),
            "with_a_negative_verdict": sum(p["negative"] > 0 for p in rows),
            "negative_verdicts_per_paper": round(sum(p["negative"] for p in rows) / len(rows), 2),
            "further_testing_per_paper": round(sum(p["further_testing"] for p in rows) / len(rows), 2),
            "judged_claims": judged,
            "negative_share_of_judged": round(sum(p["negative"] for p in rows) / max(1, judged), 2),
        }

    rejected = [p for p in papers if p["group"] == "rejected"]
    accepted = [p for p in papers if p["group"] == "accepted"]
    summary = {g: describe(rows) for g, rows in (("rejected", rejected), ("accepted", accepted)) if rows}
    if rejected and accepted:
        def share(p):
            return p["negative"] / p["judged"] if p["judged"] else 0

        table = [
            [sum(p["negative"] for p in rows), sum(p["judged"] - p["negative"] for p in rows)]
            for rows in (rejected, accepted)
        ]
        summary["tests_one_sided"] = {
            "per_paper_share_mann_whitney_p": round(
                float(mannwhitneyu([share(p) for p in rejected], [share(p) for p in accepted], alternative="greater").pvalue), 4
            ),
            "per_claim_fisher_p": round(float(fisher_exact(table, alternative="greater").pvalue), 4),
        }
        summary["rejected_by_reviewers_reason"] = {
            reason: describe([p for p in rejected if p["agreed_label"] == reason])
            for reason in sorted({p["agreed_label"] for p in rejected if p["agreed_label"]})
        }
    output.write_text(json.dumps({"summary": summary, "papers": papers}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    for p in papers:
        print(f"\n{p['group']:8} {p['id']:15} {p['verdicts']}")
        for o in p.get("objections", []):
            print(f"   objection: {o['reviewers_objected_to'][:110]}")
            print(f"   closest:   [{o['closest_verdict']}] ({o['similarity']}) {str(o['closest_claim'])[:110]}")


if __name__ == "__main__":
    main()
