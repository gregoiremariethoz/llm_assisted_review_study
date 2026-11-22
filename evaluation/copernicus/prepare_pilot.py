"""Merge the second reading into labels.json and prepare a run set (evaluator-only, no AI calls).

Sets: "pilot" = the rejected preprints that both independent readings label "falsification";
"full" = every rejected preprint first labelled "falsification" or "mixed" (50). Each comes with its
accepted control. For each preprint this script records the cutoff (its posting date, from Crossref)
and writes the DOIs to withhold from the evidence: possible resubmissions, the control's final paper,
and every work citing the preprint or that final paper (OpenAlex), which could reveal the outcome.

Outputs: evaluation/copernicus/labels.json (updated), evaluation/copernicus/<set>.json and
tmp/copernicus/pilot/<id>.exclude.txt. Run IDs, cutoffs and exclusion files already recorded in
pilot.json are reused. Missing PDFs are downloaded. Run from the repository root:
.venv/Scripts/python.exe evaluation/copernicus/prepare_pilot.py [pilot|full]
"""

import json
import sys
import time
from pathlib import Path

import httpx

from papercheck.settings import Settings

LABELS = Path("evaluation/copernicus/labels.json")
PILOT = Path("evaluation/copernicus/pilot.json")
# PaperChecker's own OpenAlex key: the keyless allowance is too small for citing-work lookups.
OPENALEX_KEY = Settings().openalex_api_key
EXCLUDE_DIR = Path("tmp/copernicus/pilot")
PAUSE = 1.2

client = httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "PaperChecker-eval"})


def agreed(first, second):
    """Combined label of two independent readings; any disagreement involving "other" is disputed."""
    pair = {first, second}
    if pair == {"falsification"}:
        return "falsification"
    if pair == {"falsification", "mixed"}:
        return "falsification_or_mixed"
    if pair == {"mixed"}:
        return "mixed"
    return "disputed"


def crossref(doi):
    """Posting date (YYYY-MM-DD) and final-paper DOIs of a Copernicus preprint."""
    message = client.get(f"https://api.crossref.org/works/{doi}").json()["message"]
    time.sleep(PAUSE)
    parts = (message.get("posted") or message["created"])["date-parts"][0]
    posted = "-".join(f"{p:02d}" for p in parts)
    finals = [r["id"].lower() for r in message.get("relation", {}).get("is-preprint-of", []) if r.get("id-type") == "doi"]
    return posted, finals


def citing(doi):
    """DOIs of works citing `doi`, according to OpenAlex (empty when OpenAlex does not know it)."""
    work = client.get(f"https://api.openalex.org/works/doi:{doi}", params={"select": "id", "api_key": OPENALEX_KEY})
    time.sleep(PAUSE)
    if work.status_code != 200:
        return []
    found, cursor = [], "*"
    while cursor:
        page = client.get(
            "https://api.openalex.org/works",
            params={"filter": f"cites:{work.json()['id'].split('/')[-1]}", "select": "doi", "per-page": 200,
                    "cursor": cursor, "api_key": OPENALEX_KEY},
        ).json()
        time.sleep(PAUSE)
        found += [w["doi"].replace("https://doi.org/", "").lower() for w in page.get("results", []) if w.get("doi")]
        cursor = page.get("meta", {}).get("next_cursor") if page.get("results") else None
    return found


def main():
    data = json.loads(LABELS.read_text(encoding="utf-8"))
    second = {
        s["id"]: s
        for k in (1, 2, 3)
        for s in json.loads(Path(f"tmp/copernicus/second_labels{k}.json").read_text(encoding="utf-8"))
    }
    for o in data["preprints"]:
        o.pop("human_checked", None)
        s = second.get(o["id"])
        o["second_reading"] = s and {k: s[k] for k in ("label", "confidence", "rationale", "main_point")}
        o["agreed_label"] = agreed(o["label"], s["label"]) if s else None
    data["instructions"] = (
        "Never send this file to the reviewed model. 'label' and 'falsified_points' come from a first "
        "reading of the full RC/EC comments; 'second_reading' is an independent blind reading by a "
        "different model (falsification and mixed cases only); 'agreed_label' combines them."
    )
    LABELS.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    which = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    output = Path(f"evaluation/copernicus/{which}.json")
    selected = {
        "pilot": lambda o: o["agreed_label"] == "falsification",
        "full": lambda o: o["label"] in {"falsification", "mixed"},
    }[which]
    # Entries already prepared (and run) for the pilot are reused, so no run is repeated.
    previous = {e["id"]: e for e in json.loads(PILOT.read_text(encoding="utf-8"))} if PILOT.exists() else {}
    EXCLUDE_DIR.mkdir(parents=True, exist_ok=True)
    entries, seen = [], set()
    for o in data["preprints"]:
        if not selected(o):
            continue
        folder = "rejected" if o["label"] == "falsification" else "mixed"
        for group, doi, extra, directory in (
            ("rejected", o["doi"], o["resubmitted_as"], folder),
            ("accepted", o["control"]["doi"], [], "accepted"),
        ):
            pid = doi.split("/")[1]
            if pid in seen:
                continue
            seen.add(pid)
            exclusions = EXCLUDE_DIR / f"{pid}.exclude.txt"
            if pid in previous and exclusions.exists():
                posted = previous[pid]["cutoff"]
                withheld = exclusions.read_text(encoding="utf-8").split()
            else:
                posted, finals = crossref(doi)
                withheld = sorted({*extra, *finals, *citing(doi), *(c for f in finals for c in citing(f))})
                exclusions.write_text("\n".join(withheld) + "\n", encoding="utf-8")
            pdf = Path(f"Papers_pdf/copernicus/{directory}/{pid}.pdf")
            if not pdf.exists():
                journal = pid.split("-")[0]
                response = client.get(f"https://{journal}.copernicus.org/preprints/{pid}/{pid}.pdf")
                time.sleep(PAUSE)
                if response.status_code != 200 or not response.content.startswith(b"%PDF"):
                    print(f"  PDF unavailable for {pid}; skipped")
                    continue
                pdf.parent.mkdir(parents=True, exist_ok=True)
                pdf.write_bytes(response.content)
            entries.append(
                {
                    "id": pid,
                    "group": group,
                    "pair": o["id"],
                    # The reviewers' reason (rejected only), for subgroup analysis.
                    "label": o["label"] if group == "rejected" else None,
                    "agreed_label": o["agreed_label"] if group == "rejected" else None,
                    "pdf": pdf.as_posix(),
                    "cutoff": posted,
                    "withheld_dois": len(withheld),
                    "runs": dict(previous.get(pid, {}).get("runs", {})),
                }
            )
            print(f"{group:8} {pid:15} cutoff {posted}  withheld {len(withheld)}")
    output.write_text(json.dumps(entries, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
