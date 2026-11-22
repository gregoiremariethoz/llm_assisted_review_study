"""Run PaperChecker on a prepared run set (live Mistral calls; about $0.15 per paper with Large 3).

Each preprint runs at Full papers depth with 5 claims and automatic sources, its posting date as the
cutoff, and its withheld DOIs (tmp/copernicus/pilot/<id>.exclude.txt). Reviews are never supplied.
Run IDs are written back to the set file per model ("runs"), so an interrupted run resumes where it
stopped. A paper uses about 340 OpenAlex credits: before each one the remaining daily allowance is
checked, and below RESERVE the runner waits for the reset (midnight UTC), leaving the rest for the
user's own analyses. A run whose searches still hit the limit is discarded and repeated after the reset.
Run from the repository root:
.venv/Scripts/python.exe evaluation/copernicus/run_pilot.py [MODEL] [pilot|full]
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

from papercheck.settings import Settings

RESERVE = 1000  # OpenAlex credits kept free for the user's own analyses
EXHAUSTED = "exhausted daily allowance"


def openalex_allowance():
    """Remaining OpenAlex credits for PaperChecker's key and seconds until they reset (one cheap lookup)."""
    response = httpx.get(
        "https://api.openalex.org/works/W2741809807",
        params={"select": "id", "api_key": Settings().openalex_api_key},
        timeout=30,
    )
    return int(response.headers.get("x-ratelimit-remaining", 0)), int(response.headers.get("x-ratelimit-reset", 3600))


def wait_for_allowance():
    """Sleep until the OpenAlex allowance is above RESERVE (skipped with COPERNICUS_NO_WAIT=1, for a prepaid balance)."""
    if os.environ.get("COPERNICUS_NO_WAIT"):
        return
    announced = False
    while True:
        try:
            remaining, reset = openalex_allowance()
        except httpx.HTTPError:
            remaining, reset = 0, 600
        if remaining > RESERVE:
            return
        if not announced:
            print(f"  {datetime.now():%Y-%m-%d %H:%M} OpenAlex allowance {remaining}; waiting {reset // 60} min for the reset", flush=True)
            announced = True
        # Check again at least every 15 minutes: a long sleep stops counting while the computer sleeps.
        time.sleep(min(reset + 300, 900))


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "mistral-small-latest"
    path = Path(f"evaluation/copernicus/{sys.argv[2] if len(sys.argv) > 2 else 'pilot'}.json")
    entries = json.loads(path.read_text(encoding="utf-8"))
    for entry in entries:
        while not entry["runs"].get(model):
            wait_for_allowance()
            print(f"{datetime.now():%H:%M} Running {entry['group']} {entry['id']} with {model}", flush=True)
            done = subprocess.run(
                [
                    str(Path(".venv/Scripts/papercheck.exe").resolve()), "check", entry["pdf"],
                    "--cutoff", entry["cutoff"],
                    "--provider", "anthropic" if model.startswith("claude") else "mistral",
                    "--model", model,
                    "--depth", "full_papers",
                    "--claims", "5",
                    "--exclude-dois", f"tmp/copernicus/pilot/{entry['id']}.exclude.txt",
                ],
                capture_output=True, text=True, encoding="utf-8",
            )
            if done.returncode:
                print(f"  failed: {done.stderr.strip().splitlines()[-1] if done.stderr.strip() else done.returncode}")
                break
            run_id = json.loads(done.stdout[done.stdout.index("{"):])["run_id"]
            report = json.loads(Path(f".papercheck/runs/{run_id}/report.json").read_text(encoding="utf-8"))
            if any(EXHAUSTED in reason for reason in report["result"].get("incomplete_reasons", [])):
                # Searches failed part-way: this run would have less evidence than the others.
                entry.setdefault("discarded_runs", []).append(
                    {"model": model, "run_id": run_id, "reason": "OpenAlex daily allowance exhausted during the run"}
                )
                print(f"  run {run_id} discarded: OpenAlex allowance ran out; repeating after the reset", flush=True)
            else:
                entry["runs"][model] = run_id
                print(f"  run {run_id}", flush=True)
            path.write_text(json.dumps(entries, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
