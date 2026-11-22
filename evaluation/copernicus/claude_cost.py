"""Money spent so far on Claude models in the Copernicus evaluation, from the recorded token usage.

Sums the usage of every Claude result file (holistic, severity, structured, flaws, probe, for the pilot
and large sets) and of every PaperChecker run recorded in full.json and large_a.json under a Claude
model. Prices are Anthropic's list prices (USD per million tokens), October 2026.
Run from the repository root: .venv/Scripts/python.exe evaluation/copernicus/claude_cost.py
Exit status 1 when the total exceeds COPERNICUS_MAX_COST_USD (if set), so a run chain can stop.
"""

import json
import os
import sys
from pathlib import Path

E = Path("evaluation/copernicus")
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
          "claude-fable-5-1": (5.0, 25.0)}  # Fable 5.1 through the Message Batches API (half the list price of 10 / 50)


def cost(model, tokens_in, tokens_out):
    p_in, p_out = PRICES[model]
    return tokens_in / 1e6 * p_in + tokens_out / 1e6 * p_out


totals = {}
for path in E.glob("*claude-*.json"):
    kind = path.name.split("_")[0]
    model = next((m for m in PRICES if m in path.name), None)
    if model is None:  # the Claude Code runs (claude-code) are not metered
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    usages = []
    for entry in data.values():
        if kind in ("holistic", "severity"):
            usages += [j.get("usage") or {} for j in entry["judgements"]]
        elif kind == "structured":
            usages += [a.get("usage") or {} for run in entry["runs"] for a in run["aspects"].values()] + [run["final"].get("usage") or {} for run in entry["runs"]]
        elif kind == "flaws" and entry.get("judgement"):
            usages.append(entry["judgement"].get("usage") or {})
        elif kind == "probe":
            usages.append(entry.get("usage") or {"prompt_tokens": 700, "completion_tokens": 150})  # probe.py keeps no usage; typical call
    t_in = sum(u.get("prompt_tokens") or 0 for u in usages)
    t_out = sum(u.get("completion_tokens") or 0 for u in usages)
    totals[path.name] = cost(model, t_in, t_out)

for name in ("full.json", "large_a.json"):
    for entry in json.loads((E / name).read_text(encoding="utf-8")):
        for model, run_id in entry.get("runs", {}).items():
            if model not in PRICES:
                continue
            t_in = t_out = 0
            for f in Path(f".papercheck/runs/{run_id}").glob("model_*.json"):
                u = json.loads(f.read_text(encoding="utf-8")).get("usage") or {}
                t_in += u.get("input_tokens") or 0
                t_out += u.get("output_tokens") or 0
            totals[f"S1 {name} {model}"] = totals.get(f"S1 {name} {model}", 0) + cost(model, t_in, t_out)

for name, value in sorted(totals.items()):
    print(f"  {name:48} ${value:7.2f}")
total = sum(totals.values())
print(f"TOTAL ${total:.2f}")
limit = os.environ.get("COPERNICUS_MAX_COST_USD")
if limit and total > float(limit):
    print(f"over the limit of ${limit}")
    sys.exit(1)
