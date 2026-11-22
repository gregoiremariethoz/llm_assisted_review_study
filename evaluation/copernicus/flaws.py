"""Flaw finding by stronger reasoning models on the clear falsification rejections and their controls.

Each model reads the preprint text (as in holistic.py; no reviews, labels or literature search) and lists
the most serious specific problems, with severity, and whether any is fatal. Models: Mistral Large 4
(paid, reasoning) and Gemini (free tier). Results: evaluation/copernicus/flaws_<MODEL>.json.
Run from the repository root:
.venv/Scripts/python.exe evaluation/copernicus/flaws.py MODEL [clear|full|score]
"""

import json
import sys
import time

import httpx
import numpy as np
from holistic import SET, ask_claude, auroc, corpus, journal_name, manuscript_text, result_path

from papercheck.providers.openai_provider import reply_text
from papercheck.settings import Settings

PROMPT = """You are an expert referee for {journal}. Find the most serious problems in the manuscript below:
errors in derivations or equations, methods that cannot support the stated results, invalid or circular
validation, conclusions contradicted or not supported by the paper's own results, key assumptions that are
unjustified or violated. Be specific to this manuscript (name the equation, section, figure or table).
Ignore writing style, formatting and minor issues. Do not invent problems: if the work is sound, say so.
Return JSON only:
"problems": up to 5 objects with "problem" (one or two sentences), "affected_conclusion" (one sentence),
  "severity" ("fatal" = invalidates a main conclusion, "major" = must be fixed, "minor");
"fatal_flaw_found": true or false;
"recommendation": "accept", "minor revision", "major revision" or "reject";
"acceptance_probability": 0-100, your estimate that the journal will publish it."""


def ask_mistral(client, model, system, user):
    key = Settings().extra_providers["mistral"]["api_key"]
    for attempt in range(6):
        r = client.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=1200,
        )
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        data = r.json()
        # Reasoning models return [thinking, text] blocks; only the text block is the answer.
        result = json.loads(reply_text(data["choices"][0]["message"]["content"]))
        result["usage"] = data.get("usage")
        return result
    raise RuntimeError("Mistral kept refusing the request.")


def ask_for(model):
    """The function that asks `model`: Gemini, Claude or Mistral, by the model name."""
    if model.startswith("gemini"):
        return ask_gemini
    if model.startswith("claude"):
        return ask_claude
    return ask_mistral


def ask_gemini(client, model, system, user):
    key = Settings().gemini_api_key
    for attempt in range(6):
        r = client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": key},
            json={"systemInstruction": {"parts": [{"text": system}]},
                  "contents": [{"role": "user", "parts": [{"text": user}]}],
                  "generationConfig": {"responseMimeType": "application/json"}},
            timeout=1200,
        )
        if r.status_code == 429 or r.status_code >= 500:  # free tier: rate limits and overloads
            time.sleep(60 * (attempt + 1))
            continue
        r.raise_for_status()
        data = r.json()
        parts = data["candidates"][0]["content"]["parts"]
        result = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
        result["usage"] = data.get("usageMetadata")
        return result
    raise RuntimeError("Gemini kept refusing the request.")


def selection(which="clear"):
    """'clear': the 9 rejected preprints both readings label 'falsification' and their controls (done
    first); 'full': all 98 papers of full.json, the clear ones first."""
    entries = corpus()
    if SET != "full":
        return entries
    rejected = {e["id"] for e in entries if e["group"] == "rejected" and e.get("agreed_label") == "falsification"}
    clear = [e for e in entries if e["id"] in rejected or (e["group"] == "accepted" and e["pair"] in rejected)]
    return clear if which == "clear" else clear + [e for e in entries if e not in clear]


def run(model, which="clear"):
    out = result_path("flaws", model)
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    ask = ask_for(model)
    with httpx.Client() as client:
        for entry in selection(which):
            if results.get(entry["id"], {}).get("judgement"):
                continue
            title, text = manuscript_text(entry["pdf"])
            system = PROMPT.format(journal=journal_name(entry["id"]))
            started = time.monotonic()
            try:
                judgement = ask(client, model, system, f"Title: {title}\n\n{text}")
            except (httpx.HTTPError, json.JSONDecodeError, KeyError, IndexError, RuntimeError) as exc:
                print(f"  {entry['id']}: {type(exc).__name__}: {exc}", flush=True)
                continue
            results[entry["id"]] = {"group": entry["group"], "seconds": round(time.monotonic() - started), "judgement": judgement}
            out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            fatal = sum(p.get("severity") == "fatal" for p in judgement.get("problems", []))
            print(f"{entry['group']:8} {entry['id']:15} fatal {fatal} prob {judgement.get('acceptance_probability')} ({results[entry['id']]['seconds']} s)", flush=True)


def score(model):
    results = json.loads(result_path("flaws", model).read_text(encoding="utf-8"))
    rows = [(r["group"], r["judgement"]) for r in results.values() if r.get("judgement")]
    for group in ("rejected", "accepted"):
        js = [j for g, j in rows if g == group]
        fatal = [sum(p.get("severity") == "fatal" for p in j.get("problems", [])) for j in js]
        print(f"{group:8} papers {len(js)}  with a fatal flaw {sum(f > 0 for f in fatal)}  mean fatal {np.mean(fatal):.2f}  "
              f"recommendations {dict((r, sum(j.get('recommendation') == r for j in js)) for r in ('accept', 'minor revision', 'major revision', 'reject'))}")
    prob = {g: [j.get("acceptance_probability", 50) for gg, j in rows if gg == g] for g in ("rejected", "accepted")}
    print("AUROC acceptance probability:", auroc(prob["rejected"], prob["accepted"]))
    fatal = {g: [-sum(p.get("severity") == "fatal" for p in j.get("problems", [])) for gg, j in rows if gg == g] for g in ("rejected", "accepted")}
    print("AUROC fewer fatal flaws:", auroc(fatal["rejected"], fatal["accepted"]))


if __name__ == "__main__":
    model = sys.argv[1]
    option = sys.argv[2] if len(sys.argv) > 2 else "clear"
    score(model) if option == "score" else run(model, option)
