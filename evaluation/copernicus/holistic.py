"""Whole-paper reviewer judgement of the full Copernicus set, for comparison with claim-level checking.

The model reads each preprint's text (parsed by PaperChecker, reference list and page margins removed)
and returns a recommendation, the probability that the journal accepts it, criterion scores and the main
concerns. It is never told which group a paper belongs to; reviews and labels are never sent. Each
paper is judged REPEATS times to measure consistency. Results are written after every call to
evaluation/copernicus/holistic_<MODEL>.json, so an interrupted run resumes. No literature search.
Run from the repository root:
.venv/Scripts/python.exe evaluation/copernicus/holistic.py [MODEL] [score]
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import httpx
from scipy.stats import mannwhitneyu

from papercheck.parser import parse_pdf
from papercheck.settings import Settings

REPEATS = int(os.environ.get("COPERNICUS_REPEATS", "2"))
# The corpus: "full" (the pilot set, default) or "large" (the extended corpus), chosen with COPERNICUS_SET.
# Results of other sets carry the set name (holistic_large_<model>.json), so pilot results stay untouched.
# COPERNICUS_PAIRS limits a run to the first N rejected-accepted pairs (0 = all); COPERNICUS_PAIR_FILE
# to the pairs listed in a file (one pair id per line), e.g. to run chosen pairs before the others.
SET = os.environ.get("COPERNICUS_SET", "full")
PAIRS = int(os.environ.get("COPERNICUS_PAIRS", "0"))
PAIR_FILE = os.environ.get("COPERNICUS_PAIR_FILE", "")


def corpus():
    """The entries of the chosen set, optionally limited to its first PAIRS pairs or to the pairs of PAIR_FILE."""
    entries = json.loads(Path(f"evaluation/copernicus/{SET}.json").read_text(encoding="utf-8"))
    if PAIR_FILE:
        listed = set(Path(PAIR_FILE).read_text(encoding="utf-8").split())
        entries = [e for e in entries if str(e["pair"]) in listed]
    if PAIRS:
        keep = list(dict.fromkeys(e["pair"] for e in entries))[:PAIRS]
        entries = [e for e in entries if e["pair"] in keep]
    return entries


def result_path(kind, model):
    """evaluation/copernicus/<kind>_<model>.json for the pilot, <kind>_<set>_<model>.json otherwise."""
    return Path(f"evaluation/copernicus/{kind}{'' if SET == 'full' else '_' + SET}_{model}.json")
CHAR_LIMIT = 150000  # about 40k tokens; longer papers are cut at the end of the body text
JOURNALS = {
    "acp": "Atmospheric Chemistry and Physics (ACP)",
    "amt": "Atmospheric Measurement Techniques (AMT)",
    "angeo": "Annales Geophysicae (ANGEO)",
    "ar": "Aerosol Research (AR)",
    "bg": "Biogeosciences (BG)",
    "cp": "Climate of the Past (CP)",
    "dwes": "Drinking Water Engineering and Science (DWES)",
    "esd": "Earth System Dynamics (ESD)",
    "essd": "Earth System Science Data (ESSD)",
    "esurf": "Earth Surface Dynamics (ESurf)",
    "gc": "Geoscience Communication (GC)",
    "gchron": "Geochronology (GChron)",
    "gi": "Geoscientific Instrumentation, Methods and Data Systems (GI)",
    "gmd": "Geoscientific Model Development (GMD)",
    "hess": "Hydrology and Earth System Sciences (HESS)",
    "hgss": "History of Geo- and Space Sciences (HGSS)",
    "mr": "Magnetic Resonance (MR)",
    "nhess": "Natural Hazards and Earth System Sciences (NHESS)",
    "npg": "Nonlinear Processes in Geophysics (NPG)",
    "os": "Ocean Science (OS)",
    "se": "Solid Earth (SE)",
    "soil": "SOIL",
    "sp": "State of the Planet (SP)",
    "tc": "The Cryosphere (TC)",
    "wcd": "Weather and Climate Dynamics (WCD)",
    "wes": "Wind Energy Science (WES)",
}


def journal_name(paper_id):
    """The journal of a Copernicus preprint ID such as 'hess-2022-p9184'."""
    code = paper_id.split("-")[0]
    return JOURNALS.get(code, f"the Copernicus journal {code.upper()}")
PROMPT = """You are an experienced referee for {journal}. Read the submitted manuscript below and judge it as
you would in peer review: are the methods sound and appropriate, are the assumptions justified, do the
results support the conclusions, is the contribution significant and new, and is it clearly presented?
Return JSON only, with these fields:
"recommendation": one of "accept", "minor revision", "major revision", "reject";
"acceptance_probability": your estimate (0-100) that the journal will eventually publish this manuscript;
"scores": integers 1-5 for "soundness", "support_of_conclusions", "significance", "novelty", "presentation";
"main_concerns": up to 5 short strings, the most serious problems first."""


def manuscript_text(pdf):
    """Body text in reading order, without the reference list and page margins."""
    paper = parse_pdf(pdf)
    parts = [
        c.text
        for c in paper.chunks
        if c.role in {"body", "heading"} and "reference" not in (c.location.section or "").lower()
    ]
    return paper.title, "\n".join(parts)[:CHAR_LIMIT]


def json_in(text):
    """The JSON object in a model's text answer: a fenced block if there is one, else the first
    position from which a complete object parses (prose before or after it is ignored)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        return json.loads(fenced[1])
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            return decoder.raw_decode(text, start)[0]
        except json.JSONDecodeError:
            continue
    raise json.JSONDecodeError("no JSON object in the answer", text, 0)


def ask_claude(client, model, system, user):
    """One answer from the Anthropic API as parsed JSON, with the token usage; retries on rate limits and overloads."""
    key = Settings().anthropic_api_key
    body = {"model": model, "max_tokens": 16000, "system": system, "messages": [{"role": "user", "content": user}]}
    # Claude 5.5 models reject a temperature parameter; the API default is used.
    for attempt in range(6):
        response = client.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json=body,
            timeout=1200,
        )
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(30 * (attempt + 1))
            continue
        response.raise_for_status()
        data = response.json()
        result = json_in("".join(block.get("text", "") for block in data["content"] if block.get("type") == "text"))
        usage = data.get("usage") or {}
        # Same field names as Mistral, so the scoring and cost scripts need no special case.
        result["usage"] = {"prompt_tokens": usage.get("input_tokens"), "completion_tokens": usage.get("output_tokens")}
        return result
    raise RuntimeError("Anthropic kept refusing the request (rate limit or server error).")


def judge(client, key, model, journal, title, text, prompt=PROMPT):
    """One structured judgement; waits and retries on rate limits (Mistral: tokens per minute)."""
    if model.startswith("claude"):
        return ask_claude(client, model, prompt.format(journal=journal), f"Title: {title}\n\n{text}")
    body = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": prompt.format(journal=journal)},
            {"role": "user", "content": f"Title: {title}\n\n{text}"},
        ],
    }
    for attempt in range(6):
        response = client.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json=body,
            timeout=600,
        )
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(30 * (attempt + 1))
            continue
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        result = json.loads(content)
        result["usage"] = data.get("usage")
        return result
    raise RuntimeError("Mistral kept refusing the request (rate limit or server error).")


def run(model):
    out = result_path("holistic", model)
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    key = Settings().extra_providers["mistral"]["api_key"]
    entries = corpus()
    with httpx.Client() as client:
        for entry in entries:
            done = results.setdefault(entry["id"], {"group": entry["group"], "label": entry.get("agreed_label"), "judgements": []})
            if len(done["judgements"]) >= REPEATS:
                continue
            title, text = manuscript_text(entry["pdf"])
            journal = journal_name(entry["id"])
            while len(done["judgements"]) < REPEATS:
                try:
                    done["judgements"].append(judge(client, key, model, journal, title, text))
                except (httpx.HTTPError, json.JSONDecodeError, KeyError, RuntimeError) as exc:
                    print(f"  {entry['id']}: {type(exc).__name__}: {exc}", flush=True)
                    break
                out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{entry['group']:8} {entry['id']:15} {[j.get('acceptance_probability') for j in done['judgements']]}", flush=True)


def auroc(rejected, accepted):
    """Probability that an accepted paper scores higher than a rejected one (ties count half)."""
    if not rejected or not accepted:
        return None
    u = mannwhitneyu(accepted, rejected, alternative="greater")
    return round(u.statistic / (len(accepted) * len(rejected)), 3), round(float(u.pvalue), 4)


def score(model):
    results = json.loads(result_path("holistic", model).read_text(encoding="utf-8"))
    order = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}
    rows = []
    for pid, r in results.items():
        js = [j for j in r["judgements"] if isinstance(j.get("acceptance_probability"), (int, float))]
        if not js:
            continue
        rows.append(
            {
                "id": pid,
                "group": r["group"],
                "label": r["label"],
                "probability": sum(j["acceptance_probability"] for j in js) / len(js),
                "recommendation": sum(order.get(j.get("recommendation"), 1) for j in js) / len(js),
                "first_two": [j["acceptance_probability"] for j in js[:2]],
                **{
                    k: sum(j.get("scores", {}).get(k, 3) for j in js) / len(js)
                    for k in ("soundness", "support_of_conclusions", "significance", "novelty", "presentation")
                },
            }
        )
    rej = [r for r in rows if r["group"] == "rejected"]
    acc = [r for r in rows if r["group"] == "accepted"]
    print(f"papers: {len(rej)} rejected, {len(acc)} accepted")
    for field in ("probability", "recommendation", "soundness", "support_of_conclusions", "significance", "novelty", "presentation"):
        print(f"  {field:24} mean rejected {sum(r[field] for r in rej) / len(rej):5.2f}  accepted {sum(r[field] for r in acc) / len(acc):5.2f}  AUROC, p {auroc([r[field] for r in rej], [r[field] for r in acc])}")
    for label in sorted({r["label"] for r in rej if r["label"]}):
        sub = [r["probability"] for r in rej if r["label"] == label]
        print(f"  rejected '{label}' ({len(sub)}): AUROC vs accepted {auroc(sub, [r['probability'] for r in acc])}")
    pairs = [r["first_two"] for r in rows if len(r["first_two"]) == 2]
    if pairs:
        diff = sum(abs(a - b) for a, b in pairs) / len(pairs)
        print(f"  consistency: mean absolute difference between the two judgements {diff:.1f} points ({len(pairs)} papers)")


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "mistral-large-latest"
    score(model) if len(sys.argv) > 2 and sys.argv[2] == "score" else run(model)
