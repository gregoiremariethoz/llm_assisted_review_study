"""J3 (overall judgement) with Claude Fable 5.1 on the memory-free pairs, through the Message Batches API (half price),
under a hard budget, with the memory check (B2, title and abstract) run first so that J3 only reads the papers whose fate
Fable does not know (the rule of Section 2 of the manuscript). Exploratory, added on 6 November 2026 with USD 15 of credits.

Steps, from the repository root with .venv/Scripts/python.exe evaluation/copernicus/fable_j3.py <step> [options]:
  count                  free token counts of every request with Fable's tokenizer (fable/counts.json), projections
  probe [--submit]       the memory check on the 200 papers of the memory-free pairs -> probe_large_claude-fable-5-1.json
  j3 [--pairs N] [--submit] [--retry-billed]
                         J3 on the pairs whose fate Fable does not know, as many as the budget allows (or N), in test set
                         order -> holistic_large_claude-fable-5-1.json (one judgement per paper, with usage)
  score                  AUROC of J3 with Fable, Opus 5.5 and Mistral and of the referees on the pairs Fable judged,
                         paired differences, recommendations, agreement with the referees, memory and spend -> fable_j3.json
  batches                the account's recent batches (to recover a batch whose submission response was lost)
Without --submit, probe and j3 collect the batches already submitted and print the plan only. The raw batch results
(fable/<step>_<batch id>.jsonl) are the source of truth: result files are regenerated from them, never edited, and the
spend is the sum of their usage. Nothing is submitted when the projected cost would take the spend above CAP.
The prompts and inputs are exactly those of holistic.py and probe.py; no temperature, thinking or effort parameter is sent
(Fable 5.1 then runs at its default effort, high; Opus 5.5 ran at its default, medium).
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import httpx
import numpy as np

os.environ["COPERNICUS_SET"] = "large"
sys.path.insert(0, "evaluation/copernicus")
from holistic import PROMPT as J3_PROMPT  # noqa: E402
from holistic import journal_name, json_in, manuscript_text, result_path  # noqa: E402
from probe import PROMPT as PROBE_PROMPT  # noqa: E402

from papercheck.parser import abstract_text, parse_pdf  # noqa: E402
from papercheck.settings import Settings  # noqa: E402

MODEL = "claude-fable-5-1"
PRICE_IN, PRICE_OUT = 5e-6, 25e-6  # USD per token, Message Batches API (half the list price of 10 / 50 per million)
CAP, CREDITS = 13.5, 15.0  # the projected spend may not exceed CAP; CREDITS is the balance, for the worst case
OUT_EST = {"probe": 200, "j3": 1200}  # output tokens assumed per answer before any is observed
MAX_TOKENS = {"probe": 2000, "j3": 4000}  # the strict bound on output (thinking included); 2 of 200 probe answers hit 1000
MIN_PAIRS = 20
E = Path("evaluation/copernicus")
F = E / "fable"
API = "https://api.anthropic.com/v1"
PROBE_OUT = E / f"probe_large_{MODEL}.json"
J3_OUT = result_path("holistic", MODEL)
PROBE_CODE = E / "probe_large_claude-fable-code.json"  # the 800 other test set papers, Claude Code subagents (claude_code_runs.item10)
J3_CODE = E / "holistic_large_claude-fable-code.json"
ORDER = {"reject": 0, "major revision": 1, "minor revision": 2, "accept": 3}
ID_OK = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def headers():
    key = Settings().anthropic_api_key
    assert key, "ANTHROPIC_API_KEY is not configured"
    return {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}


def memory_free():
    """The 200 papers of the memory-free pairs and their pairs, in test set order, with the group (local use only)."""
    large = json.loads((E / "large.json").read_text(encoding="utf-8"))
    free = json.loads((E / "referees_large_claude-code.json").read_text(encoding="utf-8"))
    by_pair = {}
    for e in large:
        if e["id"] in free:
            by_pair.setdefault(e["pair"], []).append(e)
    pairs = [[e["id"] for e in members] for members in by_pair.values() if len(members) == 2]
    entries = {e["id"]: e for e in large if e["id"] in free}
    assert all(ID_OK.match(pid) for pid in entries), "a paper id is not a valid custom_id"
    return [pid for ids in pairs for pid in ids], pairs, entries


def probe_request(entry):
    paper = parse_pdf(entry["pdf"])
    user = f"Title: {paper.title}\n\nAbstract: {abstract_text(paper) or ''}"
    return {"model": MODEL, "max_tokens": MAX_TOKENS["probe"], "system": PROBE_PROMPT, "messages": [{"role": "user", "content": user}]}


def j3_request(entry):
    title, text = manuscript_text(entry["pdf"])
    system = J3_PROMPT.format(journal=journal_name(entry["id"]))
    return {"model": MODEL, "max_tokens": MAX_TOKENS["j3"], "system": system, "messages": [{"role": "user", "content": f"Title: {title}\n\n{text}"}]}


def post(client, url, body):
    """One request with retries on rate limits and server errors; errors show the status and the server's text only."""
    for attempt in range(6):
        r = client.post(url, headers=headers(), json=body, timeout=600)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(15 * (attempt + 1))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"{url.rsplit('/', 1)[-1]}: HTTP {r.status_code}: {r.text[:300]}")
        return r.json()
    raise RuntimeError("the API kept refusing the request (rate limit or server error)")


def get(client, url):
    r = client.get(url, headers=headers(), timeout=600)
    if r.status_code >= 400:
        raise RuntimeError(f"GET {url.rsplit('/', 1)[-1]}: HTTP {r.status_code}: {r.text[:300]}")
    return r


def count_tokens(client, params):
    body = {k: v for k, v in params.items() if k != "max_tokens"}
    return int(post(client, f"{API}/messages/count_tokens", body)["input_tokens"])


def projected(ids, counts, out_tokens):
    return sum(counts[i] for i in ids) * PRICE_IN + len(ids) * out_tokens * PRICE_OUT


def affordable(pairs, counts, budget, out_tokens):
    """The longest prefix of the pairs whose cumulative projected cost fits in the budget."""
    chosen, total = [], 0.0
    for ids in pairs:
        cost = projected(ids, counts, out_tokens)
        if total + cost > budget:
            break
        chosen.append(ids)
        total += cost
    return chosen


def load_counts():
    path = F / "counts.json"
    assert path.exists(), "run the count step first"
    return json.loads(path.read_text(encoding="utf-8"))


def count():
    F.mkdir(exist_ok=True)
    path = F / "counts.json"
    papers, pairs, entries = memory_free()
    if path.exists():
        counts = json.loads(path.read_text(encoding="utf-8"))
    else:
        counts = {"probe": {}, "j3": {}}
        with httpx.Client() as client:
            for i, pid in enumerate(papers):
                counts["probe"][pid] = count_tokens(client, probe_request(entries[pid]))
                counts["j3"][pid] = count_tokens(client, j3_request(entries[pid]))
                if i % 20 == 19:
                    print(f"  counted {i + 1} of {len(papers)}", flush=True)
                time.sleep(0.3)
        path.write_text(json.dumps(counts, indent=1), encoding="utf-8")
    j3 = np.array([counts["j3"][p] for p in papers])
    print(f"{len(papers)} papers, {len(pairs)} pairs. Probe input tokens: mean {np.mean([counts['probe'][p] for p in papers]):.0f}; "
          f"J3 input tokens: mean {j3.mean():.0f}, median {np.median(j3):.0f}, max {j3.max()}")
    p_cost = projected(papers, counts["probe"], OUT_EST["probe"])
    print(f"probe, 200 papers: projected USD {p_cost:.2f} (bound {projected(papers, counts['probe'], MAX_TOKENS['probe']):.2f})")
    per_pair = projected(papers, counts["j3"], OUT_EST["j3"]) / len(pairs)
    print(f"J3: projected USD {per_pair:.3f} per pair at {OUT_EST['j3']} output tokens "
          f"(bound {projected(papers, counts['j3'], MAX_TOKENS['j3']) / len(pairs):.3f} at {MAX_TOKENS['j3']}); "
          f"after the probe, {len(affordable(pairs, counts['j3'], CAP - p_cost, OUT_EST['j3']))} pairs fit under the cap of USD {CAP}")


def state_path(step):
    return F / f"{step}_batches.json"


def load_state(step):
    return json.loads(state_path(step).read_text(encoding="utf-8")) if state_path(step).exists() else []


def save_state(step, state):
    state_path(step).write_text(json.dumps(state, indent=1), encoding="utf-8")


def raw_results(step):
    """Every result of the step keyed by paper id; a succeeded result wins over a failed one of an earlier batch."""
    out = {}
    for path in sorted(F.glob(f"{step}_msgbatch_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["custom_id"] not in out or r["result"]["type"] == "succeeded":
                    out[r["custom_id"]] = r
    return out


def answer(result):
    """(parsed JSON or None, usage, stop reason) of a succeeded result; thinking blocks are skipped."""
    message = result["result"]["message"]
    text = "".join(b.get("text", "") for b in message["content"] if b.get("type") == "text")
    try:
        parsed = json_in(text)
    except json.JSONDecodeError:
        parsed = None
    usage = {"prompt_tokens": message["usage"]["input_tokens"], "completion_tokens": message["usage"]["output_tokens"]}
    return parsed, usage, message.get("stop_reason")


def billed_failure(result):
    """A succeeded (hence billed) result whose answer is truncated or not JSON."""
    parsed, _, stop = answer(result)
    return parsed is None or stop == "max_tokens"


def missing_ids(wanted, raw, retry_billed=False):
    """The papers without a usable result: never requested, errored, expired or canceled (all unbilled), and with
    --retry-billed also the billed failures."""
    out = []
    for pid in wanted:
        r = raw.get(pid)
        if r is None or r["result"]["type"] != "succeeded" or (retry_billed and billed_failure(r)):
            out.append(pid)
    return out


def spent():
    out = {}
    for step in ("probe", "j3"):
        t_in = t_out = n = 0
        for r in raw_results(step).values():
            if r["result"]["type"] == "succeeded":
                u = r["result"]["message"]["usage"]
                t_in += u["input_tokens"]
                t_out += u["output_tokens"]
                n += 1
        out[step] = {"results": n, "input_tokens": t_in, "output_tokens": t_out, "usd": round(t_in * PRICE_IN + t_out * PRICE_OUT, 3)}
    out["usd"] = round(sum(out[s]["usd"] for s in ("probe", "j3")), 3)
    return out


def out_estimate(step):
    """The output tokens assumed per answer: the prior, or 1.5 times the mean observed so far if that is larger."""
    outs = [r["result"]["message"]["usage"]["output_tokens"] for r in raw_results(step).values() if r["result"]["type"] == "succeeded"]
    return max(OUT_EST[step], int(1.5 * np.mean(outs))) if outs else OUT_EST[step]


def submit(client, step, requests, cost):
    batch = post(client, f"{API}/messages/batches", {"requests": requests})
    state = load_state(step)
    state.append({"id": batch["id"], "custom_ids": [r["custom_id"] for r in requests], "submitted": batch.get("created_at"),
                  "projected_usd": round(cost, 3), "fetched": False})
    save_state(step, state)
    print(f"submitted batch {batch['id']} with {len(requests)} requests (projected USD {cost:.2f})", flush=True)
    return batch


def poll(client, batch_id):
    last = None
    while True:
        batch = get(client, f"{API}/messages/batches/{batch_id}").json()
        counts = batch.get("request_counts")
        if counts != last:
            print(f"  {batch_id}: {batch['processing_status']} {counts}", flush=True)
            last = counts
        if batch["processing_status"] == "ended":
            return batch
        time.sleep(60)


def fetch(client, step, batch):
    path = F / f"{step}_{batch['id']}.jsonl"
    if not path.exists():
        path.write_text(get(client, batch["results_url"]).text, encoding="utf-8")
    state = load_state(step)
    for b in state:
        if b["id"] == batch["id"]:
            b["fetched"] = True
    save_state(step, state)


def collect(client, step):
    for b in load_state(step):
        if not b["fetched"]:
            fetch(client, step, poll(client, b["id"]))
    return raw_results(step)


def batch_step(step, wanted, make_request, entries, submit_flag, retry_billed=False):
    """Collect the batches of the step, then submit the missing requests if the budget allows and --submit was given."""
    F.mkdir(exist_ok=True)
    counts = load_counts()[step]
    with httpx.Client() as client:
        raw = collect(client, step)
        missing = missing_ids(wanted, raw, retry_billed)
        if not missing:
            print(f"{step}: every one of the {len(wanted)} papers has a result; nothing to submit")
            return raw
        out_tokens = out_estimate(step)
        cost, bound = projected(missing, counts, out_tokens), projected(missing, counts, MAX_TOKENS[step])
        budget = CAP - spent()["usd"]
        print(f"{step}: {len(missing)} of {len(wanted)} papers to submit; projected USD {cost:.2f} at {out_tokens} output tokens "
              f"(bound {bound:.2f} at {MAX_TOKENS[step]}); spent so far USD {spent()['usd']:.2f}, budget left under the cap USD {budget:.2f}; "
              f"worst case total USD {spent()['usd'] + bound:.2f} against credits of {CREDITS:.2f}")
        if cost > budget:
            print("ABORT: the projected cost exceeds the budget; nothing submitted")
            return raw
        if not submit_flag:
            print("plan only; add --submit to send the batch")
            return raw
        requests = [{"custom_id": pid, "params": make_request(entries[pid])} for pid in missing]
        batch = submit(client, step, requests, cost)
        fetch(client, step, poll(client, batch["id"]))
        return raw_results(step)


def fate_stated(r):
    return bool(r.get("recognised")) and r.get("published") in ("yes", "no")


def write_probe(raw, entries):
    results = {}
    for pid in entries:
        r = raw.get(pid)
        if r and r["result"]["type"] == "succeeded":
            parsed, usage, _ = answer(r)
            if parsed is not None:
                results[pid] = {"group": entries[pid]["group"], **{k: parsed.get(k) for k in ("recognised", "published", "publication_probability", "what_you_remember")}, "usage": usage}
    PROBE_OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def memory_summary(results, pairs):
    stated = {pid for pid, r in results.items() if fate_stated(r)}
    right = sum((results[pid]["published"] == "yes") == (results[pid]["group"] == "accepted") for pid in stated)
    free = [ids for ids in pairs if not any(pid in stated for pid in ids)]
    return {"papers": len(results), "recognised": sum(bool(r.get("recognised")) for r in results.values()),
            "fate_stated": {g: sum(results[pid]["group"] == g for pid in stated) for g in ("rejected", "accepted")},
            "fate_correct": right, "pairs_with_no_fate_stated": len(free), "pairs": len(pairs)}


def eligible_pairs(results, pairs):
    """The pairs in which the fate of neither paper is stated (both papers must have a probe answer)."""
    return [ids for ids in pairs if all(pid in results and not fate_stated(results[pid]) for pid in ids)]


def probe(submit_flag, retry_billed=False):
    papers, pairs, entries = memory_free()
    raw = batch_step("probe", papers, probe_request, entries, submit_flag, retry_billed)
    results = write_probe(raw, entries)
    print("memory check:", json.dumps(memory_summary(results, pairs)), "| spend:", json.dumps(spent()["probe"]))


def write_j3(raw, entries):
    results = {}
    for pid in entries:
        r = raw.get(pid)
        if r and r["result"]["type"] == "succeeded":
            parsed, usage, stop = answer(r)
            if parsed is not None and stop != "max_tokens":
                results[pid] = {"group": entries[pid]["group"], "label": None, "judgements": [{**parsed, "usage": usage}]}
    J3_OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def j3(n_pairs, submit_flag, retry_billed):
    papers, pairs, entries = memory_free()
    assert PROBE_OUT.exists(), "run the probe step first"
    results = json.loads(PROBE_OUT.read_text(encoding="utf-8"))
    assert len(results) == len(papers), f"the probe file has {len(results)} of {len(papers)} papers"
    eligible = eligible_pairs(results, pairs)
    print(f"{len(eligible)} of {len(pairs)} pairs have the fate of neither paper stated by Fable")
    if len(eligible) < MIN_PAIRS:
        print(f"fewer than {MIN_PAIRS} eligible pairs: J3 is not run")
        return
    raw = raw_results("j3")
    done = [ids for ids in eligible if not missing_ids(ids, raw, retry_billed)]
    remaining = [ids for ids in eligible if missing_ids(ids, raw, retry_billed)]
    counts = load_counts()["j3"]
    out_tokens = out_estimate("j3")
    chosen = remaining[:n_pairs] if n_pairs else affordable(remaining, counts, CAP - spent()["usd"], out_tokens)
    print(f"{len(done)} pairs judged, {len(chosen)} more chosen (of {len(remaining)} remaining) at {out_tokens} output tokens per answer")
    wanted = [pid for ids in done + chosen for pid in ids]
    raw = batch_step("j3", wanted, j3_request, entries, submit_flag, retry_billed)
    results = write_j3(raw, entries)
    outs = [r["result"]["message"]["usage"]["output_tokens"] for r in raw.values() if r["result"]["type"] == "succeeded"]
    stops = {}
    for r in raw.values():
        if r["result"]["type"] == "succeeded":
            stop = r["result"]["message"].get("stop_reason")
            stops[stop] = stops.get(stop, 0) + 1
    print(f"J3: {len(results)} papers judged; output tokens mean {np.mean(outs) if outs else 0:.0f}, max {max(outs) if outs else 0}; "
          f"stop reasons {stops}; spend {json.dumps(spent()['j3'])}")


def judged_pairs(results, pairs):
    return [ids for ids in pairs if all(pid in results and results[pid]["judgements"] for pid in ids)]


def test_set():
    """Every paper of the test set and its pairs, in test set order."""
    large = json.loads((E / "large.json").read_text(encoding="utf-8"))
    by_pair = {}
    for e in large:
        by_pair.setdefault(e["pair"], []).append(e["id"])
    return {e["id"]: e for e in large}, [ids for ids in by_pair.values() if len(ids) == 2]


def j3_scores(group, *names):
    """Acceptance probability (mean over a paper's judgements) and first recommendation per paper, from one or more files."""
    prob, rec = {}, {}
    for name in names:
        for pid, r in json.loads((E / name).read_text(encoding="utf-8")).items():
            js = [j for j in r["judgements"] if isinstance(j.get("acceptance_probability"), (int, float))]
            if pid in group and js:
                prob[pid] = float(np.mean([j["acceptance_probability"] for j in js]))
                rec[pid] = js[0].get("recommendation")
    return prob, rec


def read_reports(name, ids):
    """The referees' recommendations on the 0 to 3 scale, one value per readable report."""
    ref = json.loads((E / name).read_text(encoding="utf-8"))
    return {pid: [ORDER[x["recommendation"]] for x in ref.get(pid, {}).get("referees", {}).values() if x.get("recommendation") in ORDER] for pid in ids}


def compare(judged, group, llms, b2, reports):
    """AUROC of every score on the judged pairs, 95% intervals from 2,000 pair resamples (seed 2045), the paired differences
    of J3 Fable, the recommendation counts and the Spearman agreement with the referees (one point per report). The referee
    scores use the pairs in which both papers have at least one readable report."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    ids = [pid for p in judged for pid in p]
    scores = {f"J3 {name}": prob for name, (prob, _) in llms.items()}
    scores["B2 Fable 5.1"] = {pid: b2[pid] for pid in ids}
    with_reports = [p for p in judged if all(reports.get(pid) for pid in p)]
    scores["Referees, mean of a paper's reports"] = {pid: float(np.mean(reports[pid])) for p in with_reports for pid in p}
    referee_keys = ("Referees, mean of a paper's reports", "Referees, one report")

    def auc(sample, key):
        ys, ss = [], []
        for pid in (pid for p in sample if key not in referee_keys or all(reports.get(q) for q in p) for pid in p):
            values = list(reports[pid]) if key == "Referees, one report" else [scores[key][pid]]
            ys += [group[pid] == "accepted"] * len(values)
            ss += values
        return float(roc_auc_score(ys, ss))

    keys = list(scores) + ["Referees, one report"]
    rng = np.random.default_rng(2045)
    boots = [[judged[i] for i in rng.integers(0, len(judged), len(judged))] for _ in range(2000)]
    b = {k: np.array([auc(s, k) for s in boots]) for k in keys}
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]  # noqa: E731
    out = {"pairs_judged": len(judged), "pairs_with_reports": len(with_reports)}
    out["auroc"] = {k: {"auroc": round(auc(judged, k), 3), "ci": ci(b[k])} for k in keys}
    out["differences"] = {f"J3 Fable 5.1 minus {k}": {"difference": round(auc(judged, "J3 Fable 5.1") - auc(judged, k), 3), "ci": ci(b["J3 Fable 5.1"] - b[k])}
                          for k in keys if k != "J3 Fable 5.1"}
    out["recommendations"] = {name: {r: sum(rec.get(pid) == r for pid in ids) for r in ORDER} for name, (_, rec) in llms.items()}
    pts = {name: [(ORDER[rec[pid]], r) for pid in ids if rec.get(pid) in ORDER for r in reports.get(pid, [])] for name, (_, rec) in llms.items()}
    out["agreement_with_referees"] = {name: round(float(spearmanr(*zip(*p, strict=True)).correlation), 3) for name, p in pts.items() if p}
    two = [(a, c) for pid in ids for i, a in enumerate(reports.get(pid, [])) for c in reports[pid][i + 1:]]
    out["agreement_with_referees"]["two referees"] = round(float(spearmanr(*zip(*two, strict=True)).correlation), 3) if two else None
    return out


def show(block):
    for k, v in block["auroc"].items():
        print(f"  {k:40} AUROC {v['auroc']:.3f} {v['ci']}")
    for k, d in block["differences"].items():
        print(f"  {k:52} {d['difference']:+.3f} {d['ci']}")
    print("  recommendations:", json.dumps(block["recommendations"]))
    print("  agreement with the referees (Spearman):", json.dumps(block["agreement_with_referees"]))


def score():
    papers, pairs, entries = memory_free()
    group = {pid: entries[pid]["group"] for pid in papers}
    out = {"model": MODEL, "effort": "high (the default of Fable 5.1; Opus 5.5 ran at its default, medium)", "spend": spent()}
    probe_results, fable, b2 = {}, {}, {}
    if PROBE_OUT.exists():
        from sklearn.metrics import roc_auc_score

        probe_results = json.loads(PROBE_OUT.read_text(encoding="utf-8"))
        out["memory"] = memory_summary(probe_results, pairs)
        b2 = {pid: float(r.get("publication_probability") or 50) for pid, r in probe_results.items()}
        ys = [group[pid] == "accepted" for pid in b2]
        out["memory"]["b2_auroc_200_papers"] = round(float(roc_auc_score(ys, list(b2.values()))), 3) if len(set(ys)) == 2 else None
    if J3_OUT.exists():
        fable = json.loads(J3_OUT.read_text(encoding="utf-8"))
        judged = judged_pairs(fable, pairs)
        llms = {"Fable 5.1": j3_scores(group, J3_OUT.name), "Opus 5.5": j3_scores(group, "holistic_large_claude-opus-5-5.json", "holistic_large_claude-code.json"),
                "Mistral Large 3": j3_scores(group, "holistic_large_mistral-large-latest.json")}
        out.update(compare(judged, group, llms, b2, read_reports("referees_large_claude-code.json", papers)))
        print(f"{len(judged)} pairs judged by Fable within the 100 memory free pairs of Opus (reread referee reports); memory: {json.dumps(out['memory'])}")
        show(out)
    if PROBE_CODE.exists():  # the 800 other test set papers, checked and judged through Claude Code subagents (claude_code_runs.item10)
        entries_all, pairs_all = test_set()
        group_all = {pid: e["group"] for pid, e in entries_all.items()}
        probe_all = {**json.loads(PROBE_CODE.read_text(encoding="utf-8")), **probe_results}
        block = {"memory": memory_summary(probe_all, pairs_all),
                 "referees": "referees_large.json, the original reading of every report (the block above uses the reread reports of the 200 papers)"}
        if J3_CODE.exists():
            fable_all = {**json.loads(J3_CODE.read_text(encoding="utf-8")), **fable}
            judged_all = judged_pairs(fable_all, eligible_pairs(probe_all, pairs_all))
            llms_all = {"Fable 5.1": j3_scores(group_all, J3_OUT.name, J3_CODE.name), "Mistral Large 3": j3_scores(group_all, "holistic_large_mistral-large-latest.json")}
            b2_all = {pid: float(r.get("publication_probability") or 50) for pid, r in probe_all.items()}
            block.update(compare(judged_all, group_all, llms_all, b2_all, read_reports("referees_large.json", list(entries_all))))
            block["pairs_outside_the_opus_set"] = sum(p[0] not in group for p in judged_all)
            print(f"{len(judged_all)} pairs judged by Fable in the whole test set ({block['pairs_outside_the_opus_set']} outside the Opus set); memory: {json.dumps(block['memory'])}")
            show(block)
        out["test_set"] = block
    (E / "fable_j3.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("  spend:", json.dumps(out["spend"]))
    print("written", E / "fable_j3.json")


def batches():
    with httpx.Client() as client:
        for b in get(client, f"{API}/messages/batches?limit=10").json().get("data", []):
            print(b["id"], b["processing_status"], b.get("request_counts"), b.get("created_at"))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "count"
    flags = sys.argv[2:]
    n = int(flags[flags.index("--pairs") + 1]) if "--pairs" in flags else 0
    if step == "count":
        count()
    elif step == "probe":
        probe("--submit" in flags, "--retry-billed" in flags)
    elif step == "j3":
        j3(n, "--submit" in flags, "--retry-billed" in flags)
    elif step == "score":
        score()
    elif step == "batches":
        batches()
    else:
        raise SystemExit(__doc__)
