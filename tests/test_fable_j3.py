"""The money-guarding pure functions of evaluation/copernicus/fable_j3.py (no network, no files)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fable_j3", ROOT / "evaluation" / "copernicus" / "fable_j3.py")
fable_j3 = importlib.util.module_from_spec(spec)
sys.modules["fable_j3"] = fable_j3
spec.loader.exec_module(fable_j3)


def succeeded(text, output_tokens=100, stop="end_turn"):
    return {"result": {"type": "succeeded", "message": {"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
                                                           "usage": {"input_tokens": 1000, "output_tokens": output_tokens}, "stop_reason": stop}}}


def test_affordable_stops_at_the_budget():
    counts = {"a": 20000, "b": 20000, "c": 20000, "d": 20000}
    pairs = [["a", "b"], ["c", "d"]]
    per_pair = 2 * (20000 * fable_j3.PRICE_IN + 1200 * fable_j3.PRICE_OUT)
    assert fable_j3.affordable(pairs, counts, per_pair * 1.5, 1200) == [["a", "b"]]
    assert fable_j3.affordable(pairs, counts, per_pair * 2.01, 1200) == pairs
    assert fable_j3.affordable(pairs, counts, per_pair * 0.5, 1200) == []


def test_eligible_pairs_excludes_a_pair_when_either_fate_is_stated():
    results = {"a": {"recognised": True, "published": "yes"}, "b": {"recognised": False, "published": "unknown"},
               "c": {"recognised": True, "published": "unknown"}, "d": {"recognised": False, "published": "unknown"}}
    assert fable_j3.eligible_pairs(results, [["a", "b"], ["c", "d"], ["d", "e"]]) == [["c", "d"]]


def test_answer_parses_fenced_json_and_flags_truncation():
    parsed, usage, stop = fable_j3.answer(succeeded('Here it is:\n```json\n{"recommendation": "reject", "acceptance_probability": 10}\n```'))
    assert parsed["recommendation"] == "reject" and usage == {"prompt_tokens": 1000, "completion_tokens": 100} and stop == "end_turn"
    assert fable_j3.billed_failure(succeeded('{"recommendation": "reject"}', stop="max_tokens"))
    assert fable_j3.billed_failure(succeeded("no json here"))
    assert not fable_j3.billed_failure(succeeded('{"recommendation": "accept"}'))


def test_missing_ids_never_contains_a_succeeded_result():
    raw = {"a": succeeded('{"x": 1}'), "b": {"result": {"type": "errored"}}, "c": succeeded("broken", stop="max_tokens")}
    assert fable_j3.missing_ids(["a", "b", "c", "d"], raw) == ["b", "d"]
    assert fable_j3.missing_ids(["a", "b", "c", "d"], raw, retry_billed=True) == ["b", "c", "d"]
