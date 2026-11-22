"""Benchmark evaluation: unreviewed or demo results are never ground truth; misses are counted."""

import json
from datetime import date

from papercheck.evaluation import evaluate_report
from papercheck.models import CheckResult, RunConfig, RunReport, RunState


def test_unreviewed_or_demo_results_never_count_as_ground_truth(tmp_path, paper):
    truth = tmp_path / "truth.json"
    report_path = tmp_path / "report.json"
    run = RunState(
        run_id="test", config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1), mode="demo")
    )
    report = RunReport(
        run=run,
        paper=paper,
        result=CheckResult(
            assessments=[], candidates=[], sources=[], summary="Demo", counts={}, limitations=[]
        ),
    )
    report_path.write_text(report.model_dump_json(), encoding="utf-8")
    truth.write_text(json.dumps({"reviewed": False, "claims": []}), encoding="utf-8")
    assert evaluate_report(truth, report_path)["status"] == "not_scored"
    truth.write_text(json.dumps({"reviewed": True, "claims": []}), encoding="utf-8")
    assert "demo" in evaluate_report(truth, report_path)["reason"]


def test_missing_claim_demonstration_counts_as_a_miss_and_duration_is_reported(tmp_path, paper):
    report = RunReport(
        run=RunState(
            run_id="live",
            config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1)),
            elapsed_seconds=123.4,
        ),
        paper=paper,
        result=CheckResult(
            assessments=[], candidates=[], sources=[], summary="No located claim", counts={}, limitations=[]
        ),
    )
    report_path, truth = tmp_path / "report.json", tmp_path / "truth.json"
    report_path.write_text(report.model_dump_json(), "utf-8")
    truth.write_text(
        json.dumps(
            {
                "reviewed": True,
                "paper_sha256": paper.sha256,
                "claims": [
                    {
                        "claim": "A specified benchmark improvement",
                        "allowed_demonstrations": ["Demonstrated within reported conditions"],
                    }
                ],
            }
        ),
        "utf-8",
    )
    result = evaluate_report(truth, report_path)
    assert result["metrics"]["demonstration_correct"] == 0
    assert result["elapsed_seconds"] == 123.4 and result["methods_status"] == "not_recorded"
