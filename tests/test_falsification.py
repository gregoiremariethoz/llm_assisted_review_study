"""Falsification step: dates, evidence and quote validation, verdict downgrades, repairs, budgets."""

import asyncio
from datetime import date
from unittest.mock import AsyncMock

import pytest

from papercheck.dates import reconcile_dates
from papercheck.models import (
    Coverage,
    DemonstrationConclusion,
    EvidenceQuote,
    FalsificationPlan,
    MethodConcernResponse,
    MethodObservation,
    MethodsAssessment,
    MethodsConclusion,
    ProposedTest,
    ScientificConclusion,
)
from papercheck.models import (
    FalsificationVerdict as Verdict,
)
from papercheck.providers.scholarly import ProviderError
from papercheck.services.comparison import assess_claim
from papercheck.services.falsification import (
    drop_unlocated_quotes,
    prepare_images,
    relevant_concerns,
    review_claims,
    validate_finding,
)
from papercheck.services.quoted_evidence import locate_quote, validate_quotes
from papercheck.services.ranking import assess_eligibility
from papercheck.services.review import claim_passages
from papercheck.storage import Store
from papercheck.text import date_parts


def test_exact_date_survives_enclosing_month_and_linked_version_is_separate(paper):
    paper.dates = [
        date_parts([2010, 11], "Crossref print", "published-print"),
        date_parts([2010, 11, 20], "PDF page 1", "published"),
        date_parts([2010, 11, 20], "Crossref online", "published-online"),
    ]
    reconcile_dates(paper)
    assert paper.publication_date.earliest == date(2010, 11, 20)
    assert paper.suggested_cutoff == date(2010, 11, 20)
    paper.dates += [
        date_parts([2010, 9, 2], "Preprint", "linked_version:posted"),
        date_parts([2009, 1, 1], "Received", "received"),
    ]
    reconcile_dates(paper)
    assert paper.publication_date.earliest == date(2010, 11, 20)
    assert paper.suggested_cutoff == date(2010, 9, 2)


def test_coarse_dates_are_not_invented_and_conflicts_visible(paper):
    paper.dates = [date_parts([2010, 11], "print", "published")]
    reconcile_dates(paper)
    assert paper.suggested_cutoff is None
    paper.dates = [
        date_parts([2010, 11, 20], "first", "published"),
        date_parts([2010, 12, 20], "second", "published"),
    ]
    reconcile_dates(paper)
    assert paper.date_conflicts


def finding(quote, verdict=Verdict.FURTHER_TESTING):
    return ScientificConclusion(
        demonstration=DemonstrationConclusion(
            judgment="Not demonstrated in evidence examined",
            rationale="Test pending",
            demonstrated_statement="",
            conditions=[],
            evidence=[quote],
            test_or_derivation="Not supplied",
            uncertainty="Unknown",
            independent_evidence=[],
            independence_limits="No independent evidence",
            remaining_gaps=["Test pending"],
        ),
        verdict=verdict,
        rationale="The stated benchmark needs a controlled comparison.",
        supporting_evidence=[quote],
        challenging_evidence=[],
        scope_matches=True,
        scope_mismatch="",
        alternative_explanations=["Hardware and implementation differences"],
        test_quality="Repeated timings are needed.",
        visual_observations=[],
        proposed_tests=[
            ProposedTest(
                description="Repeat the benchmark under matching conditions",
                required_data="Input data and implementation",
                comparison="Same baseline and hardware",
                measurements="Runtime distribution with uncertainty",
                refuting_outcome="A reproducible loss of the stated advantage",
            )
        ],
        limitations=[],
    )


def test_negative_findings_need_matching_scope_and_substantive_evidence(claim):
    quote = EvidenceQuote(
        source_id="results",
        source_text="The experiment applies only to the stated two-dimensional benchmark.",
    )
    allowed = {"results": quote.source_text}
    f = finding(quote, Verdict.CONTRADICTED)
    f.challenging_evidence = [quote]
    f.scope_matches = False
    assert any("conditions" in p for p in validate_finding(f, allowed, set(), claim))
    f.verdict = Verdict.OVERSTATED
    assert any("mismatch" in p for p in validate_finding(f, allowed, set(), claim))
    f.scope_mismatch = "A two-dimensional result was generalized to all dimensions."
    assert not validate_finding(f, allowed, set(), claim)
    f.challenging_evidence = [
        EvidenceQuote(source_id="invented", source_text="This source is not available.")
    ]
    assert validate_finding(f, allowed, set(), claim)


def test_missing_decisive_test_cannot_be_reported_as_no_counterevidence(claim):
    quote = EvidenceQuote(
        source_id="result", source_text="The equivalence is asserted without a matched comparison."
    )
    f = finding(quote, Verdict.NO_COUNTEREVIDENCE)
    f.decisive_test_missing = True
    assert any("decisive test" in p for p in validate_finding(f, {"result": quote.source_text}, set(), claim))
    f.verdict = Verdict.FURTHER_TESTING
    assert not validate_finding(f, {"result": quote.source_text}, set(), claim)


def test_wrong_source_id_is_repaired_only_for_a_unique_exact_quote(claim):
    quote = EvidenceQuote(
        source_id="wrong_block",
        source_text="Repeated timings were measured under matching hardware conditions.",
    )
    f = finding(quote)
    original_text = quote.source_text
    assert not validate_finding(f, {"actual_block": quote.source_text}, set(), claim)
    assert f.supporting_evidence[0].source_id == "actual_block"
    f.supporting_evidence[0].source_id = "wrong_block"
    assert validate_finding(f, {"one": quote.source_text, "two": quote.source_text}, set(), claim)
    f.supporting_evidence[0].source_text = "This statement was fabricated and does not occur anywhere."
    assert validate_finding(f, {"actual_block": original_text}, set(), claim)


def test_quotes_read_from_page_images_are_dropped_only_if_the_rest_still_holds(claim):
    # Text read on a page image and cited under the image ID is in no supplied passage.
    valid = EvidenceQuote(
        source_id="result", source_text="Repeated timings were measured under matching hardware conditions."
    )
    image = EvidenceQuote(source_id="img_b7c1ecb64b5e_p3", source_text="A sentence read only on a page image.")
    f = finding(valid)
    f.supporting_evidence = [valid, image]
    allowed = {"result": valid.source_text}
    assert validate_finding(f, allowed, set(), claim) == ["Invalid exact quotation or source: img_b7c1ecb64b5e_p3."]
    assert drop_unlocated_quotes(f, allowed) == 1
    assert f.supporting_evidence == [valid] and not validate_finding(f, allowed, set(), claim)
    # With nothing verified left, the finding still fails.
    f.supporting_evidence = [image]
    validate_finding(f, allowed, set(), claim)
    drop_unlocated_quotes(f, allowed)
    assert any("no located textual evidence" in p for p in validate_finding(f, allowed, set(), claim))


def test_material_methods_concern_cannot_be_ignored_or_support_a_positive_finding(claim):
    quote = EvidenceQuote(source_id="methods", source_text="Observational associations were measured.")
    f = finding(quote, Verdict.NO_COUNTEREVIDENCE)
    allowed = {"methods": quote.source_text}
    concerns = [{"concern_id": "M2"}]
    # A concern the model silently skips is advisory, not a blocking problem: it's recorded as a
    # limitation for the reader, not a forced repair -- only a *material, unresolved* concern (below)
    # actually blocks a positive verdict.
    assert not validate_finding(f, allowed, set(), claim, concerns)
    assert any("M2" in note for note in f.limitations)
    f.method_concern_responses = [
        MethodConcernResponse(
            concern_id="M2",
            resolution="unresolved",
            material_to_claim=True,
            rationale="No causal identification design is supplied for the physical causal claim.",
        )
    ]
    assert any("material unresolved" in p for p in validate_finding(f, allowed, set(), claim, concerns))
    f.decisive_test_missing = True
    f.verdict = Verdict.FURTHER_TESTING
    assert not validate_finding(f, allowed, set(), claim, concerns)
    # A descriptive association does not require causal identification.
    f.method_concern_responses[0].resolution = "not_applicable"
    f.method_concern_responses[0].material_to_claim = False
    f.method_concern_responses[0].rationale = "This claim describes the fitted association only."
    f.decisive_test_missing = False
    f.verdict = Verdict.NO_COUNTEREVIDENCE
    assert not validate_finding(f, allowed, set(), claim, concerns)
    f.method_concern_responses *= 2
    assert validate_finding(f, allowed, set(), claim, concerns)


def _plan_with_assumption(assumption, statement="A stated statistical property holds."):
    return FalsificationPlan(
        testability="testable",
        statement=statement,
        scope=["the stated sample"],
        assumptions=[assumption],
        falsifier="An observation contradicting the stated property under the stated assumption.",
    )


def test_counterevidence_violating_the_claims_own_iid_assumption_is_rejected(claim):
    # Mirrors the false positive on Claim 3 in evaluation/gemini_direct_20260917/comparison.md:
    # the property is stated for independent observations; a "counterexample" built from
    # correlated observations does not test the theorem the manuscript actually asserts.
    plan = _plan_with_assumption(
        "Observations are independent and identically distributed.",
        statement="The variance of the sample mean equals sigma^2 / n for iid observations.",
    )
    claim_with_plan = claim.model_copy(update={"falsification_plan": plan})
    quote = EvidenceQuote(
        source_id="methods",
        source_text=(
            "Using positively correlated, autocorrelated observations, the sample mean's "
            "variance exceeds sigma^2 / n."
        ),
    )
    f = finding(quote, Verdict.CONTRADICTED)
    f.challenging_evidence = [quote]
    f.rationale = "Correlated observations increase the variance of the sample mean beyond sigma^2 / n."
    allowed = {"methods": quote.source_text}
    problems = validate_finding(f, allowed, set(), claim_with_plan)
    assert any("stated assumption" in p for p in problems)


def test_counterevidence_violating_the_claims_own_normality_assumption_is_rejected(claim):
    # Mirrors the false positive on Claim 10: coverage is stated for normal data; nonnormal
    # counterexamples do not refute it.
    plan = _plan_with_assumption(
        "The underlying observations are normally distributed.",
        statement="The stated interval achieves its nominal coverage under a normal distribution.",
    )
    claim_with_plan = claim.model_copy(update={"falsification_plan": plan})
    quote = EvidenceQuote(
        source_id="methods",
        source_text="With nonnormal, heavy-tailed data the interval's coverage falls below the nominal rate.",
    )
    f = finding(quote, Verdict.CONTRADICTED)
    f.challenging_evidence = [quote]
    f.rationale = "Heavy-tailed, nonnormal data reduce coverage below the nominal rate."
    allowed = {"methods": quote.source_text}
    problems = validate_finding(f, allowed, set(), claim_with_plan)
    assert any("stated assumption" in p for p in problems)


def test_counterevidence_consistent_with_stated_assumptions_is_not_rejected(claim):
    plan = _plan_with_assumption("Observations are independent and identically distributed.")
    claim_with_plan = claim.model_copy(update={"falsification_plan": plan})
    quote = EvidenceQuote(
        source_id="methods",
        source_text="Even under the stated iid assumption, a documented computational error changes the constant.",
    )
    f = finding(quote, Verdict.CONTRADICTED)
    f.challenging_evidence = [quote]
    f.rationale = "A located computational error under the iid assumption changes the constant."
    allowed = {"methods": quote.source_text}
    problems = validate_finding(f, allowed, set(), claim_with_plan)
    assert not any("stated assumption" in p for p in problems)


def test_concern_filter_keeps_only_claim_relevant_methods_observations(claim):
    manuscript_ids = {"manuscript_p001_b001"}
    linked = MethodObservation(
        title="Train/test split unit",
        category="limitation",
        evidence=[EvidenceQuote(source_id="manuscript_p001_b001", source_text="Patches were split by tile.")],
        implication="Dependence between patches could inflate reported accuracy.",
        countercheck="Authors report tile-level splitting elsewhere.",
        suggested_check="Confirm no tile overlap between folds.",
    )
    unrelated = MethodObservation(
        title="Unrelated data-availability note",
        category="limitation",
        evidence=[
            EvidenceQuote(
                source_id="manuscript_p009_b003", source_text="Weather station records were archived offline."
            )
        ],
        implication="A different section's supplementary data are not posted.",
        countercheck="Not discussed further.",
        suggested_check="Request the archived records.",
    )
    strength = MethodObservation(
        title="Reasonable baseline",
        category="strength",
        evidence=[EvidenceQuote(source_id="manuscript_p001_b001", source_text="Patches were split by tile.")],
        implication="The comparison baseline is standard.",
        countercheck="None needed.",
        suggested_check="",
    )
    kept = relevant_concerns(claim, manuscript_ids, [linked, unrelated, strength])
    assert kept == [linked]


async def test_one_503_keeps_other_claim_and_no_placeholder_score(settings, paper, claim):
    claim.chunk_id = paper.chunks[-1].chunk_id
    claim.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=claim.normalized_claim,
        scope=["Specified benchmark"],
        assumptions=["Matched hardware"],
        falsifier="Reproducible loss of speed advantage",
    )
    claims = [claim, claim.model_copy(update={"claim_id": "C2"})]
    assessments = [assess_claim(c, [], Coverage(), {}, {}) for c in claims]

    class Model:
        supports_vision = False
        active = peak = 0

        async def structured(self, task, system, payload, schema):
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(0.01)
                if payload["claim"]["claim_id"] == "C2":
                    raise ProviderError("Gemini HTTP 503: high demand")
                passage = payload["manuscript_passages"][0]
                return finding(EvidenceQuote(source_id=passage["source_id"], source_text=passage["text"]))
            finally:
                self.active -= 1

    model = Model()
    await review_claims(paper, assessments, {}, model, Store(settings.data_dir), "partial", None, "fast")
    assert assessments[0].falsification.status == "complete"
    assert assessments[1].falsification.status == "incomplete"
    assert assessments[1].falsification.finding is None
    assert model.peak <= 2


async def test_recheck_can_withdraw_a_proposed_refutation(settings, paper, claim):
    claim.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=claim.normalized_claim,
        scope=["Benchmark"],
        assumptions=[],
        falsifier="Failure on matching benchmark",
    )
    a = assess_claim(claim, [], Coverage(), {}, {})
    passage = claim_passages(paper, claim)[0]
    quote = EvidenceQuote(source_id=passage["source_id"], source_text=passage["text"])
    from papercheck.models import EvidenceSource

    external = EvidenceSource(
        source_id="published_result",
        candidate_id="published",
        kind="full_text",
        text="The repeated matched benchmark showed no speed advantage, but its baseline used additional processors.",
        url="https://example.org/fixture",
    )
    challenge = EvidenceQuote(source_id=external.source_id, source_text=external.text)
    negative = finding(quote, Verdict.CONTRADICTED)
    negative.challenging_evidence = [challenge]
    model = type("MockModel", (), {"supports_vision": False})()
    model.structured = AsyncMock(side_effect=[negative, finding(quote)])
    activities = []
    await review_claims(
        paper,
        [a],
        {claim.claim_id: [external]},
        model,
        Store(settings.data_dir),
        "recheck",
        None,
        "fast",
        activity=activities.append,
    )
    assert activities[0].startswith("Testing Claim 1:")
    assert activities[1].startswith("Rechecking assumptions and evidence for Claim 1:")
    assert a.falsification.rechecked
    assert a.falsification.finding.verdict == Verdict.FURTHER_TESTING
    assert model.structured.call_args.args[0] == "falsification_recheck"


def test_later_candidates_only_eligible_for_validity(paper, candidate):
    candidate.publication_date = date_parts([2025, 5, 1], "test")
    assess_eligibility(candidate, paper, date(2020, 1, 1))
    assert candidate.validity_eligible
    assert candidate.eligibility == "excluded"
    candidate.title = paper.title
    assess_eligibility(candidate, paper, date(2020, 1, 1))
    assert not candidate.validity_eligible


def test_withheld_dois_are_never_evidence(paper, candidate):
    # Evaluation runs withhold e.g. a resubmission of the tested preprint, whatever its date.
    candidate.doi = "10.5194/hess-2022-p1222"
    candidate.publication_date = date_parts([2010, 5, 1], "test")
    assess_eligibility(candidate, paper, date(2020, 1, 1), frozenset({"10.5194/hess-2022-p1222"}))
    assert candidate.eligibility == "excluded" and not candidate.validity_eligible
    assess_eligibility(candidate, paper, date(2020, 1, 1))
    assert candidate.eligibility == "prior" and candidate.validity_eligible


@pytest.mark.parametrize("limit", [8, 16])
async def test_visual_budget_counts_distinct_pages(settings, paper, claim, monkeypatch, limit):
    sample = paper.chunks[0]
    paper.chunks = [
        sample.model_copy(
            update={
                "text": f"Figure {i}. Runtime of conditional image simulation.",
                "role": "body",
                "chunk_id": f"fig{i}",
                "location": sample.location.model_copy(update={"page": i, "section": "Results"}),
            }
        )
        for i in range(1, 25)
    ]
    monkeypatch.setattr("papercheck.services.falsification.render_page", lambda *args: b"image")
    images, pending, metadata, warnings = await prepare_images(
        paper, [claim], {}, Store(settings.data_dir), None, limit
    )
    # The analysis-wide limit bounds rendering; each claim then receives only its best pages.
    from papercheck.services.falsification import IMAGES_PER_CLAIM

    assert len(metadata) == limit
    assert len(images[claim.claim_id]) == IMAGES_PER_CLAIM
    assert pending[claim.claim_id] == 24 - IMAGES_PER_CLAIM
    assert not warnings


def test_reproduced_by_paperchecker_true_is_clamped_to_false_instead_of_rejected():
    # A model mistaking "I can derive this myself" for "reproduced" used to crash the whole
    # claim to Incomplete via a pydantic ValidationError; the correct value is always known in
    # advance, so it is now silently normalized instead of rejected.
    d = DemonstrationConclusion(
        judgment="Not demonstrated in evidence examined",
        rationale="",
        demonstrated_statement="",
        conditions=[],
        evidence=[],
        test_or_derivation="",
        uncertainty="",
        independent_evidence=[],
        independence_limits="",
        remaining_gaps=[],
        reproduced_by_paperchecker=True,
    )
    assert d.reproduced_by_paperchecker is False


def test_proposed_test_executed_true_is_clamped_to_false_instead_of_rejected():
    # Same failure class, live-observed on this sibling field: a model claiming an unexecuted
    # proposed test was executed used to crash the whole claim via a pydantic ValidationError.
    t = ProposedTest(
        description="d", required_data="r", comparison="c", measurements="m", refuting_outcome="o", executed=True
    )
    assert t.executed is False


def test_quote_location_and_validation_are_case_insensitive():
    source = "The effect was Statistically Significant across all cohorts studied here."
    assert locate_quote("the effect was statistically significant across all cohorts", source)
    problems = validate_quotes(
        [
            EvidenceQuote(
                source_id="s1",
                source_text="THE EFFECT WAS STATISTICALLY SIGNIFICANT ACROSS ALL COHORTS",
            )
        ],
        {"s1": source},
    )
    assert not problems


def test_established_principle_verdict_needs_a_specific_named_principle_not_a_citation(claim):
    quote = EvidenceQuote(
        source_id="manuscript_p001_b001",
        source_text="Zero Pearson correlation is defined for these two clinical biomarkers.",
    )
    f = finding(quote, Verdict.CONTRADICTED_BY_PRINCIPLE)
    f.challenging_evidence = [quote]
    allowed = {"manuscript_p001_b001": quote.source_text}
    # No decisive external citation is required for this tier, but a vague/empty principle is rejected.
    assert any("established_principle" in p for p in validate_finding(f, allowed, set(), claim))
    f.established_principle = "vague"
    assert any("established_principle" in p for p in validate_finding(f, allowed, set(), claim))
    f.established_principle = (
        "Definition of Pearson correlation as a linear-association measure — probability theory"
    )
    assert not validate_finding(f, allowed, set(), claim)


async def test_uncited_contradiction_downgrades_to_principle_tier_when_named(settings, paper, claim):
    claim.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=claim.normalized_claim,
        scope=["The stated benchmark"],
        assumptions=[],
        falsifier="A documented counterexample under matching conditions",
    )
    a = assess_claim(claim, [], Coverage(), {}, {})
    passages = claim_passages(paper, claim)
    passage = next(p for p in passages if p["text"].strip() != claim.verbatim_text.strip())
    quote = EvidenceQuote(source_id=passage["source_id"], source_text=passage["text"])

    def uncited_contradiction(verdict):
        f = finding(quote, verdict)
        f.challenging_evidence = [quote]
        f.established_principle = (
            "Definition of Pearson correlation as a linear-association measure — probability theory"
        )
        return f

    model = type("MockModel", (), {"supports_vision": False})()
    model.structured = AsyncMock(
        side_effect=[
            # Only one initial attempt: the sole problem (missing external citation) is
            # structurally unfixable, so the plain repair attempt is now skipped entirely and the
            # downgrade below fires straight after attempt 0 -- then the recheck runs as usual.
            uncited_contradiction(Verdict.CONTRADICTED),
            uncited_contradiction(Verdict.CONTRADICTED_BY_PRINCIPLE),
        ]
    )
    await review_claims(paper, [a], {}, model, Store(settings.data_dir), "principle", None, "fast")
    assert a.falsification.status == "complete"
    assert a.falsification.finding.verdict == Verdict.CONTRADICTED_BY_PRINCIPLE
    assert model.structured.call_args.args[0] == "falsification_recheck"
    assert model.structured.call_count == 2


async def test_uncited_contradiction_without_a_named_principle_still_downgrades_to_further_testing(
    settings, paper, claim
):
    # The downgrade path reconstructs supporting_evidence directly from claim.chunk_id/verbatim_text,
    # so both must genuinely correspond to real parsed manuscript content for that reconstruction to
    # validate; the shared `claim` fixture's defaults are not drawn from this parsed demo PDF.
    claim.chunk_id = "p001_b004"
    claim.verbatim_text = (
        "We introduce a new conditional simulation workflow using training images for geological modeling."
    )
    claim.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=claim.normalized_claim,
        scope=["The stated benchmark"],
        assumptions=[],
        falsifier="A documented counterexample under matching conditions",
    )
    a = assess_claim(claim, [], Coverage(), {}, {})
    passages = claim_passages(paper, claim)
    passage = next(p for p in passages if p["text"].strip() != claim.verbatim_text.strip())
    quote = EvidenceQuote(source_id=passage["source_id"], source_text=passage["text"])
    f = finding(quote, Verdict.CONTRADICTED)
    f.challenging_evidence = [quote]
    model = type("MockModel", (), {"supports_vision": False})()
    model.structured = AsyncMock(side_effect=[f, f])
    await review_claims(paper, [a], {}, model, Store(settings.data_dir), "no-principle", None, "fast")
    assert a.falsification.status == "complete"
    assert a.falsification.finding.verdict == Verdict.FURTHER_TESTING
    # The sole problem (missing external citation) is structurally unfixable: the plain repair
    # attempt is skipped entirely rather than spending a second request on a ~10% organic fix rate.
    assert model.structured.call_count == 1


async def test_overstatement_quoting_only_the_claim_becomes_further_testing(settings, paper, claim):
    # counterfactual_long, Mistral: "Overstated" with no challenging quote beyond the claim was Incomplete.
    claim.chunk_id = "p001_b004"
    claim.verbatim_text = (
        "We introduce a new conditional simulation workflow using training images for geological modeling."
    )
    claim.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=claim.normalized_claim,
        scope=["The stated benchmark"],
        assumptions=[],
        falsifier="A documented counterexample under matching conditions",
    )
    a = assess_claim(claim, [], Coverage(), {}, {})
    quote = EvidenceQuote(source_id="manuscript_" + claim.chunk_id, source_text=claim.verbatim_text)
    f = finding(quote, Verdict.OVERSTATED)
    f.scope_mismatch = "The claim generalizes beyond the tested cases."
    model = type("MockModel", (), {"supports_vision": False})()
    model.structured = AsyncMock(side_effect=[f, f.model_copy(deep=True)])
    await review_claims(paper, [a], {}, model, Store(settings.data_dir), "overstated", None, "fast")
    assert a.falsification.status == "complete"
    assert a.falsification.finding.verdict == Verdict.FURTHER_TESTING
    assert "'Overstated' finding could not be supported" in a.falsification.finding.rationale


async def test_the_claim_itself_is_tested_even_if_the_plan_states_its_negation(settings, paper, claim):
    # Mistral often wrote the plan statement as the claim's negation, which inverted the verdicts.
    claim.chunk_id = "p001_b004"
    claim.verbatim_text = (
        "We introduce a new conditional simulation workflow using training images for geological modeling."
    )
    claim.falsification_plan = FalsificationPlan(
        testability="testable",
        statement="The workflow does not use training images.",
        scope=["The stated benchmark"],
        assumptions=[],
        falsifier="A documented counterexample under matching conditions",
    )
    a = assess_claim(claim, [], Coverage(), {}, {})
    quote = EvidenceQuote(source_id="manuscript_" + claim.chunk_id, source_text=claim.verbatim_text)
    model = type("MockModel", (), {"supports_vision": False})()
    model.structured = AsyncMock(return_value=finding(quote, Verdict.NO_COUNTEREVIDENCE))
    await review_claims(paper, [a], {}, model, Store(settings.data_dir), "direction", None, "fast")
    payload = model.structured.call_args_list[0].args[2]
    assert payload["assessment_target"]["statement"] == claim.normalized_claim
    assert "does not use" not in str(payload)


async def test_mechanical_repair_problem_still_gets_a_repair_attempt_and_can_succeed(settings, paper, claim):
    claim.chunk_id = "p001_b004"
    claim.verbatim_text = (
        "We introduce a new conditional simulation workflow using training images for geological modeling."
    )
    claim.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=claim.normalized_claim,
        scope=["The stated benchmark"],
        assumptions=[],
        falsifier="A documented counterexample under matching conditions",
    )
    a = assess_claim(claim, [], Coverage(), {}, {})
    methods = MethodsAssessment(
        status="complete",
        finding=MethodsConclusion(
            observations=[
                MethodObservation(
                    title="Train/test split unit",
                    category="limitation",
                    evidence=[
                        EvidenceQuote(source_id="manuscript_p001_b004", source_text=claim.verbatim_text)
                    ],
                    implication="Dependence between patches could inflate reported accuracy.",
                    countercheck="Authors report tile-level splitting elsewhere.",
                    suggested_check="Confirm no tile overlap between folds.",
                )
            ],
            scope="Whole manuscript",
            missing_materials=[],
        ),
    )
    quote = EvidenceQuote(source_id="manuscript_p001_b004", source_text="It contains no research findings.")
    incomplete_response = finding(quote, Verdict.NO_COUNTEREVIDENCE)
    # Reference a concern_id that was never supplied: a purely mechanical, locatable confusion
    # (unlike a merely *missing* response, which is advisory and no longer forces a repair).
    incomplete_response.method_concern_responses = [
        MethodConcernResponse(
            concern_id="M99", resolution="not_applicable", material_to_claim=False, rationale="Wrong id."
        )
    ]
    repaired_response = finding(quote, Verdict.NO_COUNTEREVIDENCE)
    repaired_response.method_concern_responses = [
        MethodConcernResponse(
            concern_id="M1", resolution="not_applicable", material_to_claim=False, rationale="Not material here."
        )
    ]
    model = type("MockModel", (), {"supports_vision": False})()
    # A third response for the always-on recheck that follows a NO_COUNTEREVIDENCE verdict.
    model.structured = AsyncMock(side_effect=[incomplete_response, repaired_response, repaired_response])
    await review_claims(
        paper, [a], {}, model, Store(settings.data_dir), "mechanical-repair", None, "fast", methods=methods
    )
    assert a.falsification.status == "complete"
    assert model.structured.call_args_list[1].args[0] == "falsification_repair"


async def test_relevant_concerns_are_not_leaked_back_in_via_manuscript_extension(settings, paper, claim):
    # Regression for a bug the repair-rate audit surfaced: manuscript.extend() used to inject every
    # methods concern's own evidence chunk into the claim's manuscript passages BEFORE
    # relevant_concerns() checked whether that evidence already overlapped the claim's own
    # manuscript context -- making that check trivially true for almost every concern and
    # defeating the filter. An unrelated concern must stay excluded from what's actually sent.
    claim.chunk_id = "anchor"
    claim.verbatim_text = (
        "We introduce conditional image simulation for geological training data using patch quilting."
    )
    claim.location = claim.location.model_copy(update={"paragraph_id": "anchor"})
    claim.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=claim.normalized_claim,
        scope=["The stated benchmark"],
        assumptions=[],
        falsifier="A documented counterexample under matching conditions",
    )
    # Distinct from claim.verbatim_text (only used for term-relevance scoring): must not start with
    # a "we introduce/discuss/present..." phrase, or the unrelated "announces a topic but supplies
    # no substantive evidence" quote check would fire and contaminate this test with a second,
    # unrelated validation problem.
    anchor_text = "The training image approach reduces computation time in this synthetic benchmark."
    sample = paper.chunks[0]
    anchor_chunk = sample.model_copy(
        update={
            "chunk_id": "anchor",
            "role": "body",
            "text": anchor_text,
            "location": sample.location.model_copy(update={"section": "Abstract", "page": 1}),
        }
    )
    filler = [
        sample.model_copy(
            update={
                "chunk_id": f"filler{i}",
                "role": "body",
                "text": "The unrelated widget factory processes inventory logistics daily for retail distribution networks.",
                "location": sample.location.model_copy(update={"section": "Methods", "page": 2}),
            }
        )
        for i in range(10)
    ]
    target = sample.model_copy(
        update={
            "chunk_id": "target_unrelated",
            "role": "body",
            "text": "The unrelated widget factory processes inventory logistics daily for retail distribution networks, unlike anything else.",
            "location": sample.location.model_copy(update={"section": "Methods", "page": 9}),
        }
    )
    paper2 = paper.model_copy(update={"chunks": [anchor_chunk, *filler, target]})
    a = assess_claim(claim, [], Coverage(), {}, {})
    linked = MethodObservation(
        title="Linked concern",
        category="limitation",
        evidence=[EvidenceQuote(source_id="manuscript_anchor", source_text=anchor_text)],
        implication="Directly tied to this claim's own manuscript passage.",
        countercheck="None.",
        suggested_check="",
    )
    unrelated = MethodObservation(
        title="Unrelated logistics concern",
        category="limitation",
        evidence=[
            EvidenceQuote(
                source_id="manuscript_target_unrelated",
                source_text=target.text,
            )
        ],
        implication="Concerns an unrelated part of the manuscript.",
        countercheck="None.",
        suggested_check="",
    )
    methods = MethodsAssessment(
        status="complete",
        finding=MethodsConclusion(observations=[linked, unrelated], scope="Whole manuscript", missing_materials=[]),
    )
    captured_concerns = []

    async def structured(task, system, payload, schema, **kwargs):
        if not captured_concerns:
            captured_concerns.extend(payload["method_concerns"])
        quote = EvidenceQuote(source_id="manuscript_anchor", source_text=anchor_text)
        f = finding(quote, Verdict.NO_COUNTEREVIDENCE)
        f.method_concern_responses = [
            MethodConcernResponse(
                concern_id=c["concern_id"], resolution="not_applicable", material_to_claim=False, rationale="n/a"
            )
            for c in payload["method_concerns"]
        ]
        return f

    model = type("MockModel", (), {"supports_vision": False})()
    model.structured = structured
    await review_claims(
        paper2, [a], {}, model, Store(settings.data_dir), "concern-leak", None, "fast", methods=methods
    )
    assert a.falsification.status == "complete"
    assert [c["title"] for c in captured_concerns] == ["Linked concern"]


async def test_invalid_quotation_alone_downgrades_instead_of_failing_the_whole_claim(settings, paper, claim):
    claim.chunk_id = "p001_b004"
    claim.verbatim_text = (
        "We introduce a new conditional simulation workflow using training images for geological modeling."
    )
    claim.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=claim.normalized_claim,
        scope=["The stated benchmark"],
        assumptions=[],
        falsifier="A documented counterexample under matching conditions",
    )
    a = assess_claim(claim, [], Coverage(), {}, {})
    bad_quote = EvidenceQuote(source_id="manuscript_p001_b001", source_text="This text was never actually written.")
    f = finding(bad_quote, Verdict.CONTRADICTED)
    f.challenging_evidence = [bad_quote]
    model = type("MockModel", (), {"supports_vision": False})()
    model.structured = AsyncMock(side_effect=[f, f])
    await review_claims(paper, [a], {}, model, Store(settings.data_dir), "invalid-quote", None, "fast")
    assert a.falsification.status == "complete"
    assert a.falsification.finding.verdict == Verdict.FURTHER_TESTING



async def test_figure_ranking_favors_claim_specific_timing_over_generic_simulation_terms(
    settings, paper, claim, monkeypatch
):
    sample = paper.chunks[0]
    texts = [
        "Figure 1. Conditional simulation methods and simulation results.",
        "Figure 2. CPU runtime comparison averaged over ten realizations.",
        "Conditional simulation is described in Figure 1; CPU runtime is measured in Figure 2.",
    ]
    paper.chunks = [
        sample.model_copy(
            update={
                "chunk_id": f"b{i}",
                "role": "body",
                "text": t,
                "location": sample.location.model_copy(update={"page": i + 1, "section": "Results"}),
            }
        )
        for i, t in enumerate(texts)
    ]
    claim.chunk_id = "b2"
    claim.normalized_claim = "The conditional simulation method reduces CPU runtime."
    claim.verbatim_text = texts[2]
    claim.components.keywords = ["CPU runtime"]
    monkeypatch.setattr("papercheck.services.falsification.render_page", lambda *args: b"image")
    _, _, metadata, _ = await prepare_images(paper, [claim], {}, Store(settings.data_dir), None, 1)
    assert [m["page"] for m in metadata] == [2]


SOURCE = (
    "When focusing on the dependence between extremes, we observe a consistent pattern across all three "
    "datasets (observations, block-sampled data, and downscaled projections)."
)


def test_near_miss_quotation_is_snapped_to_the_exact_source_text():
    # Spacing and hyphenation slips used to cost a full repair call each.
    whole = EvidenceQuote(source_id="s1", source_text=SOURCE.replace("extremes,", "extremes ,").replace("block-", "block "))
    inner = EvidenceQuote(source_id="s1", source_text="we observe a consistent pattern across all three data sets (observations, block sampled data")
    assert validate_quotes([whole, inner], {"s1": SOURCE}) == []
    assert whole.source_text == SOURCE and inner.source_text in SOURCE


def test_paraphrase_or_unknown_source_is_not_snapped():
    paraphrase = EvidenceQuote(
        source_id="s1", source_text="We see a consistent pattern of dependence between extremes in all three datasets."
    )
    elsewhere = EvidenceQuote(source_id="unknown", source_text=SOURCE.replace("extremes,", "extremes ,"))
    assert validate_quotes([paraphrase], {"s1": SOURCE})
    assert validate_quotes([elsewhere], {"s1": SOURCE})  # near-misses are only accepted in their own source


def test_untested_no_counterevidence_is_relabelled_further_testing():
    from papercheck.models import FalsificationPlan, MethodConcernResponse
    from papercheck.services.falsification import settle_untested

    plan = FalsificationPlan(
        testability="testable", statement="The method preserves dependence.", scope=[], assumptions=[],
        falsifier="Dependence differs significantly between observed and sampled series.",
    )
    quote = EvidenceQuote(source_id="s1", source_text=SOURCE)
    flagged = finding(quote, Verdict.NO_COUNTEREVIDENCE)
    flagged.decisive_test_missing, flagged.proposed_tests = True, []
    assert settle_untested(flagged, plan)
    assert flagged.verdict == Verdict.FURTHER_TESTING and flagged.proposed_tests
    assert "Relabelled by PaperChecker" in flagged.limitations[-1]
    concern = finding(quote, Verdict.NO_COUNTEREVIDENCE)
    concern.decisive_test_missing = False
    concern.method_concern_responses = [
        MethodConcernResponse(concern_id="M1", resolution="unresolved", material_to_claim=True, rationale="Open")
    ]
    assert settle_untested(concern, plan)
    assert concern.verdict == Verdict.FURTHER_TESTING and concern.decisive_test_missing
    tested = finding(quote, Verdict.NO_COUNTEREVIDENCE)
    tested.decisive_test_missing = False
    assert not settle_untested(tested, plan) and tested.verdict == Verdict.NO_COUNTEREVIDENCE


def test_external_evidence_budget_and_compact_sources():
    from papercheck.models import EvidenceSource
    from papercheck.services.falsification import (
        EXTERNAL_CHARS,
        PASSAGES_PER_SOURCE,
        budget_passages,
        model_source,
    )

    def source(sid, cid, kind, size):
        return EvidenceSource(source_id=sid, candidate_id=cid, kind=kind, text="x" * size, url="https://example.org")

    passages = [source(f"a{i}", "a", "full_text", 1000) for i in range(10)]
    passages += [source(f"b{i}", "b", "full_text", 9000) for i in range(4)] + [source("c", "c", "abstract", 500)]
    kept = budget_passages(passages)
    assert kept[0].source_id == "c"  # short abstracts come first
    assert sum(s.candidate_id == "a" for s in kept) == PASSAGES_PER_SOURCE
    assert sum(len(s.text) for s in kept) <= EXTERNAL_CHARS
    assert set(model_source(kept[0])) == {"source_id", "kind", "text"}
