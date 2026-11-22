"""Located, scope-aware attempts to challenge claims; never numerical truth estimates.

Per-claim validity stage, called by pipeline.py after evidence retrieval: one model call per claim tests
it against manuscript passages, external sources and page images; deterministic rules then validate,
repair, relabel or downgrade the verdict before it enters the report.
"""

import asyncio
import math
import re
from collections import Counter
from itertools import zip_longest

from ..models import (
    EvidenceQuote,
    FalsificationAssessment,
    FalsificationConclusion,
    ProposedTest,
)
from ..models import FalsificationVerdict as Verdict
from ..parser import render_page
from ..providers.images import PageImage
from ..providers.scholarly import ProviderError
from ..text import meaningful_tokens, normalize, tokens
from .activity import claim_activity, source_activity
from .evidence import model_source, select_passages
from .quoted_evidence import locate_quote, validate_quotes
from .review import claim_passages

PROMPT = """Review ONE scientific claim against its assessment_target (statement, scope, assumptions and
falsifier) and the supplied evidence. Apply Popper's risky-test principle with Duhem's auxiliary-assumption
caution and Mayo's severe testing: state whether the actual tests could expose meaningful departures.
Scope: preserve the original conditions, quantifiers, baselines, dimensionality, conditioning, data and hardware.
Atomic claims are not universal unless stated so. If the target is narrower than the quoted author assertion,
assess that scope mismatch instead of declaring the broad claim supported. If a draft combines distinct
assertions, assess only the target and flag the others as unassessed. Do not substitute a novelty objection;
originality is assessed separately. Later papers may challenge validity but never establish priority.
Evidence: assess methods, results and limitations; repeated assertions or citations are not independent
evidence. Parameters with similar names need not measure the same phenomenon: show the mapping of inputs,
quantities and outcomes before treating evidence as a counterexample. For timing comparisons, identify which
method received extra processors and the direction of the possible advantage. Consider opposing observations
and author qualifications; reject unsupported criticisms as well. scope_matches means the evidence's
population, setting, definitions and assumptions apply, NOT that it agrees with the claim: disagreement under
the same conditions has scope_matches=true.
Statistics: one stochastic draw, nonsignificance, or a failed replication under different conditions is not
refutation. Statistical equivalence needs a defined metric/tolerance and informative uncertainty. Distinguish
significance, effect magnitude, power, multiple testing and exploratory analyses. Missing preregistration is not
refutation or misconduct. Fitted-model attribution cannot show a physical causal effect without an
identification argument; for a purely descriptive claim, explain why causal identification is not required.
Methods concerns: method_concerns come from a separate model pass and are not authoritative. For EACH one,
return a method_concern_responses entry (concern_id; resolution addressed, not_applicable or unresolved;
material_to_claim; a specific rationale). Addressed means the supplied evidence resolves it for this claim,
not that the authors acknowledge it.
Decisive tests: set decisive_test_missing=true when the evidence lacks an observation, derivation or experiment
essential to this claim, including when a material concern stays unresolved. Then, without a substantiated
contradiction or overstatement, the verdict is Further testing required, even if nobody disputes the assertion.
An assertion of identical distributions is not a derivation. A located algorithm description can address a
structural algorithm property.
Verdicts (all provisional; absence of counterevidence does not prove truth; do not force contradictions):
- Contradicted: reliable PUBLISHED counterevidence conflicts with the claim under matching conditions. It needs a
  located external source; your own calculation, memory or the general review cannot establish it. A derived
  incompatibility with a quoted published equation, definition or theorem can be decisive when all assumptions
  are supplied: explain the derivation (not an executed experiment) and check its assumptions.
- Contradicted by established principle: only when no external citation was located but the claim contradicts a
  textbook principle of mathematics, statistics or logic that follows from the manuscript's own definitions.
  Name it in established_principle (e.g. "Definition of Pearson correlation as a linear-association measure -
  probability theory") and quote the manuscript's definitions in challenging_evidence.
- Overstated: quote the author's wording AND the limiting evidence, and always fill scope_mismatch (inferential
  mismatches such as association versus causation count). Missing replication alone is not overstatement.
- No counterevidence found in evidence examined: relevant material was examined, with no substantiated
  contradiction and no decisive missing test; state which tests the claim survived and their limits.
- Further testing required: name the concrete missing observation or discriminating test.
Quotations: every finding needs exact contiguous quotations with their supplied source IDs. Put a published
quote that challenges the claim in challenging_evidence. Quote substantive methods, results, definitions,
equations or qualifications: not a sentence announcing a topic, and not the claim repeated. Preserve the supplied
equation serialization exactly. If decisive published passages are unavailable, choose Further testing required
and say what is missing.
Images: labelled by image_id and page. Record visual_observations separately, never as quotations; never invent
plot values; explain axes, baseline and conditions; flag a pending visual check if a relevant image is missing.
Proposed tests are unexecuted: give required data, comparison, measurements and a refuting outcome that
contradicts the EXACT claim (a test on more cores cannot refute a two-core claim; new settings are exploration,
not refutation). Do not invent thresholds absent from the manuscript. Statistical refuting outcomes need effect
sizes and uncertainty, not a lone p-value.
Use concise evidence-based explanations. Judge claims, never author motives or AI authorship. Return empty
strings/lists where a field does not apply."""


# A stated assumption naming one of these conditions is violated when the proposed
# counterevidence itself describes the paired condition instead: e.g. a claim assumed to hold
# for independent/iid observations cannot be refuted by a counterexample built from correlated
# ones, and a claim assumed to hold under normality cannot be refuted using nonnormal data.
# These pairs generalize the concrete false positives found when comparing PaperChecker against
# a direct, unvalidated model review of the same benchmark (evaluation/gemini_direct_20260917).
ASSUMPTION_VIOLATION_CUES = (
    ("independen", ("correlat", "autocorrelat", "dependen", "not independent")),
    ("iid", ("correlat", "autocorrelat", "dependen", "non-iid", "not iid")),
    ("identically distribut", ("different distribution", "heterogeneous", "not identically")),
    ("normal", ("nonnormal", "non-normal", "not normal", "skewed", "heavy-tail", "heavy tail")),
    ("gaussian", ("nongaussian", "non-gaussian", "not gaussian")),
)

# A repair attempt resends the same payload and asks the model to look again; that only helps for
# a locatable, mechanical problem (a misquoted source, an unaddressed methods-concern id). These
# three problems are structural instead -- the decisive citation, evidence or image genuinely is
# not in what was supplied, so re-asking cannot conjure it. An audit of stored run artifacts found
# repairs whose only problem was one of these succeeded organically about 10% of the time (and most
# of those "successes" were this module's own downgrade logic overwriting the verdict, not the
# model fixing anything), versus 79-96% for the mechanical categories. Skipping the repair for this
# set only removes a second full-price request that rarely changes the outcome; the existing
# downgrade/incomplete handling below still runs on whatever `problems` remain either way.
STRUCTURALLY_UNFIXABLE_PROBLEMS = (
    "requires located published external counterevidence",
    "The finding has no located textual evidence.",
    "cites an image that was not supplied.",
)


# Per-claim external evidence budget. Uncapped, one claim carried ~29 passages (42k characters), most
# of them several passages from the same document; four per source keeps the strongest ones.
PASSAGES_PER_SOURCE = 4
EXTERNAL_CHARS = 24000
# At most this many page images per claim (the analysis-wide limit is 16): every figure page used to be
# re-sent to every claim.
IMAGES_PER_CLAIM = 4


def default_test(plan):
    """A generic unexecuted test built from the recorded falsifier, for findings that lack one."""
    return ProposedTest(
        description="Obtain a published test or applicable derivation for the recorded falsifier",
        required_data="Located published definitions, results and assumptions covering: " + plan.statement,
        comparison="Compare the published outcome with the recorded claim under matching conditions",
        measurements="The quantities and conditions identified in the recorded falsification plan",
        refuting_outcome=plan.falsifier,
    )


def settle_untested(finding, plan):
    """Relabel a finding whose own flags say the claim was not decisively tested; return True if changed.

    A model sometimes answers "No counterevidence found" while also reporting a missing decisive test or an
    unresolved material methods concern. Those flags mean the claim was not actually tested, so the honest
    verdict is "Further testing required". Settling this in code replaces a full repair call, or an
    Incomplete claim when the repair repeated the slip (seen with Mistral Small on Rivoire2026).
    """
    unresolved = any(r.resolution == "unresolved" and r.material_to_claim for r in finding.method_concern_responses)
    if not (finding.decisive_test_missing or unresolved):
        return False
    changed = False
    if finding.verdict == Verdict.NO_COUNTEREVIDENCE:
        finding.verdict = Verdict.FURTHER_TESTING
        finding.limitations.append(
            "Relabelled by PaperChecker from 'No counterevidence found' to 'Further testing required': the "
            "assessment itself identified a missing decisive test or an unresolved material methods concern."
        )
        changed = True
    if not finding.decisive_test_missing:
        finding.decisive_test_missing = True
        changed = True
    if finding.verdict == Verdict.FURTHER_TESTING and not finding.proposed_tests:
        finding.proposed_tests = [default_test(plan)]
    return changed


def budget_passages(passages):
    """Keep ranked external passages within PASSAGES_PER_SOURCE and EXTERNAL_CHARS (abstracts first: short)."""
    ordered = [s for s in passages if s.kind == "abstract"] + [s for s in passages if s.kind != "abstract"]
    kept, per_source, size = [], Counter(), 0
    for s in ordered:
        if per_source[s.candidate_id] >= PASSAGES_PER_SOURCE or size + len(s.text) > EXTERNAL_CHARS:
            continue
        kept.append(s)
        per_source[s.candidate_id] += 1
        size += len(s.text)
    return kept


def assumption_violations(plan, finding):
    """Return the stated assumptions (cue words) that the proposed counterevidence appears to violate.

    Purely lexical: an assumption cue in the plan plus a matching violation cue in the rationale or
    challenging quotations (see ASSUMPTION_VIOLATION_CUES).
    """
    if not plan or not plan.assumptions:
        return []
    assumptions_text = " ".join(plan.assumptions).lower()
    evidence_text = " ".join(
        [finding.rationale] + [q.source_text for q in finding.challenging_evidence]
    ).lower()
    return [
        assumption_cue
        for assumption_cue, violation_cues in ASSUMPTION_VIOLATION_CUES
        if assumption_cue in assumptions_text and any(cue in evidence_text for cue in violation_cues)
    ]


def drop_unlocated_quotes(finding, allowed):
    """Remove quotations that do not occur in their supplied source; return how many were removed.

    Run after validate_quotes, which has already replaced every valid quotation by its exact source text.
    Typical case: text the model read on a page image, cited under the image ID, which no text passage
    contains. The finding is then re-validated on the remaining, verified evidence only.
    """
    before = len(finding.supporting_evidence) + len(finding.challenging_evidence)
    for field in ("supporting_evidence", "challenging_evidence"):
        setattr(
            finding,
            field,
            [q for q in getattr(finding, field) if locate_quote(q.source_text, allowed.get(q.source_id, ""))],
        )
    return before - len(finding.supporting_evidence) - len(finding.challenging_evidence)


def validate_finding(finding, allowed, image_ids, claim, concerns=()):
    """Check a falsification finding against the verdict rules; return a list of problems (empty = valid).

    `allowed` maps the supplied source IDs to their text, `image_ids` are the supplied page images and
    `concerns` the methods concerns sent with the claim. Quotations are corrected in place by
    validate_quotes, and unanswered concerns are added to the finding's limitations.
    """
    problems = []
    if finding.verdict in {Verdict.CONTRADICTED, Verdict.CONTRADICTED_BY_PRINCIPLE, Verdict.OVERSTATED}:
        violated = assumption_violations(
            claim.falsification_plan if claim else None, finding
        )
        if violated:
            problems.append(
                "Proposed counterevidence appears to violate the claim's own stated assumption(s) "
                "(" + ", ".join(violated) + "); a counterexample must satisfy the claim's stated "
                "conditions to serve as a contradiction or overstatement."
            )
    quotes = finding.supporting_evidence + finding.challenging_evidence
    if not quotes:
        problems.append("The finding has no located textual evidence.")
    problems.extend(validate_quotes(quotes, allowed))
    for q in quotes:
        # Placeholder written by math_markup for MathML it cannot transcribe.
        if "[Equation notation unavailable:" in q.source_text:
            problems.append(
                "Quoted equation could not be reliably extracted; the published equation remains unavailable."
            )
        # A quote that only announces a topic ('In this paper we discuss ...') is not evidence for a
        # definite verdict, unless it contains a result, comparison or definition.
        if (
            finding.verdict != Verdict.FURTHER_TESTING
            and (not q.source_id.startswith("manuscript_") or finding.verdict == Verdict.NO_COUNTEREVIDENCE)
            and re.search(
                r"^(?:in this (?:paper|study|note)[, ]*|this (?:paper|study|note) |we )(?:aim to |seek to )?(?:discuss|compar|present|introduc|examin|review)\w*",
                q.source_text,
                re.I,
            )
            and not re.search(
                r"[=<>]|\b(?:found|showed|because|negative|cannot|equals|defined as)\b", q.source_text, re.I
            )
        ):
            problems.append(
                f"Quotation announces a topic but supplies no substantive evidence: {q.source_id}."
            )
    # "Contradicted" needs at least one challenging quote from an external (non-manuscript) source.
    if finding.verdict == Verdict.CONTRADICTED and not any(
        not q.source_id.startswith("manuscript_") and q.source_id in allowed
        for q in finding.challenging_evidence
    ):
        problems.append(
            "Contradiction requires located published external counterevidence. Quote the supplied published definitions or equations if they justify the derivation; a model calculation alone is insufficient."
        )
    if any(o.image_id not in image_ids for o in finding.visual_observations):
        problems.append("A visual observation cites an image that was not supplied.")
    if finding.verdict in {Verdict.CONTRADICTED, Verdict.CONTRADICTED_BY_PRINCIPLE} and not finding.scope_matches:
        problems.append("Counterevidence does not match the original claim's conditions.")
    if finding.verdict in {Verdict.CONTRADICTED, Verdict.CONTRADICTED_BY_PRINCIPLE, Verdict.OVERSTATED}:
        if not finding.challenging_evidence:
            problems.append("A negative finding requires specific challenging evidence.")
        if all(
            normalize(q.source_text) in normalize(claim.verbatim_text) for q in finding.challenging_evidence
        ):
            problems.append("Quoting only the claim is not evidence against it.")
    if finding.verdict == Verdict.CONTRADICTED_BY_PRINCIPLE and len(finding.established_principle.strip()) < 10:
        problems.append(
            "Contradicted by established principle requires established_principle to name the specific "
            "field of established knowledge being invoked, not a vague appeal to consensus."
        )
    if finding.verdict == Verdict.OVERSTATED and not finding.scope_mismatch.strip():
        problems.append("Overstatement requires a specific demonstrated scope mismatch.")
    if finding.verdict == Verdict.FURTHER_TESTING and not finding.proposed_tests:
        problems.append("Further testing requires a concrete unexecuted test proposal.")
    if finding.decisive_test_missing and finding.verdict == Verdict.NO_COUNTEREVIDENCE:
        problems.append(
            "An identified missing decisive test requires Further testing required, not a finding of no counterevidence."
        )
    # Coverage is advisory, not a strict gate: a concern the model silently skips is recorded as a
    # limitation for the reader to see, not a reason to force a repair round-trip -- this was, by a
    # wide margin, the single most common (and least fixable-by-repair) reason a claim needed one.
    # A hallucinated or duplicated concern_id is a real confusion signal and still blocks the finding.
    expected = {c["concern_id"] for c in concerns}
    responses = finding.method_concern_responses
    actual = [r.concern_id for r in responses]
    if len(actual) != len(set(actual)):
        problems.append("Method concern responses must not repeat the same concern_id.")
    unknown = set(actual) - expected
    if unknown:
        problems.append("Method concern response references an unsupplied concern_id: " + ", ".join(sorted(unknown)))
    missing = expected - set(actual)
    if missing:
        finding.limitations.append(
            "Methods concern(s) not addressed in this response: " + ", ".join(sorted(missing)) + "."
        )
    if any(not r.rationale.strip() for r in responses):
        problems.append("Every methods-concern response needs a specific rationale.")
    unresolved = any(r.resolution == "unresolved" and r.material_to_claim for r in responses)
    if unresolved and (not finding.decisive_test_missing or finding.verdict == Verdict.NO_COUNTEREVIDENCE):
        problems.append(
            "A material unresolved methods concern requires a missing decisive test and cannot support No counterevidence."
        )
    return problems


def relevant_concerns(claim, manuscript_ids, observations):
    """Keep only methods concerns plausibly connected to this specific claim.

    The whole-manuscript methods review returns up to eight strengths/limitations across the
    entire paper. Requiring every claim to enumerate a response to all of them, including ones
    about unrelated sections or data, made repair attempts near-universal without adding
    substantive scrutiny. A concern stays in scope when its own quoted evidence overlaps this
    claim's manuscript context, or its wording meaningfully overlaps the claim's own terms.
    """
    claim_terms = meaningful_tokens(claim.normalized_claim + " " + " ".join(claim.components.keywords))
    kept = []
    for item in observations:
        if item.category == "strength":
            continue
        if any(q.source_id in manuscript_ids for q in item.evidence):
            kept.append(item)
            continue
        concern_terms = meaningful_tokens(item.title + " " + item.implication)
        if claim_terms and concern_terms and len(claim_terms & concern_terms) >= 2:
            kept.append(item)
    return kept


async def prepare_images(paper, claims, sources_by_claim, store, pool, limit):
    """Round-robin relevant figure pages, bounded across the entire analysis.

    Scores manuscript figure pages (and external pages mentioning a figure or table) per claim, takes
    pages from each claim in turn up to `limit`, and renders them (CPU work in `pool`). Returns
    (images per claim, at most IMAGES_PER_CLAIM each; uninspected page counts; image metadata; warnings).
    """
    pages_by_claim = {}
    stop = tokens(
        "the and for with from this that these those into than they their its are was were can has have both between compared method methods results simulation simulations"
    )
    body_words = [tokens(c.text) - stop for c in paper.chunks if c.role == "body"]
    frequency = Counter(w for ws in body_words for w in ws)
    # IDF-style weights: words used in few body chunks are more specific to a figure.
    weights ={w: math.log(1 + len(body_words) / n) for w, n in frequency.items()}
    for claim in claims:
        passages = claim_passages(paper, claim)
        words = tokens(claim.normalized_claim + " " + " ".join(claim.components.keywords)) - stop
        # Broad context can mention most figures. Weight those references by their relevance to this claim.
        wanted = {}
        for passage in passages:
            pw = tokens(passage["text"]) - stop
            relevance = sum(weights.get(w, 1) for w in words & pw) / math.sqrt(max(1, len(pw)))
            for number in re.findall(r"(?:Figures?|Fig\.?)\s*(\d+)", passage["text"], re.I):
                wanted[number] = max(wanted.get(number, 0), relevance)
        # Page key: (document hash, page). A chunk starting 'Figure N' is taken as that figure's caption.
        scores = {}
        for chunk in paper.chunks:
            if chunk.role != "body":
                continue
            match =re.match(r"(?:Figure|Fig\.?)\s*(\d+)", chunk.text, re.I)
            if match:
                key = (paper.sha256, chunk.location.page)
                scores[key] = max(
                    scores.get(key, 0),
                    3
                    + sum(weights.get(w, 1) for w in words & tokens(chunk.text))
                    + 2 * wanted.get(match[1], 0),
                )
        for source in sources_by_claim.get(claim.claim_id, []):
            if (
                source.document_id
                and source.location
                and re.search(r"\b(fig(?:ure)?\.?|table)\s*\d", source.text, re.I)
            ):
                key = (source.document_id, source.location.page)
                scores[key] = max(scores.get(key, 0), 2 + len(words & tokens(source.text)))
        # Manuscript pages first, then by score.
        pages_by_claim[claim.claim_id] = sorted(
            scores, key=lambda key: (key[0] != paper.sha256, -scores[key], key)
        )
    # Each claim's best page, then each claim's second page, ... until the analysis-wide limit.
    chosen = []
    for row in zip_longest(*pages_by_claim.values()):
        for key in row:
            if key and key not in chosen and len(chosen) < limit:
                chosen.append(key)
    loaded, warnings = {}, []
    for digest, page in chosen:
        try:
            content = await asyncio.get_running_loop().run_in_executor(
                pool, render_page, str(store.document_path(digest)), page
            )
            loaded[(digest, page)] = PageImage(f"img_{digest[:12]}_p{page}", digest, page, content)
        except (OSError, ValueError) as exc:
            warnings.append(f"Page image unavailable ({digest[:12]}, page {page}): {type(exc).__name__}")
    per_claim = {
        cid: [loaded[key] for key in keys if key in loaded][:IMAGES_PER_CLAIM] for cid, keys in pages_by_claim.items()
    }
    pending = {cid: len(keys) - len(per_claim[cid]) for cid, keys in pages_by_claim.items()}
    return per_claim, pending, [img.metadata() for img in loaded.values()], warnings


async def review_claims(
    paper,
    assessments,
    sources_by_claim,
    model,
    store,
    run_id,
    pool,
    depth,
    demo=False,
    methods=None,
    activity=None,
    candidate_titles=None,
    targeted=None,
):
    """Try to falsify each assessed claim; sets a.falsification on every assessment in place.

    Per claim (two at a time): build the payload, call the model (task 'falsification'), validate, and
    if needed fetch targeted published passages ('falsification_targeted'), repair once
    ('falsification_repair'), apply deterministic downgrades, and recheck negative verdicts
    ('falsification_recheck'). Writes 'falsification_inputs_<claim>' and 'falsification_<claim>'
    artifacts. Returns the metadata of the page images used.
    """
    if demo:
        for a in assessments:
            a.falsification = FalsificationAssessment(
                status="demo", error="Synthetic demonstration; no scientific assessment performed."
            )
        return []
    claims = [a.claim for a in assessments]
    # Depth modes that send only abstracts as external evidence and no page images.
    abstracts_only = depth in {"debug", "ultrafast", "abstract_only"}
    scope_instruction = (
        (
            "\nUltrafast abstracts-only review. The located claim and falsifier define the target; they are not evidence that it is demonstrated. Use the supplied manuscript passages for the claim, assumptions and definitions; external literature evidence is limited to abstracts. Do not infer external methods, results or figures beyond those abstracts. Absence of methodological details in an abstract is not evidence of a flaw. Where full details are needed, select Further testing required, explaining the limited review scope."
        )
        if abstracts_only
        else ""
    )
    if getattr(model, "supports_vision", False) and not abstracts_only:
        images, pending, metadata, warnings = await prepare_images(
            paper, claims, sources_by_claim, store, pool, 16
        )
    else:
        images, pending, metadata, warnings = {}, {}, [], []
    slots = asyncio.Semaphore(2)  # claims reviewed concurrently
    conclusion_schema = FalsificationConclusion

    async def review(a):
        """Falsify one claim and store its FalsificationAssessment (complete or incomplete)."""
        async with slots:
            plan = a.claim.falsification_plan
            # The claim's own wording is what gets tested: some models write the plan's statement as
            # the claim's negation (the hypothesis to refute), which would invert every verdict.
            if plan:
                plan = plan.model_copy(update={"statement": a.claim.normalized_claim})
            # Claims whose plan failed validation, or that are not testable, get no model call.
            if a.claim.falsification_error:
                a.falsification = FalsificationAssessment(
                    status="incomplete", error=a.claim.falsification_error
                )
                store.artifact(run_id, f"falsification_{a.claim.claim_id}", a.falsification)
                return
            if not plan or plan.testability != "testable":
                a.falsification = FalsificationAssessment(
                    status=plan.testability if plan else "requires_clarification",
                    error=plan.clarification if plan else "No operational falsification plan was extracted.",
                )
                store.artifact(run_id, f"falsification_{a.claim.claim_id}", a.falsification)
                return
            manuscript = claim_passages(paper, a.claim)
            concerns = []
            if methods and methods.finding:
                # Filter for relevance BEFORE extending manuscript with any concern's evidence --
                # relevant_concerns() treats "this concern's evidence already overlaps the claim's
                # own manuscript passages" as a sign of relevance, so extending with every concern's
                # evidence first (using the claim's un-extended passages) would make that check
                # trivially true for almost everything and defeat the filter. Only the concerns that
                # survive get their evidence chunk added as context.
                manuscript_ids = {p["source_id"] for p in manuscript}
                kept = relevant_concerns(a.claim, manuscript_ids, methods.finding.observations)
                concern_ids = {q.source_id for item in kept for q in item.evidence}
                manuscript.extend(
                    {
                        "source_id": "manuscript_" + c.chunk_id,
                        "page": c.location.page,
                        "section": c.location.section,
                        "text": c.text,
                    }
                    for c in paper.chunks
                    if "manuscript_" + c.chunk_id in concern_ids - manuscript_ids
                )
                # Concern IDs (M1, M2, ...) are local to this claim; the model must answer each one.
                concerns = [
                    {
                        "concern_id": f"M{i + 1}",
                        "category": item.category,
                        "title": item.title,
                        "implication": item.implication,
                    }
                    for i, item in enumerate(kept)
                ]
            external = sources_by_claim.get(a.claim.claim_id, [])
            if abstracts_only:
                external = [s for s in external if s.kind == "abstract"]
            # Rank passages against the claim, then apply the per-source and character budgets.
            selected = select_passages(a.claim, external, 6 if abstracts_only else 24)
            selected = budget_passages(selected)
            page_images = images.get(a.claim.claim_id, [])
            visual_status = (
                f"{len(page_images)} relevant page images supplied; {pending.get(a.claim.claim_id, 0)} additional pages not inspected."
                if getattr(model, "supports_vision", False)
                else "Pending visual check: this provider has no declared vision capability."
            )
            if abstracts_only:
                visual_status = "Not inspected: Ultrafast uses abstracts only; full-text and visual checks were not performed."
            payload = {
                "review_scope": "abstract_first"
                if depth == "abstract_first"
                else ("abstracts_only" if abstracts_only else "full_review"),
                # The plan and context passages are already in assessment_target and manuscript_passages.
                "claim": a.claim.model_dump(
                    mode="json", exclude={"context_passages", "falsification_plan", "location", "extraction_notes"}
                ),
                "assessment_target": plan.model_dump(mode="json", include={"statement", "scope", "assumptions", "falsifier"}),
                "manuscript_passages": manuscript,
                "external_sources": [model_source(s) for s in selected],
                "search_coverage": a.coverage.model_dump(mode="json"),
                "visual_status": visual_status,
                "images": [img.metadata() for img in page_images],
            }
            payload["method_concerns"] = concerns
            # Every quotation in the finding must come from one of these supplied passages.
            allowed ={p["source_id"]: p["text"] for p in manuscript} | {
                s.source_id: s.text for s in selected
            }
            store.artifact(run_id, f"falsification_inputs_{a.claim.claim_id}", payload)
            kwargs = {"images": page_images} if page_images else {}
            evidence_label = source_activity(
                (candidate_titles or {}).get(s.candidate_id, s.candidate_id) for s in selected
            )

            def announce(action):
                """Post a progress message naming the claim and the evidence examined."""
                if activity:
                    activity(f"{action} {claim_activity(a.claim)} against {evidence_label}")

            rechecked = False
            diagnostics = []

            def salvage(finding, problems):
                """Keep a finding whose only problem is unlocated quotations, if it holds without them."""
                if not problems or not all("Invalid exact quotation or source:" in p for p in problems):
                    return problems
                trial = finding.model_copy(deep=True)
                dropped = drop_unlocated_quotes(trial, allowed)
                remaining = validate_finding(trial, allowed, {img.image_id for img in page_images}, a.claim, concerns)
                if remaining:
                    return problems
                diagnostics.append(
                    f"{dropped} quotation(s) not found in the supplied text were dropped; the verified evidence "
                    "left still supports the verdict."
                )
                finding.supporting_evidence = trial.supporting_evidence
                finding.challenging_evidence = trial.challenging_evidence
                return []

            try:
                finding = None
                # Attempt 0 is the main call; attempt 1 is the single repair (with repair_errors set).
                for attempt in range(2):
                    announce("Testing" if attempt == 0 else "Repairing evidence for")
                    try:
                        # A repair only fixes quotations or fields: it is sent without page images.
                        finding = await model.structured(
                            "falsification" if attempt == 0 else "falsification_repair",
                            PROMPT + scope_instruction,
                            payload,
                            conclusion_schema,
                            **(kwargs if attempt == 0 else {}),
                        )
                    except ValueError as exc:
                        diagnostics.append("Malformed response: " + str(exc))
                        if attempt:
                            raise
                        payload["repair_errors"] = ["Return a response satisfying the schema. " + str(exc)]
                        continue
                    if settle_untested(finding, plan):
                        diagnostics.append("Untested 'No counterevidence' finding relabelled 'Further testing required'.")
                    problems = validate_finding(
                        finding, allowed, {img.image_id for img in page_images}, a.claim, concerns
                    )
                    diagnostics.extend(problems)
                    # Look for decisive published passages only when published evidence is what is missing;
                    # a valid "Further testing required" finding does not need another full call.
                    missing_published = any(
                        term in " ".join(problems).lower()
                        for term in (
                            "no located",
                            "requires specific",
                            "published external",
                            "announces a topic",
                        )
                    )
                    if attempt == 0 and targeted and missing_published:
                        announce("Retrieving decisive published passages for")
                        extra = await targeted.retrieve(a.claim, finding.rationale)
                        if extra:
                            # The decisive passages go first so the evidence budget keeps them.
                            selected = budget_passages(list({s.source_id: s for s in [*extra, *selected]}.values()))
                            external = list({s.source_id: s for s in [*external, *extra]}.values())
                            sources_by_claim[a.claim.claim_id] = external
                            payload["external_sources"] = [model_source(s) for s in selected]
                            allowed.update({s.source_id: s.text for s in extra})
                            payload["evidence_update"] = (
                                "New published passages. Reassess this claim only; unavailable evidence cannot establish a contradiction."
                            )
                            finding = await model.structured(
                                "falsification_targeted",
                                PROMPT + scope_instruction,
                                payload,
                                conclusion_schema,
                                **kwargs,
                            )
                            settle_untested(finding, plan)
                            problems = validate_finding(
                                finding, allowed, {img.image_id for img in page_images}, a.claim, concerns
                            )
                            diagnostics.extend(problems)
                    if not problems:
                        break
                    if all(any(marker in p for marker in STRUCTURALLY_UNFIXABLE_PROBLEMS) for p in problems):
                        break
                    # Repair input: the problems, the previous finding and a smaller passage set (8).
                    payload["repair_errors"] = problems
                    payload["external_sources"] = [model_source(s) for s in select_passages(a.claim, selected, 8)]
                    payload["previous_finding"] = finding.model_dump(mode="json")
                problems = salvage(finding, problems)
                if (
                    finding.verdict == Verdict.CONTRADICTED
                    and problems
                    and all("requires located published external counterevidence" in p for p in problems)
                    and len(finding.established_principle.strip()) >= 10
                ):
                    # No published citation was located, but the model already named a specific
                    # established principle and derived the contradiction from the manuscript's own
                    # stated definitions/assumptions: downgrade to the weaker, distinctly-labeled
                    # tier rather than discarding a substantively correct finding as Incomplete or
                    # burying it in the more uncertain Further testing required.
                    diagnostics.append(
                        "Contradiction downgraded to 'Contradicted by established principle': no external "
                        "citation was located, but a named principle and derivation were retained."
                    )
                    finding.verdict = Verdict.CONTRADICTED_BY_PRINCIPLE
                    problems = validate_finding(
                        finding, allowed, {img.image_id for img in page_images}, a.claim, concerns
                    )
                # Second fallback: a contradiction or overstatement whose only problems are missing or
                # unlocatable counterevidence (including none quoted beyond the claim itself) becomes
                # "Further testing required" instead of Incomplete.
                if problems and all(
                    (
                        "requires located published external counterevidence" in p
                        or "Quoting only the claim is not evidence against it" in p
                        or "A negative finding requires specific challenging evidence" in p
                        or "Invalid exact quotation or source:" in p
                    )
                    for p in problems
                ):
                    proposed = finding.verdict.value
                    diagnostics.append(
                        f"Proposed '{proposed}' withheld: decisive published counterevidence was not located."
                    )
                    finding.verdict = Verdict.FURTHER_TESTING
                    finding.rationale = (
                        f"The proposed '{proposed}' finding could not be supported by located counterevidence "
                        "beyond the claim itself. The claim remains unresolved in this review. "
                        + plan.clarification
                    )
                    finding.decisive_test_missing = True
                    finding.challenging_evidence = []
                    finding.supporting_evidence = [
                        EvidenceQuote(
                            source_id="manuscript_" + a.claim.chunk_id, source_text=a.claim.verbatim_text
                        )
                    ]
                    finding.test_quality = "No decisive published test or applicable derivation was located."
                    finding.proposed_tests = finding.proposed_tests or [default_test(plan)]
                    problems = validate_finding(
                        finding, allowed, {img.image_id for img in page_images}, a.claim, concerns
                    )
                # Any remaining problem makes the claim Incomplete (handled by the except below).
                if problems:
                    raise ValueError(" ".join(problems))
                if finding.verdict in {
                    Verdict.CONTRADICTED,
                    Verdict.CONTRADICTED_BY_PRINCIPLE,
                    Verdict.OVERSTATED,
                }:
                    # Only the consequential, risk-bearing verdicts get a second, adversarial look;
                    # "No counterevidence found" is already the conservative default outcome and
                    # doesn't need the same scrutiny an accusation of being wrong does.
                    announce("Rechecking assumptions and evidence for")
                    # Recheck just this claim's cited evidence with adjacent manuscript context.
                    cited_ids = {
                        q.source_id for q in finding.supporting_evidence + finding.challenging_evidence
                    }
                    payload["external_sources"] = [model_source(s) for s in selected if s.source_id in cited_ids]
                    payload.pop("previous_finding", None)
                    payload.pop("repair_errors", None)
                    payload["proposed_finding"] = finding.model_dump(mode="json")
                    finding = await model.structured(
                        "falsification_recheck",
                        PROMPT
                        + scope_instruction
                        + "\nIndependently scrutinize this proposed finding against its falsifier. Check source context, qualifications in conclusions, auxiliary assumptions, statistical noise and whether absence of evidence is mistaken for refutation or an adequate test. Similar runtime does NOT establish statistical equivalence. Visual resemblance does NOT establish equivalence of joint distributions. Repeated author assertions are not a severe test. If a specific decisive test has not been supplied, choose Further testing required and describe it. For structural algorithm properties, a located algorithmic description can be informative without a performance experiment. Correct unsupported criticism and unsupported claims of adequate testing alike.",
                        payload,
                        conclusion_schema,
                        **kwargs,
                    )
                    settle_untested(finding, plan)
                    problems = salvage(
                        finding,
                        validate_finding(finding, allowed, {img.image_id for img in page_images}, a.claim, concerns),
                    )
                    if problems:
                        raise ValueError("Recheck failed: " + " ".join(problems))
                    rechecked = True
                if not external:
                    finding.limitations.append(
                        "No external evidence was available; this review concerns the manuscript's own reported tests."
                    )
                if (
                    abstracts_only
                    or pending.get(a.claim.claim_id)
                    or not getattr(model, "supports_vision", False)
                ):
                    finding.limitations.append(visual_status)
                finding.limitations.extend(warnings)
                a.falsification = FalsificationAssessment(
                    status="complete",
                    finding=finding,
                    visual_status=visual_status,
                    rechecked=rechecked,
                )
            except (ProviderError, ValueError, OSError) as exc:
                a.falsification = FalsificationAssessment(
                    status="incomplete", error=str(exc), visual_status=visual_status
                )
            a.falsification.retrieval_fallback = list(targeted.records[a.claim.claim_id]) if targeted else []
            a.falsification.evidence_diagnostics = list(dict.fromkeys(diagnostics))
            # The inputs artifact is rewritten so it reflects the final payload (after repair/recheck).
            store.artifact(run_id, f"falsification_inputs_{a.claim.claim_id}", payload)
            store.artifact(run_id, f"falsification_{a.claim.claim_id}", a.falsification)

    await asyncio.gather(*(review(a) for a in assessments))
    return metadata
