"""Manuscript-wide study-design review: methods, inference, strengths and counterchecks, in one call.

A paper-level stage called by pipeline.py; the result appears in the report's study-design section.
"""

from ..models import MethodsAssessment, MethodsConclusion
from ..providers.scholarly import ProviderError
from .quoted_evidence import validate_quotes

PROMPT = """Review the supplied manuscript's study design and inference, independently of publication
status, journal prestige and author identity. Return up to eight consequential observations: supported
strengths, specific limitations, or details requiring clarification. Do not force an equal number of each.
Include up to three observations on the INFERENCE from design and results to the strongest conclusions: for
those, quote BOTH the authors' conclusion and the method, result or qualification that supports or limits it,
and explain the connection. Keep a legitimate descriptive result while testing any stronger causal,
generalisation, equivalence or robustness reading separately; if none is asserted, say the conclusion is
appropriately scoped.
Each observation needs exact contiguous manuscript quotations with their supplied source IDs, an implication,
a countercheck against the authors' qualifications and other sections, and a concrete suggested check if needed.
Copy each quotation from ONE passage only; never join text across a page or block boundary or add words.
Check whether measurement definitions, filtering, comparator conditions, sampling and uncertainty match the
conclusions. Distinguish descriptive or predictive associations from causal mechanisms: feature importance,
SHAP/ALE or prediction skill explain a fitted model, and a physical effect needs an identification strategy and
confounding checks; plausible physics alone does not identify a cause. Do not omit a consequential
causal-identification problem because descriptive results are plausible.
For dependent observations, check train/test splitting at the unit of the claimed generalisation (spatial,
temporal, subject, station or group); separate training per group does not prevent leakage within a group. Do
not assert leakage just because the unit is unclear: say what must be clarified or tested. Check controls,
sensitivity to exclusions, imbalanced subgroups and whether generalisation reaches the intended population.
"Nested" validation needs hyperparameters selected inside the outer folds. A model ensemble shares observations
and confounding: diversity is not statistical robustness, and an ensemble spread is not a sampling confidence
interval. A low R-squared alone does not invalidate a scoped improvement over a baseline. In simulation papers,
separate algorithmic capability, a measured benchmark and guarantees of statistical quality.
For computational comparisons, record which method received extra processors and the direction of any
advantage; implementation differences can limit generalisation without disproving a workload-specific timing.
Check scale alignment and the availability of data, code and settings. Check the whole supplied text before
calling a definition, split or caveat absent; referenced but unavailable supplements are "unavailable here", not
absent from the study. A caveat the authors already address is not a new defect. Different aggregation metrics
are not automatically contradictory. Report only what the text and captions support (this pass has no images)
and never infer hidden values or sample counts.
Replication and incremental contributions are valuable; lack of novelty is not a methodological defect. No
acceptance decision, motive inference or quality score. Never claim that raw data were inspected, code run,
checks executed or experiments reproduced. Return scope stating exactly what was reviewed, and
missing_materials that are referenced but unavailable.
"""
# Manuscript text sent to the review (characters). One call replaces the former separate methods and
# inference passes, which each re-sent the same text.
BUDGET = 110000


async def review_methods(paper, model, store, run_id, demo=False):
    """Review the whole manuscript's methods and inference in one model call; return a MethodsAssessment.

    Each observation must quote the manuscript exactly (near-misses are snapped by validate_quotes).
    Observations whose quotations cannot be located are withheld. A repair call, which re-sends the whole
    manuscript, is made only when no observation survives validation.
    Model tasks: 'methods_review', then 'methods_repair'. Writes the 'methods_inputs' artifact.
    """
    if demo:
        return MethodsAssessment(status="demo", error="Synthetic demo; no methods assessment performed.")
    # Body text only, in reading order, until the character budget is reached; later text is not sent.
    selected, size = [], 0
    for chunk in paper.chunks:
        if chunk.role != "body" or chunk.location.section in {"References", "Acknowledgments"}:
            continue
        if size + len(chunk.text) > BUDGET:
            break
        selected.append(
            {
                "source_id": f"manuscript_{chunk.chunk_id}",
                "page": chunk.location.page,
                "section": chunk.location.section,
                "text": chunk.text,
            }
        )
        size += len(chunk.text)
    allowed = {p["source_id"]: p["text"] for p in selected}
    payload = {"passages": selected, "context_characters": size, "page_count": paper.page_count}
    store.artifact(run_id, "methods_inputs", payload)
    try:
        for attempt in range(2):
            result = await model.structured(
                "methods_review" if not attempt else "methods_repair", PROMPT, payload, MethodsConclusion
            )
            problems, valid = [], []
            for item in result.observations:
                # Quotations are corrected in place; an observation with any unlocated quotation is dropped.
                errors = validate_quotes(item.evidence, allowed)
                if not item.evidence or not item.countercheck.strip():
                    errors.append("Every observation needs located evidence and a countercheck.")
                if errors:
                    problems.extend(item.title + ": " + error for error in errors)
                else:
                    valid.append(item)
            # Accept partial results (withheld count noted in scope); repair only if nothing survived.
            if valid or not result.observations:
                withheld = len(result.observations) - len(valid)
                if withheld:
                    result.scope += (
                        f" {withheld} further observation(s) were withheld because their quotations could not"
                        " be located in the manuscript."
                    )
                return MethodsAssessment(status="complete", finding=result.model_copy(update={"observations": valid}))
            payload.update(repair_errors=problems, previous_finding=result.model_dump(mode="json"))
            payload["repair_instruction"] = (
                "Correct only the invalid quotations using exact text from one supplied passage. Do not replace the "
                "review with a different set of observations."
            )
        return MethodsAssessment(status="incomplete", error="No observation could be located: " + " ".join(problems))
    except (ProviderError, ValueError, OSError) as exc:
        return MethodsAssessment(status="incomplete", error=str(exc))
