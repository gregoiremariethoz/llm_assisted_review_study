"""Shared pydantic records for parsed papers, claims, evidence, findings, runs and saved reports.

Used by every stage, the API, the report views and evaluation. Saved reports are read back with these
classes, so legacy fields and values stay accepted. Classes carry # comments, not docstrings: pydantic
copies a class docstring into the JSON schema sent to the model, which would change the prompts.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utcnow() -> datetime:
    """Timezone-aware current UTC time, used for every saved timestamp."""
    return datetime.now(timezone.utc)


# Base of every record: unknown fields are rejected, so model output and saved files must match.
class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# A date known only to a range (earliest..latest) at a stated precision, never a fictitious day.
# Used for manuscript dates, the suggested cutoff and candidate publication dates.
class PublicationDate(Model):
    earliest: date
    latest: date
    precision: Literal["day", "month", "year"]
    # Where the date was read, e.g. "PDF page 1: Published online ..." or a metadata provider.
    source: str
    # Event: publication, received, accepted, linked_version:<doi>, ...; received/accepted dates and
    # linked versions do not set the manuscript's own publication date (see dates.py).
    kind: str = "publication"


# Where a passage sits in a PDF; used for evidence links and highlighted page images.
class Location(Model):
    page: int = Field(ge=1)
    section: str
    paragraph_id: str
    # Text-block rectangle (x0, y0, x1, y1) in PDF points.
    bbox: tuple[float, float, float, float]
    # Character span of the passage within the block text.
    start: int = 0
    end: int = 0


# One extracted text block of a PDF (manuscript or evidence source) with its location and role.
class TextChunk(Model):
    chunk_id: str
    text: str
    # `text` is normalized for matching; `raw_text` is as extracted, with line breaks.
    raw_text: str
    location: Location
    # margin: running headers/footers repeated across pages; kept but not treated as content.
    role: Literal["body", "heading", "reference", "margin"] = "body"


# A detected section heading and the ids of its text blocks, in reading order.
class Section(Model):
    name: str
    paragraph_ids: list[str]


# One bibliography entry parsed from the manuscript; assessed in report section 2.
class Reference(Model):
    reference_id: str
    raw_text: str
    doi: str | None = None
    title: str | None = None
    year: int | None = None
    author: str | None = None
    # Text blocks the entry was read from.
    chunk_ids: list[str] = Field(default_factory=list)
    # Numeric citation label for numbered styles; year_suffix is the "a" of "2015a" (author-year).
    label: str | None = None
    year_suffix: str = ""


# Citation counts for the manuscript from one database, shown with the parsed manuscript.
class CitationMetrics(Model):
    provider: str
    source_url: str
    retrieved_at: datetime
    cited_by_count: int | None = None
    counts_by_year: list[dict[str, int]] = Field(default_factory=list)
    # Field-weighted citation impact, as reported by OpenAlex.
    fwci: float | None = None
    citation_percentile: float | None = None
    note: str = "Counts reflect this database at retrieval time; they do not measure correctness."


# One place in the manuscript text where a reference is cited, with the citing sentence.
class CitationContext(Model):
    context_id: str
    chunk_id: str
    location: Location
    marker: str
    text: str
    # How the in-text marker was linked to the reference (numeric label, author-year, ...).
    match_method: str
    citing_sentence: str = ""


# Relevance of one reference to the manuscript: score, role, rationale and citation contexts.
# One row of report section 2 (Relevance of the citations).
class ReferenceAssessment(Model):
    reference: Reference
    contexts: list[CitationContext]
    relevance_score: int = Field(ge=1, le=100)
    # unassessed: no in-text use located or no source text; counted as an incomplete reason.
    score_method: Literal["model", "heuristic", "unassessed", "demo"]
    role: str
    rationale: str
    evidence: list["EvidenceQuote"] = Field(default_factory=list)
    source_title: str | None = None
    source_abstract: str | None = None
    source_url: str | None = None
    limitations: list[str] = Field(default_factory=list)


# The manuscript as parsed from its PDF (parser.py) and enriched with metadata; saved under
# .papercheck/papers and embedded in every report.
class ParsedPaper(Model):
    paper_id: str
    sha256: str
    filename: str
    title: str
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    page_count: int
    # Ids of the text blocks forming the abstract (empty when no bounded abstract was found).
    abstract: list[str] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    chunks: list[TextChunk]
    references: list[Reference] = Field(default_factory=list)
    dates: list[PublicationDate] = Field(default_factory=list)
    # Earliest exact public date; proposed as the originality cutoff, None when only imprecise dates exist.
    suggested_cutoff: date | None = None
    cutoff_basis: str | None = None
    publication_date: PublicationDate | None = None
    date_conflicts: list[str] = Field(default_factory=list)
    # DOIs of other versions of the same work (e.g. preprint); excluded from prior work.
    related_version_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # True when a References heading was found and at least three entries were parsed.
    references_complete: bool = False
    citation_metrics: list[CitationMetrics] = Field(default_factory=list)


# A claim broken into parts used to build search queries and rank candidates.
class ClaimComponents(Model):
    object: str
    task: str
    data_source: str | None
    domain: str | None
    # What the claimed contribution is new with respect to, in the authors' terms.
    novelty_scope: str
    keywords: list[str]


ClaimType = Literal["method", "dataset", "theory", "application", "empirical_result", "synthesis", "other"]
NoveltyType = Literal["method", "combination", "application", "dataset", "empirical", "scale", "synthesis"]


# How a claim could be shown false: statement, scope, assumptions and the falsifier to look for.
# Recorded at claim identification; a claim needs a valid plan to be selected for assessment.
class FalsificationPlan(Model):
    testability: Literal["testable", "requires_clarification", "non_empirical"]
    statement: str
    scope: list[str]
    assumptions: list[str]
    falsifier: str
    clarification: str = ""


# A test the reviewer could run to settle a claim; PaperChecker never runs it.
class ProposedTest(Model):
    description: str
    required_data: str
    comparison: str
    measurements: str
    refuting_outcome: str
    executed: bool = False

    @field_validator("executed")
    @classmethod
    def _proposed_tests_are_never_executed(cls, _value: bool) -> bool:
        # Same fix as DemonstrationConclusion.reproduced_by_paperchecker below, and for the same
        # reason: a model setting this true (live-observed) is always wrong, and the correct value
        # is known in advance, so clamp instead of failing the whole claim over one field.
        return False


# The five falsification verdicts shown in report section 1.
class FalsificationVerdict(StrEnum):
    CONTRADICTED = "Contradicted"
    CONTRADICTED_BY_PRINCIPLE = "Contradicted by established principle"
    OVERSTATED = "Overstated"
    NO_COUNTEREVIDENCE = "No counterevidence found in evidence examined"
    FURTHER_TESTING = "Further testing required"


# What the model saw on one reviewed page image (figure or table), cited by image id.
class VisualObservation(Model):
    image_id: str
    observation: str


# Whether the paper itself demonstrates the claim, within its reported conditions. Part of the full
# ScientificConclusion; light providers skip it. The judgment values are kept so saved reports load.
class DemonstrationConclusion(Model):
    judgment: Literal[
        "Demonstrated within reported conditions",
        "Partially demonstrated",
        "Not demonstrated in evidence examined",
        "Not applicable",
    ]
    rationale: str
    demonstrated_statement: str
    conditions: list[str]
    evidence: list[EvidenceQuote]
    test_or_derivation: str
    uncertainty: str
    independent_evidence: list[EvidenceQuote]
    independence_limits: str
    remaining_gaps: list[str]
    visual_observations: list[VisualObservation] = Field(default_factory=list)
    reproduced_by_paperchecker: bool = False

    @field_validator("reproduced_by_paperchecker")
    @classmethod
    def _paperchecker_never_reproduces(cls, _value: bool) -> bool:
        # This app never executes or reproduces an experiment itself; a model reporting `true`
        # here (e.g. mistaking "I can derive this myself" for "reproduced") is always wrong,
        # so the correct value is known in advance regardless of what was returned. Clamping
        # instead of rejecting avoids failing the entire claim over this one field.
        return False


# How a falsification finding answers one concern raised by the study-design review.
class MethodConcernResponse(Model):
    concern_id: str
    resolution: Literal["addressed", "not_applicable", "unresolved"]
    material_to_claim: bool
    rationale: str


# The model's falsification finding for one claim: verdict, rationale and quoted evidence.
# Also the JSON schema the falsification call must return (field descriptions are part of the prompt).
class FalsificationConclusion(Model):
    verdict: FalsificationVerdict
    rationale: str
    supporting_evidence: list[EvidenceQuote]
    challenging_evidence: list[EvidenceQuote]
    scope_matches: bool = Field(
        description="Whether evidence applies under the claim's conditions; disagreement with its conclusion does not mean a scope mismatch."
    )
    scope_mismatch: str
    alternative_explanations: list[str]
    test_quality: str
    # True when the evidence lacks a test essential to the claim; without a substantiated
    # contradiction or overstatement, the verdict is then Further testing required.
    decisive_test_missing: bool | None = None
    established_principle: str = Field(
        default="",
        description=(
            "For verdict 'Contradicted by established principle' only: name the specific, "
            "well-established field of knowledge the claim contradicts (e.g. 'Definition of "
            "Pearson correlation as a linear-association measure — probability theory'), "
            "not a vague appeal to consensus."
        ),
    )
    visual_observations: list[VisualObservation]
    proposed_tests: list[ProposedTest]
    limitations: list[str]
    method_concern_responses: list[MethodConcernResponse] = Field(default_factory=list)


# Falsification finding plus the demonstration judgment; returned by full (non-light) providers.
class ScientificConclusion(FalsificationConclusion):
    demonstration: DemonstrationConclusion


# One study-design observation (strength, limitation or point to clarify) with quoted evidence.
class MethodObservation(Model):
    title: str
    category: Literal["strength", "limitation", "clarification"]
    evidence: list[EvidenceQuote]
    implication: str
    countercheck: str
    suggested_check: str


# The study-design review's result: observations, their scope and materials the paper lacks.
class MethodsConclusion(Model):
    observations: list[MethodObservation]
    scope: str
    missing_materials: list[str]


# Status wrapper for the study-design review, saved in the result as `methods`.
class MethodsAssessment(Model):
    status: Literal["complete", "incomplete", "demo"]
    finding: MethodsConclusion | None = None
    error: str | None = None


# Outcome of the falsification stage for one claim, shown in report section 1.
class FalsificationAssessment(Model):
    # Targeted-retrieval attempts for this claim (searches, documents tried), for the audit trail.
    retrieval_fallback: list[dict] = Field(default_factory=list)
    # Reader-facing notes about the evidence, including a labeled, unverified secondary opinion
    # from the general LLM assessment when this claim's assessment is incomplete.
    evidence_diagnostics: list[str] = Field(default_factory=list)
    status: Literal["complete", "incomplete", "requires_clarification", "non_empirical", "demo"]
    # A provider light enough to skip the demonstration fields (see providers/openai_provider.py)
    # stores a plain FalsificationConclusion; every other provider stores the full
    # ScientificConclusion, demonstration included -- one finding, one section, not two.
    finding: ScientificConclusion | FalsificationConclusion | None = None
    error: str | None = None
    visual_status: str = "No relevant page images available"
    # True when the proposed finding passed a second, independent scrutiny call.
    rechecked: bool = False


# Another manuscript passage that qualifies a claim (scope, assumption, definition, ...).
class ClaimPassage(Model):
    role: Literal["scope", "assumption", "qualification", "definition", "repetition"]
    chunk_id: str
    verbatim_text: str
    location: Location | None = None


# A claim as returned by the identification call, before it is located in the PDF.
# Also the JSON schema of that call (via ClaimBatch).
class ClaimDraft(Model):
    assertion_kind: Literal[
        "empirical",
        "causal",
        "mathematical",
        "capability",
        "originality",
        "descriptive",
        "interpretive",
        "other",
    ] = "other"
    attribution: Literal[
        "author_assertion", "adopted_assumption", "hypothesis", "cited_only", "background"
    ] = "author_assertion"
    # Shared by atomic subclaims of the same contribution, so selection picks distinct claims.
    contribution_group: str = ""
    centrality: Literal["main", "supporting"] = "main"
    context_passages: list[ClaimPassage] = Field(default_factory=list)
    extraction_notes: list[str] = Field(default_factory=list)
    chunk_id: str
    verbatim_text: str
    normalized_claim: str
    claim_type: ClaimType
    explicit_or_implicit: Literal["explicit", "implicit"]
    components: ClaimComponents
    falsification_plan: FalsificationPlan | None = None
    # Why the falsification plan failed validation; such a claim is not selected.
    falsification_error: str | None = None


# A located claim with its stable id; shown throughout the report.
class Claim(ClaimDraft):
    # The paper's own label for the claim (e.g. "Claim 2"), when it has one.
    manuscript_label: str | None = None
    claim_id: str
    location: Location


# JSON schema of the claim identification call: a list of claim drafts.
class ClaimBatch(Model):
    claims: list[ClaimDraft]


# Every claim identified in the manuscript and which ones were selected for assessment.
# Cached per manuscript and model; shown in report section 1.
class ClaimInventory(Model):
    version: str = "claim_inventory_v1"
    claims: list[Claim]
    selected_ids: list[str] = Field(default_factory=list)
    # claim_id -> why the claim was not assessed (the assessment limit was reached).
    unassessed: dict[str, str] = Field(default_factory=dict)
    assessment_limit: int
    identification_limit: int = 40
    audit_status: Literal["not_needed", "complete", "incomplete", "debug", "demo"] = "not_needed"
    audit_reasons: list[str] = Field(default_factory=list)
    coverage: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    # True when the inventory was reused from the cache instead of a new model call.
    cache_hit: bool = False
    model_id: str | None = None


# One literature search for one claim: originality (before the cutoff) or validity (through today).
class SearchQuery(Model):
    query_id: str
    claim_id: str
    text: str
    strategy: str
    purpose: Literal["originality", "validity"] = "originality"


# Which query and provider returned a candidate, and when.
class Retrieval(Model):
    query_id: str
    query: str
    provider: str
    retrieved_at: datetime


# A work found by search, citing-work lookup, the bibliography or a local PDF; a possible source.
class Candidate(Model):
    candidate_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    year: int | None = None
    publication_date: PublicationDate | None = None
    venue: str | None = None
    citation_count: int = 0
    abstract: str | None = None
    abstract_provenance: str | None = None
    url: str
    # Origin identifiers: OpenAlex work id, doi:<doi>, local:<sha256>, manuscript_reference:<id>.
    source_ids: list[str] = Field(default_factory=list)
    version_ids: list[str] = Field(default_factory=list)
    oa_pdf_urls: list[str] = Field(default_factory=list)
    retrievals: list[Retrieval] = Field(default_factory=list)
    # prior: published strictly before the cutoff, so usable for originality. uncertain: no date.
    eligibility: Literal["prior", "excluded", "uncertain"] = "uncertain"
    exclusion_reason: str | None = None
    # Whether the manuscript's bibliography lists this work; unknown when no bibliography was parsed.
    citation_status: Literal["cited", "not_found", "unknown"] = "unknown"
    citation_match: str | None = None
    # False only for the manuscript itself or a version of it; later work can still be counterevidence.
    validity_eligible: bool = True


# A candidate's rank and score for one claim (lexical and claim-component similarity).
class RankedCandidate(Model):
    candidate_id: str
    rank: int
    score: float
    lexical: float
    # Embedding similarity; None because current ranking requests no embeddings.
    semantic: float | None
    components: float


# A passage of a candidate (its abstract or a full-text block) that a finding can quote.
class EvidenceSource(Model):
    source_id: str
    candidate_id: str
    kind: Literal["abstract", "full_text"]
    text: str
    url: str
    location: Location | None = None
    # sha256 of the stored PDF in .papercheck/documents, when the passage came from full text.
    document_id: str | None = None
    version_note: str | None = None
    # verified: the PDF itself carries a date; metadata_only: the date comes from the database record.
    date_status: Literal["verified", "metadata_only", "uncertain"] = "metadata_only"
    # Whether the passage may count as earlier work for originality.
    prior_eligible: bool = True


# A verbatim quote from one evidence source (or the manuscript), cited by source id.
class EvidenceQuote(Model):
    source_id: str
    source_text: str


# How much a candidate overlaps a claim, as judged by the comparison call.
class Relation(StrEnum):
    SAME = "same"
    SUBSTANTIAL = "substantial_overlap"
    PARTIAL = "partial_overlap"
    DISTINCT = "related_but_distinct"
    UNRELATED = "unrelated"
    INSUFFICIENT = "insufficient_evidence"


# The comparison of one claim with one earlier work (originality), with quoted evidence.
class Comparison(Model):
    candidate_id: str
    relation: Relation
    overlap_dimensions: list[str]
    reasoning_summary: str
    evidence: list[EvidenceQuote]
    confidence: float = Field(ge=0, le=1)
    supported_novelty_types: list[NoveltyType]
    limitations: list[str]
    # Whether the overlap rests on the candidate's own contribution or on its description of others' work.
    evidence_basis: Literal["candidate_contribution", "secondary_attribution", "unclear"] | None = None
    attribution_note: str = ""


# JSON schema of one comparison call: comparisons for a batch of candidates.
class ComparisonBatch(Model):
    comparisons: list[Comparison]


# Originality class of a claim against the searched earlier work.
class Classification(StrEnum):
    LIKELY_NOVEL = "Likely novel within searched literature"
    INCREMENTAL = "Incremental extension"
    OVERLAP = "Substantial overlap with prior work"
    PUBLISHED = "Likely already published"
    INSUFFICIENT = "Insufficient evidence to determine"


# Search and evidence coverage for one claim: how many queries ran and how much was examined.
class Coverage(Model):
    queries_attempted: int = 0
    queries_succeeded: int = 0
    candidates_retrieved: int = 0
    eligible_candidates: int = 0
    candidates_compared: int = 0
    candidates_with_evidence: int = 0
    fulltext_documents: int = 0
    # Whether embedding similarity was used in ranking; current runs request no embeddings.
    embedding_available: bool = True
    warnings: list[str] = Field(default_factory=list)
    validity_queries_attempted: int = 0
    validity_queries_succeeded: int = 0


# Whether a claim's own cited reference supports it.
class CitationSupportVerdict(StrEnum):
    NO_CITATION = "No reference cited"
    SUPPORTED = "Reference supports the claim"
    UNSUPPORTED = "Reference does not support the claim"
    UNVERIFIABLE = "Reference text unavailable to verify"


# The check of one cited reference against the claim it is cited for.
class CitationSupportFinding(Model):
    reference_id: str | None = None
    verdict: CitationSupportVerdict
    rationale: str
    evidence: list[EvidenceQuote] = Field(default_factory=list)


# Status wrapper for a claim's cited-reference check, attached to its ClaimAssessment.
class CitationSupportAssessment(Model):
    status: Literal["complete", "incomplete", "not_applicable", "demo"]
    findings: list[CitationSupportFinding] = Field(default_factory=list)
    error: str | None = None


# Everything assessed for one claim: originality comparisons, falsification and citation support.
# One claim section of report section 1.
class ClaimAssessment(Model):
    # Archived reports stored these separately. Keep their original payloads readable;
    # new scientific reviews use falsification.finding instead. Do not migrate saved files.
    likelihood: dict | None = None
    demonstration: dict | None = None
    claim: Claim
    classification: Classification
    confidence: float = Field(ge=0, le=1)
    summary: str
    supported_novelty_types: list[NoveltyType]
    closest_prior_work: list[str]
    comparisons: list[Comparison]
    coverage: Coverage
    # Candidate ids of overlapping earlier work not found in the bibliography.
    uncited_prior_work: list[str]
    falsification: FalsificationAssessment | None = None
    citation_support: CitationSupportAssessment | None = None


# What the user asked for in one analysis; saved with the run and never migrated.
class RunConfig(Model):
    paper_id: str
    cutoff: date
    cutoff_basis: str = "User-confirmed first public release or review cutoff"
    mode: Literal["live", "demo"] = "live"
    # groq/xai/openrouter* are no longer offered but stay valid so saved reports still load.
    provider: Literal[
        "auto",
        "openai",
        "gemini",
        "anthropic",
        "deepseek",
        "mistral",
        "groq",
        "xai",
        "openrouter",
        "openrouter_free",
        "compatible",
    ] = "auto"
    model: str | None = Field(default=None, min_length=1, max_length=200)
    # Claims assessed in detail; None uses the default (5). At most 12, the number identified.
    max_claims: int | None = Field(default=None, ge=1, le=12)
    # Optional cap on ranked sources per claim (originality and validity together).
    sources_per_claim: int | None = Field(default=None, ge=1, le=30)
    # Evaluation only: DOIs never used as evidence, e.g. a resubmission of the tested paper or later
    # works discussing it, which would reveal the expected answer. A much cited data paper can have
    # more than 1,000 citing works, hence the high cap.
    excluded_dois: list[str] = Field(default_factory=list, max_length=10000)
    # Run the independent general LLM assessment (report section 3); about 15% of a run's AI usage.
    general_review: bool = False
    # New runs use abstract_first, full_papers or debug. ultrafast, abstract_only, fast and balanced
    # are legacy values kept so saved reports load (fast and balanced now run as full_papers).
    analysis_depth: Literal[
        "abstract_first", "abstract_only", "full_papers", "debug", "ultrafast", "fast", "balanced"
    ] = "full_papers"


RunStatus = Literal["queued", "running", "completed", "failed", "interrupted"]


# Live status of one run (stage, progress, timing, errors); polled by the UI and saved in SQLite
# and as run.json.
class RunState(Model):
    schema_version: str = "1.0"
    run_id: str
    config: RunConfig
    status: RunStatus = "queued"
    stage: str = "queued"
    progress: float = 0
    message: str = "Waiting to start"
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    stop_requested_at: datetime | None = None
    elapsed_seconds: float | None = None
    queue_seconds: float | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


# One claim as judged by the independent general LLM assessment (report section 3); unverified.
class GeneralClaimFinding(Model):
    claim: str
    scope: str
    assumptions: list[str]
    possible_falsifier: str
    finding: Literal["Contradicted", "Overstated", "No counterevidence found", "Further testing required"]
    evidence: str
    source_ids: list[str]
    paper_pages: list[int]
    originality: str


# The general LLM assessment's result: per-claim findings, overview and suggested checks.
class GeneralLLMFindings(Model):
    claims: list[GeneralClaimFinding] = Field(default_factory=list)
    overview: str
    # Legacy free-text findings: new reviews leave this empty (claims hold the findings).
    findings: list[str] = Field(default_factory=list)
    suggested_checks: list[str]
    limitations: list[str]


# JSON schema of the general LLM assessment call.
class GeneralLLMReviewResponse(GeneralLLMFindings):
    # Required for new reviews; the saved base model still accepts legacy reports.
    claims: list[GeneralClaimFinding]


# Status wrapper for the optional general LLM assessment (report section 3).
class GeneralLLMAssessment(Model):
    sources: list[dict] = Field(default_factory=list)
    # "skipped": the user switched the independent review off for this analysis.
    status: Literal["complete", "incomplete", "demo", "skipped"]
    provider: str
    model_id: str
    basis: str = "General LLM assessment of manuscript text and extracted claims, before literature retrieval. Uses model knowledge; not independently verified against retrieved sources."
    finding: GeneralLLMFindings | None = None
    error: str | None = None


# The whole analysis result for one run; the `result` part of a saved report.
class CheckResult(Model):
    claim_inventory: ClaimInventory | None = None
    # Default is the legacy value for old reports; new runs record "falsification_v2".
    checker: str = "novelty_v1"
    review_scope: Literal["full_review", "abstracts_only", "abstract_first"] = "full_review"
    assessments: list[ClaimAssessment]
    candidates: list[Candidate]
    sources: list[EvidenceSource]
    summary: str
    counts: dict[str, int]
    limitations: list[str]
    references: list[ReferenceAssessment] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
    assessment_status: Literal["complete", "incomplete", "demo"] = "complete"
    # Why an analysis is incomplete, in reader terms. Older reports have none recorded.
    incomplete_reasons: list[str] = Field(default_factory=list)
    reviewed_at: datetime | None = None
    model_id: str | None = None
    prompt_version: str | None = None
    reviewed_images: list[dict] = Field(default_factory=list)
    methods: MethodsAssessment | None = None
    general_llm: GeneralLLMAssessment | None = None


# A saved report (report.json): the run state, the parsed paper and the result.
class RunReport(Model):
    schema_version: str = "1.0"
    run: RunState
    paper: ParsedPaper
    result: CheckResult
