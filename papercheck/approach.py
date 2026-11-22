"""Offline-readable project context and scientific method."""

FIGURE_MARKER = "<!-- figure: claim_workflow -->"

ABOUT = """
# About Paper Checker

Scientific writing can now be produced and polished much faster, while careful review still requires time,
subject knowledge and access to evidence. PaperChecker aims to help researchers spend that scarce attention
on what a paper actually claims, how it was tested, and where its conclusions might fail.

PaperChecker can help expose a gap between a claimed contribution and the evidence offered for it: an
unclear advance over earlier work, a sweeping conclusion from a narrow benchmark, or an assertion without
a discriminating test. These are specific, reviewable concerns. It cannot determine whether someone
published merely to increase their publication count. Useful incremental work, negative results and
replication deserve fair assessment.


## Credits

**Grégoire Mariethoz** | **University of Lausanne (UNIL)** | **GAIA Lab**

PaperChecker is intended to help researchers and reviewers assess scientific claims with inspectable evidence.
The philosophical foundations, testing principles and implemented workflow are explained on **The approach** page.


"""

APPROACH = """
# The approach

## Publication pressure and reviewing capacity

Publication growth predates generative AI. Hanson and colleagues found that the number of articles indexed
in both Scopus and Web of Science was approximately 47% higher in 2022 than in 2016, while the number of
researchers did not grow comparably. Their study describes increasing pressure on the people who review
and maintain the literature. [8]

AI adds another change to this environment. Kobak and colleagues found abrupt vocabulary shifts in a corpus
of more than 15 million biomedical abstracts; their analysis estimated that at least 13.5% of 2024 abstracts
had been processed with language models. This is an aggregate linguistic estimate. It does not establish
that an individual paper is AI-written, scientifically weak, or the product of fabricated research. [9]

Incentives also matter. Publications can influence careers, funding and institutional assessments. In a
large survey of researchers in the Netherlands, greater reported publication pressure was associated with
more frequent questionable research practices. The evidence is observational and self-reported; it does
not establish an individual author's intentions or prove a causal explanation for a particular paper. [10]

## From confirmation to possible refutation

Karl Popper proposed falsifiability as a criterion for empirical scientific claims: a claim must exclude
some possible observation. A useful review therefore asks **what result, under what conditions, would
conflict with this claim?** A claim being falsifiable means it is exposed to testing; it does not mean it
has been falsified. Nor does a successful test establish its final truth. Popper described serious tests
that a theory survives as grounds for provisional corroboration. [1]

This changes the reviewer's questions. Instead of collecting repetitions of an author's assertion, look
for tests that could reveal a meaningful error, and check whether the evidence actually addresses the
assertion as written. A model's confident wording and a long bibliography are not substitutes for such tests.

There is more to this approach than a single counterexample. Pierre Duhem emphasized that experiments
depend on groups of assumptions: the target hypothesis, measurement methods, initial conditions and
background theories. A failed prediction does not automatically identify which component failed.
PaperChecker consequently checks conditions and alternative explanations before proposing a contradiction. [2]

Thomas Kuhn emphasized the importance of ordinary research within established scientific frameworks,
alongside periods of more profound change. Imre Lakatos examined sequences of related theories and
research programmes, asking how they respond to problems and develop new empirical content. These
perspectives complicate any mechanical rule that one anomaly invalidates an entire scientific programme.
They also caution against treating every incremental contribution as intellectually empty. [3, 4]

The philosophical debate remains open. PaperChecker adopts a practical, claim-level method informed by
these ideas; it does not present Popper's demarcation criterion as an uncontested universal definition of
valuable scholarship. Definitions, formal proofs, descriptive resources and interpretive arguments may
require other standards. Claims outside empirical testing are identified separately.

## What makes a test informative?

Deborah Mayo's severe-testing perspective asks whether a procedure had a good chance of finding a
meaningful error, if that error were present. Agreement with a prediction is less informative when the test
would commonly produce that agreement even when the claim fails. The assessment must remain tied to the
particular claim, data and testing context; test severity is not a probability that the claim is true. [5]

For statistical claims, PaperChecker therefore examines reported uncertainty, sample size, effect magnitude,
comparison design and test sensitivity. A single atypical simulation does not by itself refute a
probabilistic claim. Failure to obtain statistical significance does not establish equivalence. Equivalence
needs a defined notion of sufficiently small difference and data informative enough to assess it. The ASA
statement explains why a p-value alone should not determine scientific conclusions or be interpreted as
the probability that a hypothesis is true. [6]

Exploration is valuable, but it should be distinguished from a test specified before observing its outcome.
Preregistration can make that distinction easier to assess. PaperChecker records its proposed falsifiers
before retrieving external evidence and keeps subsequent findings separately. This local audit step is
not a preregistration of the original study, and an AI model may already have encountered relevant material
during training. Missing preregistration is not, by itself, evidence that a study is wrong. [7]

## A worked example: “our simulator is faster”

Suppose a paper reports that a new simulator is faster than method B on a specified three-dimensional
benchmark. A faithful claim preserves that benchmark, conditioning, hardware and quality requirements.
It does not become a claim that the simulator is faster on every problem.

An informative proposed test would run the two implementations on the specified workloads, with matched
hardware and comparable output quality, and report repeated timings and their variability. A reproducible
loss of the claimed speed advantage under those conditions would challenge the scoped claim. If the paper
only supplies one favourable workload but claims universal superiority, the issue is overstatement of scope.
If the essential benchmark settings or measurements are missing, further testing or clarification is needed.

**These experiments are proposals. PaperChecker does not execute them.** Figure inspection may reveal a
baseline mismatch or a difference between two- and three-dimensional benchmarks; it does not reproduce
the experiment or recover unavailable raw measurements.

## How the analysis works

The analysis is organised around claims. After the paper is read, its five main claims are each located,
linked to the references they cite, checked against those references and against the wider literature,
and tested for falsification. Three checks of the whole paper run alongside.

<!-- figure: claim_workflow -->

*Blue: reading the paper. Green: the work repeated for each of the five main claims; step 3 and steps 4 to 6
run side by side and meet in one finding per claim. Grey: checks of the whole paper. Violet: the report and
its four sections.*

1. Read a searchable PDF, locate statements and reconcile available public dates. Show the detected
   publication date separately from the editable cutoff for historical originality.
2. Identify atomic claims across manuscript sections, including methods, results, captions and conclusions.
   Separate author assertions, adopted assumptions and hypotheses from cited-only/background statements.
   Preserve contribution groups and exact, located quotations for the assertion, its scope, assumptions,
   qualifications and repeated formulations. Different scopes remain separate. Record possible falsifiers
   before searching claim evidence. Up to twelve candidate claims are identified in one pass; the five
   main, distinct claims with a valid falsifier are assessed. Put underspecified claims
   under **Requires clarification** and non-empirical claims in their own category. Mathematical assertions
   may be challenged by a counterexample or proof error; a model calculation alone remains insufficient evidence.
3. Search two evidence windows: work before the cutoff for originality, and literature through the review
   date for validity. Include available citing works and identified bibliographic baselines. Match locally
   supplied PDFs before attempting accessible online full text in Full papers mode.
4. Read selected passages and relevant page images. Full papers mode permits sixteen distinct page images per analysis; providers without declared vision capability retain a pending visual check.
   Exact quotations and visual interpretations are recorded separately.
5. Assess claims independently. Recheck proposed contradictions and overstatements against scope,
   assumptions, test strength and source context. Keep successful results when another assessment encounters a service error.
6. Present findings, evidence, limitations and proposed tests alongside a separate originality assessment
   and contextual reference-relevance review. Show elapsed time and retain an audit trail.

### Analysis depth and source budget

**Abstract first** identifies claims throughout the manuscript, retaining each quotation, its nearby
assumptions and relevant definitions. External assessment starts with abstracts. When a decisive check
needs published equations, definitions or qualifications, a focused lookup can examine at most two
additional documents per unresolved claim, within a 30-second retrieval budget. Matched local PDFs and
the claim's cited sources are preferred. Exact quotations, source locations and retrieval failures remain
visible. A model calculation or general LLM opinion alone cannot establish a contradiction.

Claim identification and detailed assessment have separate limits: the inventory can retain up to 12
assertions, while the assessment budget defaults to 5 (1-12 under Advanced). Main contributions with a valid falsifier and
distinct quotations are selected across contribution groups, without predicting the verdict. The report counts the other identified claims
without listing them, to stay short; they remain in the audit record. Neither text coverage nor a completed extraction
establishes that every scientific claim has been found. Inventories are cached by manuscript, parsed text,
model and extraction version, independently of literature settings. Debug remains a separate one-claim test.

By default the number of sources checked per claim is automatic: each claim starts with the 4
best-ranked sources across originality and validity, and only a claim whose test lacks published
evidence gets up to two targeted documents. Under Advanced, a fixed limit (1-30) can be set instead.
With a fixed limit, Abstract first initially reserves up to two slots for targeted retrieval, while keeping at least one
initial source. Reading a source already selected does not consume another slot. Full papers retrieves
accessible text and figures, with an overall cap of 100 PDFs; its targeted fallback stays within the
same per-claim source limit. Debug identifies only one claim and uses external abstracts.

Missing sources and inadequate tests are disclosed. A missing published passage is not a refutation.
The separate general LLM assessment is optional; its findings never replace the main review's located
evidence. Saved Abstract only, Ultrafast, Fast and Balanced reports retain their recorded scope; new runs
with the retired Fast or Balanced depth run as Full papers.

Bibliography lookup and local indexing overlap extraction; manuscript methods review overlaps literature
retrieval. Model concurrency is two, with bounded retries. Repeated requests share cached responses,
and parsed documents are cached by content and parser version. Operational service failures retain
successful claim assessments. The interface displays total elapsed time; the audit records overlapping
stage intervals, request durations and queue waits separately.

### Reading a finding

| Finding | Meaning |
| --- | --- |
| **Contradicted** | Located counterevidence conflicts with the claim under matching conditions. The proposed criticism has been rechecked. |
| **Overstated** | The wording exceeds the demonstrated scope; the report identifies that mismatch and its evidence. |
| **No counterevidence found in evidence examined** | The examined material yielded no substantiated contradiction. This is bounded by the search and tests actually examined. |
| **Further testing required** | A specific missing observation or unperformed discriminating test prevents a firmer finding. |
| **Requires clarification** | An operational definition or other essential part of a falsifiable claim is missing. |
| **Incomplete assessment** | A service, parsing or evidence-validation problem prevented assessment. It says nothing about the claim's truth. |

The AI can misread a source or misjudge an inference even when a quotation is authentic. Search coverage
is incomplete, accessible versions may differ, and selected images do not replace complete expert reading.
Reviewers should inspect the linked passages and original figures, especially before relying on criticism.
Reference relevance scores describe contextual use; they are not probabilities of correctness or measures
of an author's worth. PaperChecker provides no acceptance/rejection decision or AI-authorship detector.

## What can be demonstrated?

Scientific evidence can establish a result within stated conditions without proving a universal claim.
The National Academies distinguish building justified confidence from attaining certainty, and distinguish
computational reproduction with the same data from replication with new data. PaperChecker reads reports
of these activities; it does not execute them. [11]

Verification also has a narrower technical meaning. In computational modelling it can concern whether
equations or algorithms were implemented and solved correctly, while validation concerns agreement with
observations for an intended use. Neither implies that every physical assumption is true. NIST's review
emphasises numerical, input and measurement uncertainty. Bayesian evidence likewise depends on its model
and assumptions; model checking and revision remain necessary. [12, 13]

PaperChecker therefore states, within each claim's finding, what the located evidence supports and under
which conditions, rather than issuing a separate verdict of proof. (Reports made before October 2026 also
carry a separate Demonstration judgment; it is still shown for those reports.) "No counterevidence found"
requires that the decisive test was actually examined: when the assessment itself identifies a missing
observation, derivation or experiment, the finding is "Further testing required".

An authentic quotation establishes what a source says, not whether its inference is sound. Repeated
assertions and an unsuccessful search for counterexamples do not count as a decisive test.
Reported author evidence and external corroboration are shown separately; shared datasets, repeated
citations and related author teams may limit independence. Mathematical proof checking would require a
different workflow: an AI's reading of a proof is not formal verification.

For example, reported faster runtimes support a comparison on the measured workloads. A claim of equal
statistical distributions needs a derivation or an informative distributional comparison as well. The
runtime result can be supported while the equivalence claim still needs testing.

## Study design and the limits of inference

One manuscript-wide study-design pass checks methods and inference: consequential strengths, limitations and missing details, with
located evidence and a countercheck against the authors' own qualifications. Its checklist includes
measurement definitions, exclusions, comparators, uncertainty, data and code availability, and the scope
of generalisation. Missing supplementary material is labelled unavailable to this review, not necessarily
absent from the study.

This pass runs before the individual claim assessments, and each claim receives only the concerns
relevant to it, to address against their original source passages. A concern essential to a claim that
remains unresolved means the claim is reported as "Further testing required", not "No counterevidence found". This consistency check does not establish that the AI's
interpretation is correct; reviewers should inspect the quoted evidence and the explanation themselves.

Validation splits must match the intended prediction task. Spatial, temporal or hierarchical dependence
can make ordinary random splits misleading for transfer to new locations, times or groups. The appropriate
blocking scheme depends on that task; unexplained grouping calls for clarification, not an accusation of
proven leakage. [14] Feature attribution describes a model's predictions; interpreting it causally requires
additional assumptions about the data-generating process and confounding. A stable importance ranking
alone does not establish a physical mechanism. [15]

## Originality and batch processing

Novelty is assessed separately for every claim against dated work strictly before the selected cutoff.
The report compares specific shared and distinct components. A bounded “Likely novel within searched
literature” result requires successful searches, substantive comparisons and supported distinctions;
absence of a match alone is insufficient. Ranking uses lexical and claim-component overlap; a high rank is
not itself a scientific distinction. The source slider limits candidates checked per claim; smaller user
budgets can leave originality unresolved. Later literature may corroborate or challenge validity, but
cannot establish historical priority.

An earlier paper that merely credits a contribution to another source is a lead for further investigation.
It does not establish that the citing paper independently introduced the contribution. Such attributions
must be traced to the primary source or an earlier public version before concluding overlap.

The local HTTP API offers uploads, individual runs, batches, status polling and saved report/PDF retrieval.
Batch requests use the same workflow as the interface, including partial-results and failure reporting.
See the application's `/docs` page and the repository's batch API guide. Batch size does not change the
scientific criteria, and a completed processing job can still contain incomplete assessments.

## Annotated bibliography

1. **Popper, K. R. (1963).** *Conjectures and Refutations*.
   [“Science as Falsification” excerpt](https://tildesites.bowdoin.edu/~j.knockel/falsification/).
   The starting point for risky predictions and provisional corroboration; see also *The Logic of Scientific
   Discovery* (1934/1959).
2. **Duhem, P. (1906/1954).** *The Aim and Structure of Physical Theory*.
   [“Physical Theory and Experiment” excerpt](https://thehangedman.com/teaching-files/hps/duhem.pdf).
   Explains why experimental failures implicate systems of assumptions rather than isolating a single hypothesis automatically.
3. **Kuhn, T. S. (1962).**
   [The Structure of Scientific Revolutions](https://press.uchicago.edu/ucp/books/book/chicago/S/bo13179781.html).
   Historical context for normal science, anomalies and changes in scientific frameworks.
4. **Lakatos, I. (1970).**
   [Falsification and the Methodology of Scientific Research Programmes](https://www.csun.edu/~vcsoc00i/classes/s680f14/Lakatos.pdf).
   In *Criticism and the Growth of Knowledge*. Shifts attention to the development and appraisal of related theories over time.
5. **Mayo, D. G. (2018).** *Statistical Inference as Severe Testing: How to Get Beyond the Statistics Wars*.
   Cambridge University Press. See the author's [discussion of severity](https://errorstatistics.com/2013/01/02/severity-as-a-metastatistical-assessment/).
   Motivates scrutiny of a test's capacity to expose specific errors, without assigning a truth score.
6. **Wasserstein, R. L., & Lazar, N. A. (2016).**
   [The ASA's Statement on p-Values: Context, Process, and Purpose](https://doi.org/10.1080/00031305.2016.1154108).
   *The American Statistician, 70*, 129–133. Principles for interpreting statistical evidence in context.
7. **Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018).**
    [The preregistration revolution](https://doi.org/10.1073/pnas.1708274114).
    *PNAS, 115*, 2600–2606. Explains the distinction between predictions and analyses informed by observed outcomes.

8. **Hanson, M. A., Gómez Barreiro, P., Crosetto, P., & Brockington, D. (2024).**
   [The strain on scientific publishing](https://doi.org/10.1162/qss_a_00327).
   *Quantitative Science Studies, 5*, 823–843. Documents publication growth and discusses reviewing capacity
   and incentives; the underlying observation periods matter when interpreting its figures.
9. **Kobak, D., González-Márquez, R., Horvát, E.-Á., & Lause, J. (2025).**
   [Delving into LLM-assisted writing in biomedical publications through excess vocabulary](https://doi.org/10.1126/sciadv.adt3813).
   *Science Advances, 11*. Evidence about aggregate writing patterns, not a reliable verdict on individual papers.
10. **Gopalakrishna, G., et al. (2022).**
   [Prevalence of questionable research practices, research misconduct and their potential explanatory factors](https://doi.org/10.1371/journal.pone.0263023).
   *PLOS ONE, 17*, e0263023. Survey evidence connecting research conditions with reported practices, subject
   to the limitations of self-report and observational inference.

11. **National Academies of Sciences, Engineering, and Medicine (2019).**
    [Reproducibility and Replicability in Science](https://doi.org/10.17226/25303).
    Explains uncertainty, corroboration, computational reproducibility and replication with new data.
12. **Yeo, D. (2020).**
    [A Summary of Industrial Verification, Validation, and Uncertainty Quantification Procedures in Computational Fluid Dynamics](https://doi.org/10.6028/NIST.IR.8298).
    NISTIR 8298. Distinguishes numerical verification, validation against observations and intended-use uncertainty.
13. **Gelman, A., & Shalizi, C. R. (2013).**
    [Philosophy and the practice of Bayesian statistics](https://arxiv.org/abs/1006.3868).
    *British Journal of Mathematical and Statistical Psychology, 66*, 8–38.
    Argues for model checking and revision alongside conditional Bayesian inference.
14. **Roberts, D. R., et al. (2017).**
    [Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure](https://doi.org/10.1111/ecog.02881).
    *Ecography, 40*, 913–929. Explains how dependence and prediction targets guide validation design.
15. **Janzing, D., Minorics, L., & Blöbaum, P. (2020).**
    [Feature relevance quantification in explainable AI: A causal problem](https://proceedings.mlr.press/v108/janzing20a.html).
    *PMLR, 108*, 2907–2916. Shows why feature-attribution choices involve assumptions about causal structure.

Method: falsification_v2 with a study-design review and an optional independent LLM assessment. This page is maintained with the implementation and remains available offline.
"""
