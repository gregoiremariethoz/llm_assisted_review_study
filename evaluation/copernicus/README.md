# Copernicus corpus: rejected versus accepted preprints

A real-conditions test set. Copernicus journals post every submission as a public discussion preprint;
rejected preprints stay online with their referee (RC) and editor (EC) comments.

- `build_candidates.py` lists HESS, NHESS and GMD preprints posted in 2021-2022 (Crossref), checks the
  status line of every preprint without a final paper, and keeps the rejected ones ("not accepted" or
  "revision was not accepted"; withdrawn and "final paper not foreseen" are excluded). Each gets an
  accepted control from the same journal with the most similar title and abstract; a near-identical
  title, or shared authors with a similar topic, is flagged as a possible resubmission or follow-up
  (`resubmitted_as`, to exclude from evidence when scoring); works sharing an author are never controls. No AI calls.
- `candidates.json` and `labels.json` are **evaluator-only**: they hold the reviewers' verdicts. Never
  send them, or the cached comments in `tmp/copernicus/`, to a review model.
- `labels.json` covers the 80 rejected preprints whose comments contain falsification cues (the other
  69 were not read): why each was rejected ("falsification", "mixed", "other", "unclear"), with the
  claims the reviewers showed wrong or unsupported and verbatim quotations of the objections. The 50
  falsification and mixed cases were re-read blind by a second, different model (`second_reading`);
  `agreed_label` combines both readings ("falsification" when both agree, "disputed" when one says
  "other"). Two independent readings replace an expert check, which is impractical across fields.

Ground truth is the **editorial decision** (rejected versus accepted). The labels only select the
rejected papers on which a falsification tool should be able to tell the difference, and support a
secondary, unverified check of whether flagged claims match the reviewers' objections.

The preprint PDFs are downloaded (not tracked by git): the 18 falsification-labelled rejections to
`Papers_pdf/copernicus/rejected/`, the 32 mixed ones to `Papers_pdf/copernicus/mixed/`, and their
accepted controls (48, some shared) to `Papers_pdf/copernicus/accepted/`.

Running PaperChecker on the corpus:
- Use the discussion preprint PDF for both groups (same review stage), with the cutoff set to the
  preprint's posting date.
- Leakage: validity searches may find later work that cites the rejected preprint or a resubmitted
  version of it; exclude such sources before scoring.
- Score per falsified point: did PaperChecker identify the claim, and did it report it as
  Contradicted, Overstated or Further testing required? On accepted controls, count how often it
  reports Contradicted or Overstated (false alarms are expected to be rarer, not absent).

Pilot (`prepare_pilot.py`, `run_pilot.py`): the 9 rejected preprints both readings label
"falsification" and their 8 accepted controls, at Full papers depth with Mistral, 5 claims, automatic
sources, the posting date as cutoff and the withheld DOIs in `tmp/copernicus/pilot/` (possible
resubmissions, the control's final paper, and every work citing the preprint or that paper).
`pilot.json` records each run ID.

Full set (`prepare_pilot.py full`, `run_pilot.py mistral-large-latest full`): all 50 rejected
preprints first labelled "falsification" or "mixed" and their 48 controls (`full.json`), with Mistral
Large 3; the pilot's runs are reused. A paper uses about 340 OpenAlex credits, so the runner checks the
daily allowance before each paper and waits for the midnight-UTC reset below a reserve of 1,000
credits (left for the user's own analyses); runs whose searches still hit the limit are discarded and
repeated. `score_pilot.py MODEL full` scores the set, with one-sided tests and a breakdown by the
reviewers' reason.

Whole-paper judgement (`holistic.py MODEL`, then `holistic.py MODEL score`): the same model reads each
preprint's text (no reviews, no labels, no literature search) and returns a recommendation, an
acceptance probability, five criterion scores and its main concerns, twice per paper. Used to compare
an overall reviewer-style judgement with PaperChecker's claim-level checking on the same papers.

Severity of testing (`severity.py MODEL`, then `severity.py MODEL score`): for the 3-5 main conclusions,
the model names the authors' test, whether it could have failed, missing decisive tests and untested
assumptions, and rates severity 1-5 (significance, novelty and writing excluded). A Popper/Mayo-style
check, compared with the whole-paper judgement on the same papers.
