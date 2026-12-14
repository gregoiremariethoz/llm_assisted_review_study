# Weighing strategies for LLM-based peer review

Code and data of the paper *Automated fact checking vs peer review: five LLM methods compared using over 1,000
editorial decisions* (Grégoire Mariéthoz, University of Lausanne).

The study compares five ways of using a large language model (LLM) to assess a manuscript with the editorial
decisions of the Copernicus journals, where rejected preprints remain online with their referee reports. It uses a
development set of 100 papers and a test set of 1,000 papers (500 rejected, each paired with an accepted paper of
the same journal and year).

## What is in this repository

| Folder | Content |
|---|---|
| `papercheck/`, `tests/` | The software of the structured method P1 (falsification of claims), with its tests. Its own documentation is in `docs/papercheck.md`. |
| `evaluation/copernicus/*.py` | The scripts that built the two sets, ran the other methods and analysed the results. The prompts are in the scripts. |
| `evaluation/copernicus/*.json` | The results, per paper and aggregated (see below). |
| `preregistration/` | The analysis plan fixed before the test set was analysed, and the scripts as they were at that moment. |
| `paper/` | The scripts that draw the figures of the paper. |

## Names of the methods

The paper names the methods P1, P2 (structured) and J1, J2, J3 (judgements), with two baselines B1 and B2. The
scripts and the result files keep the letters of the analysis plan.

| Paper | Plan and scripts | Script | Result files |
|---|---|---|---|
| P1, falsification of claims | A (also S1) | the `papercheck` package, `prepare_large_a.py`, `run_pilot.py`, `score_pilot.py` | `p1_verdicts_large.json`, `full_scores_*.json` |
| P2, structured assessments | E (also S2) | `structured.py` | `structured_*.json` |
| J1, severity of testing | C | `severity.py` | `severity_*.json` |
| J2, serious flaws | D | `flaws.py` | `flaws_*.json` |
| J3, overall judgement | B | `holistic.py` | `holistic_*.json` |
| B1, text features | Text features | `surface.py` | `surface_features*.json` |
| B2, title and abstract only (also the memory check) | Title and abstract only | `probe.py` | `probe_*.json` |
| Human referees | Referees | `referees.py` | `referees*.json` |

A file name with `_large` belongs to the test set, and a file name without it to the development set (called the
pilot in the scripts). The end of the name is the LLM. The files ending in `claude-code` hold runs made with Claude
Opus 5.5 (or Claude Fable 5.1 where the name says so) through Claude Code and not through the API, with the same
prompts.

The analysis scripts are `analyse_large.py` (the analysis fixed in advance, Table S3 and S4 of the paper),
`memory_free_checks.py` and `compare_models.py` (both LLMs on the same pairs, Table S5), `claude_code_runs.py` (P2
with Claude), `fable_j3.py`, `extra_reviewer.py`, `replace_reviewer.py`, `anonymised_check.py` and
`review_checks.py` (Section 4.8 and Table S7), `concerns_memory_free.py` and `objections_memory_free.py` (the
concerns of J3 and the objections of the referees). Their outputs are the result files without a paper identifier
in their name pattern, for example `analysis_large.json` or `memory_free_checks.json`.

## What the data contain, and what is withheld

Rejected manuscripts and their authors are not named in this repository. In every per paper file:

- each preprint is identified by a number of the form `journal-year-pNNNN`, which keeps its journal and year. The
  number is drawn at random and is not the number of the preprint;
- titles, links, DOIs and posting dates are removed;
- every free text field is replaced by `[withheld]`: the concerns and problems written by the LLMs, the passages
  they quote from the manuscripts, the claims extracted by P1, and the objections of the referees. These texts
  would allow a rejected manuscript to be found by a search;
- scores, probabilities, recommendations, verdicts, severities, labels and token counts are kept.

`labels.json` gives, for the development set, the reason for rejection found by each of the two readings of the
referee reports and the type of each objection. `p1_verdicts_large.json` gives the verdicts of P1 on the test set.

The list of candidate preprints, the PDFs, the cached referee comments, the reports of P1 and the raw outputs of
the LLM runs are not included. The mapping to the preprint identifiers and the withheld texts are available from
the author for replication.

## Reproducing the numbers

Python 3.12 is required.

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest -q
```

On macOS or Linux the interpreter is `.venv/bin/python`. `requirements.lock` records the exact environment used
(Windows, Python 3.12).

The analysis scripts run on the released files, from the root of the repository, for example
`python evaluation/copernicus/analyse_large.py`. They were checked on these files:

| Script | Result on the released files |
|---|---|
| `memory_free_checks.py`, `compare_models.py`, `review_checks.py`, `replace_reviewer.py` | Identical to the released results. |
| `analyse_large.py` | Identical to a run on the original files. The released `analysis_large.json` is the analysis as it was first made, when J2 (method D) had been run on the first 50 pairs (0.46). J2 was later run on more pairs, so a new run gives J2 on 141 pairs, and some bounds of the other intervals move by 0.001. |
| `extra_reviewer.py` | Same estimates. The bounds of the intervals move by up to 0.005, because the order of the resampling follows the identifiers. |
| `fable_j3.py score` | Same results, except the cost of the runs, which needs the raw outputs. |
| `holistic.py MODEL score`, `severity.py MODEL score` | Run. |
| `concerns_memory_free.py`, `objections_memory_free.py`, `anonymised_check.py`, `claude_code_runs.py`, `score_pilot.py` | Need the withheld texts or the raw outputs. Their results are released as files. |

The scripts that call an LLM, read the PDFs or read the referee comments cannot be rerun from this repository
alone, since they need the manuscripts. They are included to show exactly what was done.

## The analysis plan

`preregistration/Preregistration_extended_corpus.docx` is the plan written on 13 October 2026, before any LLM was
run on the test set. `preregistration/scripts_at_tag/` holds the scripts as they were at that moment (git tag
`copernicus-prereg-v1`, commit `cf9d689`). `evaluation/copernicus/DEVIATIONS.md` lists the three technical
deviations from the plan. The development history of the project is not part of this repository.

## Licence

The code is under the MIT licence (`LICENSE`). The data and the analysis plan are under the Creative Commons
Attribution 4.0 licence (`LICENSE-DATA.md`).
