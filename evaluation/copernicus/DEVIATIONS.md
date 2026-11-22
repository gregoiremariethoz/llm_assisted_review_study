# Deviations from the preregistration (tag copernicus-prereg-v1)

1. **2026-10-14, journal names.** The tagged scripts named only HESS, NHESS and GMD in the prompts
   ("You are a referee for {journal}"), so preprints from the other 19 journals of the extended corpus
   failed with an error before any model call. The list now names every Copernicus journal. Runs
   already completed (HESS, NHESS, GMD papers) were kept; no prompt text changed otherwise.
2. **2026-10-14, preparation of the claim-checking subsample.** `prepare_large_a.py` was written after
   the tag. It applies the safeguards stated in the plan (posting date as cutoff; resubmissions, final
   papers and citing works withheld) to the first 50 pairs, as for the pilot.
3. **2026-10-17, cap on withheld works.** PaperChecker accepted at most 1,000 withheld DOIs per run, so
   essd-2017-p3197 (an accepted data paper with 1,542 citing works) failed before any search. The cap was
   raised to 10,000 and the paper was run again with all its citing works withheld, as the plan states.
