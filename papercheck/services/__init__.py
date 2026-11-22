"""Independent stages of the analysis pipeline (claims, search ranking, comparison, falsification, review).

Each module is called by papercheck/pipeline.py; they share no state beyond the run store and model client.
"""
