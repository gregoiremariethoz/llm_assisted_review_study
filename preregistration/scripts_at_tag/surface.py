"""Surface-feature baseline: do simple text features separate rejected from accepted preprints?

Features from PaperChecker's parse of each preprint (no AI calls): length, figures, tables, references,
sentence and word length, readability, title and abstract length. Reports the AUROC of each feature
(direction shown) and a cross-validated logistic regression on all of them, for comparison with the
whole-paper judgement (holistic.py). Run from the repository root:
.venv/Scripts/python.exe evaluation/copernicus/surface.py
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from holistic import SET, corpus
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from papercheck.parser import abstract_text, parse_pdf

WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


def syllables(word):
    """Rough English syllable count (vowel groups, silent final e)."""
    groups = re.findall(r"[aeiouy]+", word.lower())
    return max(1, len(groups) - (word.lower().endswith("e") and len(groups) > 1))


def features(entry):
    paper = parse_pdf(entry["pdf"])
    body = [c.text for c in paper.chunks if c.role == "body" and "reference" not in (c.location.section or "").lower()]
    text = " ".join(body)
    words = WORD.findall(text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if len(s.split()) >= 3]
    syl = sum(syllables(w) for w in words)
    captions = [c.text for c in paper.chunks]
    figures = {m for c in captions for m in re.findall(r"^(?:Figure|Fig\.)\s*(\d+)", c)}
    tables = {m for c in captions for m in re.findall(r"^Table\s*(\d+)", c)}
    n_words, n_sent = max(1, len(words)), max(1, len(sentences))
    return entry["id"], entry["group"], {
        "pages": paper.page_count,
        "body_words": len(words),
        "figures": len(figures),
        "tables": len(tables),
        "references": len(paper.references),
        "words_per_sentence": n_words / n_sent,
        "long_word_share": sum(len(w) >= 12 for w in words) / n_words,
        "flesch_reading_ease": 206.835 - 1.015 * (n_words / n_sent) - 84.6 * (syl / n_words),
        "title_words": len(paper.title.split()),
        "abstract_words": len((abstract_text(paper) or "").split()),
    }


def main():
    entries = corpus()
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(features, entries))
    names = list(rows[0][2])
    y = np.array([int(g == "accepted") for _, g, _ in rows])
    X = np.array([[f[n] for n in names] for _, _, f in rows])
    print(f"papers: {len(rows)} ({y.sum()} accepted)")
    for i, name in enumerate(names):
        auc = roc_auc_score(y, X[:, i])
        rej, acc = X[y == 0, i].mean(), X[y == 1, i].mean()
        print(f"  {name:22} rejected {rej:8.2f}  accepted {acc:8.2f}  AUROC {max(auc, 1 - auc):.3f} ({'higher' if auc >= 0.5 else 'lower'} if accepted)")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
    aucs = [
        roc_auc_score(y, cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1])
        for s in range(20)
    ]
    print(f"  cross-validated AUROC, all surface features: {np.mean(aucs):.3f} (sd over splits {np.std(aucs):.3f})")
    Path(f"evaluation/copernicus/surface_features{'' if SET == 'full' else '_' + SET}.json").write_text(
        json.dumps([{"id": i, "group": g, **f} for i, g, f in rows], indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
