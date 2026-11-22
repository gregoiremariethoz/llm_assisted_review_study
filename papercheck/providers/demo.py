"""Offline fixtures for demo mode: a keyword-based claim picker and synthetic literature.

Used by factory.create_model and the pipeline when mode is "demo". These are demonstrations,
not scientific assessments, and make no network or model calls.
"""

import re
from datetime import timedelta

from sklearn.feature_extraction.text import HashingVectorizer

from ..models import Candidate, ClaimBatch, ClaimComponents, ClaimDraft, Retrieval, utcnow
from ..text import date_parts, stable_id

# Phrases that usually introduce a contribution claim; used only by the demo claim picker.
MARKERS = re.compile(
    r"\b(we (?:propose|introduce|present|show|develop)|first|novel|new|our method|approach proposed|allows|advantage)\b",
    re.I,
)


class DemoModel:
    """Stand-in for an AI model in demo mode."""

    async def extract(self, paper, max_claims: int) -> ClaimBatch:
        """Pick up to `max_claims` body sentences containing contribution phrases, Abstract first."""
        claims = []
        seen = set()
        priorities = {"Abstract": 0, "Introduction": 1, "Conclusion": 2}
        chunks = sorted(paper.chunks, key=lambda c: priorities.get(c.location.section, 3))
        for chunk in chunks:
            if chunk.role != "body" or chunk.location.section in {"References", "Acknowledgments"}:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", chunk.text):
                if 60 <= len(sentence) <= 900 and MARKERS.search(sentence) and sentence not in seen:
                    seen.add(sentence)
                    claims.append(
                        ClaimDraft(
                            chunk_id=chunk.chunk_id,
                            verbatim_text=sentence,
                            normalized_claim=sentence,
                            claim_type="other",
                            explicit_or_implicit="explicit",
                            components=ClaimComponents(
                                object="Contribution identified by an offline keyword heuristic",
                                task=paper.title,
                                data_source=None,
                                domain=None,
                                novelty_scope="Not assessed in demo mode",
                                keywords=re.findall(r"[A-Za-z]{5,}", paper.title)[:8],
                            ),
                        )
                    )
                if len(claims) >= max_claims:
                    return ClaimBatch(claims=claims)
        return ClaimBatch(claims=claims)

    async def embed(self, texts):
        """Return local hashed bag-of-words vectors (128 dimensions) instead of model embeddings."""
        return HashingVectorizer(n_features=128, alternate_sign=False).transform(texts).toarray().tolist()

    async def close(self):
        """Nothing to close; present for interface compatibility."""
        pass


class DemoLiterature:
    """Stand-in for OpenAlex/Crossref in demo mode."""

    async def search(self, query, cutoff):
        """Return four synthetic, clearly labelled candidates dated about 400 days before `cutoff`."""
        prior = cutoff - timedelta(days=400)
        candidates = []
        for index, theme in enumerate(
            ("training images", "conditional simulation", "parallel algorithms", "image synthesis"), 1
        ):
            identifier = f"demo-{index}"
            candidates.append(
                Candidate(
                    candidate_id=stable_id(identifier),
                    title=f"DEMO FIXTURE: {theme}",
                    authors=["Synthetic example author"],
                    year=prior.year,
                    publication_date=date_parts(
                        [prior.year, prior.month, prior.day], "Synthetic demo fixture"
                    ),
                    abstract=f"This synthetic fixture illustrates {theme}. It is not a real publication and provides no evidence about the uploaded manuscript.",
                    url=f"https://example.org/papercheck-demo/{identifier}",
                    source_ids=[identifier],
                    retrievals=[
                        Retrieval(
                            query_id=query.query_id,
                            query=query.text,
                            provider="Demo fixture",
                            retrieved_at=utcnow(),
                        )
                    ],
                )
            )
        return candidates
