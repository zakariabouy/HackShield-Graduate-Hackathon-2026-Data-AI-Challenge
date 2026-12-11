"""Contract retrieval (RAG) over the policy wording, with section-aware chunking.

The contract is split on its ``## Clause C-xx`` headings (one chunk per clause, never across
clauses, so negations and exclusions stay attached to their scope). Retrieval is BM25 with a
FR/EN synonym expansion; an optional dense re-scoring with sentence-transformers is used when
``VERICLAIM_DENSE_MODEL`` is set. Every hit keeps its clause id so citations can be validated.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .schemas import ClauseHit
from .zones import strip_accents

_CLAUSE_RE = re.compile(r"^##\s+Clause\s+(?P<id>[A-Z]-\d+)\s*[-:]\s*(?P<title>.+)$", re.MULTILINE)
_STOP = set("a an the is are be of to and or in on for when by with without its it this that de la le les du des et ou en un une est".split())
_SYNONYM_GROUPS = [
    ["collision", "accident", "impact", "crash", "choc"], ["mechanical", "engine", "breakdown", "moteur", "panne"],
    ["fraud", "suspicious", "fraude"], ["contradiction", "inconsistency", "mismatch", "match", "incoherence"],
    ["deductible", "franchise"], ["missing", "absent", "lack", "manquant"],
    ["evidence", "proof", "document", "photo", "quote", "piece"], ["estimate", "devis", "quote"],
    ["excluded", "exclusion", "exclu"], ["covered", "coverage", "garantie"],
]
_SYNONYMS = {w: [x for x in g if x != w] for g in _SYNONYM_GROUPS for w in g}


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9_]+", strip_accents(text).replace("_", " "))
    return [t[:-1] if len(t) > 4 and t.endswith("s") else t for t in toks if t not in _STOP]


@dataclass(frozen=True)
class Clause:
    clause_id: str
    title: str
    text: str


def parse_contract(path: Path) -> list[Clause]:
    md = Path(path).read_text(encoding="utf-8")
    matches = list(_CLAUSE_RE.finditer(md))
    clauses = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        body = md[m.end():end].strip()
        clauses.append(Clause(m.group("id"), m.group("title").strip(), body))
    return clauses


class ContractIndex:
    def __init__(self, clauses: list[Clause], k1: float = 1.5, b: float = 0.75):
        self.clauses = clauses
        self.by_id = {c.clause_id: c for c in clauses}
        self.docs = [tokenize(f"{c.title} {c.title} {c.text}") for c in clauses]
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        self.df = Counter(t for d in self.docs for t in set(d))
        self.k1, self.b = k1, b
        self._dense = None
        model_name = os.environ.get("VERICLAIM_DENSE_MODEL")
        if model_name:
            try:
                from sentence_transformers import SentenceTransformer

                self._dense = SentenceTransformer(model_name)
                self._dense_emb = self._dense.encode([f"{c.title}. {c.text}" for c in clauses], normalize_embeddings=True)
            except Exception:
                self._dense = None

    @classmethod
    @lru_cache(maxsize=8)
    def from_file(cls, path: str) -> "ContractIndex":
        return cls(parse_contract(Path(path)))

    def _bm25(self, q: list[str], i: int) -> float:
        doc, n = self.docs[i], len(self.docs)
        tf = Counter(doc)
        score = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
            score += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl))
        return score

    def search(self, query: str, k: int = 3) -> list[ClauseHit]:
        q = tokenize(query)
        q += [s for t in q for s in _SYNONYMS.get(t, [])]
        scores = [self._bm25(q, i) for i in range(len(self.clauses))]
        # squash raw BM25 into [0, 1) so a threshold means the same thing for every query
        scores = [1 - math.exp(-s / 4) for s in scores]
        if self._dense is not None:
            qe = self._dense.encode([query], normalize_embeddings=True)[0]
            dense = [float(qe @ e) for e in self._dense_emb]
            scores = [0.5 * s + 0.5 * d for s, d in zip(scores, dense)]
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [ClauseHit(clause_id=self.clauses[i].clause_id, title=self.clauses[i].title,
                          text=self.clauses[i].text, score=round(scores[i], 4), query=query) for i in order]


MIN_SCORE = 0.35

# Retrieval needs expressed as natural-language queries; the arbiter only cites what comes back.
TOPIC_QUERIES = {
    "coverage": "{incident} damage covered when the incident occurs between the policy effective dates",
    "exclusion": "{incident} without an insured collision is excluded from coverage",
    "evidence": "missing evidence of the damage, description of the incident, requires human review",
    "fraud": "material contradictions between declared date, damage description and repair estimate require fraud review",
    "deductible": "covered claim accepted, deductible subtracted from the eligible repair amount",
}


def retrieve_for_topics(index: ContractIndex, incident_type: str | None, topics: list[str]) -> dict[str, ClauseHit]:
    incident = (incident_type or "incident").replace("_", " ")
    out = {}
    for t in topics:
        hits = index.search(TOPIC_QUERIES[t].format(incident=incident), k=1)
        if hits and hits[0].score >= MIN_SCORE:
            out[t] = hits[0]
    return out
