"""Approved-only, effective-date-checked retrieval for finance FAQs (Phase 3)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from knowledge.ingestion import DEFAULT_FINANCE_FAQS_PATH, load_finance_faqs
from knowledge.metadata import KnowledgeItem

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "get",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "so",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "us",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


@dataclass(frozen=True)
class RetrievalMatch:
    """A retrieved knowledge item with relevance score."""

    item: KnowledgeItem
    score: float


class FinanceKnowledgeRetriever:
    """Deterministic local retriever that enforces approval and effective dates.

    Only items where ``approval_status == "approved"`` and the date falls within
    ``[effective_date, expiry_date]`` are ever eligible for customer answers.
    """

    def __init__(
        self,
        items: list[KnowledgeItem] | None = None,
        *,
        data_path: Path = DEFAULT_FINANCE_FAQS_PATH,
    ):
        self._items = items if items is not None else load_finance_faqs(data_path)

    @property
    def all_items(self) -> list[KnowledgeItem]:
        """Return all loaded items (including unapproved/expired for auditing)."""
        return list(self._items)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        min_score: float = 1.5,
        customer_category: str | None = None,
        topic_filter: str | None = None,
        as_of: date | None = None,
    ) -> list[RetrievalMatch]:
        """Return top approved & currently applicable FAQ items for a query."""
        query_lower = query.lower().strip()
        if not query_lower:
            return []

        query_tokens = _tokenize(query_lower)
        if not query_tokens:
            return []

        scored: list[RetrievalMatch] = []
        for item in self._items:
            if not item.is_currently_applicable(as_of=as_of):
                continue
            if topic_filter and item.topic != topic_filter:
                continue
            if (
                customer_category
                and item.customer_category != "all"
                and item.customer_category != customer_category
            ):
                continue

            score = 0.0

            # Exact phrase matches on curated keywords are strongest signal.
            for kw in item.keywords:
                kw_lower = kw.lower()
                if kw_lower in query_lower:
                    score += 3.0 if " " in kw_lower else 2.0

            # Token overlap with question and topic.
            q_tokens = _tokenize(item.question)
            a_tokens = _tokenize(item.answer)
            topic_tokens = _tokenize(item.topic.replace("_", " "))

            score += 1.5 * len(query_tokens & q_tokens)
            score += 1.0 * len(query_tokens & topic_tokens)
            score += 0.4 * len(query_tokens & a_tokens)

            if score >= min_score:
                scored.append(RetrievalMatch(item=item, score=round(score, 3)))

        scored.sort(key=lambda m: m.score, reverse=True)
        return scored[:top_k]
