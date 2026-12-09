"""Adaptive multi-lane query router (rules first, optional lightweight classifier, safe default)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from anchor.core.config import RouterConfig
from anchor.core.models import Lane

_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|bye|goodbye)[!.,?\s]*$",
    re.I,
)
_META_CAPABILITY_RE = re.compile(
    r"^\s*(?:what\s+can\s+you\s+do|who\s+are\s+you|how\s+do\s+you\s+work|help)\s*\??\s*$",
    re.I,
)
_EXACT_ID_RE = re.compile(
    r"\b(?:ERR[-_]?\d{2,6}|CVE-\d{4}-\d{3,7}|HTTP[-_\s]?[45]\d{2}|[A-Z]{2,8}-\d{2,6}|v\d+\.\d+(?:\.\d+)?|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b"
)
_COMPLEX_MARKERS_RE = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|trade-?offs?|differences?\s+between|explain\s+why|"
    r"step\s+by\s+step|root\s+cause|synthesize|pros\s+and\s+cons|across\s+all|how\s+does.*interact|"
    r"multiple\s+(?:sources|documents|systems|steps)|and\s+also|architecture\s+of)\b",
    re.I,
)
_AGENTIC_MARKERS_RE = re.compile(
    r"\b(?:investigate\s+step\s+by\s+step|across\s+all\s+incidents|synthesize\s+a\s+.*report|"
    r"deep\s+research|multi-?hop\s+investigation|audit\s+every)\b",
    re.I,
)
_SIMPLE_PREFIX_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are|does|do)\b|what\s+[a-z0-9_-]+|which\b|who\s+(?:is|are)\b|when\s+(?:is|was|does)\b|where\s+(?:is|are)\b|how\s+(?:many|much)\b|define|list|show\s+me|get|find)\b",
    re.I,
)

# Lightweight labeled prototypes for rule-ambiguous classifier fallback
_PROTOTYPES: dict[str, list[str]] = {
    "no_retrieval": [
        "hello how are you doing today",
        "thank you very much for your help",
        "what capabilities do you have",
    ],
    "simple": [
        "what is the default timeout value",
        "where is the config file located",
        "what port does the server listen on",
        "who owns the billing service",
    ],
    "complex": [
        "why did latency spike and how do we mitigate and roll back",
        "compare the latency cost and security implications of each option",
        "analyze the architectural differences between storage adapters and caching layers",
    ],
}


def _cosine_bow(a: str, b: str) -> float:
    ta = re.findall(r"[a-z0-9]+", a.lower())
    tb = re.findall(r"[a-z0-9]+", b.lower())
    if not ta or not tb:
        return 0.0
    sa, sb = set(ta), set(tb)
    overlap = len(sa & sb)
    return overlap / math.sqrt(len(sa) * len(sb))


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision with lane, confidence, reason, and expansion hint."""

    lane: Lane
    confidence: float
    reason: str
    exact_identifier: bool = False
    skip_expansion: bool = False


class AdaptiveQueryRouter:
    """Routes queries to the cheapest lane that satisfies quality requirements."""

    def __init__(self, config: RouterConfig | None = None) -> None:
        self.config = config or RouterConfig()

    def _classify_prototype(self, query: str) -> tuple[Lane, float]:
        scores: dict[Lane, float] = {"no_retrieval": 0.0, "simple": 0.0, "complex": 0.0}
        for lane, examples in _PROTOTYPES.items():
            best = max(_cosine_bow(query, ex) for ex in examples)
            scores[lane] = best  # type: ignore[index]
        best_lane: Lane = max(scores, key=lambda k: scores[k])  # type: ignore[arg-type]
        return best_lane, scores[best_lane]

    def route(self, query: str) -> RouteDecision:
        q = query.strip()
        if not q:
            return RouteDecision(lane="no_retrieval", confidence=1.0, reason="empty_query")

        if _GREETING_RE.match(q) or _META_CAPABILITY_RE.match(q):
            return RouteDecision(lane="no_retrieval", confidence=0.99, reason="rule:greeting_or_meta")

        has_exact_id = bool(_EXACT_ID_RE.search(q))
        if self.config.allow_agentic and _AGENTIC_MARKERS_RE.search(q):
            return RouteDecision(
                lane="agentic",
                confidence=0.90,
                reason="rule:agentic_opt_in",
                exact_identifier=has_exact_id,
                skip_expansion=has_exact_id,
            )

        words = q.split()
        multi_question = q.count("?") > 1 or bool(re.search(r"\band\s+(?:how|why|what)\b", q, re.I))
        if _COMPLEX_MARKERS_RE.search(q) or multi_question or len(words) > 22:
            return RouteDecision(
                lane="complex",
                confidence=0.92,
                reason="rule:complex_markers_or_length",
                exact_identifier=has_exact_id,
                skip_expansion=has_exact_id,
            )

        if has_exact_id or (len(words) <= 18 and _SIMPLE_PREFIX_RE.match(q)):
            return RouteDecision(
                lane="simple",
                confidence=0.90,
                reason="rule:exact_id_or_simple_fact",
                exact_identifier=has_exact_id,
                skip_expansion=has_exact_id,
            )

        if self.config.mode == "rules_then_classifier":
            cls_lane, cls_conf = self._classify_prototype(q)
            if cls_conf >= self.config.classifier_confidence_min:
                return RouteDecision(
                    lane=cls_lane,
                    confidence=cls_conf,
                    reason="classifier:prototype_match",
                    exact_identifier=has_exact_id,
                    skip_expansion=has_exact_id,
                )

        # Safe default per §14 risk table: fall back to complex when unsure (or simple for very short lookups)
        if len(words) <= 8 and "?" in q:
            return RouteDecision(
                lane="simple",
                confidence=0.65,
                reason="default:short_question",
                exact_identifier=has_exact_id,
                skip_expansion=has_exact_id,
            )

        return RouteDecision(
            lane="complex",
            confidence=0.55,
            reason="safe_default:uncertain_route",
            exact_identifier=has_exact_id,
            skip_expansion=has_exact_id,
        )
