"""Anchor retrieval plane: adaptive routing, embedders, hybrid fusion, reranking, context building."""

from anchor.retrieve.context import BuiltContext, ContextBuilder
from anchor.retrieve.embedders import (
    GeminiEmbedder,
    HashDenseEmbedder,
    OllamaEmbedder,
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
    build_embedder,
)
from anchor.retrieve.hybrid import HybridRetriever, reciprocal_rank_fusion
from anchor.retrieve.rerankers import (
    HostedReranker,
    LexicalCrossEncoderReranker,
    SentenceTransformerCrossEncoderReranker,
    build_reranker,
    calibrate_logit_score,
)
from anchor.retrieve.router import AdaptiveQueryRouter, RouteDecision

__all__ = [
    "AdaptiveQueryRouter",
    "BuiltContext",
    "ContextBuilder",
    "GeminiEmbedder",
    "HashDenseEmbedder",
    "HostedReranker",
    "HybridRetriever",
    "LexicalCrossEncoderReranker",
    "OllamaEmbedder",
    "OpenAICompatibleEmbedder",
    "RouteDecision",
    "SentenceTransformerCrossEncoderReranker",
    "SentenceTransformerEmbedder",
    "build_embedder",
    "build_reranker",
    "calibrate_logit_score",
    "reciprocal_rank_fusion",
]
