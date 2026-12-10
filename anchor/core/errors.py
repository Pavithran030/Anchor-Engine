"""Domain exception hierarchy for Anchor."""

from __future__ import annotations


class AnchorError(Exception):
    """Base exception for all Anchor engine errors."""


class ConfigError(AnchorError):
    """Raised when pipeline YAML or runtime configuration is invalid."""


class ValidationError(AnchorError):
    """Raised when input documents, queries, or metadata fail validation."""


class AuthenticationError(AnchorError):
    """Raised when API key, bearer token, or admin key authentication fails."""


class AuthorizationError(AnchorError):
    """Raised when a principal lacks permission for a tenant, collection, or action."""


class CollectionNotFoundError(AnchorError):
    """Raised when a target collection does not exist."""


class GenerationNotFoundError(AnchorError):
    """Raised when a requested index generation does not exist."""


class DocumentConflictError(AnchorError):
    """Raised when a document changes after the caller authorizes a write."""


class IngestionError(AnchorError):
    """Raised when parsing, chunking, or indexing fails critically."""


class SSRFBlockedError(AnchorError):
    """Raised when an outbound connector URL fails SSRF safety checks."""


class ProviderError(AnchorError):
    """Raised when an LLM or embedding provider fails or times out."""

    def __init__(
        self,
        message: str,
        *,
        provider_name: str = "",
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider_name = provider_name
        self.status_code = status_code
        self.retryable = retryable


class BudgetExceededError(AnchorError):
    """Raised when a wall-clock, token, or step budget is exhausted."""
