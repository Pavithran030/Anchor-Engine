"""Authentication, API key resolution, JWT bearer auth, and constant-time admin verification."""

from __future__ import annotations

import hmac
import os
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

from anchor.core.errors import AuthenticationError, ConfigError
from anchor.core.models import Principal

_MIN_JWT_SECRET_BYTES = 32


def verify_admin_key(provided: str | None, expected: str | None) -> bool:
    """Verify an admin key using constant-time comparison."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


class AuthManager:
    """Authenticates API keys, JWT bearer tokens, and admin keys."""

    def __init__(
        self,
        *,
        api_keys_raw: str | None = None,
        jwt_secret: str | None = None,
        admin_key: str | None = None,
        allow_anonymous: bool | None = None,
    ) -> None:
        self._api_keys: list[tuple[str, Principal]] = []
        raw = api_keys_raw if api_keys_raw is not None else os.environ.get("ANCHOR_API_KEYS", "")
        self._load_api_keys(raw)
        self._jwt_secret = (
            jwt_secret if jwt_secret is not None else os.environ.get("ANCHOR_JWT_SECRET", "")
        )
        if self._jwt_secret and len(self._jwt_secret.encode("utf-8")) < _MIN_JWT_SECRET_BYTES:
            raise ConfigError(
                f"ANCHOR_JWT_SECRET must be at least {_MIN_JWT_SECRET_BYTES} bytes for HS256"
            )
        self._admin_key = (
            admin_key if admin_key is not None else os.environ.get("ANCHOR_ADMIN_KEY", "")
        )
        if allow_anonymous is None:
            allow_anonymous = os.environ.get("ANCHOR_ALLOW_ANONYMOUS", "").strip() == "1"
        # Anonymous (header-trusted) access is a local-development convenience only: it is
        # never honoured once any API key or JWT secret is configured.
        self.allow_anonymous = bool(allow_anonymous) and not self.has_configured_keys()

    def _load_api_keys(self, raw: str) -> None:
        for entry in raw.split(";"):
            entry = entry.strip()
            if not entry:
                continue
            parts = entry.split(":")
            if len(parts) < 3:
                continue
            key = parts[0].strip()
            tenant_id = parts[1].strip() or "default"
            user_id = parts[2].strip() or "user"
            roles = [r.strip() for r in parts[3].split(",") if r.strip()] if len(parts) > 3 else []
            self._api_keys.append(
                (
                    key,
                    Principal(
                        tenant_id=tenant_id,
                        user_id=user_id,
                        roles=roles,
                        is_admin="admin" in roles,
                        auth_method="api_key",
                    ),
                )
            )

    def has_configured_keys(self) -> bool:
        """Return True if at least one API key or JWT secret is configured."""
        return bool(self._api_keys or self._jwt_secret)

    def authenticate_api_key(self, api_key: str) -> Principal:
        """Validate an API key using constant-time comparison across all configured entries."""
        matched: Principal | None = None
        provided_bytes = api_key.encode("utf-8")
        for candidate_key, principal in self._api_keys:
            if hmac.compare_digest(provided_bytes, candidate_key.encode("utf-8")):
                matched = principal
        if matched is None:
            raise AuthenticationError("Invalid API key")
        return matched.model_copy(deep=True)

    def issue_jwt(self, principal: Principal, *, expires_in_s: int = 3600) -> str:
        """Issue an HS256 JWT encoding tenant, user, and role claims."""
        if not self._jwt_secret:
            raise AuthenticationError("JWT secret is not configured")
        now = datetime.now(UTC)
        payload: dict[str, Any] = {
            "sub": principal.user_id,
            "tenant_id": principal.tenant_id,
            "roles": list(principal.roles),
            "is_admin": principal.is_admin,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(seconds=expires_in_s)).timestamp()),
        }
        return jwt.encode(payload, self._jwt_secret, algorithm="HS256")

    def authenticate_bearer(self, token: str) -> Principal:
        """Decode and validate an HS256 JWT bearer token."""
        if not self._jwt_secret:
            raise AuthenticationError("Bearer JWT authentication is not configured")
        try:
            claims = jwt.decode(
                token,
                self._jwt_secret,
                algorithms=["HS256"],
                options={"require": ["exp", "sub", "tenant_id", "roles"]},
            )
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Invalid or expired bearer token") from exc

        if not isinstance(claims["tenant_id"], str):
            raise AuthenticationError("Invalid tenant claim")
        tenant_id = claims["tenant_id"].strip()
        subject = claims.get("sub")
        if not isinstance(subject, str):
            raise AuthenticationError("Invalid subject claim")
        user_id = subject.strip()
        if not tenant_id or not user_id or len(tenant_id) > 128 or len(user_id) > 256:
            raise AuthenticationError("Token missing required tenant_id or sub claims")
        roles = claims["roles"]
        if not isinstance(roles, list) or len(roles) > 64 or not all(isinstance(role, str) and 0 < len(role) <= 64 for role in roles):
            raise AuthenticationError("Invalid roles claim")
        if not isinstance(claims.get("is_admin", False), bool):
            raise AuthenticationError("Invalid admin claim")
        is_admin = bool(claims.get("is_admin", False) or ("admin" in roles))
        return Principal(
            tenant_id=tenant_id,
            user_id=user_id,
            roles=roles,
            is_admin=is_admin,
            auth_method="jwt",
        )

    def verify_admin(self, provided_key: str | None) -> bool:
        """Verify admin key using constant-time digest comparison."""
        return verify_admin_key(provided_key, self._admin_key)

    def resolve_request_principal(
        self,
        *,
        api_key: str | None = None,
        authorization: str | None = None,
        tenant_header: str | None = None,
        user_header: str | None = None,
        roles_header: str | None = None,
    ) -> Principal:
        """Resolve caller Principal from headers, enforcing credentials when configured."""
        if api_key:
            return self.authenticate_api_key(api_key)
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
            return self.authenticate_bearer(token)

        if authorization:
            raise AuthenticationError("Unsupported Authorization scheme (expected Bearer)")
        if not self.allow_anonymous:
            raise AuthenticationError("Missing authentication credentials")

        # Local single-node development mode only (no keys configured, explicitly enabled).
        # Identity headers are trusted here, but they can never grant admin privileges.
        roles = [r.strip() for r in (roles_header or "").split(",") if r.strip()]
        return Principal(
            tenant_id=(tenant_header or "default").strip()[:128] or "default",
            user_id=(user_header or "local-user").strip()[:128] or "local-user",
            roles=[r[:64] for r in roles[:32]],
            is_admin=False,
            auth_method="local_dev",
        )
