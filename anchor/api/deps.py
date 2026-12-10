"""FastAPI dependencies using Annotated style for engine, principal, and admin auth."""

from __future__ import annotations

import json
import math
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from anchor.core.errors import AuthenticationError
from anchor.core.models import Principal
from anchor.sdk.engine import AnchorEngine
from anchor.security.ratelimit import TokenBucketLimiter


def get_engine(request: Request) -> AnchorEngine:
    """Retrieve the active AnchorEngine instance from FastAPI app state."""
    return request.app.state.engine  # type: ignore[no-any-return]


EngineDep = Annotated[AnchorEngine, Depends(get_engine)]


def _charge_identity(request: Request, *, operator: bool, principal: Principal | None = None) -> None:
    limiter: TokenBucketLimiter | None = getattr(request.app.state, "identity_limiter", None)
    if limiter is None:
        return
    if operator:
        key = "operator"
    elif principal is not None and principal.auth_method != "local_dev":
        key = json.dumps([principal.tenant_id, principal.user_id])
    else:
        key = "ip:" + (request.client.host if request.client else "unknown")
    allowed, retry_after = limiter.allow(key)
    if not allowed:
        raise HTTPException(
            status_code=429, detail="Rate limit exceeded",
            headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
        )


async def get_principal(
    request: Request,
    engine: EngineDep,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-Id")] = None,
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
    x_roles: Annotated[str | None, Header(alias="X-Roles")] = None,
) -> Principal:
    """Authenticate and resolve the caller's tenant and ACL principal.

    A valid ``X-Admin-Key`` elevates the caller to tenant admin. Without other credentials the
    admin acts in the tenant named by ``X-Tenant-Id`` (operator tooling such as the console).
    """
    is_operator = engine.auth.verify_admin(x_admin_key)
    try:
        if is_operator and not x_api_key and not authorization:
            principal = Principal(
                tenant_id=(x_tenant_id or "default").strip()[:128] or "default",
                user_id=(x_user_id or "admin").strip()[:128] or "admin",
                roles=["admin"],
                is_admin=True,
                auth_method="admin_key",
            )
        else:
            principal = engine.auth.resolve_request_principal(
                api_key=x_api_key,
                authorization=authorization,
                tenant_header=x_tenant_id,
                user_header=x_user_id,
                roles_header=x_roles,
            )
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    if is_operator and not principal.is_admin:
        principal = principal.model_copy(update={"is_admin": True})
    _charge_identity(request, operator=is_operator, principal=principal)
    return principal


PrincipalDep = Annotated[Principal, Depends(get_principal)]


def require_admin_principal(principal: PrincipalDep) -> Principal:
    """Require a tenant-admin principal (admin role credential or a valid admin key)."""
    if not principal.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This operation requires tenant admin privileges",
        )
    return principal


AdminPrincipalDep = Annotated[Principal, Depends(require_admin_principal)]


async def require_admin(
    request: Request,
    engine: EngineDep,
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
) -> None:
    """Verify constant-time admin key on privileged cross-tenant operational endpoints."""
    if not engine.auth.verify_admin(x_admin_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing admin key",
        )
    _charge_identity(request, operator=True)


AdminDep = Annotated[None, Depends(require_admin)]
