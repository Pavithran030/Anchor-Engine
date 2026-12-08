"""FastAPI dependencies using Annotated style for engine, principal, and admin auth."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from anchor.core.errors import AuthenticationError
from anchor.core.models import Principal
from anchor.sdk.engine import AnchorEngine


def get_engine(request: Request) -> AnchorEngine:
    """Retrieve the active AnchorEngine instance from FastAPI app state."""
    return request.app.state.engine  # type: ignore[no-any-return]


EngineDep = Annotated[AnchorEngine, Depends(get_engine)]


def get_principal(
    engine: EngineDep,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-Id")] = None,
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
    x_roles: Annotated[str | None, Header(alias="X-Roles")] = None,
) -> Principal:
    """Authenticate and resolve the caller's tenant and ACL principal."""
    try:
        return engine.auth.resolve_request_principal(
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
        ) from exc


PrincipalDep = Annotated[Principal, Depends(get_principal)]


def require_admin(
    engine: EngineDep,
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
) -> None:
    """Verify constant-time admin key on privileged operational endpoints."""
    if not engine.auth.verify_admin(x_admin_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing admin key",
        )


AdminDep = Annotated[None, Depends(require_admin)]
