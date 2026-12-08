"""ACL evaluation and SQL ACL-in-query predicate compilation."""

from __future__ import annotations

import re
from typing import Any

from anchor.core.errors import ValidationError
from anchor.core.models import ACL, Principal

_SAFE_META_KEY = re.compile(r"^[A-Za-z0-9_.-]+$")


def is_principal_authorized(principal: Principal, acl: ACL, *, tenant_id: str | None = None) -> bool:
    """Defense-in-depth authorization check for a principal against a chunk/doc ACL."""
    if tenant_id is not None and principal.tenant_id != tenant_id:
        return False
    if acl.visibility == "public":
        return True
    if acl.owner_id and acl.owner_id == principal.user_id:
        return True
    if principal.user_id in acl.allowed_users:
        return True
    return bool(principal.roles and set(principal.roles) & set(acl.allowed_roles))


def can_manage_document(principal: Principal, acl: ACL, *, tenant_id: str) -> bool:
    """Write authorization: tenant admins, or the document's owner, may modify a document."""
    if principal.tenant_id != tenant_id:
        return False
    if principal.is_admin:
        return True
    return bool(acl.owner_id) and acl.owner_id == principal.user_id


def compile_sqlite_acl_where(
    principal: Principal,
    alias: str = "c",
    *,
    require_acl: bool = True,
) -> tuple[str, list[Any]]:
    """Compile parameterized SQLite ACL predicates pushed into sparse & dense queries."""
    if not require_acl:
        return "1=1", []

    clauses = [
        f"{alias}.visibility = 'public'",
        f"{alias}.owner_id = ?",
        f"EXISTS (SELECT 1 FROM json_each({alias}.allowed_users_json) WHERE value = ?)",
    ]
    params: list[Any] = [principal.user_id, principal.user_id]

    roles = sorted(set(principal.roles))
    if roles:
        placeholders = ",".join("?" for _ in roles)
        clauses.append(
            f"EXISTS (SELECT 1 FROM json_each({alias}.allowed_roles_json) "
            f"WHERE value IN ({placeholders}))"
        )
        params.extend(roles)

    return "(" + " OR ".join(clauses) + ")", params


def compile_sqlite_metadata_where(
    metadata_filter: dict[str, Any] | None,
    alias: str = "c",
) -> tuple[str, list[Any]]:
    """Compile validated, parameterized SQLite metadata equality/membership predicates."""
    if not metadata_filter:
        return "1=1", []

    clauses: list[str] = []
    params: list[Any] = []
    for raw_key, value in sorted(metadata_filter.items()):
        if not _SAFE_META_KEY.match(raw_key):
            raise ValidationError(f"Unsupported metadata filter key: {raw_key!r}")
        json_path = f"$.{raw_key}"
        if isinstance(value, list):
            if not value:
                return "0=1", []
            placeholders = ",".join("?" for _ in value)
            clauses.append(f"json_extract({alias}.metadata_json, ?) IN ({placeholders})")
            params.append(json_path)
            params.extend(value)
        elif value is None:
            clauses.append(f"json_extract({alias}.metadata_json, ?) IS NULL")
            params.append(json_path)
        else:
            clauses.append(f"json_extract({alias}.metadata_json, ?) = ?")
            params.extend([json_path, value])

    return " AND ".join(clauses), params


def matches_metadata_filter(metadata: dict[str, Any], metadata_filter: dict[str, Any] | None) -> bool:
    """Evaluate a metadata filter dictionary in memory (used by InMemoryStore & defense check)."""
    if not metadata_filter:
        return True
    for key, expected in metadata_filter.items():
        actual = metadata.get(key)
        if isinstance(expected, list):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True
