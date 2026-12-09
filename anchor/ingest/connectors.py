"""Ingestion connectors: local filesystem, git repo, SQL database attach, web crawler, and push API."""

from __future__ import annotations

import asyncio
import importlib.metadata
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from anchor.core.errors import AnchorError, IngestionError, ValidationError
from anchor.core.models import ACL, DocumentInput
from anchor.security.ssrf import fetch_pinned, resolve_pinned_target, validate_outbound_url

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".anchor_data"}
DEFAULT_MAX_FILE_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_FILES = 10_000
_DEFAULT_EXTS = {".md", ".markdown", ".txt", ".pdf", ".html", ".htm", ".py", ".json", ".jsonl", ".csv", ".docx", ".pptx", ".xlsx"}


class LocalFilesystemConnector:
    """Safely walks a local directory and yields DocumentInput objects."""

    @property
    def source_type(self) -> str:
        return "filesystem"

    async def fetch_documents(self, config: dict[str, Any]) -> list[DocumentInput]:
        return await asyncio.to_thread(self._fetch_sync, config)

    def _fetch_sync(self, config: dict[str, Any]) -> list[DocumentInput]:
        root = Path(str(config["root_dir"])).resolve()
        if not root.exists() or not root.is_dir():
            raise IngestionError(f"Directory does not exist: {root}")
        extensions = set(config.get("extensions") or _DEFAULT_EXTS)
        tenant_id = str(config.get("tenant_id", "default"))
        collection_id = str(config.get("collection_id", "default"))
        acl = ACL.model_validate(config.get("acl") or {"visibility": "public"})
        max_file_bytes = int(config.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES))
        max_files = int(config.get("max_files", DEFAULT_MAX_FILES))
        skipped_large = 0

        docs: list[DocumentInput] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(root).parts
            if any(part.startswith(".") or part in _SKIP_DIRS for part in rel_parts):
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                continue
            if extensions and path.suffix.lower() not in extensions:
                continue
            if path.is_symlink():
                continue
            if resolved.stat().st_size > max_file_bytes:
                skipped_large += 1
                continue
            if len(docs) >= max_files:
                raise IngestionError(f"Directory exceeds max_files limit ({max_files})")

            raw = resolved.read_bytes()
            rel_posix = path.relative_to(root).as_posix()
            docs.append(
                DocumentInput(
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    source_uri=f"fs://{rel_posix}",
                    display_name=path.name,
                    content=raw,
                    metadata={"relative_path": rel_posix, "source_type": "filesystem"},
                    acl=acl,
                )
            )
        return docs


class GitRepoConnector:
    """Indexes tracked files in a local Git repository with latest commit metadata."""

    @property
    def source_type(self) -> str:
        return "git"

    async def fetch_documents(self, config: dict[str, Any]) -> list[DocumentInput]:
        return await asyncio.to_thread(self._fetch_sync, config)

    def _fetch_sync(self, config: dict[str, Any]) -> list[DocumentInput]:
        repo_dir = Path(str(config["repo_dir"])).resolve()
        if not (repo_dir / ".git").exists():
            raise IngestionError(f"Not a git repository: {repo_dir}")
        git = shutil.which("git")
        if git is None:
            raise IngestionError("git executable not found on PATH")
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell, validated repo path
            [git, "-C", str(repo_dir), "-c", "core.fsmonitor=false", "ls-files", "-z"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        head_sha = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [git, "-C", str(repo_dir), "-c", "core.fsmonitor=false", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()

        extensions = set(config.get("extensions") or _DEFAULT_EXTS)
        tenant_id = str(config.get("tenant_id", "default"))
        collection_id = str(config.get("collection_id", "default"))
        acl = ACL.model_validate(config.get("acl") or {"visibility": "public"})
        max_file_bytes = int(config.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES))
        max_files = int(config.get("max_files", DEFAULT_MAX_FILES))

        docs: list[DocumentInput] = []
        for rel in sorted(p for p in proc.stdout.split("\0") if p):
            file_path = (repo_dir / rel).resolve()
            if not file_path.is_file() or not file_path.is_relative_to(repo_dir):
                continue
            if extensions and file_path.suffix.lower() not in extensions:
                continue
            if file_path.stat().st_size > max_file_bytes:
                continue
            if len(docs) >= max_files:
                raise IngestionError(f"Repository exceeds max_files limit ({max_files})")
            docs.append(
                DocumentInput(
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    source_uri=f"git://{rel}",
                    display_name=rel,
                    content=file_path.read_bytes(),
                    metadata={"git_commit": head_sha, "source_type": "git"},
                    acl=acl,
                )
            )
        return docs


class SQLTableConnector:
    """Attaches to an existing SQLite or PostgreSQL table and maps rows into ACL-aware documents."""

    @property
    def source_type(self) -> str:
        return "sql_table"

    @staticmethod
    def _validate_ident(name: str) -> str:
        if not _SQL_IDENT_RE.match(name):
            raise ValidationError(f"Unsafe SQL identifier rejected: {name!r}")
        return name

    async def fetch_documents(self, config: dict[str, Any]) -> list[DocumentInput]:
        dsn = str(config["dsn"])
        table = self._validate_ident(str(config["table"]))
        text_cols = [self._validate_ident(str(c)) for c in config["text_cols"]]
        id_col = self._validate_ident(str(config.get("id_col", "id")))
        acl_col = self._validate_ident(str(config["acl_col"])) if config.get("acl_col") else None
        limit = max(1, min(int(config.get("limit", 1000)), 100_000))
        tenant_id = str(config.get("tenant_id", "default"))
        collection_id = str(config.get("collection_id", "default"))

        select_cols = [id_col, *text_cols]
        if acl_col and acl_col not in select_cols:
            select_cols.append(acl_col)
        sql = f"SELECT {', '.join(select_cols)} FROM {table} LIMIT ?"

        if dsn.startswith("sqlite:///"):
            db_file = dsn[len("sqlite:///") :]


            def _read_sqlite() -> list[dict[str, Any]]:
                conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                try:
                    return [dict(r) for r in conn.execute(sql, (limit,)).fetchall()]
                finally:
                    conn.close()

            rows = await asyncio.to_thread(_read_sqlite)
        elif dsn.startswith(("postgres://", "postgresql://")):
            try:
                import psycopg  # type: ignore[import-not-found]
            except ImportError as exc:
                raise IngestionError(
                    "PostgreSQL attach requires optional extra 'anchor-rag[postgres]'."
                ) from exc
            pg_sql = f"SELECT {', '.join(select_cols)} FROM {table} LIMIT %s"
            async with await psycopg.AsyncConnection.connect(dsn) as conn, conn.cursor() as cur:
                await cur.execute(pg_sql, (limit,))
                col_names = [desc[0] for desc in cur.description]
                rows = [dict(zip(col_names, r, strict=True)) for r in await cur.fetchall()]
        else:
            raise ValidationError(f"Unsupported SQL DSN scheme: {urlparse(dsn).scheme!r}")

        docs: list[DocumentInput] = []
        for row in rows:
            row_id = str(row[id_col])
            parts = [f"{col}: {row[col]}" for col in text_cols if row.get(col) is not None]
            if not parts:
                continue
            if acl_col and row.get(acl_col):
                acl_val = str(row[acl_col])
                acl = ACL(visibility="restricted", allowed_roles=[acl_val], allowed_users=[acl_val])
            else:
                acl = ACL(visibility="public")
            docs.append(
                DocumentInput(
                    document_id=f"{table}_{row_id}",
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    source_uri=f"db://{table}/{row_id}",
                    display_name=f"{table} #{row_id}",
                    content="\n".join(parts),
                    mime_type="text/plain",
                    metadata={"table": table, "row_id": row_id, "source_type": "sql_table"},
                    acl=acl,
                )
            )
        return docs


def _package_version() -> str:
    try:
        return importlib.metadata.version("anchor-rag")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


class WebCrawlerConnector:
    """SSRF-safe and robots.txt-respecting web page fetcher."""

    @property
    def source_type(self) -> str:
        return "web"

    async def _load_robots(
        self,
        client: httpx.AsyncClient,
        *,
        origin: str,
        allowed_domains: list[str] | None,
        allow_http: bool,
        resolve_dns: bool,
    ) -> RobotFileParser:
        robots_url = validate_outbound_url(
            f"{origin}/robots.txt",
            allowed_domains=allowed_domains,
            allow_http=allow_http,
            resolve_dns=resolve_dns,
        )
        parser = RobotFileParser()
        try:
            target = resolve_pinned_target(
                robots_url,
                allowed_domains=allowed_domains,
                allow_http=allow_http,
                resolve_dns=resolve_dns,
            )
            resp = await fetch_pinned(client, target, max_bytes=512 * 1024)
            if resp.status_code == 200:
                parser.parse(resp.text.splitlines())
            elif resp.status_code in {401, 403}:
                parser.disallow_all = True  # type: ignore[attr-defined]
            else:
                parser.allow_all = True  # type: ignore[attr-defined]
        except (httpx.HTTPError, AnchorError):
            parser.allow_all = True  # type: ignore[attr-defined]
        return parser

    async def fetch_documents(self, config: dict[str, Any]) -> list[DocumentInput]:
        urls = [str(u) for u in config.get("urls", [])]
        allowed_domains = config.get("allowed_domains")
        allow_http = bool(config.get("allow_http", False))
        resolve_dns = bool(config.get("resolve_dns", True))
        respect_robots = bool(config.get("respect_robots", True))
        on_disallow = str(config.get("on_robots_disallow", "error"))
        user_agent = str(config.get("user_agent") or f"anchor-rag/{_package_version()}")
        max_crawl_delay_s = float(config.get("max_crawl_delay_s", 2.0))
        max_bytes = int(config.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES))
        if len(urls) > 1000:
            raise IngestionError("Web source accepts at most 1000 URLs per sync")
        transport: httpx.AsyncBaseTransport | None = config.get("transport")
        tenant_id = str(config.get("tenant_id", "default"))
        collection_id = str(config.get("collection_id", "default"))
        acl = ACL.model_validate(config.get("acl") or {"visibility": "public"})

        docs: list[DocumentInput] = []
        robots_cache: dict[str, RobotFileParser] = {}
        headers = {"User-Agent": user_agent}
        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=False,
            headers=headers,
            transport=transport,
        ) as client:
            for url in urls:
                safe_url = validate_outbound_url(
                    url,
                    allowed_domains=allowed_domains,
                    allow_http=allow_http,
                    resolve_dns=resolve_dns,
                )
                parsed = urlparse(safe_url)
                if respect_robots:
                    origin = f"{parsed.scheme}://{parsed.netloc}"
                    rp = robots_cache.get(origin)
                    if rp is None:
                        rp = await self._load_robots(
                            client,
                            origin=origin,
                            allowed_domains=allowed_domains,
                            allow_http=allow_http,
                            resolve_dns=resolve_dns,
                        )
                        robots_cache[origin] = rp
                    if not rp.can_fetch(user_agent, safe_url):
                        if on_disallow == "skip":
                            continue
                        raise IngestionError(f"Blocked by robots.txt policy for {safe_url}")
                    delay = rp.crawl_delay(user_agent)
                    if delay is not None and float(delay) > 0:
                        await asyncio.sleep(min(float(delay), max_crawl_delay_s))

                target = resolve_pinned_target(
                    safe_url,
                    allowed_domains=allowed_domains,
                    allow_http=allow_http,
                    resolve_dns=resolve_dns,
                )
                resp = await fetch_pinned(client, target, max_bytes=max_bytes)
                if resp.status_code >= 400:
                    raise IngestionError(f"HTTP {resp.status_code} fetching {safe_url}")
                if 300 <= resp.status_code < 400:
                    raise IngestionError(f"Redirects are not followed ({safe_url})")
                ctype = resp.headers.get("content-type", "text/html").split(";")[0].strip()
                docs.append(
                    DocumentInput(
                        tenant_id=tenant_id,
                        collection_id=collection_id,
                        source_uri=safe_url,
                        display_name=parsed.path.strip("/") or parsed.netloc,
                        public_url=safe_url,
                        content=(
                            resp.text
                            if ctype.startswith("text/") or ctype.endswith(("json", "xml"))
                            else resp.content
                        ),
                        mime_type=ctype,
                        metadata={
                            "source_type": "web",
                            "status_code": resp.status_code,
                            "robots_checked": respect_robots,
                        },
                        acl=acl,
                    )
                )
        return docs


class PushApiConnector:
    """Normalizes direct push payloads into DocumentInput objects."""

    @property
    def source_type(self) -> str:
        return "push"

    async def fetch_documents(self, config: dict[str, Any]) -> list[DocumentInput]:
        raw_docs = config.get("documents", [])
        if not isinstance(raw_docs, list):
            raise ValidationError("push source 'documents' must be a list")
        tenant_id = str(config.get("tenant_id", "default"))
        collection_id = str(config.get("collection_id", "default"))
        docs: list[DocumentInput] = []
        for raw in raw_docs:
            doc = DocumentInput.model_validate(raw)
            # Tenant/collection always come from the (authenticated) sync context, never payload.
            doc.tenant_id = tenant_id
            doc.collection_id = collection_id
            docs.append(doc)
        return docs


def get_connector(source_type: str) -> LocalFilesystemConnector | GitRepoConnector | SQLTableConnector | WebCrawlerConnector | PushApiConnector:
    """Instantiate connector by source type name."""
    mapping = {
        "filesystem": LocalFilesystemConnector,
        "git": GitRepoConnector,
        "sql_table": SQLTableConnector,
        "web": WebCrawlerConnector,
        "push": PushApiConnector,
    }
    cls = mapping.get(source_type)
    if cls is None:
        raise ValidationError(f"Unknown connector source_type: {source_type!r}")
    return cls()  # type: ignore[return-value]
