"""Ingestion connectors: local filesystem, git repo, SQL database attach, web crawler, and push API."""

from __future__ import annotations

import asyncio
import importlib.metadata
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from collections.abc import AsyncIterator, Generator, Iterator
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


class _Connector:
    def __init__(self) -> None:
        self.reconciliation_complete = True

    async def iter_documents(self, config: dict[str, Any]) -> AsyncIterator[DocumentInput]:
        raise NotImplementedError
        yield  # pragma: no cover

    async def fetch_documents(self, config: dict[str, Any]) -> list[DocumentInput]:
        return [doc async for doc in self.iter_documents(config)]


def _walk_files(root: Path) -> Iterator[Path]:
    def on_error(error: OSError) -> None:
        raise IngestionError("Could not completely enumerate the source directory") from error

    for directory, dirs, names in os.walk(root, onerror=on_error):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in _SKIP_DIRS)
        for name in sorted(names):
            yield Path(directory) / name


def _git_paths(git: str, repo: Path) -> Iterator[str]:
    with tempfile.TemporaryFile() as paths:
        subprocess.run([git, "-C", str(repo), "-c", "core.fsmonitor=false", "ls-files", "-z"],  # noqa: S603 - fixed argv
                       stdout=paths, check=True, timeout=30)
        paths.seek(0)
        rest = b""
        while block := paths.read(65536):
            *names, rest = (rest + block).split(b"\0")
            for name in names:
                yield os.fsdecode(name)


class LocalFilesystemConnector(_Connector):
    """Safely walks a local directory and yields DocumentInput objects."""

    @property
    def source_type(self) -> str:
        return "filesystem"

    async def iter_documents(self, config: dict[str, Any]) -> AsyncIterator[DocumentInput]:
        items = self._fetch_sync(config)
        try:
            while (doc := await asyncio.to_thread(next, items, None)) is not None:
                yield doc
        finally:
            items.close()

    def _fetch_sync(self, config: dict[str, Any]) -> Generator[DocumentInput, None, None]:
        root = Path(str(config["root_dir"])).resolve()
        if not root.exists() or not root.is_dir():
            raise IngestionError(f"Directory does not exist: {root}")
        extensions = set(config.get("extensions") or _DEFAULT_EXTS)
        tenant_id = str(config.get("tenant_id", "default"))
        collection_id = str(config.get("collection_id", "default"))
        acl = ACL.model_validate(config.get("acl") or {"visibility": "public"})
        max_file_bytes = int(config.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES))
        max_files = int(config.get("max_files", DEFAULT_MAX_FILES))

        count = 0
        for path in _walk_files(root):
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
                self.reconciliation_complete = False
                continue
            if count >= max_files:
                raise IngestionError(f"Directory exceeds max_files limit ({max_files})")

            raw = resolved.read_bytes()
            rel_posix = path.relative_to(root).as_posix()
            count += 1
            yield DocumentInput(
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    source_uri=f"fs://{rel_posix}",
                    display_name=path.name,
                    content=raw,
                    metadata={"relative_path": rel_posix, "source_type": "filesystem"},
                    acl=acl,
            )


class GitRepoConnector(_Connector):
    """Indexes tracked files in a local Git repository with latest commit metadata."""

    @property
    def source_type(self) -> str:
        return "git"

    async def iter_documents(self, config: dict[str, Any]) -> AsyncIterator[DocumentInput]:
        items = self._fetch_sync(config)
        try:
            while (doc := await asyncio.to_thread(next, items, None)) is not None:
                yield doc
        finally:
            items.close()

    def _fetch_sync(self, config: dict[str, Any]) -> Generator[DocumentInput, None, None]:
        repo_dir = Path(str(config["repo_dir"])).resolve()
        if not (repo_dir / ".git").exists():
            raise IngestionError(f"Not a git repository: {repo_dir}")
        git = shutil.which("git")
        if git is None:
            raise IngestionError("git executable not found on PATH")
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

        count = 0
        for rel in _git_paths(git, repo_dir):
            file_path = (repo_dir / rel).resolve()
            if not file_path.is_file() or not file_path.is_relative_to(repo_dir):
                continue
            if extensions and file_path.suffix.lower() not in extensions:
                continue
            if file_path.stat().st_size > max_file_bytes:
                self.reconciliation_complete = False
                continue
            if count >= max_files:
                raise IngestionError(f"Repository exceeds max_files limit ({max_files})")
            count += 1
            yield DocumentInput(
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    source_uri=f"git://{rel}",
                    display_name=rel,
                    content=file_path.read_bytes(),
                    metadata={"git_commit": head_sha, "source_type": "git"},
                    acl=acl,
            )


class SQLTableConnector(_Connector):
    """Attaches to an existing SQLite or PostgreSQL table and maps rows into ACL-aware documents."""

    @property
    def source_type(self) -> str:
        return "sql_table"

    @staticmethod
    def _validate_ident(name: str) -> str:
        if not _SQL_IDENT_RE.match(name):
            raise ValidationError(f"Unsafe SQL identifier rejected: {name!r}")
        return name

    async def iter_documents(self, config: dict[str, Any]) -> AsyncIterator[DocumentInput]:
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

        async def iter_rows() -> AsyncIterator[dict[str, Any]]:
            if dsn.startswith("sqlite:///"):
                db_file = await asyncio.to_thread(Path(dsn[len("sqlite:///"):]).resolve)
                conn = sqlite3.connect(db_file.as_uri() + "?mode=ro", uri=True, check_same_thread=False)
                conn.row_factory = sqlite3.Row
                try:
                    cur = await asyncio.to_thread(conn.execute, sql, (limit,))
                    while row := await asyncio.to_thread(cur.fetchone):
                        yield dict(row)
                finally:
                    conn.close()
            elif dsn.startswith(("postgres://", "postgresql://")):
                try:
                    import psycopg
                    from psycopg.rows import dict_row
                except ImportError as exc:
                    raise IngestionError("PostgreSQL attach requires anchor-rag[postgres].") from exc
                pg_sql = f"SELECT {', '.join(select_cols)} FROM {table} LIMIT %s"
                async with await psycopg.AsyncConnection.connect(dsn, row_factory=dict_row) as pg, pg.cursor(name="anchor_source_rows") as cursor:
                        cursor.itersize = 32
                        await cursor.execute(pg_sql, (limit,))
                        async for record in cursor:
                            yield dict(record)
            else:
                raise ValidationError(f"Unsupported SQL DSN scheme: {urlparse(dsn).scheme!r}")

        async for row in iter_rows():
            row_id = str(row[id_col])
            parts = [f"{col}: {row[col]}" for col in text_cols if row.get(col) is not None]
            if not parts:
                continue
            if acl_col:
                value = row.get(acl_col)
                acl_val = str(value).strip() if value is not None else ""
                kind = config.get("acl_kind", "role")
                if kind not in {"role", "user"}:
                    raise ValidationError("acl_kind must be role or user")
                acl = ACL(visibility="restricted",
                          allowed_roles=[acl_val] if acl_val and kind == "role" else [],
                          allowed_users=[acl_val] if acl_val and kind == "user" else [])
            else:
                acl = ACL(visibility="public")
            yield DocumentInput(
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


def _package_version() -> str:
    try:
        return importlib.metadata.version("anchor-rag")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


class WebCrawlerConnector(_Connector):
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
            elif resp.status_code in {404, 410}:
                parser.allow_all = True  # type: ignore[attr-defined]
            else:
                parser.disallow_all = True  # type: ignore[attr-defined]
        except (httpx.HTTPError, AnchorError):
            parser.disallow_all = True  # type: ignore[attr-defined]
        return parser

    async def iter_documents(self, config: dict[str, Any]) -> AsyncIterator[DocumentInput]:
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
                            self.reconciliation_complete = False
                            continue
                        raise IngestionError(f"Blocked by robots.txt policy for {safe_url}")
                    delay = rp.crawl_delay(user_agent)
                    if delay is not None and float(delay) > 0:
                        if float(delay) > max_crawl_delay_s:
                            if on_disallow == "skip":
                                self.reconciliation_complete = False
                                continue
                            raise IngestionError("Required robots.txt delay exceeds crawl budget")
                        await asyncio.sleep(float(delay))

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
                yield DocumentInput(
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


class PushApiConnector(_Connector):
    """Normalizes direct push payloads into DocumentInput objects."""

    @property
    def source_type(self) -> str:
        return "push"

    async def iter_documents(self, config: dict[str, Any]) -> AsyncIterator[DocumentInput]:
        raw_docs = config.get("documents", [])
        if not isinstance(raw_docs, list):
            raise ValidationError("push source 'documents' must be a list")
        tenant_id = str(config.get("tenant_id", "default"))
        collection_id = str(config.get("collection_id", "default"))
        for raw in raw_docs:
            doc = DocumentInput.model_validate(raw)
            # Tenant/collection always come from the (authenticated) sync context, never payload.
            doc.tenant_id = tenant_id
            doc.collection_id = collection_id
            yield doc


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
