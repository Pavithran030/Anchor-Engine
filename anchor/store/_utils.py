"""Shared store helpers: deterministic fingerprinting, FTS query sanitization, vector packing."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Iterable

import numpy as np

from anchor.core.models import ACL

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def pack_embedding(vec: list[float] | None) -> bytes | None:
    """Pack a float vector into IEEE-754 float32 bytes (no pickle)."""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def unpack_embedding(blob: bytes | None) -> np.ndarray | None:
    """Unpack IEEE-754 float32 bytes back into a 1D numpy float32 array."""
    if blob is None or len(blob) == 0:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


def cosine_similarity_batch(query_vec: list[float], candidate_vecs: list[np.ndarray]) -> list[float]:
    """Compute normalized cosine similarity between one query and N candidate vectors."""
    if not candidate_vecs:
        return []
    q = np.asarray(query_vec, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return [0.0] * len(candidate_vecs)
    q = q / q_norm

    dim = q.shape[0]
    scores: list[float] = []
    valid_indices: list[int] = []
    valid_rows: list[np.ndarray] = []
    for idx, vec in enumerate(candidate_vecs):
        if vec.shape[0] == dim:
            valid_indices.append(idx)
            valid_rows.append(vec)
        else:
            scores.append(0.0)

    if not valid_rows:
        return [0.0] * len(candidate_vecs)

    mat = np.vstack(valid_rows)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    mat_norm = mat / norms
    dots = mat_norm @ q

    out = [0.0] * len(candidate_vecs)
    for out_idx, sim in zip(valid_indices, dots.tolist(), strict=True):
        out[out_idx] = float(sim)
    return out


def build_fts5_match_query(query: str) -> str:
    """Convert raw user query into a safe SQLite FTS5 MATCH expression."""
    tokens = _FTS_TOKEN_RE.findall(query.lower())
    # Deduplicate preserving order to keep query bounded
    seen: set[str] = set()
    unique: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            unique.append(f'"{tok}"')
        if len(unique) >= 24:
            break
    return " OR ".join(unique)


def compute_collection_fingerprint(items: Iterable[tuple[str, ACL]]) -> str:
    """Compute deterministic per-collection version fingerprint from active chunks and ACLs."""
    hasher = hashlib.sha256()
    sorted_items = sorted(items, key=lambda item: item[0])
    hasher.update(str(len(sorted_items)).encode("utf-8"))
    for chunk_id, acl in sorted_items:
        acl_str = json.dumps(acl.model_dump(), sort_keys=True, separators=(",", ":"))
        hasher.update(chunk_id.encode("utf-8"))
        hasher.update(b":")
        hasher.update(acl_str.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()[:24]


def pack_f32_header(dim: int) -> bytes:
    """Helper for explicit dimension tagging if needed."""
    return struct.pack("<I", dim)
