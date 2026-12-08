# ADR-002: Storage Architecture, Persistent Sparse Index, and Index Generations

- **Status:** Accepted
- **Date:** 2026-12-08
- **Context:** The reference Lexicon AI architecture stored BM25 in memory as a serialized pickle and relied on embedded ChromaDB with global corpus invalidation. That creates security risks (unsafe deserialization), process-local coupling, O(N) rebuilds, and cross-tenant cache wipes.
- **Decision:**
  - Define a clean `Store` port (`anchor/core/interfaces.py`) that isolates chunk/metadata persistence, sparse search, dense search, generation management, and ACL filtering.
  - Implement **EmbeddedStore** (`anchor/store/embedded.py`) on **SQLite (WAL mode)** + **SQLite FTS5** (persistent, incrementally updated BM25 sparse index) + **packed IEEE-754 float32 binary BLOBs** searched via NumPy BLAS matrix operations — **zero pickle usage anywhere**.
  - Model immutable **index generations** (`index_generations` table) with an atomic `active_generation_id` pointer per collection (`collections` table). Reindexing populates a new generation and swaps the pointer in a single SQLite transaction; rollback flips the pointer back.
  - Compute per-collection **version fingerprints** (`chunk_count + sha256(sorted chunk_ids + acl_hashes)`) so cache invalidation is scoped strictly to the modified collection.
  - Enforce **ACL-in-query** (`tenant_id`, `collection_id`, `generation_id`, and principal ACL predicates) inside both SQLite FTS5 SQL `WHERE` clauses and dense candidate SQL pre-filtering, backed by a defense-in-depth post-check.
  - Provide `PostgresPgvectorStore` (`anchor/store/postgres.py`) and `QdrantStore` (`anchor/store/qdrant.py`) adapters conforming to the same `Store` interface (tested via contract/SQL-generation suites locally without Docker).
- **Consequences:**
  - Zero external databases needed for local development and testing.
  - No unsafe `pickle.loads` attack surface.
  - Complete tenant isolation and atomic generation rollback by construction.
