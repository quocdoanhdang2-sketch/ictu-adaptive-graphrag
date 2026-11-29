"""Neo4j 5.x unified database client with strict read-only Cypher guard (Phase 2).

Implements ``neo4j-cypher-auditor`` rules:
- Manages Neo4j Bolt driver lifecycle using ``.env`` settings.
- Initializes UNIQUE constraints, ``khoan_vector_index``, and ``khoan_fulltext_index``
  from ``src/graph/init_indexes.cypher``.
- Provides ``execute_read_only(cypher, params)`` which rejects any write/DDL/admin
  Cypher keywords (DELETE, DETACH, DROP, REMOVE, SET, CREATE, MERGE, LOAD CSV, etc.)
  and executes inside a Neo4j read transaction.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Self

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase

logger = logging.getLogger("neo4j_client")

# Strip single-line comments, block comments, and string literals before auditing
_COMMENT_LINE_RE = re.compile(r"//[^\n]*")
_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_STRING_SINGLE_RE = re.compile(r"'(?:\\.|[^'\\])*'")
_STRING_DOUBLE_RE = re.compile(r'"(?:\\.|[^"\\])*"')

# Forbidden write / schema / dangerous procedure keywords in read-only retrieval
FORBIDDEN_CYPHER_RE = re.compile(
    r"\b("
    r"DELETE|DETACH|DROP|REMOVE|SET|CREATE|MERGE|FOREACH"
    r"|LOAD\s+CSV"
    r"|CALL\s+dbms\."
    r"|CALL\s+apoc\.cypher\.doIt"
    r"|CALL\s+apoc\.periodic\.iterate"
    r")\b",
    re.IGNORECASE,
)


class ReadOnlyCypherViolationError(ValueError):
    """Raised when a query passed to execute_read_only contains write/DDL operations."""


def audit_read_only_cypher(cypher: str) -> None:
    """Validate that a Cypher query is strictly read-only. Raises on violation."""
    sanitized = _COMMENT_BLOCK_RE.sub(" ", cypher)
    sanitized = _COMMENT_LINE_RE.sub(" ", sanitized)
    sanitized = _STRING_SINGLE_RE.sub("''", sanitized)
    sanitized = _STRING_DOUBLE_RE.sub('""', sanitized)

    match = FORBIDDEN_CYPHER_RE.search(sanitized)
    if match:
        raise ReadOnlyCypherViolationError(
            f"Blocked non-read-only Cypher keyword '{match.group(0)}' in execute_read_only()."
        )


class Neo4jClient:
    """Unified Neo4j 5.x client for Structural Graph + Vector + BM25."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        load_dotenv()
        self.uri: str = uri or os.getenv("NEO4J_URI") or "bolt://localhost:7687"
        self.user: str = user or os.getenv("NEO4J_USER") or "neo4j"
        self.password: str = password or os.getenv("NEO4J_PASSWORD") or "StrongPassword123!"
        dim_raw = embedding_dim if embedding_dim is not None else (os.getenv("EMBEDDING_DIM") or "768")
        self.embedding_dim = int(dim_raw)
        self._driver: Driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def verify_connectivity(self) -> None:
        self._driver.verify_connectivity()

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> Self:
        self.verify_connectivity()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def init_indexes(self, cypher_file: Path = Path("src/graph/init_indexes.cypher")) -> list[str]:
        """Execute all constraints and index DDL statements in ``init_indexes.cypher``."""
        raw_sql = cypher_file.read_text(encoding="utf-8")
        # Remove single-line // comments and inject EMBEDDING_DIM
        lines = [line for line in raw_sql.splitlines() if not line.strip().startswith("//")]
        cleaned = "\n".join(lines).replace("__EMBEDDING_DIM__", str(self.embedding_dim))
        statements = [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]

        executed: list[str] = []
        with self._driver.session() as session:
            for stmt in statements:
                session.run(stmt).consume()
                first_line = stmt.splitlines()[0]
                logger.info("Initialized DDL: %s", first_line)
                executed.append(first_line)
        return executed

    def execute_read_only(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Audit and execute a strictly read-only parameterized Cypher query."""
        audit_read_only_cypher(cypher)
        query_params = params or {}

        def _tx_read(tx: Any) -> list[dict[str, Any]]:
            result = tx.run(cypher, **query_params)
            return [record.data() for record in result]

        with self._driver.session() as session:
            return session.execute_read(_tx_read)

    def execute_write(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a parameterized write Cypher query (for ingestion pipelines only)."""
        query_params = params or {}

        def _tx_write(tx: Any) -> list[dict[str, Any]]:
            result = tx.run(cypher, **query_params)
            return [record.data() for record in result]

        with self._driver.session() as session:
            return session.execute_write(_tx_write)

    def get_graph_stats(self) -> dict[str, Any]:
        """Return counts of all nodes by label and relationships by type."""
        node_rows = self.execute_read_only(
            """
            MATCH (n)
            UNWIND labels(n) AS label
            RETURN label, count(*) AS count
            ORDER BY count DESC, label ASC
            """
        )
        edge_rows = self.execute_read_only(
            """
            MATCH ()-[r]->()
            RETURN type(r) AS type, count(*) AS count
            ORDER BY count DESC, type ASC
            """
        )
        total_nodes = self.execute_read_only("MATCH (n) RETURN count(n) AS total")[0]["total"]
        total_edges = self.execute_read_only("MATCH ()-[r]->() RETURN count(r) AS total")[0]["total"]
        return {
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "nodes_by_label": {r["label"]: r["count"] for r in node_rows},
            "edges_by_type": {r["type"]: r["count"] for r in edge_rows},
        }
