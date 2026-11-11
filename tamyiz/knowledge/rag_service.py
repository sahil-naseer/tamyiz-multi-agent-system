"""Tenant-isolated document ingestion (PDF, DOCX, TXT, CSV), chunking, and vector RAG."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import uuid
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import PROJECT_ROOT
from tamyiz.auth.security import wrap_untrusted_content
from tamyiz.db.database import PlatformDatabase, TenantAccessDeniedError, utc_now_iso
from tamyiz.tools_registry import _extract_pdf_text_stdlib, scrub_secrets

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf", ".docx"}
EMBEDDING_DIM = 128


@dataclass(frozen=True)
class RetrievedChunk:
    """A tenant-scoped document chunk retrieved via cosine similarity."""

    chunk_id: str
    doc_id: str
    kb_id: str
    filename: str
    chunk_index: int
    content: str
    similarity_score: float


def compute_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Computes a normalized L2 vector embedding from token and character n-grams."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_]{2,}", (text or "").lower())
    if not tokens:
        return vec

    features: list[str] = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [round(v / norm, 6) for v in vec]
    return vec


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Computes cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _extract_docx_text(raw_bytes: bytes) -> str:
    """Extracts plain text from a .docx archive safely using stdlib zipfile + XML."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid DOCX file: missing word/document.xml")
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}t") and elem.text:
            paragraphs.append(elem.text)
        elif elem.tag.endswith("}p"):
            paragraphs.append("\n")
    return re.sub(r"\n{3,}", "\n\n", "".join(paragraphs)).strip()


def _extract_csv_text(raw_bytes: bytes) -> str:
    """Converts CSV rows into structured readable text for chunking and analysis."""
    text = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return ""
    header = rows[0]
    lines = [f"Columns: {', '.join(header)}"]
    for idx, row in enumerate(rows[1:501], 1):
        pairs = [f"{header[i] if i < len(header) else f'col_{i}'}: {val}" for i, val in enumerate(row)]
        lines.append(f"Row {idx}: " + " | ".join(pairs))
    return "\n".join(lines)


def split_into_chunks(text: str, *, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """Splits extracted document text into overlapping chunks."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


class KnowledgeBaseService:
    """Manages tenant-scoped knowledge bases, document ingestion, and RAG retrieval."""

    def __init__(
        self,
        db: PlatformDatabase,
        *,
        storage_root: Path | None = None,
        max_file_bytes: int = 1_048_576,
    ) -> None:
        self.db = db
        self.storage_root = (storage_root or (PROJECT_ROOT / "storage" / "tenants")).resolve()
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self.max_file_bytes = max_file_bytes

    def create_knowledge_base(
        self,
        *,
        tenant_id: str,
        name: str,
        description: str = "",
        created_by: str,
        kb_id: str | None = None,
    ) -> dict[str, Any]:
        kid = kb_id or f"kb_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO knowledge_bases (kb_id, tenant_id, name, description, created_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (kid, tenant_id, name.strip(), description.strip(), created_by, now),
            )
            row = conn.execute(
                "SELECT * FROM knowledge_bases WHERE kb_id = ? AND tenant_id = ?",
                (kid, tenant_id),
            ).fetchone()
            return dict(row)

    def list_knowledge_bases(self, *, tenant_id: str) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_bases WHERE tenant_id = ? ORDER BY created_at DESC",
                (tenant_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def ingest_document(
        self,
        *,
        tenant_id: str,
        kb_id: str,
        filename: str,
        raw_bytes: bytes,
        uploaded_by: str,
    ) -> dict[str, Any]:
        """Validates, stores, extracts, chunks, and indexes a tenant document."""
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension '{suffix}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        if not raw_bytes:
            raise ValueError("Uploaded document is empty.")
        if len(raw_bytes) > self.max_file_bytes:
            raise ValueError(
                f"Document size ({len(raw_bytes)} bytes) exceeds max allowed ({self.max_file_bytes} bytes)."
            )

        with self.db.connect() as conn:
            kb_row = conn.execute(
                "SELECT tenant_id FROM knowledge_bases WHERE kb_id = ?", (kb_id,)
            ).fetchone()
            if kb_row is None:
                raise KeyError(f"Knowledge base '{kb_id}' not found.")
            if kb_row["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError(
                    "Cross-tenant document ingestion into foreign knowledge base denied."
                )

        # Extract text by format
        if suffix == ".pdf":
            extracted_text = _extract_pdf_text_stdlib(raw_bytes)
        elif suffix == ".docx":
            extracted_text = _extract_docx_text(raw_bytes)
        elif suffix == ".csv":
            extracted_text = _extract_csv_text(raw_bytes)
        else:
            extracted_text = raw_bytes.decode("utf-8", errors="replace")

        chunks = split_into_chunks(scrub_secrets(extracted_text))
        if not chunks:
            raise ValueError(f"No readable text could be extracted from '{safe_name}'.")

        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        tenant_dir = self.storage_root / tenant_id / kb_id
        tenant_dir.mkdir(parents=True, exist_ok=True)
        stored_path = tenant_dir / f"{doc_id}_{safe_name}"
        stored_path.write_bytes(raw_bytes)

        now = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, kb_id, tenant_id, filename, file_type,
                    size_bytes, storage_path, chunk_count, uploaded_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    kb_id,
                    tenant_id,
                    safe_name,
                    suffix.lstrip("."),
                    len(raw_bytes),
                    str(stored_path),
                    len(chunks),
                    uploaded_by,
                    now,
                ),
            )
            for idx, chunk_text in enumerate(chunks):
                cid = f"chk_{uuid.uuid4().hex[:12]}"
                emb = compute_embedding(chunk_text)
                conn.execute(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, doc_id, kb_id, tenant_id, chunk_index,
                        content, embedding_json, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        doc_id,
                        kb_id,
                        tenant_id,
                        idx,
                        chunk_text,
                        json.dumps(emb),
                        json.dumps({"filename": safe_name, "chunk_index": idx}),
                        now,
                    ),
                )
            doc_row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ? AND tenant_id = ?",
                (doc_id, tenant_id),
            ).fetchone()
            return dict(doc_row)

    def list_documents(
        self,
        *,
        tenant_id: str,
        kb_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            if kb_id:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE tenant_id = ? AND kb_id = ? ORDER BY created_at DESC",
                    (tenant_id, kb_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE tenant_id = ? ORDER BY created_at DESC",
                    (tenant_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, *, tenant_id: str, doc_id: str) -> bool:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT tenant_id, storage_path FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if row is None:
                return False
            if row["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant document deletion denied.")

            conn.execute(
                "DELETE FROM document_chunks WHERE doc_id = ? AND tenant_id = ?",
                (doc_id, tenant_id),
            )
            conn.execute(
                "DELETE FROM documents WHERE doc_id = ? AND tenant_id = ?",
                (doc_id, tenant_id),
            )
            try:
                p = Path(row["storage_path"])
                if p.exists():
                    p.unlink()
            except OSError:
                pass
            return True

    def retrieve_chunks(
        self,
        *,
        tenant_id: str,
        query: str,
        kb_id: str | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieves the top-K most relevant chunks strictly owned by `tenant_id`."""
        query_emb = compute_embedding(query)
        with self.db.connect() as conn:
            if kb_id:
                rows = conn.execute(
                    """
                    SELECT c.chunk_id, c.doc_id, c.kb_id, c.chunk_index,
                           c.content, c.embedding_json, d.filename
                    FROM document_chunks c
                    JOIN documents d ON d.doc_id = c.doc_id
                    WHERE c.tenant_id = ? AND c.kb_id = ?
                    """,
                    (tenant_id, kb_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.chunk_id, c.doc_id, c.kb_id, c.chunk_index,
                           c.content, c.embedding_json, d.filename
                    FROM document_chunks c
                    JOIN documents d ON d.doc_id = c.doc_id
                    WHERE c.tenant_id = ?
                    """,
                    (tenant_id,),
                ).fetchall()

        scored: list[RetrievedChunk] = []
        for row in rows:
            emb = json.loads(row["embedding_json"])
            score = cosine_similarity(query_emb, emb)
            if score > 0.0:
                scored.append(
                    RetrievedChunk(
                        chunk_id=row["chunk_id"],
                        doc_id=row["doc_id"],
                        kb_id=row["kb_id"],
                        filename=row["filename"],
                        chunk_index=int(row["chunk_index"]),
                        content=row["content"],
                        similarity_score=round(score, 4),
                    )
                )

        scored.sort(key=lambda item: item.similarity_score, reverse=True)
        return scored[: max(1, top_k)]

    def format_rag_context(
        self,
        *,
        tenant_id: str,
        query: str,
        kb_id: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Retrieves tenant chunks and formats them with prompt-injection guards and source citations."""
        chunks = self.retrieve_chunks(
            tenant_id=tenant_id,
            query=query,
            kb_id=kb_id,
            top_k=top_k,
        )
        if not chunks:
            return {
                "status": "no_matching_documents",
                "tenant_id": tenant_id,
                "query": query,
                "results": [],
                "formatted_context": "No matching internal client documents found in the tenant knowledge base.",
            }

        results = []
        blocks = []
        for c in chunks:
            source_tag = f"INTERNAL_KB:{c.filename}#chunk-{c.chunk_index}"
            wrapped = wrap_untrusted_content(source_tag, c.content)
            blocks.append(
                f"### Source: `{c.filename}` (Chunk #{c.chunk_index}, Similarity: {c.similarity_score})\n{wrapped}"
            )
            results.append(
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "kb_id": c.kb_id,
                    "filename": c.filename,
                    "chunk_index": c.chunk_index,
                    "similarity_score": c.similarity_score,
                    "content": c.content,
                }
            )
        return {
            "status": "success",
            "tenant_id": tenant_id,
            "query": query,
            "results": results,
            "formatted_context": "\n\n".join(blocks),
        }

