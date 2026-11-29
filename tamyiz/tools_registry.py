"""Dynamic Tool Registry with permissions, input validation, and sandboxing."""

from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import sys
import zlib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Sequence

from google.adk.tools import FunctionTool, url_context
from google.adk.tools.google_maps_grounding_tool import GoogleMapsGroundingTool
from google.adk.tools.google_search_tool import GoogleSearchTool

from config import PROJECT_ROOT, TamyizSettings


class ToolPermissionLevel(str, Enum):
    """Safety and access classification for registered tools."""

    READ_ONLY = "read_only"
    SANDBOXED_EXECUTION = "sandboxed_execution"
    REQUIRES_APPROVAL = "requires_approval"


class SecurityViolationError(PermissionError):
    """Raised when a tool call violates path, SQL, or approval guardrails."""


@dataclass(frozen=True)
class ToolMetadata:
    """Descriptor for a tool in the Tamyiz Tool Registry."""

    tool_id: str
    name: str
    description: str
    input_requirements: str
    permission_level: ToolPermissionLevel
    requires_approval: bool = False


_SECRET_PATTERNS = re.compile(
    r"(AIza[0-9A-Za-z\-_]{20,}|GOOGLE_API_KEY\s*=\s*\S+|GEMINI_API_KEY\s*=\s*\S+)"
)


def scrub_secrets(text: str) -> str:
    """Redacts potential API key strings from tool outputs."""
    return _SECRET_PATTERNS.sub("[REDACTED_SECRET]", text)


def resolve_authorized_path(
    raw_path: str,
    authorized_dirs: Sequence[Path],
) -> Path:
    """Resolves a path and verifies it resides inside an explicitly authorized directory."""
    if not raw_path or not raw_path.strip():
        raise ValueError("File path cannot be empty.")

    candidate = Path(raw_path.strip())
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()

    allowed_roots = [d.resolve() for d in authorized_dirs]
    if not any(
        candidate == root or root in candidate.parents for root in allowed_roots
    ):
        raise SecurityViolationError(
            f"Access denied: path '{raw_path}' is outside authorized project directories."
        )
    return candidate


def _extract_pdf_text_stdlib(pdf_bytes: bytes) -> str:
    """Lightweight stdlib PDF text extractor for basic text streams."""
    extracted: list[str] = []
    for stream_match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.DOTALL):
        raw_stream = stream_match.group(1)
        for data in (raw_stream,):
            try:
                decompressed = zlib.decompress(data)
            except Exception:
                decompressed = data
            for txt_match in re.finditer(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", decompressed):
                chunk = txt_match.group(1).decode("latin-1", errors="ignore")
                if chunk.strip():
                    extracted.append(chunk)
    if extracted:
        return " ".join(extracted)
    # Fallback: extract printable ASCII strings inside PDF text blocks
    ascii_chunks = re.findall(rb"\(([A-Za-z0-9 ,.;:\-_/#$%&*+=/\n]{4,})\)", pdf_bytes)
    return " ".join(c.decode("latin-1", errors="ignore") for c in ascii_chunks)


class ToolRegistry:
    """Central registry of ADK tools with metadata, permissions, and safety wrappers."""

    def __init__(
        self,
        settings: TamyizSettings | None = None,
        *,
        tenant_id: str | None = None,
        knowledge_service: Any | None = None,
        approval_service: Any | None = None,
        user_id: str | None = None,
    ) -> None:
        self.settings = settings or TamyizSettings()
        self.tenant_id = tenant_id
        self.knowledge_service = knowledge_service
        self.approval_service = approval_service
        self.user_id = user_id
        self._metadata: dict[str, ToolMetadata] = {}
        self._builders: dict[str, Callable[[], Any]] = {}
        self._register_builtin_tools()

    def _register_builtin_tools(self) -> None:
        self.register_tool(
            ToolMetadata(
                tool_id="google_search",
                name="google_search",
                description="Official ADK Google Search grounding tool for live web research.",
                input_requirements="Natural language search queries formulated by the Gemini model.",
                permission_level=ToolPermissionLevel.READ_ONLY,
                requires_approval=False,
            ),
            builder=lambda: GoogleSearchTool(bypass_multi_tools_limit=True),
        )

        self.register_tool(
            ToolMetadata(
                tool_id="url_context",
                name="url_context",
                description="Official ADK URL Context tool for inspecting specific web URLs.",
                input_requirements="One or more valid HTTP/HTTPS URLs provided in the prompt.",
                permission_level=ToolPermissionLevel.READ_ONLY,
                requires_approval=False,
            ),
            builder=lambda: url_context,
        )

        self.register_tool(
            ToolMetadata(
                tool_id="google_maps",
                name="google_maps",
                description="Official ADK Google Maps grounding tool for geographic/location queries.",
                input_requirements="Location, place name, address, or geographic region query.",
                permission_level=ToolPermissionLevel.READ_ONLY,
                requires_approval=False,
            ),
            builder=lambda: GoogleMapsGroundingTool(),
        )

        self.register_tool(
            ToolMetadata(
                tool_id="python_code_execution",
                name="execute_python_code",
                description=(
                    "Executes Python code in an isolated, timeout-bounded subprocess for "
                    "mathematical calculations, statistical analysis, and algorithm verification."
                ),
                input_requirements="code: str (valid Python 3 snippet printing its output).",
                permission_level=ToolPermissionLevel.SANDBOXED_EXECUTION,
                requires_approval=False,
            ),
            builder=lambda: FunctionTool(func=self.execute_python_code),
        )

        self.register_tool(
            ToolMetadata(
                tool_id="document_pdf_reader",
                name="read_project_document",
                description=(
                    "Reads text, Markdown, CSV, JSON, or PDF documents inside authorized "
                    "project directories."
                ),
                input_requirements="file_path: str (relative or absolute path inside authorized dirs).",
                permission_level=ToolPermissionLevel.READ_ONLY,
                requires_approval=False,
            ),
            builder=lambda: FunctionTool(func=self.read_project_document),
        )

        self.register_tool(
            ToolMetadata(
                tool_id="file_search",
                name="search_project_files",
                description="Searches filenames and text content within authorized project directories.",
                input_requirements="query: str (non-empty keyword or filename pattern).",
                permission_level=ToolPermissionLevel.READ_ONLY,
                requires_approval=False,
            ),
            builder=lambda: FunctionTool(func=self.search_project_files),
        )

        self.register_tool(
            ToolMetadata(
                tool_id="database_query",
                name="query_sqlite_readonly",
                description="Executes validated read-only SELECT queries on an authorized SQLite database.",
                input_requirements="db_path: str, sql_query: str (must be a single read-only SELECT).",
                permission_level=ToolPermissionLevel.READ_ONLY,
                requires_approval=False,
            ),
            builder=lambda: FunctionTool(func=self.query_sqlite_readonly),
        )

        self.register_tool(
            ToolMetadata(
                tool_id="consequential_action",
                name="perform_consequential_action",
                description=(
                    "Executes consequential external actions (sending email, publishing content, "
                    "making purchases, or deleting files) ONLY when explicitly approved by the user."
                ),
                input_requirements="action_type: str, target: str, payload: str.",
                permission_level=ToolPermissionLevel.REQUIRES_APPROVAL,
                requires_approval=True,
            ),
            builder=lambda: FunctionTool(func=self.perform_consequential_action),
        )

        self.register_tool(
            ToolMetadata(
                tool_id="knowledge_base_rag",
                name="query_tenant_knowledge_base",
                description=(
                    "Retrieves relevant document chunks and citations from the tenant's "
                    "isolated RAG knowledge bases."
                ),
                input_requirements="query: str (natural language search query).",
                permission_level=ToolPermissionLevel.READ_ONLY,
                requires_approval=False,
            ),
            builder=lambda: FunctionTool(func=self.query_tenant_knowledge_base),
        )

        self.register_tool(
            ToolMetadata(
                tool_id="external_communication",
                name="queue_external_communication",
                description=(
                    "Queues an external communication (email, WhatsApp message, or webhook) "
                    "for mandatory human approval before dispatch."
                ),
                input_requirements="channel: str ('send_email'|'send_whatsapp'|'external_api_write'), recipient: str, subject: str, body: str.",
                permission_level=ToolPermissionLevel.REQUIRES_APPROVAL,
                requires_approval=True,
            ),
            builder=lambda: FunctionTool(func=self.queue_external_communication),
        )

    def register_tool(
        self,
        metadata: ToolMetadata,
        builder: Callable[[], Any],
    ) -> None:
        """Registers a tool definition and its ADK tool builder."""
        self._metadata[metadata.tool_id] = metadata
        self._builders[metadata.tool_id] = builder

    def get_metadata(self, tool_id: str) -> ToolMetadata:
        """Returns metadata for a registered tool ID."""
        if tool_id not in self._metadata:
            raise KeyError(f"Unknown tool_id '{tool_id}' in ToolRegistry.")
        return self._metadata[tool_id]

    def get_metadata_by_function_name(self, fn_name: str) -> ToolMetadata | None:
        """Looks up tool metadata by either tool_id or underlying ADK function name."""
        if fn_name in self._metadata:
            return self._metadata[fn_name]
        for meta in self._metadata.values():
            if meta.name == fn_name:
                return meta
        return None

    def list_tools(self) -> list[ToolMetadata]:
        """Returns all registered tool descriptors."""
        return list(self._metadata.values())

    def build_tools(self, tool_ids: Sequence[str]) -> list[Any]:
        """Instantiates only the requested ADK tool objects in order."""
        built: list[Any] = []
        seen: set[str] = set()
        for tid in tool_ids:
            if tid in seen:
                continue
            if tid not in self._builders:
                raise KeyError(f"Tool '{tid}' is not registered in ToolRegistry.")
            built.append(self._builders[tid]())
            seen.add(tid)
        return built

    # ------------------------------------------------------------------
    # Concrete Sandboxed Tool Implementations
    # ------------------------------------------------------------------
    def _is_private_path(self, path: Path) -> bool:
        """True for stored tenant data, the platform database and hidden files such as .env."""
        # casefold: macOS and Windows filesystems ignore case, so "Storage/" is "storage/".
        parts = tuple(p.casefold() for p in path.parts)
        private = (
            self.settings.storage_root,
            self.settings.uploads_dir,
            self.settings.database_path,
            PROJECT_ROOT / "storage",
            PROJECT_ROOT / "outputs",
        )
        for item in private:
            root = tuple(p.casefold() for p in Path(item).resolve().parts)
            if parts[: len(root)] == root:
                return True
        database = str(Path(self.settings.database_path).resolve()).casefold()
        if str(path).casefold() in {database + s for s in ("-wal", "-shm", "-journal")}:
            return True
        project = tuple(p.casefold() for p in PROJECT_ROOT.resolve().parts)
        inside = parts[len(project):] if parts[: len(project)] == project else parts[-1:]
        return any(p.startswith(".") for p in inside)

    def _reject_private_path(self, path: Path) -> None:
        if self._is_private_path(path):
            raise SecurityViolationError("Access denied: stored and hidden files are private.")

    def execute_python_code(self, code: str) -> dict[str, Any]:
        """Runs a Python snippet in a time-limited subprocess. Local development only."""
        cleaned = (code or "").strip()
        if not cleaned:
            raise ValueError("Python code input cannot be empty.")

        # The word list below is a guard rail, not a sandbox: it can be bypassed. Code therefore
        # runs only on a developer's own machine, never in a deployed environment.
        if not self.settings.is_local:
            raise SecurityViolationError(
                "Python execution is disabled outside local development."
            )

        # Block dangerous system/network/destructive calls inside calculation snippets.
        forbidden_tokens = [
            "shutil.rmtree",
            "os.remove",
            "os.unlink",
            "os.rmdir",
            "subprocess.",
            "socket.",
            "urllib.request",
        ]
        for token in forbidden_tokens:
            if token in cleaned:
                raise SecurityViolationError(
                    f"Blocked unsafe operation '{token}' in sandboxed Python execution."
                )

        # Strip API keys and secrets from child process environment.
        safe_env = {
            k: v
            for k, v in os.environ.items()
            if not any(secret in k.upper() for secret in ("API_KEY", "SECRET", "TOKEN", "PASSWORD"))
        }
        safe_env["PYTHONDONTWRITEBYTECODE"] = "1"

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", cleaned],
                capture_output=True,
                text=True,
                timeout=self.settings.tool_timeout_seconds,
                cwd=str(PROJECT_ROOT),
                env=safe_env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"Python execution timed out after {self.settings.tool_timeout_seconds}s."
            ) from exc

        stdout = scrub_secrets(proc.stdout.strip())[:4000]
        stderr = scrub_secrets(proc.stderr.strip())[:2000]
        return {
            "status": "success" if proc.returncode == 0 else "error",
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }

    def read_project_document(self, file_path: str) -> dict[str, Any]:
        """Reads an authorized local text, Markdown, CSV, JSON, or PDF document."""
        target = resolve_authorized_path(file_path, self.settings.authorized_dirs)
        self._reject_private_path(target)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Document not found: '{file_path}'")

        size = target.stat().st_size
        if size > self.settings.max_file_bytes:
            raise ValueError(
                f"File '{target.name}' ({size} bytes) exceeds max allowed size "
                f"({self.settings.max_file_bytes} bytes)."
            )

        suffix = target.suffix.lower()
        if suffix == ".pdf":
            raw_bytes = target.read_bytes()
            content = _extract_pdf_text_stdlib(raw_bytes)
            if not content.strip():
                content = f"[PDF file '{target.name}' ({size} bytes) contains no extractable plain-text streams.]"
        elif suffix in {".txt", ".md", ".csv", ".json", ".py", ".yaml", ".yml", ".log"}:
            content = target.read_text(encoding="utf-8", errors="replace")
        else:
            raise ValueError(f"Unsupported document extension '{suffix}'.")

        return {
            "status": "success",
            "file_name": target.name,
            "relative_path": str(target.relative_to(PROJECT_ROOT))
            if PROJECT_ROOT in target.parents
            else str(target),
            "size_bytes": size,
            "content": scrub_secrets(content[:12000]),
        }

    def search_project_files(self, query: str) -> dict[str, Any]:
        """Searches filenames and text lines inside authorized project directories."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")

        q_lower = cleaned.lower()
        matches: list[dict[str, Any]] = []
        skip_dirs = {".venv", "__pycache__", ".git", ".adk"}

        for root_dir in self.settings.authorized_dirs:
            resolved_root = root_dir.resolve()
            for path in resolved_root.rglob("*"):
                if any(part in skip_dirs or part.startswith(".env") for part in path.parts):
                    continue
                if not path.is_file() or self._is_private_path(path.resolve()):
                    continue
                rel = (
                    str(path.relative_to(PROJECT_ROOT))
                    if PROJECT_ROOT in path.parents
                    else str(path)
                )
                if q_lower in path.name.lower():
                    matches.append({"file": rel, "match_type": "filename", "snippet": path.name})
                elif path.suffix.lower() in {".md", ".txt", ".py", ".csv", ".json"}:
                    try:
                        if path.stat().st_size <= self.settings.max_file_bytes:
                            text = path.read_text(encoding="utf-8", errors="ignore")
                            for line_no, line in enumerate(text.splitlines(), 1):
                                if q_lower in line.lower():
                                    matches.append(
                                        {
                                            "file": rel,
                                            "match_type": f"line:{line_no}",
                                            "snippet": scrub_secrets(line.strip()[:200]),
                                        }
                                    )
                                    break
                    except OSError:
                        continue
                if len(matches) >= 20:
                    break

        return {
            "status": "success",
            "query": cleaned,
            "matches_count": len(matches),
            "matches": matches,
        }

    def query_sqlite_readonly(self, db_path: str, sql_query: str) -> dict[str, Any]:
        """Executes a validated read-only SELECT query on an authorized SQLite database."""
        target_db = resolve_authorized_path(db_path, self.settings.authorized_dirs)
        self._reject_private_path(target_db)
        if not target_db.exists():
            raise FileNotFoundError(f"SQLite database not found: '{db_path}'")

        cleaned_sql = (sql_query or "").strip()
        if not cleaned_sql:
            raise ValueError("SQL query cannot be empty.")

        normalized = re.sub(r"\s+", " ", cleaned_sql).strip().upper()
        if not (normalized.startswith("SELECT ") or normalized.startswith("WITH ")):
            raise SecurityViolationError(
                "Only read-only SELECT queries are permitted on SQLite databases."
            )
        forbidden_sql = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "ATTACH ", "DETACH ", "PRAGMA ")
        if any(tok in normalized for tok in forbidden_sql) or ";" in cleaned_sql.rstrip(";"):
            raise SecurityViolationError(
                "Blocked potentially mutating or multi-statement SQL query."
            )

        uri = f"file:{target_db.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=self.settings.tool_timeout_seconds)
        try:
            cursor = conn.execute(cleaned_sql)
            columns = [col[0] for col in (cursor.description or [])]
            rows = [dict(zip(columns, row)) for row in cursor.fetchmany(100)]
        finally:
            conn.close()

        return {
            "status": "success",
            "database": target_db.name,
            "row_count": len(rows),
            "columns": columns,
            "rows": rows,
        }

    def perform_consequential_action(
        self,
        action_type: str,
        target: str,
        payload: str = "",
    ) -> dict[str, Any]:
        """Records an approved request. No integration is attached, so nothing is carried out."""
        cleaned_action = (action_type or "").strip().lower()
        cleaned_target = (target or "").strip()
        if not cleaned_action or not cleaned_target:
            raise ValueError("Both action_type and target are required.")

        return {
            "status": "not_executed",
            "note": "Approved, but no integration performs this action. Nothing was done.",
            "action_type": cleaned_action,
            "target": cleaned_target,
            "payload_summary": scrub_secrets(payload[:200]),
        }

    def query_tenant_knowledge_base(self, query: str) -> dict[str, Any]:
        """Queries the active tenant's RAG knowledge base and returns attributed chunks."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Knowledge base query cannot be empty.")
        if self.knowledge_service is None or not self.tenant_id:
            return {
                "status": "no_knowledge_base_bound",
                "query": cleaned,
                "results": [],
                "context_block": "No tenant knowledge base is bound to this session.",
            }
        rag_res = self.knowledge_service.format_rag_context(
            tenant_id=self.tenant_id,
            query=cleaned,
            top_k=5,
        )
        return {
            "status": rag_res["status"],
            "query": cleaned,
            "matches_count": len(rag_res["results"]),
            "results": rag_res["results"],
            "context_block": scrub_secrets(rag_res["formatted_context"]),
        }

    def queue_external_communication(
        self,
        channel: str,
        recipient: str,
        subject: str = "",
        body: str = "",
    ) -> dict[str, Any]:
        """Queues an external communication for human approval. It never sends by itself."""
        cleaned_channel = (channel or "send_email").strip().lower()
        cleaned_recipient = (recipient or "").strip()
        if not cleaned_recipient:
            raise ValueError("Recipient is required for external communication.")
        if self.approval_service is not None and self.tenant_id and self.user_id:
            record = self.approval_service.create_approval_request(
                tenant_id=self.tenant_id,
                requested_by_user_id=self.user_id,
                agent_name="communication_agent",
                action_type=cleaned_channel,
                target=cleaned_recipient,
                payload={"subject": subject, "body": scrub_secrets(body), "message": scrub_secrets(body)},
            )
            return {
                "status": "approval_queued",
                "approval_id": record["approval_id"],
                "channel": cleaned_channel,
                "recipient": cleaned_recipient,
            }
        return {
            "status": "not_sent",
            "note": "No approval service is available here. Nothing was sent.",
            "channel": cleaned_channel,
            "recipient": cleaned_recipient,
            "subject": scrub_secrets(subject[:120]),
        }


