"""Typed AnythingLLM v1.21.0 Developer REST & SSE API client."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import httpx

from anythingllm_rag.config import Settings
from anythingllm_rag.files import mime_type_for, resolve_safe_file

_BEARER_RE = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_SSE_EOL_RE = re.compile(r"\r\n|\n|\r")
_VALID_CHAT_MODES = frozenset({"query", "chat", "automatic"})
_SYNC_MARKER = "anythingllm-rag-example"


class AnythingLLMAPIError(RuntimeError):
    """Raised when AnythingLLM returns an HTTP/SSE error, invalid JSON, or connection error."""

    def __init__(self, status_code: int, endpoint: str, detail: str) -> None:
        self.status_code = status_code
        self.endpoint = endpoint
        self.detail = detail
        super().__init__(f"AnythingLLM API error ({status_code}) on {endpoint}: {detail}")


@dataclass(frozen=True)
class AuthStatus:
    authenticated: bool
    scopes: list[str] = field(default_factory=list)
    workspaces: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class WorkspaceSummary:
    id: int
    name: str
    slug: str
    chat_mode: str = "chat"
    similarity_threshold: float | None = None
    top_n: int | None = None
    documents: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class UploadedDocument:
    location: str
    title: str
    word_count: int = 0
    token_count_estimate: int = 0


@dataclass(frozen=True)
class SyncedDocument:
    """Outcome of syncing one local file: `added`, `updated` or `unchanged`."""

    location: str
    title: str
    status: str


@dataclass(frozen=True)
class VectorHit:
    id: str
    text: str
    score: float
    distance: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatSource:
    title: str
    chunk: str
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatResult:
    text: str
    sources: list[ChatSource] = field(default_factory=list)
    chat_id: str | None = None


@dataclass(frozen=True)
class ChatHistoryEntry:
    role: str
    content: str
    sources: list[ChatSource] = field(default_factory=list)


@dataclass(frozen=True)
class ThreadSummary:
    id: int
    name: str
    slug: str


def _enc(segment: str, label: str = "resource slug") -> str:
    cleaned = segment.strip()
    if not cleaned:
        raise ValueError(f"Required AnythingLLM {label} must not be empty.")
    return quote(cleaned, safe="")


def _items(data: Any, key: str) -> list[dict[str, Any]]:
    """Return the objects in `data[key]`, or an empty list when it is missing or null."""
    value = data.get(key) if isinstance(data, dict) else None
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _check_threshold(name: str, value: float | None) -> None:
    # AnythingLLM silently replaces or clamps out-of-range values, so reject them here.
    if value is not None and not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1.")


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _newest_first_to_chronological(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reverse the order of turns while keeping each user message before its reply."""
    turns: list[list[dict[str, Any]]] = []
    for item in history:
        if not turns or item.get("role") == "user":
            turns.append([])
        turns[-1].append(item)
    return [item for turn in reversed(turns) for item in turn]


def _doc_source(document: dict[str, Any]) -> str:
    """Return `docSource` from a workspace document, whose `metadata` is a JSON string."""
    try:
        metadata = json.loads(document.get("metadata") or "{}")
    except (TypeError, ValueError):
        return ""
    return str(metadata.get("docSource") or "") if isinstance(metadata, dict) else ""


def _parse_sources(raw: Any) -> list[ChatSource]:
    if not isinstance(raw, list):
        return []
    out: list[ChatSource] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        score = item.get("score")
        out.append(
            ChatSource(
                title=str(item.get("title") or item.get("chunkSource") or "unknown"),
                chunk=str(item.get("text") or item.get("chunk") or ""),
                score=float(score) if isinstance(score, (int, float)) else None,
                metadata={
                    k: v
                    for k, v in item.items()
                    if k not in {"title", "text", "chunk", "score"}
                },
            )
        )
    return out


def _iter_sse_lines(response: httpx.Response) -> Iterator[str]:
    """Yield lines split only on CRLF, LF or CR, as SSE requires.

    `httpx.Response.iter_lines` also splits on characters such as U+2028, which may
    appear unescaped inside a JSON string.
    """
    buffer = ""
    for text in response.iter_text():
        buffer += text
        # A trailing CR may be the first half of a CRLF, so keep it for the next chunk.
        end = len(buffer) - buffer.endswith("\r")
        *lines, rest = _SSE_EOL_RE.split(buffer[:end])
        buffer = rest + buffer[end:]
        yield from lines
    if buffer:
        yield from _SSE_EOL_RE.split(buffer)


class AnythingLLMClient:
    """Synchronous typed client for AnythingLLM v1.21.0 Developer APIs."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=settings.base_url,
                timeout=httpx.Timeout(settings.timeout_seconds),
                # A local server is never behind a proxy, so keep the API key out of HTTP_PROXY.
                trust_env=not is_loopback(httpx.URL(settings.base_url).host),
            )
        )

    def __enter__(self) -> AnythingLLMClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self, *, authenticated: bool = True) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if authenticated and self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def _redact(self, text: str) -> str:
        sanitized = _BEARER_RE.sub("Bearer [REDACTED]", text)
        if self.settings.api_key:
            sanitized = sanitized.replace(self.settings.api_key, "[REDACTED]")
        return sanitized

    def _raise_for_response(self, response: httpx.Response, endpoint: str) -> None:
        if response.is_success:
            return
        detail = response.text.strip()
        try:
            payload = response.json()
            if isinstance(payload, dict):
                detail = str(payload.get("error") or payload.get("message") or detail)
        except ValueError:
            pass
        raise AnythingLLMAPIError(
            status_code=response.status_code,
            endpoint=endpoint,
            detail=self._redact(detail or response.reason_phrase or "HTTP error"),
        )

    def _request_raw(
        self,
        method: str,
        endpoint: str,
        *,
        authenticated: bool = True,
        **kwargs: Any,
    ) -> httpx.Response:
        headers = self._headers(authenticated=authenticated)
        extra_headers = kwargs.pop("headers", None)
        if extra_headers:
            headers.update(extra_headers)
        try:
            response = self._client.request(method, endpoint, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise AnythingLLMAPIError(
                status_code=0,
                endpoint=endpoint,
                detail=self._redact(str(exc) or type(exc).__name__),
            ) from None
        self._raise_for_response(response, endpoint)
        return response

    def _request_json(
        self,
        method: str,
        endpoint: str,
        *,
        authenticated: bool = True,
        **kwargs: Any,
    ) -> Any:
        response = self._request_raw(method, endpoint, authenticated=authenticated, **kwargs)
        try:
            return response.json()
        except ValueError:
            raise AnythingLLMAPIError(
                status_code=response.status_code,
                endpoint=endpoint,
                detail="Expected JSON response body from AnythingLLM API.",
            ) from None

    @staticmethod
    def _parse_workspace(item: dict[str, Any]) -> WorkspaceSummary:
        sim = item.get("similarityThreshold")
        top_n = item.get("topN")
        return WorkspaceSummary(
            id=int(item.get("id") or 0),
            name=str(item.get("name") or ""),
            slug=str(item.get("slug") or ""),
            chat_mode=str(item.get("chatMode") or "chat"),
            similarity_threshold=float(sim) if isinstance(sim, (int, float)) else None,
            top_n=int(top_n) if isinstance(top_n, int) else None,
            documents=list(item.get("documents") or []),
        )

    def ping(self) -> bool:
        """GET /api/ping — unauthenticated server health probe."""
        data = self._request_json("GET", "/api/ping", authenticated=False)
        return bool(isinstance(data, dict) and data.get("online"))

    def check_auth(self) -> AuthStatus:
        """GET /api/v1/auth — verify API key validity & scopes."""
        data = self._request_json("GET", "/api/v1/auth")
        data_dict = data if isinstance(data, dict) else {}
        workspaces = data_dict.get("workspaces")
        return AuthStatus(
            authenticated=bool(data_dict.get("authenticated", False)),
            scopes=[str(s) for s in (data_dict.get("scopes") or [])],
            workspaces=list(workspaces) if isinstance(workspaces, list) else None,
        )

    def list_workspaces(self) -> list[WorkspaceSummary]:
        """GET /api/v1/workspaces — list accessible workspaces."""
        data = self._request_json("GET", "/api/v1/workspaces")
        return [self._parse_workspace(w) for w in _items(data, "workspaces")]

    def get_workspace(self, slug: str) -> WorkspaceSummary:
        """GET /api/v1/workspace/{slug} — inspect workspace metadata & documents."""
        endpoint = f"/api/v1/workspace/{_enc(slug, 'workspace slug')}"
        data = self._request_json("GET", endpoint)
        ws = data.get("workspace") if isinstance(data, dict) else None
        if isinstance(ws, list) and ws and isinstance(ws[0], dict):
            return self._parse_workspace(ws[0])
        if isinstance(ws, dict):
            return self._parse_workspace(ws)
        raise AnythingLLMAPIError(404, endpoint, "Workspace does not exist.")

    def create_workspace(
        self,
        name: str,
        *,
        chat_mode: str = "query",
        similarity_threshold: float | None = None,
        top_n: int | None = None,
        system_prompt: str | None = None,
    ) -> WorkspaceSummary:
        """POST /api/v1/workspace/new — create a new isolated RAG workspace."""
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Workspace name must not be empty.")
        if chat_mode not in _VALID_CHAT_MODES:
            raise ValueError(f"Invalid chat_mode={chat_mode!r}. Expected 'query', 'chat' or 'automatic'.")

        _check_threshold("similarity_threshold", similarity_threshold)
        if top_n is not None and top_n <= 0:
            raise ValueError("top_n must be > 0.")

        body: dict[str, Any] = {"name": cleaned_name, "chatMode": chat_mode}
        if similarity_threshold is not None:
            body["similarityThreshold"] = similarity_threshold
        if top_n is not None:
            body["topN"] = top_n
        if system_prompt is not None:
            body["openAiPrompt"] = system_prompt

        data = self._request_json("POST", "/api/v1/workspace/new", json=body)
        ws = data.get("workspace") if isinstance(data, dict) else None
        if not isinstance(ws, dict):
            msg = data.get("message") if isinstance(data, dict) else None
            raise AnythingLLMAPIError(
                status_code=400,
                endpoint="/api/v1/workspace/new",
                detail=self._redact(str(msg or "Workspace creation failed")),
            )
        return self._parse_workspace(ws)

    def upload_files(
        self,
        file_paths: list[Path],
        *,
        base_dir: Path | None = None,
        add_to_workspaces: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> list[UploadedDocument]:
        """POST /api/v1/document/upload — safely upload one file per request with dedup.

        The server ignores unknown slugs in `add_to_workspaces` as long as one is valid.
        """
        if not file_paths:
            raise ValueError("file_paths must contain at least one file.")

        allowed_base = base_dir if base_dir is not None else self.settings.docs_dir
        safe_paths = list(
            dict.fromkeys(
                resolve_safe_file(p, allowed_base, max_bytes=self.settings.max_upload_bytes)
                for p in file_paths
            )
        )

        uploaded: list[UploadedDocument] = []
        form_data: dict[str, str] = {}
        if add_to_workspaces:
            cleaned_slugs = [s.strip() for s in add_to_workspaces if s.strip()]
            if cleaned_slugs:
                form_data["addToWorkspaces"] = ",".join(cleaned_slugs)
        if metadata is not None:
            form_data["metadata"] = json.dumps(metadata, ensure_ascii=False)

        for path in safe_paths:
            with path.open("rb") as fh:
                payload = self._request_json(
                    "POST",
                    "/api/v1/document/upload",
                    data=form_data or None,
                    files={"file": (path.name, fh, mime_type_for(path))},
                )
            if not isinstance(payload, dict) or not payload.get("success", False):
                err = payload.get("error") if isinstance(payload, dict) else None
                raise AnythingLLMAPIError(
                    status_code=500,
                    endpoint="/api/v1/document/upload",
                    detail=self._redact(str(err or "Upload failed")),
                )
            for doc in payload.get("documents") or []:
                if isinstance(doc, dict) and doc.get("location"):
                    uploaded.append(
                        UploadedDocument(
                            location=str(doc["location"]),
                            title=str(doc.get("title") or path.name),
                            word_count=int(doc.get("wordCount") or 0),
                            token_count_estimate=int(doc.get("token_count_estimate") or 0),
                        )
                    )
        return uploaded

    def update_embeddings(
        self,
        slug: str,
        *,
        adds: list[str] | None = None,
        deletes: list[str] | None = None,
    ) -> WorkspaceSummary:
        """POST /api/v1/workspace/{slug}/update-embeddings — embed or remove docs in LanceDB.

        AnythingLLM answers 200 even when a document fails to embed, so the returned
        document list is checked and an error is raised for anything not applied.
        """
        if not adds and not deletes:
            raise ValueError("Provide at least one document location to add or delete.")
        endpoint = f"/api/v1/workspace/{_enc(slug, 'workspace slug')}/update-embeddings"
        body = {"adds": list(adds or []), "deletes": list(deletes or [])}
        data = self._request_json("POST", endpoint, json=body)
        ws = data.get("workspace") if isinstance(data, dict) else None
        if not isinstance(ws, dict):
            raise AnythingLLMAPIError(200, endpoint, "Response did not include the workspace.")
        summary = self._parse_workspace(ws)
        present = {d.get("docpath") for d in summary.documents if isinstance(d, dict)}
        problems = []
        missing = [loc for loc in body["adds"] if loc not in present]
        if missing:
            problems.append(f"not embedded: {', '.join(missing)}")
        # A path that is both deleted and added is a re-embed, so it should be present.
        leftover = [loc for loc in body["deletes"] if loc in present and loc not in body["adds"]]
        if leftover:
            problems.append(f"not removed: {', '.join(leftover)}")
        if problems:
            raise AnythingLLMAPIError(
                200, endpoint, f"Documents {'; '.join(problems)}. Check the AnythingLLM server logs."
            )
        return summary

    def sync_files(
        self,
        slug: str,
        file_paths: list[Path],
        *,
        base_dir: Path | None = None,
    ) -> list[SyncedDocument]:
        """Upload and embed files into a workspace without duplicating earlier syncs.

        Each upload records its folder, relative path and content hash in `docSource`, so
        folders with same-named files can share a workspace. The folder is identified by
        its absolute path: syncing it from a new location adds its files again. Files
        already embedded with the same hash are skipped, and changed files replace the
        previous version (keeping its pin). Documents added any other way are not touched.
        """
        if not file_paths:
            raise ValueError("file_paths must contain at least one file.")
        base = (base_dir if base_dir is not None else self.settings.docs_dir).resolve()
        # Hashed so the local path is not sent to the server.
        folder = hashlib.sha256(str(base).encode()).hexdigest()[:12]
        existing = [d for d in self.get_workspace(slug).documents if isinstance(d, dict)]
        safe_paths = dict.fromkeys(
            resolve_safe_file(p, base, max_bytes=self.settings.max_upload_bytes)
            for p in file_paths
        )

        synced: list[SyncedDocument] = []
        for path in safe_paths:
            prefix = f"{_SYNC_MARKER}:{folder}/{path.relative_to(base).as_posix()}#sha256="
            marker = prefix + hashlib.sha256(path.read_bytes()).hexdigest()
            previous = [d for d in existing if _doc_source(d).startswith(prefix)]
            current = next((d for d in previous if _doc_source(d) == marker), None)
            if current is not None:
                synced.append(SyncedDocument(str(current.get("docpath")), path.name, "unchanged"))
                continue

            # Embed and pin the new version before removing the old one, so a failure
            # part-way never leaves the workspace without the document.
            uploaded = self.upload_files(
                [path],
                base_dir=base,
                add_to_workspaces=[slug],
                metadata={"docSource": marker},
            )
            if not uploaded:
                raise AnythingLLMAPIError(
                    200, "/api/v1/document/upload", f"No document was created for {path.name}."
                )
            if any(d.get("pinned") for d in previous):
                for doc in uploaded:
                    self.update_pin(slug, doc.location, pinned=True)
            if previous:
                self.update_embeddings(slug, deletes=[str(d.get("docpath")) for d in previous])
            status = "updated" if previous else "added"
            synced.extend(SyncedDocument(u.location, u.title, status) for u in uploaded)
        return synced

    def update_pin(self, slug: str, doc_path: str, *, pinned: bool) -> str:
        """POST /api/v1/workspace/{slug}/update-pin — pin/unpin a full doc into prompt context."""
        cleaned_doc = doc_path.strip()
        if not cleaned_doc:
            raise ValueError("doc_path must not be empty.")
        endpoint = f"/api/v1/workspace/{_enc(slug, 'workspace slug')}/update-pin"
        data = self._request_json(
            "POST",
            endpoint,
            json={"docPath": cleaned_doc, "pinStatus": bool(pinned)},
        )
        return str((data if isinstance(data, dict) else {}).get("message") or "OK")

    def vector_search(
        self,
        slug: str,
        query: str,
        *,
        top_n: int = 4,
        score_threshold: float | None = None,
    ) -> list[VectorHit]:
        """POST /api/v1/workspace/{slug}/vector-search — raw vector retrieval without LLM."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_n <= 0:
            raise ValueError("top_n must be > 0.")
        _check_threshold("score_threshold", score_threshold)

        endpoint = f"/api/v1/workspace/{_enc(slug, 'workspace slug')}/vector-search"
        body: dict[str, Any] = {"query": query.strip(), "topN": top_n}
        if score_threshold is not None:
            body["scoreThreshold"] = score_threshold
        data = self._request_json("POST", endpoint, json=body)
        hits: list[VectorHit] = []
        for item in _items(data, "results"):
            dist = item.get("distance")
            hits.append(
                VectorHit(
                    id=str(item.get("id") or ""),
                    text=str(item.get("text") or ""),
                    score=float(item.get("score") or 0.0),
                    distance=float(dist) if isinstance(dist, (int, float)) else None,
                    metadata=dict(item.get("metadata") or {}),
                )
            )
        return hits

    @staticmethod
    def _validate_chat_args(
        message: str,
        mode: str,
        session_id: str | None,
    ) -> dict[str, Any]:
        if not message or not message.strip():
            raise ValueError("Message must not be empty.")
        if mode not in _VALID_CHAT_MODES:
            raise ValueError(f"Invalid chat mode={mode!r}. Expected 'query', 'chat' or 'automatic'.")
        if session_id is not None and not session_id.strip():
            raise ValueError("session_id must not be empty when provided.")
        body: dict[str, Any] = {"message": message.strip(), "mode": mode}
        if session_id is not None:
            body["sessionId"] = session_id.strip()
        return body

    def chat(
        self,
        slug: str,
        message: str,
        *,
        mode: str = "query",
        session_id: str | None = None,
        thread_slug: str | None = None,
        reset: bool = False,
    ) -> ChatResult:
        """POST /api/v1/workspace/{slug}[/thread/{threadSlug}]/chat — non-streaming RAG."""
        body = self._validate_chat_args(message, mode, session_id)
        if reset:
            body["reset"] = True
        if thread_slug is not None:
            endpoint = (
                f"/api/v1/workspace/{_enc(slug, 'workspace slug')}"
                f"/thread/{_enc(thread_slug, 'thread slug')}/chat"
            )
        else:
            endpoint = f"/api/v1/workspace/{_enc(slug, 'workspace slug')}/chat"

        data = self._request_json("POST", endpoint, json=body)
        if not isinstance(data, dict):
            raise AnythingLLMAPIError(200, endpoint, "Unexpected non-object chat response.")
        if data.get("type") == "abort" or data.get("error"):
            raise AnythingLLMAPIError(
                200,
                endpoint,
                self._redact(str(data.get("error") or "Workspace chat aborted")),
            )
        return ChatResult(
            text=str(data.get("textResponse") or ""),
            sources=_parse_sources(data.get("sources")),
            chat_id=str(data["id"]) if data.get("id") is not None else None,
        )

    def stream_chat(
        self,
        slug: str,
        message: str,
        *,
        mode: str = "query",
        session_id: str | None = None,
        thread_slug: str | None = None,
        reset: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> ChatResult:
        """POST /api/v1/workspace/{slug}[/thread/{threadSlug}]/stream-chat — SSE streaming RAG."""
        body = self._validate_chat_args(message, mode, session_id)
        if reset:
            body["reset"] = True
        if thread_slug is not None:
            endpoint = (
                f"/api/v1/workspace/{_enc(slug, 'workspace slug')}"
                f"/thread/{_enc(thread_slug, 'thread slug')}/stream-chat"
            )
        else:
            endpoint = f"/api/v1/workspace/{_enc(slug, 'workspace slug')}/stream-chat"

        headers = self._headers()
        headers["Accept"] = "text/event-stream"

        answer = ""
        sources: list[ChatSource] = []
        chat_id: str | None = None
        data_lines: list[str] = []
        saw_close = False

        def _emit(delta: str) -> None:
            if delta and on_token is not None:
                on_token(delta)

        def _dispatch(status_code: int) -> None:
            nonlocal answer, sources, chat_id, saw_close
            if not data_lines:
                return
            raw_data = "\n".join(data_lines)
            data_lines.clear()
            if not raw_data:
                return
            if raw_data == "[DONE]":
                saw_close = True
                return
            try:
                chunk = json.loads(raw_data)
            except json.JSONDecodeError:
                raise AnythingLLMAPIError(
                    status_code=status_code,
                    endpoint=endpoint,
                    detail=f"Malformed SSE JSON frame: {self._redact(raw_data)[:120]}",
                ) from None
            if not isinstance(chunk, dict):
                return
            if chunk.get("chatId") is not None:
                chat_id = str(chunk["chatId"])
            elif chunk.get("id") is not None:
                chat_id = str(chunk["id"])
            elif chat_id is None and chunk.get("uuid") is not None:
                chat_id = str(chunk["uuid"])
            if chunk.get("type") == "abort" or chunk.get("error"):
                raise AnythingLLMAPIError(
                    status_code=status_code,
                    endpoint=endpoint,
                    detail=self._redact(str(chunk.get("error") or "SSE chat aborted")),
                )
            if chunk.get("sources"):
                sources = _parse_sources(chunk.get("sources"))
            if chunk.get("close") is True or chunk.get("type") == "finalizeResponseStream":
                saw_close = True
            text = str(chunk.get("textResponse") or "")
            if not text:
                return
            if chunk.get("type") == "textResponseChunk":
                answer += text
                _emit(text)
            elif text != answer:
                # Other types carry the whole answer. Agents (`automatic` mode) repeat it
                # after streaming the chunks, so only emit what has not been shown yet.
                _emit(text[len(answer):] if text.startswith(answer) else f"\n{text}")
                answer = text

        try:
            with self._client.stream("POST", endpoint, headers=headers, json=body) as resp:
                if not resp.is_success:
                    resp.read()
                    self._raise_for_response(resp, endpoint)
                ctype = resp.headers.get("content-type", "").lower()
                if "text/event-stream" not in ctype:
                    resp.read()
                    raise AnythingLLMAPIError(
                        status_code=resp.status_code,
                        endpoint=endpoint,
                        detail=f"Expected text/event-stream SSE response, got {ctype or 'unknown'}.",
                    )
                for raw_line in _iter_sse_lines(resp):
                    if raw_line == "":
                        _dispatch(resp.status_code)
                        continue
                    if raw_line.startswith(":"):
                        continue
                    if raw_line.startswith("data:"):
                        val = raw_line[5:]
                        if val.startswith(" "):
                            val = val[1:]
                        data_lines.append(val)
                _dispatch(resp.status_code)
                if not saw_close:
                    raise AnythingLLMAPIError(
                        status_code=resp.status_code,
                        endpoint=endpoint,
                        detail="Incomplete SSE stream: ended before close signal.",
                    )
        except httpx.HTTPError as exc:
            raise AnythingLLMAPIError(
                status_code=0,
                endpoint=endpoint,
                detail=self._redact(str(exc) or type(exc).__name__),
            ) from None

        return ChatResult(text=answer, sources=sources, chat_id=chat_id)

    def get_chats(
        self,
        slug: str,
        *,
        api_session_id: str | None = None,
        thread_slug: str | None = None,
        limit: int = 100,
    ) -> list[ChatHistoryEntry]:
        """GET /api/v1/workspace/{slug}[/thread/{threadSlug}]/chats — fetch chat history, oldest first.

        Outside threads, `limit` keeps the most recent turns.
        """
        if api_session_id is not None and not api_session_id.strip():
            raise ValueError("session_id must not be empty when provided.")
        if limit <= 0:
            raise ValueError("limit must be > 0.")
        if thread_slug is not None:
            endpoint = (
                f"/api/v1/workspace/{_enc(slug, 'workspace slug')}"
                f"/thread/{_enc(thread_slug, 'thread slug')}/chats"
            )
            params = None
        else:
            endpoint = f"/api/v1/workspace/{_enc(slug, 'workspace slug')}/chats"
            params: dict[str, Any] = {"limit": limit, "orderBy": "desc"}
            if api_session_id is not None:
                params["apiSessionId"] = api_session_id.strip()

        data = self._request_json("GET", endpoint, params=params)
        history = _items(data, "history")
        if thread_slug is None:
            history = _newest_first_to_chronological(history)
        return [
            ChatHistoryEntry(
                role=str(item.get("role") or ""),
                content=str(item.get("content") or ""),
                sources=_parse_sources(item.get("sources")),
            )
            for item in history
        ]

    def create_thread(self, slug: str, *, name: str) -> ThreadSummary:
        """POST /api/v1/workspace/{slug}/thread/new — create an isolated conversation thread."""
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("Thread name must not be empty.")
        endpoint = f"/api/v1/workspace/{_enc(slug, 'workspace slug')}/thread/new"
        data = self._request_json("POST", endpoint, json={"name": cleaned})
        thr = data.get("thread") if isinstance(data, dict) else None
        if not isinstance(thr, dict):
            raise AnythingLLMAPIError(400, endpoint, "Thread creation failed.")
        return ThreadSummary(
            id=int(thr.get("id") or 0),
            name=str(thr.get("name") or cleaned),
            slug=str(thr.get("slug") or ""),
        )

    def delete_thread(self, slug: str, thread_slug: str) -> bool:
        """DELETE /api/v1/workspace/{slug}/thread/{threadSlug} — accepts plain-text 200 OK or 204."""
        endpoint = (
            f"/api/v1/workspace/{_enc(slug, 'workspace slug')}"
            f"/thread/{_enc(thread_slug, 'thread slug')}"
        )
        self._request_raw("DELETE", endpoint)
        return True
