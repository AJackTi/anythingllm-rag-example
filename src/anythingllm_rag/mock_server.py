"""Loopback-only (127.0.0.1) AnythingLLM v1.21.0 HTTP+SSE simulator for offline demos & tests."""

from __future__ import annotations

import json
import re
import threading
import uuid
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

_TOKEN_RE = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_MAX_REQUEST_BYTES = 15 * 1024 * 1024
_REFUSAL = "There is no relevant information in this workspace to answer your query."
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "what", "when", "where", "who", "how", "why", "can", "does", "did", "have",
        "has", "had", "not", "but", "you", "your", "our", "all", "any", "into",
    }
)


def _tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _TOKEN_RE.findall(text)
        if len(t) >= 2 and t.lower() not in _STOPWORDS
    }


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    return slug or f"ws-{uuid.uuid4().hex[:6]}"


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], list[tuple[str, bytes]]]:
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_policy).parsebytes(header_bytes + body)
    fields: dict[str, str] = {}
    files: list[tuple[str, bytes]] = []
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            files.append((str(filename), payload))
        elif name:
            fields[str(name)] = payload.decode("utf-8", errors="replace")
    return fields, files


class _MockAnythingLLMState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.default_slug = "aurora-robotics-kb"
        self.next_ws_id = 2
        self.next_thread_id = 1
        self.workspaces: dict[str, dict[str, Any]] = {
            self.default_slug: {
                "id": 1,
                "name": "Aurora Robotics KB (Offline Mock)",
                "slug": self.default_slug,
                "chatMode": "query",
                "similarityThreshold": 0.25,
                "topN": 4,
                "documents": [],
            }
        }
        self.uploaded_docs: dict[str, dict[str, Any]] = {}
        self.workspace_chunks: dict[str, list[dict[str, Any]]] = {self.default_slug: []}
        self.pinned_docs: dict[str, set[str]] = {self.default_slug: set()}
        self.chats: dict[str, dict[str | None, list[dict[str, Any]]]] = {self.default_slug: {}}
        self.threads: dict[str, dict[str, dict[str, Any]]] = {self.default_slug: {}}
        self.thread_chats: dict[tuple[str, str], dict[str | None, list[dict[str, Any]]]] = {}

    @staticmethod
    def _copy_ws(ws: dict[str, Any]) -> dict[str, Any]:
        copied = dict(ws)
        copied["documents"] = [dict(d) for d in ws.get("documents") or []]
        return copied

    def create_workspace(self, name: str, chat_mode: str, sim: float | None, top_n: int | None) -> dict[str, Any]:
        with self.lock:
            slug = _slugify(name)
            if slug in self.workspaces:
                slug = f"{slug}-{uuid.uuid4().int % 90_000_000 + 10_000_000}"
            ws = {
                "id": self.next_ws_id,
                "name": name,
                "slug": slug,
                "chatMode": chat_mode,
                "similarityThreshold": sim if sim is not None else 0.25,
                "topN": top_n if top_n is not None else 4,
                "documents": [],
            }
            self.next_ws_id += 1
            self.workspaces[slug] = ws
            self.workspace_chunks.setdefault(slug, [])
            self.pinned_docs.setdefault(slug, set())
            self.chats.setdefault(slug, {})
            self.threads.setdefault(slug, {})
            return self._copy_ws(ws)

    def upload(
        self, filename: str, raw: bytes, add_to_workspaces: list[str], metadata: dict[str, Any]
    ) -> dict[str, Any]:
        text = raw.decode("utf-8", errors="replace").strip()
        location = f"custom-documents/{filename}-{uuid.uuid4().hex[:8]}.json"
        doc = {
            "location": location,
            "title": filename,
            "text": text,
            "docSource": str(metadata.get("docSource") or "a text file uploaded by the user."),
            "wordCount": len(text.split()),
            "token_count_estimate": int(len(text.split()) * 1.3),
        }
        with self.lock:
            self.uploaded_docs[location] = doc
            valid_slugs = [slug for slug in add_to_workspaces if slug in self.workspaces]
        for slug in valid_slugs:
            self.update_embeddings(slug, adds=[location], deletes=[])
        return {
            "location": location,
            "title": filename,
            "wordCount": doc["wordCount"],
            "token_count_estimate": doc["token_count_estimate"],
        }

    def update_embeddings(self, slug: str, adds: list[str], deletes: list[str]) -> dict[str, Any] | None:
        with self.lock:
            ws = self.workspaces.get(slug)
            if ws is None:
                return None
            chunks = self.workspace_chunks.setdefault(slug, [])
            delete_set = set(deletes)
            if delete_set:
                chunks[:] = [c for c in chunks if c["docpath"] not in delete_set]
                ws["documents"] = [d for d in ws["documents"] if d.get("docpath") not in delete_set]
                self.pinned_docs.setdefault(slug, set()).difference_update(delete_set)
            existing_paths = {d.get("docpath") for d in ws["documents"]}
            for loc in adds:
                doc = self.uploaded_docs.get(loc)
                if doc is None:
                    continue
                if loc not in existing_paths:
                    meta = json.dumps({"title": doc["title"], "docSource": doc["docSource"]})
                    ws["documents"].append(
                        {"docpath": loc, "filename": doc["title"], "pinned": False, "metadata": meta}
                    )
                    existing_paths.add(loc)
                chunks[:] = [c for c in chunks if c["docpath"] != loc]
                paras = [p.strip() for p in re.split(r"\n\s*\n", doc["text"]) if p.strip()]
                for idx, para in enumerate(paras, start=1):
                    chunks.append(
                        {
                            "id": f"{loc}#c{idx}",
                            "docpath": loc,
                            "text": para,
                            "metadata": {
                                "title": doc["title"],
                                "chunkSource": doc["title"],
                                "docpath": loc,
                            },
                        }
                    )
            return self._copy_ws(ws)

    def update_pin(self, slug: str, doc_path: str, pinned: bool) -> bool:
        with self.lock:
            ws = self.workspaces.get(slug)
            if ws is None:
                return False
            matched = [d for d in ws["documents"] if d.get("docpath") == doc_path]
            if not matched:
                return False
            for d in matched:
                d["pinned"] = pinned
            pins = self.pinned_docs.setdefault(slug, set())
            if pinned:
                pins.add(doc_path)
            else:
                pins.discard(doc_path)
            return True

    def vector_search(
        self, slug: str, query: str, top_n: int = 4, score_threshold: float = 0.0
    ) -> list[dict[str, Any]]:
        q_toks = _tokens(query)
        with self.lock:
            chunks = list(self.workspace_chunks.get(slug, []))
        scored: list[tuple[float, dict[str, Any]]] = []
        for chunk in chunks:
            c_toks = _tokens(chunk["text"] + " " + chunk["metadata"].get("title", ""))
            overlap = len(q_toks & c_toks)
            if overlap <= 0:
                continue
            score = min(0.99, round(overlap / max(1, len(q_toks)) * 0.85 + 0.14, 4))
            if score < score_threshold:
                continue
            scored.append(
                (
                    score,
                    {
                        "id": chunk["id"],
                        "text": chunk["text"],
                        "metadata": dict(chunk["metadata"]),
                        "distance": round(1.0 - score, 4),
                        "score": score,
                    },
                )
            )
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[: max(1, top_n)]]

    def answer(
        self,
        slug: str,
        message: str,
        mode: str,
        session_id: str | None = None,
        thread_slug: str | None = None,
    ) -> tuple[str, list[dict[str, Any]], str]:
        with self.lock:
            ws = self.workspaces.get(slug)
            top_n = int((ws or {}).get("topN") or 4)
            threshold = float((ws or {}).get("similarityThreshold") or 0.25)
        with self.lock:
            pinned_paths = set(self.pinned_docs.get(slug, set()))
            pinned_docs = [self.uploaded_docs[p] for p in sorted(pinned_paths) if p in self.uploaded_docs]
            has_embeddings = bool(self.workspace_chunks.get(slug))
            if thread_slug is not None:
                sessions = self.thread_chats.setdefault((slug, thread_slug), {})
            else:
                sessions = self.chats.setdefault(slug, {})
            history = list(sessions.get(session_id or None, []))

        # Like the real server: pinned docs are skipped by vector search because
        # their full text is always added to the prompt, whatever the question is.
        hits = [
            h
            for h in self.vector_search(slug, message, top_n=1000, score_threshold=threshold)
            if h["metadata"]["docpath"] not in pinned_paths
        ][:top_n]
        sources: list[dict[str, Any]] = [
            {"title": d["title"], "text": d["text"][:1000] + "...continued on in source document..."}
            for d in pinned_docs
        ]
        sources += [
            {
                "title": h["metadata"]["title"],
                "text": h["text"],
                "score": h["score"],
                "docpath": h["metadata"]["docpath"],
            }
            for h in hits
        ]

        # Empty search slots are backfilled with sources cited earlier in the same
        # session. They reach the prompt but are not returned as citations.
        backfill: list[str] = []
        seen = {h["text"] for h in hits}
        for entry in reversed(history):
            for src in entry.get("sources") or []:
                if len(hits) + len(backfill) >= top_n:
                    break
                if "score" not in src or src["docpath"] in pinned_paths or src["text"] in seen:
                    continue
                seen.add(src["text"])
                backfill.append(src["text"])

        pinned_paras = [p.strip() for d in pinned_docs for p in d["text"].split("\n\n") if p.strip()]
        context = [h["text"] for h in hits] + pinned_paras + backfill
        refused = mode == "query" and (not has_embeddings or not context)
        if refused:
            reply, sources = _REFUSAL, []
        elif context:
            pin_note = f" [PINNED context active: {pinned_docs[0]['title']}]" if pinned_docs else ""
            # Stand-in for the LLM: quote the context passage closest to the question.
            best = max(context, key=lambda text: len(_tokens(message) & _tokens(text)))
            reply = f"Grounded answer ({mode} mode){pin_note}: {best}"
        else:
            reply = (
                "No workspace documents matched this query; answering from general LLM knowledge "
                f"in chat mode for: {message}"
            )

        chat_id = f"chat-{uuid.uuid4().hex[:8]}"
        if not refused:  # the real server hides refused turns from history
            with self.lock:
                sessions.setdefault(session_id or None, []).extend(
                    [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": reply, "sources": sources},
                    ]
                )
        return reply, sources, chat_id


class MockAnythingLLMServer:
    """Ephemeral loopback-only (127.0.0.1) AnythingLLM v1.21.0 simulator."""

    def __init__(self, host: str = "127.0.0.1") -> None:
        if host != "127.0.0.1":
            raise ValueError("MockAnythingLLMServer must bind strictly to 127.0.0.1.")
        self.host = host
        self.port: int = 0
        self.state = _MockAnythingLLMState()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def default_slug(self) -> str:
        return self.state.default_slug

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _read_body(self) -> bytes | None:
                raw_len = self.headers.get("Content-Length") or "0"
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(400, {"message": "Invalid Content-Length header"})
                    return None
                if length < 0:
                    self._send_json(400, {"message": "Negative Content-Length header"})
                    return None
                if length > _MAX_REQUEST_BYTES:
                    self._send_json(413, {"message": "Payload too large"})
                    return None
                return self.rfile.read(length) if length > 0 else b""

            def _read_json(self, body: bytes) -> dict[str, Any] | None:
                if not body:
                    return {}
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except ValueError:
                    self._send_json(400, {"message": "Invalid JSON body"})
                    return None
                if not isinstance(parsed, dict):
                    self._send_json(400, {"message": "Expected JSON object body"})
                    return None
                return parsed

            def _send_json(self, code: int, payload: Any) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _stream_answer(self, reply: str, sources: list[dict[str, Any]], chat_id: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                words = reply.split(" ")
                stream_uuid = str(uuid.uuid4())
                for idx, word in enumerate(words):
                    piece = word if idx == len(words) - 1 else word + " "
                    frame = {
                        "uuid": stream_uuid,
                        "type": "textResponseChunk",
                        "textResponse": piece,
                        "sources": [],
                        "close": False,
                        "error": None,
                    }
                    self.wfile.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8"))
                final = {
                    "uuid": stream_uuid,
                    "chatId": chat_id,
                    "type": "finalizeResponseStream",
                    "textResponse": "",
                    "sources": sources,
                    "close": True,
                    "error": None,
                }
                self.wfile.write(f"data: {json.dumps(final, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            def _authorize(self, path: str) -> bool:
                """Reject missing API keys, unknown workspaces and unknown threads."""
                if not path.startswith("/api/v1/"):
                    return True
                scheme, _, key = self.headers.get("Authorization", "").partition(" ")
                if scheme != "Bearer" or not key.strip():
                    self._send_json(403, {"error": "No valid api key found."})
                    return False
                match = re.match(r"/api/v1/workspace/([^/]+)(?:/thread/([^/]+))?", path)
                if match is None or path == "/api/v1/workspace/new":
                    return True
                slug = unquote(match.group(1))
                tslug = unquote(match.group(2)) if match.group(2) else None
                with state.lock:
                    ws_exists = slug in state.workspaces
                    thread_exists = tslug in state.threads.get(slug, {})
                if not ws_exists:
                    self._send_json(404, {"error": "Workspace does not exist."})
                    return False
                if tslug is not None and not path.endswith("/thread/new") and not thread_exists:
                    self._send_json(404, {"error": "Workspace thread does not exist."})
                    return False
                return True

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)
                if not self._authorize(path):
                    return

                if path == "/api/ping":
                    self._send_json(200, {"online": True})
                    return
                if path == "/api/v1/auth":
                    self._send_json(200, {"authenticated": True, "scopes": ["chat", "documents"], "workspaces": None})
                    return
                if path == "/api/v1/workspaces":
                    with state.lock:
                        items = [state._copy_ws(w) for w in state.workspaces.values()]
                    self._send_json(200, {"workspaces": items})
                    return

                m_thread_chats = re.fullmatch(r"/api/v1/workspace/([^/]+)/thread/([^/]+)/chats", path)
                if m_thread_chats:
                    slug, tslug = unquote(m_thread_chats.group(1)), unquote(m_thread_chats.group(2))
                    with state.lock:
                        hist = list(state.thread_chats.get((slug, tslug), {}).get(None, []))
                    self._send_json(200, {"history": hist})
                    return

                m_chats = re.fullmatch(r"/api/v1/workspace/([^/]+)/chats", path)
                if m_chats:
                    slug = unquote(m_chats.group(1))
                    sess = qs.get("apiSessionId", [None])[0]
                    with state.lock:
                        # Without apiSessionId, chats that belong to a session are left out.
                        hist = list(state.chats.get(slug, {}).get(sess, []))
                    turns = [hist[i : i + 2] for i in range(0, len(hist), 2)]
                    if qs.get("orderBy", ["asc"])[0] == "desc":
                        turns.reverse()
                    limit = int(qs.get("limit", ["100"])[0])
                    hist = [m for turn in turns[:limit] for m in turn]
                    self._send_json(200, {"history": hist})
                    return

                m_ws = re.fullmatch(r"/api/v1/workspace/([^/]+)", path)
                if m_ws:
                    slug = unquote(m_ws.group(1))
                    with state.lock:
                        ws = state.workspaces.get(slug)
                        copied = state._copy_ws(ws) if ws is not None else None
                    if copied is None:
                        self._send_json(404, {"message": "Workspace not found"})
                    else:
                        self._send_json(200, {"workspace": [copied]})
                    return

                self._send_json(404, {"message": f"Unknown endpoint: {path}"})

            def do_DELETE(self) -> None:
                path = urlparse(self.path).path
                if not self._authorize(path):
                    return
                m_thr = re.fullmatch(r"/api/v1/workspace/([^/]+)/thread/([^/]+)", path)
                if m_thr:
                    slug, tslug = unquote(m_thr.group(1)), unquote(m_thr.group(2))
                    with state.lock:
                        state.threads.get(slug, {}).pop(tslug, None)
                        state.thread_chats.pop((slug, tslug), None)
                    raw = b"OK"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self._send_json(404, {"message": f"Unknown endpoint: {path}"})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                body = self._read_body()
                if body is None:
                    return
                if not self._authorize(path):
                    return

                if path == "/api/v1/workspace/new":
                    data = self._read_json(body)
                    if data is None:
                        return
                    name = str(data.get("name") or "").strip()
                    if not name:
                        self._send_json(400, {"workspace": None, "message": "Name is required"})
                        return
                    ws = state.create_workspace(
                        name=name,
                        chat_mode=str(data.get("chatMode") or "query"),
                        sim=data.get("similarityThreshold"),
                        top_n=data.get("topN"),
                    )
                    self._send_json(200, {"workspace": ws, "message": None})
                    return

                if path == "/api/v1/document/upload":
                    ctype = self.headers.get("Content-Type", "")
                    fields, files = _parse_multipart(ctype, body)
                    if not files:
                        self._send_json(400, {"success": False, "error": "No file uploaded", "documents": []})
                        return
                    ws_slugs = [s.strip() for s in fields.get("addToWorkspaces", "").split(",") if s.strip()]
                    try:
                        metadata = json.loads(fields.get("metadata") or "{}")
                    except ValueError:
                        metadata = {}
                    if not isinstance(metadata, dict):
                        metadata = {}
                    docs = [state.upload(fname, content, ws_slugs, metadata) for fname, content in files]
                    self._send_json(200, {"success": True, "error": None, "documents": docs})
                    return

                m_embed = re.fullmatch(r"/api/v1/workspace/([^/]+)/update-embeddings", path)
                if m_embed:
                    data = self._read_json(body)
                    if data is None:
                        return
                    ws = state.update_embeddings(
                        unquote(m_embed.group(1)),
                        adds=list(data.get("adds") or []),
                        deletes=list(data.get("deletes") or []),
                    )
                    if ws is None:
                        self._send_json(404, {"message": "Workspace not found"})
                    else:
                        self._send_json(200, {"workspace": ws})
                    return

                m_pin = re.fullmatch(r"/api/v1/workspace/([^/]+)/update-pin", path)
                if m_pin:
                    data = self._read_json(body)
                    if data is None:
                        return
                    ok = state.update_pin(
                        unquote(m_pin.group(1)),
                        doc_path=str(data.get("docPath") or ""),
                        pinned=bool(data.get("pinStatus", False)),
                    )
                    if not ok:
                        self._send_json(404, {"message": "Workspace or document not found"})
                    else:
                        self._send_json(200, {"message": "Pin status updated successfully"})
                    return

                m_search = re.fullmatch(r"/api/v1/workspace/([^/]+)/vector-search", path)
                if m_search:
                    data = self._read_json(body)
                    if data is None:
                        return
                    query = str(data.get("query") or "").strip()
                    if not query:
                        self._send_json(400, {"message": "Query parameter cannot be empty."})
                        return
                    hits = state.vector_search(
                        unquote(m_search.group(1)),
                        query=query,
                        top_n=int(data.get("topN") or 4),
                        score_threshold=float(data.get("scoreThreshold") or 0.0),
                    )
                    self._send_json(200, {"results": hits})
                    return

                m_thr_new = re.fullmatch(r"/api/v1/workspace/([^/]+)/thread/new", path)
                if m_thr_new:
                    data = self._read_json(body)
                    if data is None:
                        return
                    slug = unquote(m_thr_new.group(1))
                    name = str(data.get("name") or "New Thread").strip()
                    tslug = str(uuid.uuid4())
                    with state.lock:
                        tid = state.next_thread_id
                        state.next_thread_id += 1
                        thr = {"id": tid, "name": name, "slug": tslug}
                        state.threads.setdefault(slug, {})[tslug] = thr
                    self._send_json(200, {"thread": thr})
                    return

                m_thr_chat = re.fullmatch(r"/api/v1/workspace/([^/]+)/thread/([^/]+)/(chat|stream-chat)", path)
                if m_thr_chat:
                    data = self._read_json(body)
                    if data is None:
                        return
                    slug = unquote(m_thr_chat.group(1))
                    tslug = unquote(m_thr_chat.group(2))
                    stream = m_thr_chat.group(3) == "stream-chat"
                    msg = str(data.get("message") or "").strip()
                    mode = str(data.get("mode") or "query")
                    reply, sources, cid = state.answer(
                        slug, msg, mode, session_id=data.get("sessionId"), thread_slug=tslug
                    )
                    if stream:
                        self._stream_answer(reply, sources, cid)
                    else:
                        self._send_json(
                            200,
                            {"id": cid, "type": "textResponse", "textResponse": reply, "sources": sources, "close": True, "error": None},
                        )
                    return

                m_chat = re.fullmatch(r"/api/v1/workspace/([^/]+)/(chat|stream-chat)", path)
                if m_chat:
                    data = self._read_json(body)
                    if data is None:
                        return
                    slug = unquote(m_chat.group(1))
                    stream = m_chat.group(2) == "stream-chat"
                    msg = str(data.get("message") or "").strip()
                    mode = str(data.get("mode") or "query")
                    sess = data.get("sessionId")
                    reply, sources, cid = state.answer(slug, msg, mode, session_id=sess)
                    if stream:
                        self._stream_answer(reply, sources, cid)
                    else:
                        self._send_json(
                            200,
                            {"id": cid, "type": "textResponse", "textResponse": reply, "sources": sources, "close": True, "error": None},
                        )
                    return

                self._send_json(404, {"message": f"Unknown endpoint: {path}"})

        return Handler

    def start(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, 0), self._make_handler())
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> MockAnythingLLMServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
