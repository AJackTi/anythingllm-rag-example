import json

import httpx
import pytest

from anythingllm_rag.client import AnythingLLMAPIError, AnythingLLMClient
from anythingllm_rag.config import Settings


def _make_client(handler, api_key: str | None = "secret-anythingllm-token-999"):
    settings = Settings(
        base_url="http://127.0.0.1:3001",
        api_key=api_key,
        workspace_slug="aurora-kb",
    )
    http_client = httpx.Client(
        base_url=settings.base_url,
        transport=httpx.MockTransport(handler),
    )
    return AnythingLLMClient(settings, http_client=http_client)


def test_ping_auth_workspaces_upload_embed_pin_and_vector_search(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    f1 = docs / "safety_protocol.md"
    f1.write_text("# Safety\nE-STOP EST-01 max payload 12 kg.\n", encoding="utf-8")
    alias = docs / "alias.md"
    alias.symlink_to(f1)

    seen_auth: list[str] = []
    upload_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upload_calls
        path = request.url.path
        if path != "/api/ping":
            seen_auth.append(request.headers.get("Authorization", ""))
        if path == "/api/ping":
            return httpx.Response(200, json={"online": True})
        if path == "/api/v1/auth":
            return httpx.Response(
                200,
                json={"authenticated": True, "scopes": ["chat", "documents"], "workspaces": None},
            )
        if path == "/api/v1/workspaces":
            return httpx.Response(
                200,
                json={
                    "workspaces": [
                        {
                            "id": 1,
                            "name": "Aurora KB",
                            "slug": "aurora-kb",
                            "chatMode": "query",
                            "similarityThreshold": 0.25,
                            "topN": 4,
                        }
                    ]
                },
            )
        if path == "/api/v1/workspace/new" and request.method == "POST":
            body = json.loads(request.content.decode())
            assert body["name"] == "Aurora KB"
            return httpx.Response(
                200,
                json={"workspace": {"id": 1, "name": "Aurora KB", "slug": "aurora-kb", "chatMode": "query"}},
            )
        if path == "/api/v1/document/upload" and request.method == "POST":
            upload_calls += 1
            raw = request.content.decode("utf-8", errors="ignore")
            assert "Content-Type: text/markdown" in raw
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "error": None,
                    "documents": [
                        {
                            "location": "custom-documents/safety_protocol.md-abc.json",
                            "title": "safety_protocol.md",
                            "wordCount": 8,
                            "token_count_estimate": 12,
                        }
                    ],
                },
            )
        if path == "/api/v1/workspace/aurora-kb/update-embeddings":
            body = json.loads(request.content.decode())
            assert body["adds"] == ["custom-documents/safety_protocol.md-abc.json"]
            return httpx.Response(
                200,
                json={"workspace": {"id": 1, "name": "Aurora KB", "slug": "aurora-kb", "documents": [{"docpath": body["adds"][0]}]}},
            )
        if path == "/api/v1/workspace/aurora-kb/update-pin":
            body = json.loads(request.content.decode())
            assert body == {"docPath": "custom-documents/safety_protocol.md-abc.json", "pinStatus": True}
            return httpx.Response(200, json={"message": "Pin status updated successfully"})
        if path == "/api/v1/workspace/aurora-kb/vector-search":
            body = json.loads(request.content.decode())
            assert body["query"] == "EST-01"
            assert body["topN"] == 3
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "vec-1",
                            "text": "E-STOP EST-01 max payload 12 kg.",
                            "metadata": {"title": "safety_protocol.md"},
                            "distance": 0.12,
                            "score": 0.88,
                        }
                    ]
                },
            )
        return httpx.Response(404, json={"message": "not found"})

    with _make_client(handler) as client:
        assert client.ping() is True
        auth = client.check_auth()
        assert auth.authenticated is True and "chat" in auth.scopes
        ws_list = client.list_workspaces()
        assert ws_list[0].slug == "aurora-kb"
        created = client.create_workspace("Aurora KB", chat_mode="query", similarity_threshold=0.25, top_n=4)
        assert created.slug == "aurora-kb"
        uploaded = client.upload_files([f1, alias], base_dir=docs)
        assert upload_calls == 1  # symlink deduplicated!
        assert uploaded[0].location == "custom-documents/safety_protocol.md-abc.json"
        ws_after = client.update_embeddings("aurora-kb", adds=[uploaded[0].location])
        assert ws_after.slug == "aurora-kb"
        msg = client.update_pin("aurora-kb", uploaded[0].location, pinned=True)
        assert "Pin status" in msg
        hits = client.vector_search("aurora-kb", "EST-01", top_n=3, score_threshold=0.25)
        assert len(hits) == 1 and hits[0].score == pytest.approx(0.88)

    assert all(h == "Bearer secret-anythingllm-token-999" for h in seen_auth)


def test_chat_stream_chat_threads_and_sse_error_handling():
    sse_ok = (
        'data: {"uuid":"u-1","type":"textResponseChunk","textResponse":"Max payload is ","sources":[],"close":false,"error":null}\n\n'
        'data: {"uuid":"u-1","type":"textResponseChunk","textResponse":"12 kg.","sources":[],"close":false,"error":null}\n\n'
        'data: {"uuid":"u-1","chatId":42,"type":"finalizeResponseStream","textResponse":"","sources":[{"title":"safety_protocol.md","chunk":"max payload 12 kg","score":0.91}],"close":true,"error":null}\n\n'
    )
    sse_abort = 'data: {"id":"2","type":"abort","textResponse":null,"sources":[],"close":true,"error":"LLM offline"}\n\n'
    sse_truncated = 'data: {"id":"3","type":"textResponseChunk","textResponse":"cut\n\n'
    sse_unclosed = 'data: {"uuid":"u-4","type":"textResponseChunk","textResponse":"partial","sources":[],"close":false,"error":null}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v1/workspace/aurora-kb/chat":
            body = json.loads(request.content.decode())
            assert body["mode"] in {"query", "chat"}
            return httpx.Response(
                200,
                json={
                    "id": "c-1",
                    "type": "textResponse",
                    "textResponse": "12 kg.",
                    "sources": [{"title": "safety_protocol.md", "chunk": "max payload 12 kg", "score": 0.91}],
                    "close": True,
                    "error": None,
                },
            )
        if path == "/api/v1/workspace/aurora-kb/stream-chat":
            body = json.loads(request.content.decode())
            if body["message"] == "abort":
                return httpx.Response(200, text=sse_abort, headers={"content-type": "text/event-stream"})
            if body["message"] == "truncated":
                return httpx.Response(200, text=sse_truncated, headers={"content-type": "text/event-stream"})
            if body["message"] == "unclosed":
                return httpx.Response(200, text=sse_unclosed, headers={"content-type": "text/event-stream"})
            if body["message"] == "html200":
                return httpx.Response(200, text="<html>Login</html>", headers={"content-type": "text/html"})
            return httpx.Response(200, text=sse_ok, headers={"content-type": "text/event-stream"})
        if path == "/api/v1/workspace/aurora-kb/chats":
            return httpx.Response(
                200,
                json={"history": [{"role": "user", "content": "Payload?"}, {"role": "assistant", "content": "12 kg."}]},
            )
        if path == "/api/v1/workspace/aurora-kb/thread/new":
            return httpx.Response(200, json={"thread": {"id": 5, "name": "Ops Review", "slug": "ops-review"}})
        if path == "/api/v1/workspace/aurora-kb/thread/ops-review/stream-chat":
            return httpx.Response(200, text=sse_ok, headers={"content-type": "text/event-stream"})
        if path == "/api/v1/workspace/aurora-kb/thread/ops-review/chats":
            return httpx.Response(200, json={"history": [{"role": "user", "content": "Hi"}]})
        if path == "/api/v1/workspace/aurora-kb/thread/ops-review" and request.method == "DELETE":
            # Real AnythingLLM v1.21.0 sends plain-text 200 "OK" (sendStatus(200))
            return httpx.Response(200, text="OK", headers={"content-type": "text/plain; charset=utf-8"})
        return httpx.Response(404)

    with _make_client(handler) as client:
        res = client.chat("aurora-kb", "Payload?", mode="query", session_id="s1")
        assert res.text == "12 kg." and res.sources[0].title == "safety_protocol.md"

        toks: list[str] = []
        sres = client.stream_chat("aurora-kb", "Payload?", mode="query", on_token=toks.append)
        assert "".join(toks) == "Max payload is 12 kg."
        assert sres.chat_id == "42"
        assert sres.sources[0].title == "safety_protocol.md"

        with pytest.raises(AnythingLLMAPIError, match="LLM offline"):
            client.stream_chat("aurora-kb", "abort")
        with pytest.raises(AnythingLLMAPIError, match="SSE"):
            client.stream_chat("aurora-kb", "truncated")
        with pytest.raises(AnythingLLMAPIError, match="closed|incomplete|SSE"):
            client.stream_chat("aurora-kb", "unclosed")
        with pytest.raises(AnythingLLMAPIError, match="event-stream|SSE"):
            client.stream_chat("aurora-kb", "html200")

        hist = client.get_chats("aurora-kb", api_session_id="s1")
        assert len(hist) == 2

        thread = client.create_thread("aurora-kb", name="Ops Review")
        assert thread.slug == "ops-review"
        tres = client.stream_chat("aurora-kb", "Payload?", thread_slug=thread.slug)
        assert tres.text == "Max payload is 12 kg."
        assert len(client.get_chats("aurora-kb", thread_slug=thread.slug)) == 1
        assert client.delete_thread("aurora-kb", thread.slug) is True


def test_errors_redact_bearer_and_wrap_html_200_and_validate_inputs():
    secret = "super-secret-anythingllm-key-777"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth":
            return httpx.Response(403, json={"message": f"Invalid Bearer {secret}"})
        if request.url.path == "/api/v1/workspaces":
            return httpx.Response(200, text="<html>Login</html>", headers={"content-type": "text/html"})
        if request.url.path == "/api/v1/workspace/new":
            return httpx.Response(200, json=["unexpected-list-error"])
        return httpx.Response(500)

    with _make_client(handler, api_key=secret) as client:
        with pytest.raises(AnythingLLMAPIError) as exc_info:
            client.check_auth()
        assert secret not in str(exc_info.value)

        with pytest.raises(AnythingLLMAPIError, match="JSON"):
            client.list_workspaces()

        with pytest.raises(AnythingLLMAPIError):
            client.create_workspace("Bad")

        with pytest.raises(ValueError, match="mode"):
            client.chat("aurora-kb", "hi", mode="invalid")
        with pytest.raises(ValueError, match="session_id"):
            client.get_chats("aurora-kb", api_session_id="   ")


def test_agent_stream_does_not_repeat_the_answer():
    def frames(*chunks):
        return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)

    part = lambda text: {"id": "a", "type": "textResponseChunk", "textResponse": text, "close": False}
    thought = {"id": "a", "type": "agentThought", "thought": "searching", "close": False}
    final = {"uuid": "a", "type": "finalizeResponseStream", "textResponse": "12 kg.", "close": True, "error": False}
    whole = {"id": "a", "type": "textResponse", "textResponse": "12 kg.", "close": True}
    streams = {
        "chunks": frames(thought, part("12 "), part("kg."), final),
        "whole": frames(thought, whole, final),
        "partial": frames(part("12 "), final),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["mode"] == "automatic"
        return httpx.Response(200, text=streams[body["message"]], headers={"content-type": "text/event-stream"})

    with _make_client(handler) as client:
        for name in streams:
            shown: list[str] = []
            result = client.stream_chat("kb", name, mode="automatic", on_token=shown.append)
            assert (result.text, "".join(shown)) == ("12 kg.", "12 kg."), name


def test_empty_and_null_responses_are_handled():
    replies = {
        "/api/v1/workspace/gone": {"workspace": []},
        "/api/v1/workspaces": {"workspaces": None},
        "/api/v1/workspace/kb/vector-search": {"results": None},
        "/api/v1/workspace/kb/chats": {"history": None},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ping":
            raise httpx.ReadTimeout("")
        return httpx.Response(200, json=replies[request.url.path])

    with _make_client(handler) as client:
        with pytest.raises(AnythingLLMAPIError, match="404.*does not exist"):
            client.get_workspace("gone")
        assert client.list_workspaces() == []
        assert client.vector_search("kb", "q") == []
        assert client.get_chats("kb") == []
        with pytest.raises(AnythingLLMAPIError, match="ReadTimeout"):
            client.ping()
        with pytest.raises(ValueError, match="between 0 and 1"):
            client.vector_search("kb", "q", score_threshold=7)
        with pytest.raises(ValueError, match="between 0 and 1"):
            client.create_workspace("kb", similarity_threshold=float("nan"))
        with pytest.raises(ValueError, match="top_n"):
            client.create_workspace("kb", top_n=0)


@pytest.mark.parametrize("char", ["\u2028", "\u0085"])
def test_sse_keeps_unicode_line_separators_inside_json(char):
    payload = "".join(
        f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
        for frame in (
            {"type": "textResponseChunk", "textResponse": f"a{char}b"},
            {"type": "finalizeResponseStream", "close": True},
        )
    )

    def handler(request: httpx.Request) -> httpx.Response:
        # One byte per network chunk also covers a CRLF split across two chunks.
        chunks = (bytes([b]) for b in payload.replace("\n", "\r\n").encode())
        return httpx.Response(200, content=chunks, headers={"content-type": "text/event-stream"})

    with _make_client(handler) as client:
        assert client.stream_chat("kb", "q").text == f"a{char}b"
