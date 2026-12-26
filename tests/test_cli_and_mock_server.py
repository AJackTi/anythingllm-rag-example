import socket
import pytest

from anythingllm_rag.cli import main
from anythingllm_rag.client import AnythingLLMAPIError, AnythingLLMClient
from anythingllm_rag.config import Settings
from anythingllm_rag.mock_server import MockAnythingLLMServer


def test_mock_server_binds_strictly_loopback_and_closes_on_exception():
    captured_port = 0
    with pytest.raises(RuntimeError, match="boom"):
        with MockAnythingLLMServer() as srv:
            assert srv.host == "127.0.0.1"
            assert srv.base_url.startswith("http://127.0.0.1:")
            captured_port = srv.port
            raise RuntimeError("boom")

    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", captured_port), timeout=1)


def test_cli_demo_offline_and_subcommands_end_to_end(monkeypatch, tmp_path, capsys):
    for key in [
        "RAG_ENV_FILE",
        "ANYTHINGLLM_BASE_URL",
        "ANYTHINGLLM_API_KEY",
        "ANYTHINGLLM_WORKSPACE_SLUG",
        "ANYTHINGLLM_DOCS_DIR",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / ".env.missing"))

    # Full 8-step offline demo runs cleanly without Docker
    assert main(["demo-offline"]) == 0
    demo_out = capsys.readouterr().out
    assert "online" in demo_out.lower()
    assert "safety_protocol.md" in demo_out
    assert "EST-01" in demo_out or "12 kg" in demo_out
    assert "[PINNED context active: safety_protocol.md]" in demo_out

    with MockAnythingLLMServer() as srv:
        monkeypatch.setenv("ANYTHINGLLM_BASE_URL", srv.base_url)
        monkeypatch.setenv("ANYTHINGLLM_API_KEY", "demo-key")
        monkeypatch.setenv("ANYTHINGLLM_WORKSPACE_SLUG", srv.default_slug)

        assert main(["ping"]) == 0
        assert "online" in capsys.readouterr().out.lower()

        assert main(["auth"]) == 0
        assert "authenticated" in capsys.readouterr().out.lower()

        assert main(["workspaces"]) == 0
        assert srv.default_slug in capsys.readouterr().out

        assert main(["upload", "--embed"]) == 0
        up_out = capsys.readouterr().out
        assert "safety_protocol.md" in up_out

        # Pin safety_protocol.md
        doc_path = next(d for d in srv.state.uploaded_docs if "safety_protocol.md" in d)
        assert main(["pin", "--doc-path", doc_path, "--status", "true"]) == 0
        capsys.readouterr()

        assert main(["search", "BMS-410 battery fault", "--top-n", "3"]) == 0
        assert "battery_maintenance.md" in capsys.readouterr().out

        # Query mode refuses out-of-scope, answers in-scope
        assert main(["ask", "What is the max payload and E-STOP code?", "--mode", "query", "--stream"]) == 0
        ans_in = capsys.readouterr().out
        assert "12 kg" in ans_in or "EST-01" in ans_in

        # Refusal needs the doc unpinned AND a session without earlier sources
        out_of_scope = ["ask", "Who won the 1998 World Cup?", "--mode", "query"]
        assert main([*out_of_scope, "--session-id", "pinned"]) == 0
        assert "no relevant" not in capsys.readouterr().out.lower()
        assert main(["pin", "--doc-path", doc_path, "--status", "false"]) == 0
        capsys.readouterr()
        assert main(out_of_scope) == 0
        assert "no relevant" not in capsys.readouterr().out.lower()
        assert main([*out_of_scope, "--session-id", "fresh"]) == 0
        assert "no relevant" in capsys.readouterr().out.lower()

        assert main(["history"]) == 0
        assert "user" in capsys.readouterr().out.lower()

        assert main(["threads", "create", "--name", "Safety Audit"]) == 0
        assert "Safety Audit" in capsys.readouterr().out

        thread_slug = next(iter(srv.state.threads[srv.default_slug]))
        assert main(["threads", "delete", "--thread-slug", thread_slug]) == 0
        capsys.readouterr()

        # Oversized Content-Length returns single clean 413 response
        with socket.create_connection((srv.host, srv.port), timeout=5) as sock:
            sock.sendall(
                b"POST /api/v1/workspace/aurora-robotics-kb/vector-search HTTP/1.0\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 20971520\r\n\r\n"
            )
            chunks = []
            while True:
                part = sock.recv(4096)
                if not part:
                    break
                chunks.append(part)
            raw_resp = b"".join(chunks)
        assert raw_resp.startswith(b"HTTP/1.0 413")
        assert raw_resp.count(b"HTTP/1.0 ") == 1

        # Validation failures
        assert main(["ask", "   "]) != 0
        assert "empty" in capsys.readouterr().err.lower()


def _client(srv, docs, api_key="demo-key"):
    return AnythingLLMClient(Settings(base_url=srv.base_url, api_key=api_key, docs_dir=docs))


def test_sync_skips_unchanged_replaces_changed_and_keeps_pin(tmp_path):
    (tmp_path / "sub").mkdir()
    doc = tmp_path / "policy.md"
    same_name = tmp_path / "sub" / "policy.md"
    doc.write_text("Payload limit is 12 kg.", encoding="utf-8")
    same_name.write_text("Battery limit is 48 V.", encoding="utf-8")

    with MockAnythingLLMServer() as srv, _client(srv, tmp_path) as client:
        slug = srv.default_slug
        manual = client.upload_files([doc])[0].location
        client.update_embeddings(slug, adds=[manual])

        first = client.sync_files(slug, [doc, same_name])
        assert [d.status for d in first] == ["added", "added"]
        again = client.sync_files(slug, [doc, same_name])
        assert [d.status for d in again] == ["unchanged", "unchanged"]
        assert [d.location for d in again] == [d.location for d in first]

        client.update_pin(slug, first[0].location, pinned=True)
        doc.write_text("Payload limit is 15 kg.", encoding="utf-8")
        updated = client.sync_files(slug, [doc])[0]
        assert updated.status == "updated"

        docs = {d["docpath"]: d["pinned"] for d in client.get_workspace(slug).documents}
        assert docs == {manual: False, first[1].location: False, updated.location: True}


def test_sync_keeps_same_named_files_from_different_folders(tmp_path):
    folders = [tmp_path / "a", tmp_path / "b"]
    with MockAnythingLLMServer() as srv, _client(srv, tmp_path) as client:
        slug = srv.default_slug
        for folder in folders:
            folder.mkdir()
            (folder / "README.md").write_text(f"Team {folder.name}", encoding="utf-8")
            synced = client.sync_files(slug, [folder / "README.md"], base_dir=folder)
            assert [d.status for d in synced] == ["added"]
        assert len(client.get_workspace(slug).documents) == 2
        again = client.sync_files(slug, [folders[0] / "README.md"], base_dir=folders[0])
        assert [d.status for d in again] == ["unchanged"]


def test_cli_embed_reports_failure(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / ".env.missing"))
    monkeypatch.setenv("ANYTHINGLLM_API_KEY", "demo-key")
    with MockAnythingLLMServer() as srv:
        monkeypatch.setenv("ANYTHINGLLM_BASE_URL", srv.base_url)
        monkeypatch.setenv("ANYTHINGLLM_WORKSPACE_SLUG", srv.default_slug)
        assert main(["embed", "--add", "custom-documents/bogus.json"]) == 1
        assert "not embedded: custom-documents/bogus.json" in capsys.readouterr().err
        assert main(["embed"]) == 1
        assert "at least one" in capsys.readouterr().err


def test_mock_rejects_what_the_real_server_rejects(tmp_path):
    with MockAnythingLLMServer() as srv:
        with _client(srv, tmp_path, api_key=None) as anonymous:
            assert anonymous.ping() is True
            with pytest.raises(AnythingLLMAPIError, match="403.*No valid api key"):
                anonymous.check_auth()

        with _client(srv, tmp_path) as client:
            with pytest.raises(AnythingLLMAPIError, match="404.*Workspace does not exist"):
                client.chat("ghost", "hi")
            with pytest.raises(AnythingLLMAPIError, match="404.*thread does not exist"):
                client.chat(srv.default_slug, "hi", thread_slug="ghost")

            one, two = client.create_workspace("Dup"), client.create_workspace("Dup")
            assert one.slug == "dup" and two.slug.startswith("dup-")
            assert len(client.list_workspaces()) == 3

            client.chat("dup", "default question", mode="chat")
            client.chat("dup", "session question", mode="chat", session_id="s1")
            assert [h.content for h in client.get_chats("dup")][0::2] == ["default question"]
            session = client.get_chats("dup", api_session_id="s1")
            assert [h.content for h in session][0::2] == ["session question"]


def test_history_limit_keeps_newest_turns_in_order(tmp_path):
    with MockAnythingLLMServer() as srv, _client(srv, tmp_path) as client:
        for n in range(4):
            client.chat(srv.default_slug, f"q{n}", mode="automatic")
        history = client.get_chats(srv.default_slug, limit=2)
        assert [h.role for h in history] == ["user", "assistant"] * 2
        assert [h.content for h in history][0::2] == ["q2", "q3"]


def test_loopback_ignores_proxy_and_demo_accepts_custom_docs(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / ".env.missing"))
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    (tmp_path / "notes.md").write_text("Hello world", encoding="utf-8")
    assert main(["demo-offline", "--docs-dir", str(tmp_path)]) == 0
    assert "[8/8]" in capsys.readouterr().out


def test_cli_strips_escapes_warns_on_plain_http_and_rejects_unused_slug(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / ".env.missing"))
    monkeypatch.setenv("ANYTHINGLLM_API_KEY", "demo-key")
    with MockAnythingLLMServer() as srv:
        monkeypatch.setenv("ANYTHINGLLM_BASE_URL", srv.base_url)
        for extra in ([], ["--stream"]):
            args = ["ask", "\x1b]0;title\x07hello", "--mode", "chat", "--slug", srv.default_slug]
            assert main([*args, *extra]) == 0
            captured = capsys.readouterr()
            assert "hello" in captured.out and "\x1b" not in captured.out
            assert captured.err == ""

        assert main(["upload", "--slug", srv.default_slug]) == 1
        assert "--embed" in capsys.readouterr().err

    monkeypatch.setattr(AnythingLLMClient, "ping", lambda self: True)
    monkeypatch.setenv("ANYTHINGLLM_BASE_URL", "http://rag.example.com")
    assert main(["ping"]) == 0
    assert "unencrypted" in capsys.readouterr().err

    def interrupt(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(AnythingLLMClient, "ping", interrupt)
    assert main(["ping"]) == 130
