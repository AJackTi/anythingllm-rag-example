import socket
import pytest

from anythingllm_rag.cli import main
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
    assert "PINNED" in demo_out or "pin" in demo_out.lower()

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

        assert main(["ask", "Who won the 1998 World Cup?", "--mode", "query"]) == 0
        ans_out = capsys.readouterr().out
        assert "no relevant" in ans_out.lower() or "cannot answer" in ans_out.lower()

        assert main(["history"]) == 0
        assert "user" in capsys.readouterr().out.lower()

        assert main(["threads", "create", "--name", "Safety Audit"]) == 0
        assert "safety-audit" in capsys.readouterr().out

        assert main(["threads", "delete", "--thread-slug", "safety-audit"]) == 0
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
