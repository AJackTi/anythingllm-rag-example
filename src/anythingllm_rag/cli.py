"""Command-line interface for anythingllm-rag-example."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from anythingllm_rag.client import AnythingLLMAPIError, AnythingLLMClient, is_loopback
from anythingllm_rag.config import ConfigError, Settings, load_settings
from anythingllm_rag.files import UnsafePathError, collect_safe_files, resolve_safe_file
from anythingllm_rag.mock_server import MockAnythingLLMServer


# Control characters except tab and newline. Documents, model output and server errors
# are untrusted, and escape sequences in them could rewrite the terminal.
_CONTROL_CHARS = {c: None for c in (*range(32), *range(127, 160)) if c not in (9, 10)}


def _print(text: str = "", **kwargs: Any) -> None:
    print(text.translate(_CONTROL_CHARS), **kwargs)


def _warn_if_key_sent_in_clear(settings: Settings) -> None:
    url = urlparse(settings.base_url)
    if settings.api_key and url.scheme == "http" and not is_loopback(url.hostname or ""):
        _print(
            f"Warning: the API key is sent unencrypted to {url.hostname}. Use https:// outside a trusted network.",
            file=sys.stderr,
        )


def _preview(text: str, limit: int = 120) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + "..."


def _require_slug(cli_val: str | None, env_val: str | None) -> str:
    val = (cli_val if cli_val is not None else env_val or "").strip()
    if not val:
        raise ValueError("Missing workspace slug. Pass --slug or set ANYTHINGLLM_WORKSPACE_SLUG in .env.")
    return val


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anythingllm-rag",
        description="CLI for AnythingLLM v1.21.0 Workspace RAG, LanceDB Vector Search & Developer REST/SSE API.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ping", help="Check AnythingLLM server status via GET /api/ping.")
    sub.add_parser("auth", help="Verify API key and scopes via GET /api/v1/auth.")

    p_ws = sub.add_parser("workspaces", help="List workspaces or inspect one by --slug.")
    p_ws.add_argument("--slug", type=str, default=None)

    p_new = sub.add_parser("create-workspace", help="Create an isolated RAG workspace.")
    p_new.add_argument("--name", type=str, required=True)
    p_new.add_argument("--mode", choices=["query", "chat", "automatic"], default="query")
    p_new.add_argument("--similarity-threshold", type=float, default=0.25)
    p_new.add_argument("--top-n", type=int, default=4)

    p_up = sub.add_parser("upload", help="Upload documents into AnythingLLM Document Library (and optionally embed).")
    p_up.add_argument("--docs-dir", type=Path, default=None)
    p_up.add_argument("--file", type=Path, action="append", default=None)
    p_up.add_argument("--slug", type=str, default=None)
    p_up.add_argument("--embed", action="store_true", help="Embed into --slug, skipping unchanged files and replacing changed ones.")

    p_emb = sub.add_parser("embed", help="Add or delete document locations in a workspace vector store.")
    p_emb.add_argument("--slug", type=str, default=None)
    p_emb.add_argument("--add", action="append", default=[])
    p_emb.add_argument("--delete", action="append", default=[])

    p_pin = sub.add_parser("pin", help="Pin or unpin a full document into a workspace prompt context.")
    p_pin.add_argument("--slug", type=str, default=None)
    p_pin.add_argument("--doc-path", type=str, required=True)
    p_pin.add_argument("--status", choices=["true", "false"], required=True)

    p_search = sub.add_parser("search", help="Run raw vector search without invoking an LLM.")
    p_search.add_argument("query", type=str)
    p_search.add_argument("--slug", type=str, default=None)
    p_search.add_argument("--top-n", type=int, default=4)
    p_search.add_argument("--threshold", type=float, default=None)

    p_ask = sub.add_parser("ask", help="Ask a workspace or thread in strict `query`, hybrid `chat` or agentic `automatic` mode.")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--slug", type=str, default=None)
    p_ask.add_argument("--mode", choices=["query", "chat", "automatic"], default="query")
    p_ask.add_argument("--session-id", type=str, default=None)
    p_ask.add_argument("--thread-slug", type=str, default=None)
    p_ask.add_argument("--stream", action="store_true")

    p_hist = sub.add_parser("history", help="Inspect workspace or thread chat history.")
    p_hist.add_argument("--slug", type=str, default=None)
    p_hist.add_argument("--session-id", type=str, default=None)
    p_hist.add_argument("--thread-slug", type=str, default=None)
    p_hist.add_argument("--limit", type=int, default=100, help="Most recent turns to show (ignored for threads).")

    p_thr = sub.add_parser("threads", help="Create or delete isolated conversation threads.")
    thr_sub = p_thr.add_subparsers(dest="thread_action", required=True)
    p_thr_new = thr_sub.add_parser("create")
    p_thr_new.add_argument("--slug", type=str, default=None)
    p_thr_new.add_argument("--name", type=str, required=True)
    p_thr_del = thr_sub.add_parser("delete")
    p_thr_del.add_argument("--slug", type=str, default=None)
    p_thr_del.add_argument("--thread-slug", type=str, required=True)

    p_demo = sub.add_parser("demo-offline", help="Run full 8-step AnythingLLM RAG demo offline (loopback mock).")
    p_demo.add_argument("--docs-dir", type=Path, default=None)

    return parser


def _run_demo_offline(docs_dir: Path, max_upload_bytes: int) -> int:
    files = collect_safe_files(docs_dir, max_bytes=max_upload_bytes)
    with MockAnythingLLMServer() as server:
        settings = Settings(
            base_url=server.base_url,
            api_key="offline-demo-key",
            workspace_slug=server.default_slug,
            docs_dir=docs_dir,
            max_upload_bytes=max_upload_bytes,
        )
        with AnythingLLMClient(settings) as client:
            online = client.ping()
            auth = client.check_auth()
            _print(f"[1/8] Ping ({server.base_url}) -> online={online} | Auth scopes={auth.scopes}")

            ws_list = client.list_workspaces()
            slug = ws_list[0].slug
            _print(f"[2/8] Workspaces -> {len(ws_list)} workspace(s): {slug} (mode={ws_list[0].chat_mode})")

            uploaded = client.upload_files(files, base_dir=docs_dir)
            locations = [u.location for u in uploaded]
            client.update_embeddings(slug, adds=locations)
            _print(f"[3/8] Uploaded & Embedded {len(uploaded)} doc(s) -> {[u.title for u in uploaded]}")

            safety_loc = next(
                (u.location for u in uploaded if "safety_protocol.md" in u.title), locations[0]
            )
            pin_msg = client.update_pin(slug, safety_loc, pinned=True)
            _print(f"[4/8] Document Pinning -> {safety_loc} ({pin_msg})")

            hits = client.vector_search(slug, "BMS-410 cell imbalance battery", top_n=3, score_threshold=0.2)
            _print(f"[5/8] Raw Vector Search -> {len(hits)} hit(s):")
            for h in hits[:2]:
                _print(f"      - {h.metadata.get('title', 'unknown')} (score={h.score:.2f}): {_preview(h.text, 95)}")

            _print("[6/8] Strict Query Mode (SSE Streaming) ->")
            _print("      Answer: ", end="", flush=True)
            res = client.stream_chat(
                slug,
                "What is the EST-01 E-STOP response time and maximum payload?",
                mode="query",
                session_id="demo-s1",
                on_token=lambda tok: _print(tok, end="", flush=True),
            )
            _print()
            for src in res.sources[:3]:
                _print(f"      Source: {src.title} -> {_preview(src.chunk, 80)}")

            # Pinned docs and sources from earlier chats in a session both count as context,
            # so strict refusal needs the doc unpinned and a session with no history.
            client.update_pin(slug, safety_loc, pinned=False)
            refusal = client.chat(slug, "Who won the 1998 FIFA World Cup?", mode="query", session_id="demo-s2")
            _print(f"[7/8] Out-of-Scope Strict Query Refusal (unpinned, new session) -> {refusal.text}")

            thread = client.create_thread(slug, name="OTA Rollback Thread")
            t_res = client.chat(slug, "How do I fix BOOT-204?", mode="query", thread_slug=thread.slug)
            t_hist = client.get_chats(slug, thread_slug=thread.slug)
            client.delete_thread(slug, thread.slug)
            _print(f"[8/8] Isolated Thread '{thread.slug}' -> {len(t_hist)} message(s), answer={_preview(t_res.text, 85)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        if args.command == "demo-offline":
            docs_dir = args.docs_dir or settings.docs_dir
            return _run_demo_offline(docs_dir, settings.max_upload_bytes)

        _warn_if_key_sent_in_clear(settings)
        with AnythingLLMClient(settings) as client:
            if args.command == "ping":
                _print(f"online={client.ping()}")
                return 0

            if args.command == "auth":
                status = client.check_auth()
                _print(f"authenticated={status.authenticated} scopes={status.scopes}")
                return 0

            if args.command == "workspaces":
                if args.slug:
                    ws = client.get_workspace(args.slug)
                    _print(f"{ws.slug} ({ws.name}) | mode={ws.chat_mode} | docs={len(ws.documents)}")
                else:
                    for ws in client.list_workspaces():
                        _print(f"- {ws.slug} | {ws.name} | mode={ws.chat_mode} | topN={ws.top_n}")
                return 0

            if args.command == "create-workspace":
                ws = client.create_workspace(
                    args.name,
                    chat_mode=args.mode,
                    similarity_threshold=args.similarity_threshold,
                    top_n=args.top_n,
                )
                _print(f"Created workspace: slug={ws.slug} (id={ws.id}, mode={ws.chat_mode})")
                return 0

            if args.command == "upload":
                if args.slug and not args.embed:
                    raise ValueError("--slug needs --embed. Without it, files only go to the shared library.")
                docs_dir = args.docs_dir or settings.docs_dir
                if args.file:
                    paths = [resolve_safe_file(p, docs_dir, max_bytes=settings.max_upload_bytes) for p in args.file]
                else:
                    paths = collect_safe_files(docs_dir, max_bytes=settings.max_upload_bytes)
                if args.embed:
                    slug = _require_slug(args.slug, settings.workspace_slug)
                    for s in client.sync_files(slug, paths, base_dir=docs_dir):
                        _print(f"- {s.title} -> {s.location} ({s.status})")
                    return 0
                docs = client.upload_files(paths, base_dir=docs_dir)
                for d in docs:
                    _print(f"- {d.title} -> {d.location} (words={d.word_count})")
                return 0

            if args.command == "embed":
                slug = _require_slug(args.slug, settings.workspace_slug)
                ws = client.update_embeddings(slug, adds=args.add, deletes=args.delete)
                _print(f"Updated embeddings on '{ws.slug}': {len(ws.documents)} document(s).")
                return 0

            if args.command == "pin":
                slug = _require_slug(args.slug, settings.workspace_slug)
                msg = client.update_pin(slug, args.doc_path, pinned=(args.status == "true"))
                _print(msg)
                return 0

            if args.command == "search":
                slug = _require_slug(args.slug, settings.workspace_slug)
                hits = client.vector_search(
                    slug, args.query, top_n=args.top_n, score_threshold=args.threshold
                )
                for idx, h in enumerate(hits, start=1):
                    _print(f"[{idx}] {h.metadata.get('title', 'unknown')} (score={h.score:.3f}): {_preview(h.text, 140)}")
                return 0

            if args.command == "ask":
                slug = _require_slug(args.slug, settings.workspace_slug)
                if args.stream:
                    res = client.stream_chat(
                        slug,
                        args.question,
                        mode=args.mode,
                        session_id=args.session_id,
                        thread_slug=args.thread_slug,
                        on_token=lambda tok: _print(tok, end="", flush=True),
                    )
                    _print()
                else:
                    res = client.chat(
                        slug,
                        args.question,
                        mode=args.mode,
                        session_id=args.session_id,
                        thread_slug=args.thread_slug,
                    )
                    _print(res.text)
                if res.sources:
                    _print("Sources:")
                    for src in res.sources:
                        _print(f"- {src.title}: {_preview(src.chunk, 100)}")
                return 0

            if args.command == "history":
                slug = _require_slug(args.slug, settings.workspace_slug)
                entries = client.get_chats(
                    slug,
                    api_session_id=args.session_id,
                    thread_slug=args.thread_slug,
                    limit=args.limit,
                )
                for e in entries:
                    _print(f"- [{e.role}] {_preview(e.content, 160)}")
                return 0

            if args.command == "threads":
                slug = _require_slug(args.slug, settings.workspace_slug)
                if args.thread_action == "create":
                    thr = client.create_thread(slug, name=args.name)
                    _print(f"Created thread: {thr.slug} ({thr.name})")
                    return 0
                if args.thread_action == "delete":
                    client.delete_thread(slug, args.thread_slug)
                    _print(f"Deleted thread: {args.thread_slug}")
                    return 0

    except (ConfigError, UnsafePathError, AnythingLLMAPIError, OSError, ValueError) as exc:
        _print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        _print("\nInterrupted.", file=sys.stderr)
        return 130
    return 0
