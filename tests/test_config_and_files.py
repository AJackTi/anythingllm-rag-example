import os
from pathlib import Path

import pytest

from anythingllm_rag.config import ConfigError, Settings, load_settings
from anythingllm_rag.files import (
    UnsafePathError,
    collect_safe_files,
    mime_type_for,
    resolve_safe_file,
)


def test_load_settings_defaults_and_non_mutating_dotenv(monkeypatch, tmp_path):
    for key in [
        "RAG_ENV_FILE",
        "ANYTHINGLLM_BASE_URL",
        "ANYTHINGLLM_API_KEY",
        "ANYTHINGLLM_WORKSPACE_SLUG",
        "ANYTHINGLLM_DOCS_DIR",
        "ANYTHINGLLM_TIMEOUT_SECONDS",
        "ANYTHINGLLM_MAX_UPLOAD_MB",
    ]:
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "ANYTHINGLLM_BASE_URL=http://127.0.0.1:3001/\nANYTHINGLLM_TIMEOUT_SECONDS=45\n",
        encoding="utf-8",
    )
    settings = load_settings(env_file=env_file)
    assert settings.base_url == "http://127.0.0.1:3001"
    assert settings.timeout_seconds == 45.0
    assert settings.api_key is None
    assert settings.max_upload_bytes == 10 * 1024 * 1024
    assert "ANYTHINGLLM_TIMEOUT_SECONDS" not in os.environ

    example = load_settings(env_file=Path(".env.example"))
    assert example.api_key is None


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("ANYTHINGLLM_BASE_URL", "ftp://127.0.0.1:3001", "ANYTHINGLLM_BASE_URL"),
        ("ANYTHINGLLM_BASE_URL", "not-a-url", "ANYTHINGLLM_BASE_URL"),
        ("ANYTHINGLLM_BASE_URL", "http://127.0.0.1:abc", "ANYTHINGLLM_BASE_URL"),
        ("ANYTHINGLLM_BASE_URL", "http://127.0.0.1:99999", "ANYTHINGLLM_BASE_URL"),
        ("ANYTHINGLLM_TIMEOUT_SECONDS", "0", "ANYTHINGLLM_TIMEOUT_SECONDS"),
        ("ANYTHINGLLM_TIMEOUT_SECONDS", "nan", "ANYTHINGLLM_TIMEOUT_SECONDS"),
        ("ANYTHINGLLM_TIMEOUT_SECONDS", "inf", "ANYTHINGLLM_TIMEOUT_SECONDS"),
        ("ANYTHINGLLM_MAX_UPLOAD_MB", "0", "ANYTHINGLLM_MAX_UPLOAD_MB"),
    ],
)
def test_load_settings_rejects_invalid_values(monkeypatch, tmp_path, key, value, match):
    monkeypatch.setenv(key, value)
    with pytest.raises(ConfigError, match=match):
        load_settings(env_file=tmp_path / ".env.missing")


def test_api_key_never_appears_in_repr_or_validation_error():
    assert "secret" not in repr(Settings(api_key="secret-key"))
    for bad in ("secret key", "secret\nkey", "secret-ké"):
        with pytest.raises(ConfigError, match="ANYTHINGLLM_API_KEY") as exc_info:
            Settings(api_key=bad)
        assert "secret" not in str(exc_info.value)


def test_file_safety_guards_traversal_symlinks_loops_size_and_mime(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("SECRET", encoding="utf-8")

    with pytest.raises(UnsafePathError):
        resolve_safe_file(docs / ".." / "outside.md", docs, max_bytes=1024)

    ok = docs / "safety.md"
    ok.write_text("# Safety\nE-STOP EST-01.\n", encoding="utf-8")
    (docs / "alias.md").symlink_to(ok)
    hidden = docs / ".hidden.md"
    hidden.write_text("HIDDEN", encoding="utf-8")
    (docs / "link_hidden.md").symlink_to(hidden)
    binary = docs / "raw.bin"
    binary.write_bytes(b"\x00\x01\x02")
    (docs / "link_bin.md").symlink_to(binary)

    files = collect_safe_files(docs, max_bytes=1024)
    assert [f.name for f in files] == ["safety.md"]
    assert mime_type_for(ok) == "text/markdown"
    assert mime_type_for(docs / "notes.txt") == "text/plain"
    assert mime_type_for(docs / "spec.pdf") == "application/pdf"

    # Oversized rejected
    big = docs / "big.txt"
    big.write_text("x" * 2048, encoding="utf-8")
    with pytest.raises(UnsafePathError, match="size"):
        resolve_safe_file(big, docs, max_bytes=1024)
    big.unlink()

    # Symlink loop raises UnsafePathError cleanly in both resolve_safe_file and collect_safe_files
    loop_a = docs / "loop_a.md"
    loop_b = docs / "loop_b.md"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(UnsafePathError, match="symlink"):
        resolve_safe_file(loop_a, docs, max_bytes=1024)
    with pytest.raises(UnsafePathError, match="symlink"):
        collect_safe_files(docs, max_bytes=1024)
    loop_a.unlink()
    loop_b.unlink()

    # External symlink rejected
    (docs / "escape.md").symlink_to(outside)
    with pytest.raises(UnsafePathError):
        collect_safe_files(docs, max_bytes=1024)
