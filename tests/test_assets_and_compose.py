from pathlib import Path
import yaml


def test_docker_compose_is_single_container_pinned_loopback_and_least_privilege():
    compose_path = Path("docker-compose.yml")
    assert compose_path.is_file()
    raw = compose_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)

    services = data.get("services", {})
    assert list(services.keys()) == ["anythingllm"]

    svc = services["anythingllm"]
    image = str(svc.get("image", ""))
    assert image.startswith("mintplexlabs/anythingllm:")
    assert ":latest" not in image
    assert "1.21.0" in image

    ports = [str(p) for p in svc.get("ports", [])]
    assert ports == ["127.0.0.1:3001:3001"]

    volumes = [str(v) for v in svc.get("volumes", [])]
    assert any("/app/server/storage" in v for v in volumes)
    assert any("/app/server/.env" in v for v in volumes)

    env = svc.get("environment", {})
    if isinstance(env, list):
        env_text = "\n".join(str(x) for x in env)
        assert "STORAGE_DIR=/app/server/storage" in env_text
    else:
        assert env.get("STORAGE_DIR") == "/app/server/storage"

    # The image's files belong to 1000:1000, so the user must not vary with the host
    assert svc.get("user") == "1000:1000"

    # Least privilege: SYS_ADMIN must NOT be enabled by default
    assert "cap_add" not in svc
    assert "healthcheck" in svc
    assert "0.0.0.0" not in raw
    assert "sk-" not in raw


def test_aurora_robotics_sample_docs_exist_and_are_non_empty():
    docs_dir = Path("data/docs")
    expected = {
        "safety_protocol.md": "EST-01",
        "firmware_release.md": "BOOT-204",
        "battery_maintenance.md": "BMS-410",
        "warranty_sla.md": "RMA-PRO",
    }
    for name, marker in expected.items():
        path = docs_dir / name
        assert path.is_file(), f"Missing sample doc: {name}"
        text = path.read_text(encoding="utf-8")
        assert marker in text
        assert len(text) > 250
