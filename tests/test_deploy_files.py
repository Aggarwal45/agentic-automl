"""Phase 11: the deployment files keep their promises (no Docker needed to check this)."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def compose() -> dict:
    return yaml.safe_load(text("docker-compose.yml"))


def test_streamlit_cloud_installs_libgomp_for_lightgbm():
    assert "libgomp1" in text("packages.txt").split()


def test_the_docker_build_never_gets_secrets_data_or_runs():
    ignored = text(".dockerignore").splitlines()
    for entry in [".env", ".env.*", "data/", "artifacts/", ".venv*", ".git", ".pytest_cache/"]:
        assert entry in ignored, f"{entry} is missing from .dockerignore"
    assert ".ruff_cache/" in ignored and "**/__pycache__" in ignored


def test_the_dockerfile_is_slim_locked_and_not_root():
    docker = text("Dockerfile")
    lines = [line.strip() for line in docker.splitlines() if not line.strip().startswith("#")]
    code = "\n".join(lines)
    assert lines[0] == "FROM python:3.12-slim"
    assert "libgomp1" in code
    assert "uv sync --locked --no-dev --no-install-project" in code
    assert "uv sync --locked --no-dev" in code
    assert "USER app" in code and "useradd" in code
    assert ".env" not in code  # keys come at runtime, never into the image
    assert "COPY . " not in code  # only the folders the app needs
    assert "autogluon" not in code.lower()


def test_compose_has_three_services_from_one_image_and_one_volume():
    found = compose()
    services = found["services"]
    assert set(services) == {"api", "worker", "ui"}
    assert {s["image"] for s in services.values()} == {"agentic-automl:local"}
    for service in services.values():
        assert service["volumes"] == ["automl-data:/app/artifacts"]
        assert service["env_file"] == [{"path": ".env", "required": False}]
    assert list(found["volumes"]) == ["automl-data"]


def test_only_the_ui_is_published_and_only_on_this_computer():
    services = compose()["services"]
    assert "ports" not in services["api"] and "ports" not in services["worker"]
    assert services["ui"]["ports"] == ["127.0.0.1:8501:8501"]
    assert services["ui"]["environment"]["API_URL"] == "http://api:8000"
    assert services["ui"]["environment"]["APP_MODE"] == "local"


def test_the_api_has_a_health_check_on_health():
    api = compose()["services"]["api"]
    assert "http://127.0.0.1:8000/health" in " ".join(api["healthcheck"]["test"])
    for name in ("worker", "ui"):
        depends = compose()["services"][name]["depends_on"]
        assert depends["api"]["condition"] == "service_healthy"


def test_ci_runs_lint_tests_and_the_image_build_without_keys_or_push():
    workflow = text(".github/workflows/ci.yml")
    found = yaml.safe_load(workflow)
    assert found[True] == "push"  # YAML reads the key "on" as True
    assert found["permissions"] == {"contents": "read"}
    steps = " ".join(step.get("run", "") for job in found["jobs"].values() for step in job["steps"])
    for command in [
        "uv sync --locked",
        "ruff check",
        "ruff format --check",
        "pytest",
        "docker build",
    ]:
        assert command in steps
    assert "secrets." not in workflow and "docker push" not in workflow
    assert "docker/login" not in workflow


def test_setup_uv_is_pinned_to_a_full_version():
    """Bug found in the first CI run: "Unable to resolve action astral-sh/setup-uv@v10".
    setup-uv publishes major tags only up to v7; newer releases exist only as full
    versions (v10.4.2), so the workflow must name one."""
    found = yaml.safe_load(text(".github/workflows/ci.yml"))
    uses = [
        step["uses"] for job in found["jobs"].values() for step in job["steps"] if "uses" in step
    ]
    setup_uv = [u for u in uses if u.startswith("astral-sh/setup-uv@")]
    assert setup_uv, "the workflow must install uv with astral-sh/setup-uv"
    for ref in setup_uv:
        assert re.fullmatch(r"astral-sh/setup-uv@v\d+\.\d+\.\d+", ref), ref
