"""The deployment files must not undo the security work: no default secrets, no root, no secrets in git or in the image."""
import re
from pathlib import Path

import yaml

COMPOSE = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
OVERRIDE = yaml.safe_load(Path("docker-compose.secrets.yml").read_text(encoding="utf-8"))
SECRET_ENV = ("GATEWAY_ADMIN_KEY", "GATEWAY_KEY_PEPPER", "METRICS_TOKEN")


def lines(path):
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]


def test_compose_keeps_local_demos_keyless_and_never_ships_a_default_secret():
    env = COMPOSE["services"]["app"]["environment"]
    assert env["AUTH_MODE"] == "${AUTH_MODE:-off}"                                  # opting in is deliberate: README explains how
    for name in SECRET_ENV:
        assert env[name] == f"${{{name}:-}}", name                                  # the default is EMPTY: nothing to leak from the repo


def test_audit_survives_the_container_and_the_app_container_is_hardened():
    app = COMPOSE["services"]["app"]
    assert "audit-data:/srv/data/audit" in app["volumes"] and "audit-data" in COMPOSE["volumes"]
    assert app["environment"]["AUDIT_LOG_PATH"].endswith("/srv/data/audit/audit.jsonl}")
    assert app["cap_drop"] == ["ALL"] and "no-new-privileges:true" in app["security_opt"]
    assert "/srv/data/audit" in Path("Dockerfile").read_text(encoding="utf-8")      # the directory the volume covers exists and is owned by the app user


def test_the_image_runs_as_a_non_root_user_with_read_only_code():
    text = lines("Dockerfile")
    user = next(i for i, ln in enumerate(text) if ln.startswith("USER "))
    assert text[user] == "USER gateway" and "uid 10001" in " ".join(text)
    assert max(i for i, ln in enumerate(text) if ln.startswith("RUN pip install")) < user    # packages are installed as root ...
    assert user < next(i for i, ln in enumerate(text) if ln.startswith("COPY app"))          # ... and the code is copied root-owned: not writable by the app
    assert not any(ln.startswith("COPY --chown") for ln in text)
    assert user < next(i for i, ln in enumerate(text) if ln.startswith("CMD"))


def test_secrets_stay_out_of_git_and_out_of_the_docker_build_context():
    for ignore in (".gitignore", ".dockerignore"):
        entries = set(lines(ignore))
        assert ".env" in entries and "secrets/" in entries, ignore
    assert "config/routing.local.yaml" in lines(".gitignore")                       # the personal allow-list stays personal (existing rule)


def test_the_secrets_override_wires_every_file_and_keeps_the_values_out_of_the_environment():
    app = OVERRIDE["services"]["app"]
    declared = set(OVERRIDE["secrets"])
    assert set(app["secrets"]) == declared == {"gateway_admin_key", "gateway_key_pepper", "metrics_token"}
    for name in SECRET_ENV:
        assert app["environment"][name] == ""                                       # blank: the file is the only source
        assert app["environment"][f"{name}_FILE"].startswith("/run/secrets/")
    for secret in OVERRIDE["secrets"].values():
        assert secret["file"].startswith("./secrets/")                              # a git-ignored folder, never a tracked file
    mounts = OVERRIDE["services"]["prometheus"]["volumes"]
    assert any(m.endswith(":/etc/prometheus/metrics_token:ro") for m in mounts)


def test_prometheus_scrapes_the_same_targets_with_a_token_read_from_a_file():
    plain = yaml.safe_load(Path("dashboards/prometheus/prometheus.yml").read_text(encoding="utf-8"))
    auth = yaml.safe_load(Path("dashboards/prometheus/prometheus.auth.yml").read_text(encoding="utf-8"))
    jobs = lambda cfg: {j["job_name"]: j.get("static_configs") for j in cfg["scrape_configs"]}   # noqa: E731
    assert jobs(plain) == jobs(auth)
    gateway = next(j for j in auth["scrape_configs"] if j["job_name"] == "llm-gateway")
    assert gateway["authorization"] == {"type": "Bearer", "credentials_file": "/etc/prometheus/metrics_token"}
    assert "credentials:" not in Path("dashboards/prometheus/prometheus.auth.yml").read_text(encoding="utf-8").replace("credentials_file", "")


def test_the_env_example_documents_the_security_settings_without_enabling_or_filling_any():
    text = Path(".env.example").read_text(encoding="utf-8")
    for name in ("AUTH_MODE", "GATEWAY_ADMIN_KEY", "GATEWAY_KEY_PEPPER", "METRICS_TOKEN", "AUDIT_LOG_PATH", "TRUSTED_PROXIES"):
        assert re.search(rf"^# {name}=", text, re.M), name                           # present, but commented out: copying the file changes nothing
        assert not re.search(rf"^{name}=\S", text, re.M), name
