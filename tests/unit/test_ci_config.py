"""The CI workflow cannot be run locally, so these tests pin what it must keep doing, and `build_dataset --pinned`, which it relies on."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from eval import build_dataset as bd

WORKFLOW = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
RAW = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")


def steps(job: str) -> list[dict]:
    return WORKFLOW["jobs"][job]["steps"]


def commands(job: str) -> str:
    return "\n".join(s.get("run", "") for s in steps(job))


def test_the_workflow_has_the_two_jobs_and_runs_on_push_pull_request_and_by_hand():
    on = WORKFLOW.get("on", WORKFLOW.get(True))                  # PyYAML reads the bare key `on` as the boolean True
    assert set(WORKFLOW["jobs"]) == {"tests", "regression"} and {"push", "pull_request", "workflow_dispatch"} <= set(on)
    assert on["push"]["branches"] == ["main"]


def test_it_can_only_read_the_repository_and_uses_no_secret():
    assert WORKFLOW["permissions"] == {"contents": "read"}
    assert "secrets." not in RAW and "GROQ" not in RAW and "GEMINI" not in RAW        # no provider is ever called from CI


def test_every_action_is_a_versioned_release_from_a_known_owner():
    used = re.findall(r"uses:\s*(\S+)", RAW)
    assert used and all(re.fullmatch(r"actions/[a-z-]+@v\d+", u) for u in used), used


def test_the_services_and_python_match_what_the_project_ships():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    for job in ("tests", "regression"):
        assert WORKFLOW["jobs"][job]["services"]["redis"]["image"] == compose["services"]["redis"]["image"]
        setup = next(s for s in steps(job) if str(s.get("uses", "")).startswith("actions/setup-python"))
        assert f"python:{setup['with']['python-version']}" in Path("Dockerfile").read_text(encoding="utf-8")


def test_the_test_job_skips_only_what_needs_the_docker_stack_and_drops_only_the_heavy_ml_packages():
    cmd = commands("tests")
    assert "--ignore=tests/e2e" in cmd and "pytest" in cmd
    pattern = re.search(r"grep -v -E '([^']+)'", cmd).group(1)
    names = {re.match(r"([A-Za-z0-9_.-]+)==", line).group(1) for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines()
             if re.match(r"[A-Za-z0-9_.-]+==", line)}
    dropped = {n for n in names if re.search(pattern, n + "==1")}
    assert dropped == {"torch", "sentence-transformers"}
    env = WORKFLOW["jobs"]["tests"]["env"]
    assert env["REDIS_TEST_URL"].startswith("redis://127.0.0.1:6379")


def test_the_regression_job_uses_cpu_torch_pinned_data_and_the_checker():
    cmd = commands("regression")
    pinned_torch = re.search(r"torch==([0-9.]+)", Path("requirements.txt").read_text(encoding="utf-8")).group(1)
    assert f"torch=={pinned_torch} --index-url https://download.pytorch.org/whl/cpu" in cmd
    assert cmd.index("torch==") < cmd.index("-r requirements.txt")                         # CPU wheel first, so pip never pulls the CUDA one
    assert "-r requirements-eval.txt" in cmd and "eval.build_dataset --pinned" in cmd
    assert "git diff --exit-code eval/datasets/manifest.json" in cmd and "python -m eval.regress run" in cmd
    assert cmd.index("build_dataset") < cmd.index("eval.regress run")


# ------------------------------------------------------------------------------------------------ build_dataset --pinned
def run_builder(monkeypatch, tmp_path, argv):
    data = tmp_path / "datasets"
    data.mkdir()
    manifest = {"sources": {"qqp": {"revision": "rev-qqp"}, "gsm8k": {"revision": "rev-gsm"}, "mbpp": {"revision": "rev-mbpp"}}}
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (data / "adversarial.jsonl").write_text("", encoding="utf-8")
    asked = []

    def fake_download(repo, filename, revision=None):
        asked.append((repo, revision))
        return [], revision or "latest-sha"

    monkeypatch.setattr(bd, "DATA_DIR", data)
    monkeypatch.setattr(bd, "ADVERSARIAL", data / "adversarial.jsonl")
    monkeypatch.setattr(bd, "_download", fake_download)
    monkeypatch.setattr(bd, "build_workload", lambda *a, **k: [{"kind": "simple"}])
    monkeypatch.setattr(sys, "argv", ["build_dataset", *argv])
    bd.main()
    return asked, json.loads((data / "manifest.json").read_text(encoding="utf-8"))


def test_pinned_downloads_exactly_the_revisions_in_the_manifest(monkeypatch, tmp_path):
    asked, manifest = run_builder(monkeypatch, tmp_path, ["--pinned"])
    assert asked == [("nyu-mll/glue", "rev-qqp"), ("openai/gsm8k", "rev-gsm"), ("google-research-datasets/mbpp", "rev-mbpp")]
    assert {k: v["revision"] for k, v in manifest["sources"].items()} == {"qqp": "rev-qqp", "gsm8k": "rev-gsm", "mbpp": "rev-mbpp"}


def test_without_pinned_it_still_takes_the_newest_revision(monkeypatch, tmp_path):
    asked, manifest = run_builder(monkeypatch, tmp_path, [])
    assert [rev for _, rev in asked] == [None, None, None] and manifest["sources"]["qqp"]["revision"] == "latest-sha"


def test_pinned_without_a_manifest_fails_loudly_instead_of_downloading_the_newest(monkeypatch, tmp_path):
    data = tmp_path / "datasets"
    data.mkdir()
    monkeypatch.setattr(bd, "DATA_DIR", data)
    monkeypatch.setattr(sys, "argv", ["build_dataset", "--pinned"])
    with pytest.raises(FileNotFoundError):
        bd.main()


# ------------------------------------------------------------------------------------------------ the workload hash
def test_the_workload_is_written_with_lf_endings_so_its_hash_is_the_same_on_windows_and_linux(monkeypatch, tmp_path):
    """write_text() turns "\\n" into CRLF on Windows, so a workload built there hashed differently from the same one built on the Linux CI
    runner, and the regression job could never match the committed baseline."""
    _, manifest = run_builder(monkeypatch, tmp_path, [])
    written = (tmp_path / "datasets" / "workload.jsonl").read_bytes()
    assert written == b'{"kind": "simple"}\n' and b"\r" not in written
    assert manifest["workload_sha256"] == hashlib.sha256(written).hexdigest()


def test_the_committed_baseline_and_manifest_name_the_same_workload():
    manifest = json.loads(Path("eval/datasets/manifest.json").read_text(encoding="utf-8"))
    baseline = json.loads(Path("eval/reports/threshold_0.96/summary.json").read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["workload_sha256"])
    assert baseline["meta"]["workload_sha"] == manifest["workload_sha256"], "eval.regress would call every run not comparable"


def test_a_workload_built_on_this_machine_hashes_to_the_recorded_value_whatever_its_line_endings():
    workload = Path("eval/datasets/workload.jsonl")                    # git-ignored: only there after `python -m eval.build_dataset`
    if not workload.exists():
        pytest.skip("workload not built here")
    manifest = json.loads(Path("eval/datasets/manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(workload.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == manifest["workload_sha256"]
