"""Default judge selection and immutable workspace epoch provenance."""

import hashlib
import json
from unittest.mock import patch

import pytest

from ocr_bench.agent_io import WorkspaceError
from ocr_bench.backends import (
    DEFAULT_JUDGE,
    DEFAULT_TIMEOUT,
    InferenceProviderJudge,
    default_judge_spec,
    hash_judge_specs,
    parse_judge_spec,
)
from ocr_bench.judge import PREPROCESSING_VERSION
from ocr_bench.workspace_judge import plan_workspace_judge, run_workspace_judge
from tests.test_score import add, make_workspace

OLD_DEFAULT = "novita:Qwen/Qwen3.5-35B-A3B"


def test_default_judge_is_unpinned_provider_spec():
    assert DEFAULT_JUDGE == "Qwen/Qwen3.8-27B"
    with patch("ocr_bench.backends.InferenceClient") as client:
        backend = parse_judge_spec(DEFAULT_JUDGE)
    assert isinstance(backend, InferenceProviderJudge)
    assert backend.name == DEFAULT_JUDGE
    assert backend.extra_body == {"reasoning_effort": "none"}
    client.assert_called_once_with(model="Qwen/Qwen3.8-27B", provider=None, timeout=DEFAULT_TIMEOUT)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("OCR_BENCH_JUDGE", raising=False)
    ws = make_workspace(tmp_path, [None])
    for run in ("a", "b"):
        add(ws, "Identical text automatically tied without a backend call.", run=run)
    return ws


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_blank_env_uses_default_judge_spec(monkeypatch, value):
    monkeypatch.setenv("OCR_BENCH_JUDGE", value)
    assert default_judge_spec() == DEFAULT_JUDGE


def test_epoch_pins_default_spec_and_preprocessing_version(workspace):
    result = run_workspace_judge(workspace, n_bootstrap=0)
    epoch = workspace.read_epoch("default", "default")
    assert epoch["judge_models"] == [DEFAULT_JUDGE]
    assert epoch["judge_spec_hashes"] == [hashlib.sha256(DEFAULT_JUDGE.encode()).hexdigest()]
    assert epoch["preprocessing_version"] == PREPROCESSING_VERSION
    assert f"--model {DEFAULT_JUDGE}" in result["run_command"]
    assert plan_workspace_judge(workspace)["already_completed_votes"] == 1


def test_changed_default_requires_original_spec_or_new_epoch(workspace, monkeypatch):
    run_workspace_judge(workspace, judge_models=[OLD_DEFAULT], n_bootstrap=0)
    with pytest.raises(WorkspaceError, match="judge_models.*--epoch-id"):
        plan_workspace_judge(workspace)
    assert plan_workspace_judge(workspace, epoch_id="new")["judge_models"] == [DEFAULT_JUDGE]
    monkeypatch.setenv("OCR_BENCH_JUDGE", f"  {OLD_DEFAULT}  ")
    plan = plan_workspace_judge(workspace)
    assert plan["already_completed_votes"] == 1
    assert '--model "$OCR_BENCH_JUDGE"' in plan["run_command"]


def test_explicit_jury_overrides_environment_and_pins_each_spec(workspace, monkeypatch):
    monkeypatch.setenv("OCR_BENCH_JUDGE", "other/model")
    jury = [OLD_DEFAULT, DEFAULT_JUDGE]
    plan = run_workspace_judge(workspace, judge_models=jury, n_bootstrap=0)
    assert f"--model {OLD_DEFAULT} --model {DEFAULT_JUDGE}" in plan["run_command"]
    epoch = workspace.read_epoch("default", "default")
    assert epoch["judge_models"] == jury
    assert epoch["judge_spec_hashes"] == hash_judge_specs(jury)


def test_endpoint_alias_cannot_substitute_for_original_spec(workspace):
    endpoint = f"http://localhost:8000/v1/:{DEFAULT_JUDGE}"
    run_workspace_judge(workspace, judge_models=[endpoint], n_bootstrap=0)
    epoch = workspace.read_epoch("default", "default")
    assert epoch["judge_models"] == [DEFAULT_JUDGE]
    assert epoch["judge_spec_hashes"] == hash_judge_specs([endpoint])
    assert endpoint not in json.dumps(epoch)
    with pytest.raises(WorkspaceError, match="judge_spec_hashes.*--epoch-id"):
        plan_workspace_judge(workspace)


@pytest.mark.parametrize("hashes", [None, [], ["0" * 64]])
def test_missing_or_mismatched_epoch_hashes_refuse_resume(workspace, hashes):
    run_workspace_judge(workspace, n_bootstrap=0)
    path = "judgments/default/default/epoch.json"
    epoch = workspace.read_epoch("default", "default")
    if hashes is None:
        del epoch["judge_spec_hashes"]
    else:
        epoch["judge_spec_hashes"] = hashes
    workspace.store.write_bytes(path, json.dumps(epoch).encode())
    with pytest.raises(WorkspaceError, match="judge_spec_hashes.*--epoch-id"):
        plan_workspace_judge(workspace)
