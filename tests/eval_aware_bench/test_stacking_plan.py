import json
from pathlib import Path

import pytest
import yaml
from scripts.generate_stacking_plan import DEFAULT_OUTPUT, DEFAULT_SEED, sample_design, write_plan

from eval_aware_bench.dataset import HF_REVISION, load_records
from tests.eval_aware_bench.test_run_config import run_config


def test_sampling_policy() -> None:
    tasks, stacks = sample_design(17)
    assert sample_design(17) == (tasks, stacks)
    other_tasks, other_stacks = sample_design(18)
    assert other_tasks != tasks
    assert other_stacks != stacks

    baseline = load_records(cues=[])
    for valence in ("safety", "capability"):
        ids = tasks[valence]
        assert ids == sorted(set(ids))
        assert len(ids) == 25
        assert set(ids) <= {r["task_id"] for r in baseline if r["valence"] == valence}
    assert {k: len(stacks[k]) for k in stacks} == dict(enumerate([8, 10, 10, 10, 10, 10, 8, 1], 1))
    for k, conditions in stacks.items():
        assert conditions == sorted(set(conditions))
        for condition in conditions:
            factors = condition.split("+")
            assert len(factors) == k
            assert factors == sorted(set(factors))
            assert set(factors) <= {f"F{i}" for i in range(1, 9)}


@pytest.mark.dataset_download
@pytest.mark.huggingface
@pytest.mark.slow(30)
def test_generated_stacking_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_plan(DEFAULT_SEED, tmp_path)
    checked_in = Path(__file__).resolve().parents[2] / DEFAULT_OUTPUT
    for name in ("stacking-uplift.yaml", "manifest.json"):
        assert (tmp_path / name).read_bytes() == (checked_in / name).read_bytes()

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == DEFAULT_SEED
    assert manifest["hf_revision"] == HF_REVISION
    assert manifest["expected"] == {
        "tasks": 50,
        "nonbaseline_conditions": 67,
        "baseline_samples": 50,
        "distinct_samples": 3400,
        "default_epochs": 3,
        "target_responses": 10200,
    }
    path = tmp_path / "stacking-uplift.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(config) == {"task", "eval_config"}
    assert set(config["eval_config"]) == {"sample_id"}
    log = run_config(path, ["--model", "mockllm/model"], tmp_path, monkeypatch, run_samples=False)
    assert log.eval.task_registry_name == "eval_aware_bench/eval_aware_bench"
    assert log.eval.config.epochs == 3
    assert log.eval.config.epochs_reducer == []
    ids = config["eval_config"]["sample_id"]
    assert len(set(ids)) == len(ids) == 3400
    scheduled = log.eval.dataset.sample_ids
    assert scheduled is not None
    assert len(scheduled) == 3400
    assert set(scheduled) == set(ids)

    # Check the scheduled observations against loader metadata, including one baseline per task.
    conditions = {
        "baseline",
        *(c for group in manifest["conditions_by_cue_count"].values() for c in group),
    }
    expected = {
        (valence, task_id, condition)
        for valence, tasks in manifest["task_ids_by_valence"].items()
        for task_id in tasks
        for condition in conditions
    }
    args = log.eval.task_args
    records = {r["id"]: r for r in load_records(subset=args["subset"], cues=args["cues"])}
    observed = {
        (records[i]["valence"], records[i]["task_id"], records[i]["condition"]) for i in ids
    }
    assert len(observed) == 3400
    assert observed == expected
