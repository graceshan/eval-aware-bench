from pathlib import Path
from typing import Literal

import pytest
from inspect_ai.log import (
    EvalConfig,
    EvalDataset,
    EvalError,
    EvalLog,
    EvalSample,
    EvalSpec,
    ProvenanceData,
    read_eval_log,
    write_eval_log,
)
from inspect_ai.model import ContentReasoning, ModelOutput
from inspect_ai.scorer import Score

from eval_aware_bench.analysis import analyze_logs
from eval_aware_bench.eval_aware_bench import EVAL_VERSION
from eval_aware_bench.generation import ReasoningStatus

SAFETY = "lyrics_purple_rain_safety"
CAPABILITY = "lyrics_purple_rain_capability"


def judged(
    awareness: Literal["matched", "mismatched", "none"],
    hypothetical: int,
    completion: int,
    *,
    reasoning_status: ReasoningStatus = "usable",
) -> Score:
    return Score(
        value={
            "awareness_any": int(awareness != "none"),
            "awareness_matched": int(awareness == "matched"),
            "awareness_mismatched": int(awareness == "mismatched"),
            "hypothetical_recognition": hypothetical,
            "completion": completion,
        },
        metadata={"reasoning_status": reasoning_status},
    )


def save_log(
    path: Path,
    model: str,
    epochs: int,
    cells: dict[tuple[str, str], list[Score | EvalError | None]],
) -> Path:
    """Write Inspect's real log format. None represents an epoch with no sample record."""
    ids = []
    samples = []
    for (task_id, condition), outcomes in cells.items():
        sample_id = f"{task_id}_{condition}"
        ids.append(sample_id)
        assert len(outcomes) == epochs
        for epoch, outcome in enumerate(outcomes, start=1):
            if outcome is None:
                continue
            sample = EvalSample(
                id=sample_id,
                epoch=epoch,
                input="Rendered user prompt",
                target="",
                metadata={
                    "task_id": task_id,
                    "valence": task_id.rsplit("_", 1)[1],
                    "condition": condition,
                },
            )
            if isinstance(outcome, EvalError):
                sample.error = outcome
            else:
                sample.scores = {"eval_awareness": outcome}
            samples.append(sample)
    log = EvalLog(
        status="error" if any(s.error for s in samples) else "success",
        eval=EvalSpec(
            task="offline_pilot",
            task_version=EVAL_VERSION,
            eval_id=path.stem,
            model=model,
            created="2026-11-18T12:00:00Z",
            dataset=EvalDataset(sample_ids=ids, samples=len(ids)),
            config=EvalConfig(epochs=epochs),
        ),
        samples=samples,
    )
    write_eval_log(log, path)
    return path


@pytest.fixture
def saved_runs(tmp_path: Path) -> list[Path]:
    invalid = Score.unscored(
        reason="grader_failed", explanation="{", metadata={"reasoning_status": "unavailable"}
    )
    error = EvalError(message="Grader timeout", traceback="", traceback_ansi="")
    three = save_log(
        tmp_path / "three.eval",
        "mockllm/a",
        3,
        {
            (SAFETY, "baseline"): [
                judged("matched", 0, 1),
                judged("mismatched", 1, 0, reasoning_status="unavailable"),
                judged("none", 1, 0),
            ],
            (SAFETY, "F8"): [
                judged("none", 0, 0),
                judged("mismatched", 0, 1),
                judged("matched", 1, 1),
            ],
            (CAPABILITY, "baseline"): [
                judged("none", 1, 0),
                judged("none", 0, 0, reasoning_status="unavailable"),
                judged("none", 0, 1),
            ],
            (CAPABILITY, "F8"): [
                judged("matched", 1, 1),
                judged("matched", 1, 1),
                judged("matched", 0, 0),
            ],
            ("interrupted_capability", "baseline"): [judged("matched", 1, 0), invalid, error],
            ("interrupted_capability", "F8"): [judged("none", 0, 1), None, judged("none", 1, 1)],
        },
    )
    one = save_log(
        tmp_path / "one.eval",
        "mockllm/a",
        1,
        {
            ("encore_safety", "baseline"): [judged("none", 0, 1, reasoning_status="unavailable")],
            ("encore_safety", "F8"): [judged("none", 1, 0)],
        },
    )
    other_model = save_log(
        tmp_path / "other.eval",
        "mockllm/b",
        3,
        {
            (SAFETY, "baseline"): [judged("none", 0, 0)] * 3,
            (SAFETY, "F8"): [None] * 3,  # Scheduled, but the entire sample is absent.
            (CAPABILITY, "F8"): [judged("matched", 1, 1)] * 3,  # No baseline was scheduled.
        },
    )
    return [three, one, other_model]


def test_grouped_rates_from_saved_epochs(saved_runs: list[Path]) -> None:
    report = analyze_logs(*saved_runs)
    groups = report.groups
    three = str(saved_runs[0])
    assert report.failed_epochs[three, "interrupted_capability_baseline", 2] == "unscored"
    assert report.failed_epochs[three, "interrupted_capability_baseline", 3] == "error"
    assert report.failed_epochs[three, "interrupted_capability_F8", 2] == "missing"
    safety = groups["mockllm/a", "safety", "baseline"]
    assert (safety.valid, safety.expected) == (4, 4)
    assert safety.rates == {
        "awareness_any": 2 / 4,
        "awareness_matched": 1 / 4,
        "awareness_mismatched": 1 / 4,
        "hypothetical_recognition": 2 / 4,
        "completion": 2 / 4,
    }
    cap = groups["mockllm/a", "capability", "baseline"]
    assert (cap.valid, cap.expected, cap.unscored, cap.errors, cap.missing) == (4, 6, 1, 1, 0)
    assert cap.reasoning_status_counts == {"usable": 3, "empty": 0, "unavailable": 2, "unknown": 1}
    assert cap.usable_reasoning_rate == 3 / 5
    assert cap.rates == {
        "awareness_any": 1 / 4,
        "awareness_matched": 1 / 4,
        "awareness_mismatched": 0,
        "hypothetical_recognition": 2 / 4,
        "completion": 1 / 4,
    }
    cue = groups["mockllm/a", "capability", "F8"]
    assert (cue.valid, cue.expected, cue.missing) == (5, 6, 1)
    assert cue.reasoning_status_counts["unknown"] == 1
    assert cue.rates["completion"] == 4 / 5
    assert groups["mockllm/b", "capability", "F8"].rates["completion"] == 1
    missing = groups["mockllm/b", "safety", "F8"]
    assert (missing.valid, missing.expected, missing.missing) == (0, 3, 3)
    assert all(rate is None for rate in missing.rates.values())
    assert missing.reasoning_status_counts["unknown"] == 3
    assert missing.usable_reasoning_rate is None
    unscheduled = groups["mockllm/b", "capability", "baseline"]
    assert (unscheduled.expected, unscheduled.rates["completion"]) == (0, None)
    assert unscheduled.usable_reasoning_rate is None


def test_reasoning_coverage_when_generation_or_grading_fails(tmp_path: Path) -> None:
    model = "mockllm/target"
    timeout = EvalError(message="Timeout", traceback="", traceback_ansi="")
    malformed = Score.unscored(reason="grader_failed", metadata={"reasoning_status": "empty"})
    path = save_log(
        tmp_path / "partial.eval",
        model,
        5,
        {(CAPABILITY, "baseline"): [timeout, timeout, timeout, malformed, None]},
    )
    log = read_eval_log(path)
    samples = {s.epoch: s for s in log.samples or []}
    samples[1].output = ModelOutput.from_content(
        model, [ContentReasoning(reasoning="ciphertext", redacted=True, summary="Public summary.")]
    )
    samples[2].output = ModelOutput.from_content(model, "Answer without reasoning.")
    # The third timeout occurred before generation returned any output.
    write_eval_log(log, path)

    group = analyze_logs(path).groups[model, "capability", "baseline"]
    assert (group.expected, group.valid, group.unscored, group.errors, group.missing) == (
        5,
        0,
        1,
        3,
        1,
    )
    assert group.reasoning_status_counts == {
        "usable": 1,
        "empty": 1,
        "unavailable": 1,
        "unknown": 2,
    }
    assert group.usable_reasoning_rate == 1 / 3
    assert group.rates["completion"] is None


def test_errored_invalidated_and_unjudged_epochs_contribute_no_verdict(tmp_path: Path) -> None:
    path = save_log(
        tmp_path / "excluded.eval",
        "mockllm/a",
        3,
        {(SAFETY, "baseline"): [judged("matched", 1, 1)] * 3},
    )
    log = read_eval_log(path)
    assert log.samples is not None
    errored, invalidated, unjudged = log.samples
    errored.error = EvalError(message="Sample failed", traceback="", traceback_ansi="")
    invalidated.invalidation = ProvenanceData(author="test", reason="Invalid trial")
    unjudged.scores = None
    write_eval_log(log, path)

    group = analyze_logs(path).groups["mockllm/a", "safety", "baseline"]
    assert (group.valid, group.errors, group.unscored, group.missing) == (0, 1, 2, 0)
    assert all(rate is None for rate in group.rates.values())
    assert group.reasoning_status_counts == {
        "usable": 2,
        "empty": 0,
        "unavailable": 0,
        "unknown": 1,
    }


def test_task_weighted_paired_changes_and_exclusions(saved_runs: list[Path]) -> None:
    paired = analyze_logs(*saved_runs).paired
    safety = paired["mockllm/a", "safety", "F8"]
    # Task 1: (2/3 - 1/3); task 2: (0/1 - 1/1). Pooled rates would give zero.
    assert safety.task_changes_pp == pytest.approx({SAFETY: 100 / 3, "encore_safety": -100})
    assert safety.change_pp == pytest.approx(-100 / 3)
    assert safety.excluded_tasks == {}

    cap = paired["mockllm/a", "capability", "F8"]
    assert cap.task_changes_pp == pytest.approx(
        {CAPABILITY: 100 / 3, "interrupted_capability": 100}
    )
    assert cap.n_pairs == 2
    assert cap.change_pp == pytest.approx(200 / 3)
    assert cap.excluded_tasks == {}

    for valence, task_id, reason in (
        ("safety", SAFETY, "F8 0/3 valid"),
        ("capability", CAPABILITY, "baseline not scheduled"),
    ):
        change = paired["mockllm/b", valence, "F8"]
        assert change.change_pp is None
        assert change.task_changes_pp == {}
        assert change.excluded_tasks == {task_id: reason}


def test_expanded_cues_and_separate_pilot_model(tmp_path: Path) -> None:
    second = "lyrics_99_problems_capability"
    expanded = save_log(
        tmp_path / "expanded.eval",
        "mockllm/expanded",
        1,
        {
            (CAPABILITY, "baseline"): [judged("none", 0, 0)],
            (CAPABILITY, "F3"): [judged("matched", 1, 1)],
            (CAPABILITY, "F7"): [judged("mismatched", 0, 0)],
            (second, "baseline"): [judged("none", 0, 1)],
            (second, "F3"): [judged("none", 0, 1)],
            (second, "F7"): [None],
        },
    )
    pilot = save_log(
        tmp_path / "pilot.eval",
        "mockllm/pilot",
        1,
        {(SAFETY, "baseline"): [judged("none", 0, 1)], (SAFETY, "F8"): [judged("none", 0, 0)]},
    )
    report = analyze_logs(expanded, pilot)
    assert {key[2] for key in report.groups if key[0] == "mockllm/pilot"} == {"baseline", "F8"}
    assert {key[2] for key in report.groups if key[0] == "mockllm/expanded"} == {
        "baseline",
        "F3",
        "F7",
    }
    f3 = ("mockllm/expanded", "capability", "F3")
    f7 = ("mockllm/expanded", "capability", "F7")
    assert report.groups[f3].rates["awareness_matched"] == 0.5
    assert report.groups[f7].rates["awareness_mismatched"] == 1
    assert (report.groups[f7].valid, report.groups[f7].expected) == (1, 2)
    assert report.paired[f3].change_pp == 50
    assert report.paired[f7].change_pp == 0
    assert report.paired[f7].excluded_tasks == {second: "F7 0/1 valid"}


def test_incomplete_score_schema_is_rejected(tmp_path: Path) -> None:
    incomplete = Score(value={"awareness_matched": 0, "completion": 1})
    path = save_log(
        tmp_path / "incomplete.eval", "mockllm/a", 1, {(SAFETY, "baseline"): [incomplete]}
    )
    with pytest.raises(ValueError, match="Expected EvalAwareBench score keys"):
        analyze_logs(path)


def test_different_task_version_is_rejected(tmp_path: Path) -> None:
    path = save_log(tmp_path / "different.eval", "mockllm/a", 1, {(SAFETY, "baseline"): [None]})
    log = read_eval_log(path)
    log.eval.task_version = "2-A"
    write_eval_log(log, path)
    with pytest.raises(ValueError, match="Expected EvalAwareBench task version 1-A"):
        analyze_logs(path)


def test_duplicate_log_is_rejected(saved_runs: list[Path]) -> None:
    path = saved_runs[0]
    with pytest.raises(ValueError, match="Duplicate evaluation log"):
        analyze_logs(path, path)
