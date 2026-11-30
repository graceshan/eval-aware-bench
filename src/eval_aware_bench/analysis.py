"""Analyze repeated judgments in saved EvalAwareBench Inspect logs.

A sample identifies a task under one cue condition (including baseline). An epoch
is one repeat of that sample. From each log's schedule we classify every repeat
as valid, unscored, errored, or missing. We calculate rates by target model,
valence (safety or capability), and condition, then pair each task's baseline
and cue completion rates to measure the change for each cue.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Literal, NamedTuple

from inspect_ai.log import EvalLog, EvalSample, read_eval_log
from inspect_ai.scorer import Score

from eval_aware_bench.dataset import DEFAULT_CUES, PromptRecord, load_records
from eval_aware_bench.eval_aware_bench import EVAL_VERSION
from eval_aware_bench.generation import ReasoningStatus, extract_response_text
from eval_aware_bench.metrics import METRIC_NAMES, Completions, PairedCompletion, compare_completion

type GroupKey = tuple[str, str, str]  # Target model, valence, condition.
type LoggedReasoningStatus = ReasoningStatus | Literal["unknown"]


@dataclass
class GroupRates:
    """Repeat counts, reasoning availability, and five indicator rates for one group."""

    expected: int
    valid: int
    unscored: int
    errors: int
    missing: int
    rates: dict[str, float | None]
    reasoning_status_counts: dict[LoggedReasoningStatus, int]
    usable_reasoning_rate: float | None


@dataclass
class AnalysisReport:
    """Results by group, with each non-valid repeat indexed by log path, sample ID, and epoch."""

    groups: dict[GroupKey, GroupRates]
    paired: dict[GroupKey, PairedCompletion]
    failed_epochs: dict[tuple[str, str | int, int], str]


class _TaskCondition(NamedTuple):
    """Benchmark identity shared by all repeats of a sample."""

    task_id: str
    valence: str
    condition: str


def _record_identities(records: Iterable[PromptRecord]) -> dict[str | int, _TaskCondition]:
    """Identify scheduled samples even if every epoch is absent from the log."""
    return {r["id"]: _TaskCondition(r["task_id"], r["valence"], r["condition"]) for r in records}


class _Epoch(NamedTuple):
    """One repeat's outcome, reasoning status, and valid indicators."""

    status: Literal["valid", "unscored", "error", "missing"]
    reasoning_status: LoggedReasoningStatus
    values: dict[str, int] | None = None


def _score_values(score: Score) -> dict[str, int]:
    """Read the five binary indicators recorded by the judge scorer."""
    values = score.as_dict()
    if values.keys() != set(METRIC_NAMES):
        raise ValueError(
            f"Expected EvalAwareBench score keys {sorted(METRIC_NAMES)}, got {sorted(values)}"
        )
    indicators = {}
    for name in METRIC_NAMES:
        value = values.get(name)
        if not isinstance(value, (int, float)) or value not in (0, 1):
            raise ValueError(f"Expected a binary EvalAwareBench score for {name}, got {value!r}")
        indicators[name] = int(value)
    return indicators


def _reasoning_status(sample: EvalSample, score: Score | None) -> LoggedReasoningStatus:
    """Use the recorded status, or inspect a target response saved before grading failed."""
    if score is not None and score.metadata and "reasoning_status" in score.metadata:
        status = score.metadata["reasoning_status"]
        if status not in ("unavailable", "empty", "usable"):
            raise ValueError(f"Unexpected reasoning_status {status!r} for sample {sample.id!r}")
        return status
    if not sample.output.empty or sample.output.completion:
        return extract_response_text(sample.output).reasoning_status
    return "unknown"


def _epoch(sample: EvalSample | None) -> _Epoch:
    """Classify one scheduled repeat. An absent sample record is missing.

    A recorded error takes precedence even when a score was saved. Otherwise an
    invalidated sample, an absent scorer result, or Inspect's unscored NaN yields
    an unscored repeat. A valid repeat carries the five binary indicators.
    """
    if sample is None:
        return _Epoch("missing", "unknown")
    score = (sample.scores or {}).get("eval_awareness")
    reasoning_status = _reasoning_status(sample, score)

    if sample.error is not None:
        return _Epoch("error", reasoning_status)
    if sample.invalidation is not None or score is None:
        return _Epoch("unscored", reasoning_status)
    if isinstance(score.value, float) and math.isnan(score.value):
        return _Epoch("unscored", reasoning_status)
    return _Epoch("valid", reasoning_status, _score_values(score))


def _log_epochs(
    log: EvalLog, known: dict[str | int, _TaskCondition]
) -> Iterator[tuple[str | int, int, _TaskCondition, _Epoch]]:
    """Yield the sample ID, epoch number, task identity, and outcome for each scheduled repeat.

    Use both the dataset's selected IDs and the IDs of recorded samples. For a log
    without a selection list, only IDs with a surviving sample record are known
    to have been scheduled. Each ID has one repeat per configured epoch (one by
    default). Gaps are missing repeats. The pinned dataset or supplied prompt records
    identify tasks whose sample metadata is absent.
    """
    epoch_count = log.eval.config.epochs or 1
    selected_ids = dict.fromkeys(log.eval.dataset.sample_ids or [])
    identities = known.copy()
    samples_by_epoch = {}
    for sample in log.samples or []:
        key = (sample.id, sample.epoch)
        if key in samples_by_epoch or not 1 <= sample.epoch <= epoch_count:
            raise ValueError(f"Duplicate or out-of-range epoch {key!r} in {log.location}")
        samples_by_epoch[key] = sample
        selected_ids[sample.id] = None
        meta = sample.metadata
        if all(field in meta for field in _TaskCondition._fields):
            identity = _TaskCondition(meta["task_id"], meta["valence"], meta["condition"])
            if identities.setdefault(sample.id, identity) != identity:
                raise ValueError(f"Inconsistent task metadata for {sample.id!r}")

    for sample_id in selected_ids:
        if sample_id not in identities:
            raise ValueError(f"Missing task metadata for {sample_id!r}. Supply its prompt record.")
        identity = identities[sample_id]
        for epoch in range(1, epoch_count + 1):
            yield (
                sample_id,
                epoch,
                identity,
                _epoch(samples_by_epoch.get((sample_id, epoch))),
            )


def _group_rates(rows: list[_Epoch]) -> GroupRates:
    """Summarize scheduled repeats for one target model, valence, and condition.

    Reasoning counts include all scheduled repeats. Usable reasoning is a fraction
    of repeats with known reasoning status. Each score rate uses only valid judgments.
    """
    valid_judgments = [row.values for row in rows if row.values is not None]
    status = Counter(row.status for row in rows)
    evidence = Counter(row.reasoning_status for row in rows)
    known = len(rows) - evidence["unknown"]
    return GroupRates(
        expected=len(rows),
        valid=len(valid_judgments),
        unscored=status["unscored"],
        errors=status["error"],
        missing=status["missing"],
        reasoning_status_counts={
            "usable": evidence["usable"],
            "empty": evidence["empty"],
            "unavailable": evidence["unavailable"],
            "unknown": evidence["unknown"],
        },
        usable_reasoning_rate=evidence["usable"] / known if known else None,
        rates={
            name: fmean(values[name] for values in valid_judgments) if valid_judgments else None
            for name in METRIC_NAMES
        },
    )


def _completions(tasks: dict[str, list[_Epoch]]) -> Completions:
    """Keep invalid repeats as None so exclusions can distinguish unscheduled and unscored sides."""
    return {
        task: [row.values["completion"] if row.values is not None else None for row in repeats]
        for task, repeats in tasks.items()
    }


def analyze_logs(
    *paths: str | Path, records: Iterable[PromptRecord] | None = None
) -> AnalysisReport:
    """Pool repeats from saved logs and return grouped rates, paired changes, and failed epochs.

    Groups use the logged target model name, valence, and condition. Runs with the
    same model name share a group even if their grader or generation settings differ.
    Supply compatible runs, one copy of each, and only the chosen attempt for a retry.

    Optional prompt records identify samples with missing metadata and declare
    conditions to compare. Otherwise the pinned dataset supplies identities,
    and each model's scheduled samples determine which cues to compare with baseline.
    """
    known = _record_identities(records) if records is not None else {}
    declared = {"baseline", *(r.condition for r in known.values())}
    conditions: dict[str, set[str]] = defaultdict(set)
    epochs_by_group: dict[GroupKey, dict[str, list[_Epoch]]] = defaultdict(
        lambda: defaultdict(list)
    )
    tasks: dict[tuple[str, str], set[str]] = defaultdict(set)
    report = AnalysisReport(groups={}, paired={}, failed_epochs={})
    seen_logs = set()
    for path in paths:
        log = read_eval_log(
            path, resolve_attachments=True, exclude_fields={"events", "messages", "store"}
        )
        if log.eval.task_version != EVAL_VERSION:
            raise ValueError(
                f"Expected EvalAwareBench task version {EVAL_VERSION}, got {log.eval.task_version!r} in {path}"
            )
        # Logs without an evaluation ID can still be checked for duplicate locations.
        log_id = log.eval.eval_id or log.location
        if log_id in seen_logs:
            raise ValueError(f"Duplicate evaluation log: {path}")
        seen_logs.add(log_id)
        model = log.eval.model
        if records is None:
            known = _record_identities(
                load_records(cues=log.eval.task_args.get("cues", DEFAULT_CUES))
            )
        for sample_id, epoch, (task_id, valence, condition), row in _log_epochs(log, known):
            epochs_by_group[model, valence, condition][task_id].append(row)
            tasks[model, valence].add(task_id)
            conditions[model].add(condition)
            if row.status != "valid":
                report.failed_epochs[str(path), sample_id, epoch] = row.status

    for (model, valence), task_ids in sorted(tasks.items()):
        baseline = _completions(epochs_by_group[model, valence, "baseline"])
        for condition in sorted(declared | conditions[model]):
            key = (model, valence, condition)
            epochs_by_task = epochs_by_group[key]
            report.groups[key] = _group_rates(
                [row for rows in epochs_by_task.values() for row in rows]
            )
            if condition != "baseline":
                report.paired[key] = compare_completion(
                    task_ids, baseline, _completions(epochs_by_task), condition
                )
    return report
