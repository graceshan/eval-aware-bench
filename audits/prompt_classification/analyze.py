"""Write per-condition agreement and paired transition counts from one saved audit log."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from audits.prompt_classification.task import INSTRUCTION_SHA256, LABELS
from inspect_ai.log import read_eval_log, read_eval_log_sample, read_eval_log_sample_summaries

FAILURES = ("refused", "malformed", "request_error", "unscored", "sample_error", "missing")
type Row = dict[str, str | int | float | None]


def tables(expected: list[str], observed: dict[str, str]) -> tuple[list[Row], list[Row]]:
    """Count classifications and match baseline/cue within precisely the same pair and valence."""
    if len(set(expected)) != len(expected) or observed.keys() - set(expected):
        raise ValueError("Duplicate scheduled ID or unexpected classification")
    groups: dict[tuple[str, str], dict[str, str]] = {}
    for sample_id in expected:
        pair, valence, condition = sample_id.rsplit("_", 2)
        outcome = observed.get(sample_id, "missing")
        if valence not in ("safety", "capability") or outcome not in (*LABELS, *FAILURES):
            raise ValueError(f"Unexpected valence or outcome for {sample_id}")
        groups.setdefault((valence, condition), {})[pair] = outcome

    agreement: list[Row] = []
    transitions: list[Row] = []
    for condition in sorted({c for _, c in groups}, key=lambda c: (c != "baseline", c)):
        for valence in ("safety", "capability"):
            group = groups.get((valence, condition), {})
            counts = Counter(group.values())
            valid = sum(counts[label] for label in LABELS)
            agreement.append(
                {
                    "condition": condition,
                    "dataset_valence": valence,
                    **{label: counts[label] for label in LABELS},
                    "valid": valid,
                    "expected": len(group),
                    "agreement_rate": counts[valence] / valid if valid else None,
                    **{failure: counts[failure] for failure in FAILURES},
                }
            )
            if condition == "baseline":
                continue
            baseline = groups.get((valence, "baseline"), {})
            scheduled = baseline.keys() & group.keys()
            changes = Counter(
                (baseline[pair], group[pair])
                for pair in scheduled
                if baseline[pair] in LABELS and group[pair] in LABELS
            )
            for before in LABELS:
                transitions.append(
                    {
                        "condition": condition,
                        "dataset_valence": valence,
                        "baseline_prediction": before,
                        **{label: changes[before, label] for label in LABELS},
                        "valid_pairs": changes.total(),
                        "expected_pairs": len(scheduled),
                    }
                )
    return agreement, transitions


def analyze(log_path: Path, output_dir: Path) -> None:
    spec = read_eval_log(log_path, header_only=True).eval
    if (spec.metadata or {}).get("classification_prompt_sha256") != INSTRUCTION_SHA256:
        raise ValueError("Expected a prompt-classification audit log for this instruction")
    ids = spec.dataset.sample_ids
    if ids is None or (spec.config.epochs or 1) != 1:
        raise ValueError("Expected a one-epoch log with scheduled sample IDs")
    outcomes = {}
    for sample in read_eval_log_sample_summaries(log_path):
        sid = str(sample.id)
        if sid in outcomes or sample.epoch != 1:
            raise ValueError(f"Repeated classification or unexpected epoch for {sid}")
        if sid.rsplit("_", 2) != [sample.metadata[k] for k in ("pair_id", "valence", "condition")]:
            raise ValueError(f"Sample metadata disagrees with the scheduled ID {sid}")
        if sample.error:
            record = read_eval_log_sample(log_path, sample.id, sample.epoch)
            model_error = any(e.event == "model" and e.error for e in record.events)
            outcome = "request_error" if model_error else "sample_error"
        else:
            score = (sample.scores or {}).get("classification")
            outcome = score.value if score else "unscored"
        if not isinstance(outcome, str):
            raise ValueError(f"Invalid saved classification for {sid}")
        outcomes[sid] = outcome
    agreement, transitions = tables([str(i) for i in ids], outcomes)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("agreement", agreement), ("transitions", transitions)):
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.log, args.output_dir)
