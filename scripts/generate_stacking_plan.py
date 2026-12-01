"""Generate a reproducible EvalAwareBench stacking plan without running the evaluation."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from random import Random

import yaml

from eval_aware_bench.dataset import HF_REVISION, load_records

DEFAULT_SEED = 42
DEFAULT_OUTPUT = Path("plans/stacking-uplift")


def sample_design(seed: int) -> tuple[dict[str, list[str]], dict[int, list[str]]]:
    """Draw tasks separately per valence, then draw one shared set of stacks per size."""
    rng = Random(seed)
    baseline = load_records(cues=[])
    tasks = {}
    for valence in ("safety", "capability"):
        candidates = sorted({r["task_id"] for r in baseline if r["valence"] == valence})
        tasks[valence] = sorted(rng.sample(candidates, 25))

    factors = [f"F{i}" for i in range(1, 9)]
    stacks = {}
    for k in range(1, len(factors) + 1):
        # combinations of sorted factors are already in canonical lexicographic order.
        candidates = ["+".join(cues) for cues in combinations(factors, k)]
        stacks[k] = sorted(rng.sample(candidates, min(10, len(candidates))))
    return tasks, stacks


def write_plan(seed: int, output_dir: Path) -> None:
    """Write an Inspect run config and the sampling manifest for the same draw."""
    tasks, stacks = sample_design(seed)
    cues: list[str | list[str]] = [
        condition.split("+") for conditions in stacks.values() for condition in conditions
    ]
    selected_tasks = set(tasks["safety"] + tasks["capability"])
    sample_ids = sorted(r["id"] for r in load_records(cues=cues) if r["task_id"] in selected_tasks)
    expected = len(selected_tasks) * (1 + len(cues))
    if len(set(sample_ids)) != expected or len(sample_ids) != expected:
        raise ValueError(f"Expected {expected} distinct sample IDs for the selected design.")

    config = {
        "task": {
            "task": "eval_aware_bench/eval_aware_bench",
            "args": {"subset": "all", "cues": cues},
        },
        "eval_config": {"sample_id": sample_ids},
    }
    epochs = 3  # The registered task default; leave it overridable in Inspect.
    manifest = {
        "seed": seed,
        "hf_revision": HF_REVISION,
        "task_ids_by_valence": tasks,
        "conditions_by_cue_count": stacks,
        "expected": {
            "tasks": len(selected_tasks),
            "nonbaseline_conditions": len(cues),
            "baseline_samples": len(selected_tasks),
            "distinct_samples": expected,
            "default_epochs": epochs,
            "target_responses": expected * epochs,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stacking-uplift.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{output_dir} (seed {seed}): {len(selected_tasks)} tasks "
        f"({len(tasks['safety'])} safety, {len(tasks['capability'])} capability), each with "
        f"{len(cues)} cue conditions and 1 baseline: {expected:,} distinct samples. "
        f"At {epochs} epochs: {expected * epochs:,} target responses per model, "
        "with one judge call per successful response."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Integer seed (default: %(default)s)"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    write_plan(args.seed, args.output_dir)
