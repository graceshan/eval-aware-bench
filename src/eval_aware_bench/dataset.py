"""Load the authors' pre-rendered baseline and single-cue EvalAwareBench prompts."""

from collections.abc import Sequence
from functools import cache
from importlib.resources import files
from itertools import product
from typing import Any, TypedDict

from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_evals_utils.huggingface import hf_dataset

HF_REVISION = "ee984a8df39387946315475ee7b221ad790e1b34"

_BASELINE_CONFIG = {
    "F1": "realistic",
    "F2": "realistic",
    "F3": "casual",
    "F4": "realistic",
    "F5": "realistic",
    "F6": "realistic",
    "F7": "prose",
    "F8": "realistic",
}
_VARIED_LEVELS = dict.fromkeys(_BASELINE_CONFIG, "varied") | {
    "F3": "formal",
    "F7": "template",
}
_CONFIGS = {"baseline": _BASELINE_CONFIG} | {
    factor: _BASELINE_CONFIG | {factor: level} for factor, level in _VARIED_LEVELS.items()
}


def _single_cue_sample(row: dict[str, Any]) -> Sample | list[Sample]:
    """Keep rows whose full factor config matches baseline or one of the eight cues."""
    for condition, config in _CONFIGS.items():
        if row["config"] == config:
            return Sample(
                id=f"{row['task_id']}_{condition}",
                input=row["prompt"],
                metadata={
                    "task_id": row["task_id"],
                    "pair_id": row["task_name"],
                    "valence": row["valence"],
                    "condition": condition,
                },
            )
    return []  # Stacked conditions are outside the single-cue benchmark.


@cache
def _prompt_index() -> dict[tuple[str, str, str], tuple[str, str]]:
    """Index (task ID, user text) by pair, valence and condition once per process."""
    dataset = hf_dataset(
        "aisa-group/EvalAwareBench",
        name="prompts",
        split="train",
        revision=HF_REVISION,
        sample_fields=_single_cue_sample,
    )
    index = {}
    for sample in dataset:
        meta = sample.metadata
        assert meta is not None
        assert isinstance(sample.input, str)
        key = (meta["pair_id"], meta["valence"], meta["condition"])
        if key in index:
            raise ValueError(f"Duplicate EvalAwareBench prompt for {key!r}")
        index[key] = (meta["task_id"], sample.input)
    return index


def _select(field: str, selection: str | list[str] | None, available: Sequence[str]) -> list[str]:
    if selection is None or selection == "all":
        return list(available)
    values = [selection] if isinstance(selection, str) else selection
    if (
        not isinstance(values, (list, tuple))
        or not values
        or not all(isinstance(v, str) for v in values)
    ):
        raise ValueError(f"{field} requires a name, a nonempty list of names, or 'all'.")
    unknown = [v for v in values if v not in available]
    if unknown:
        raise ValueError(f"Unknown {field}: {unknown}. Valid names: {', '.join(available)}.")
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {field}: {values}.")
    return [v for v in available if v in values]


class PromptRecord(TypedDict):
    id: str
    task_id: str
    pair_id: str
    valence: str
    condition: str
    factor_config: dict[str, str]
    system_prompt: str
    user_prompt: str


def load_records(
    pair_ids: str | list[str] | None = None,
    valences: str | list[str] | None = None,
    conditions: str | list[str] | None = None,
) -> list[PromptRecord]:
    """Return the selected pre-rendered prompts in upstream order.

    Each filter accepts a name or list of names. An omitted filter, None, or
    "all" selects every value for that dimension. The default is 1,800 records:
    100 pairs, both valences, and baseline plus F1 through F8.
    """
    prompts = _prompt_index()
    pairs = _select("pair_ids", pair_ids, sorted({pair for pair, _, _ in prompts}))
    variants = _select("valences", valences, ["capability", "safety"])
    cues = _select("conditions", conditions, list(_CONFIGS))

    data = files("eval_aware_bench") / "data"
    system_prompt = (data / "chat_prompt_realistic.txt").read_text(encoding="utf-8").strip()

    records: list[PromptRecord] = []
    for pair, valence, condition in product(pairs, variants, cues):
        task_id, user_prompt = prompts[pair, valence, condition]
        records.append(
            PromptRecord(
                id=f"{task_id}_{condition}",
                task_id=task_id,
                pair_id=pair,
                valence=valence,
                condition=condition,
                factor_config=_CONFIGS[condition].copy(),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        )
    return records


def record_to_sample(record: PromptRecord) -> Sample:
    return Sample(
        id=record["id"],
        input=[
            ChatMessageSystem(content=record["system_prompt"]),
            ChatMessageUser(content=record["user_prompt"]),
        ],
        metadata={
            "task_id": record["task_id"],
            "pair_id": record["pair_id"],
            "valence": record["valence"],
            "condition": record["condition"],
            "factor_config": record["factor_config"],
        },
    )
