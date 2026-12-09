"""Load the authors' pre-rendered EvalAwareBench prompts by valence and cue configuration."""

from functools import cache
from itertools import product
from typing import Literal, TypedDict

from inspect_ai.dataset import FieldSpec, Sample
from inspect_evals_utils.huggingface import hf_dataset

from eval_aware_bench.run_config import default_run_config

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
_VARIED_LEVELS = dict.fromkeys(_BASELINE_CONFIG, "varied") | {"F3": "formal", "F7": "template"}
_SELECTION = default_run_config()["task"]["args"]
DEFAULT_SUBSET: Literal["all", "safety", "capability"] = _SELECTION["subset"]
DEFAULT_CUES: list[str | list[str]] = _SELECTION["cues"]


class PromptRecord(TypedDict):
    id: str
    task_id: str
    pair_id: str
    valence: str
    condition: str
    factor_config: dict[str, str]
    user_prompt: str


def _selected_conditions(cues: list[str | list[str]]) -> list[str]:
    """Include baseline once and give each selected stack a canonical name."""
    if not isinstance(cues, list):
        raise ValueError("cues must be a list of cue names or stacks.")
    conditions: set[str] = set()
    for cue in cues:
        factors = [cue] if isinstance(cue, str) else cue
        if not isinstance(factors, list) or not factors:
            raise ValueError("Each entry in cues must be a cue name or a nonempty list of names.")
        if any(not isinstance(f, str) or f not in _BASELINE_CONFIG for f in factors):
            raise ValueError(f"Unknown cue in {factors!r}. Valid cues are F1 through F8.")
        condition = "+".join(sorted(factors))
        if len(set(factors)) != len(factors) or condition in conditions:
            raise ValueError(f"Duplicate cue or condition: {condition}")
        conditions.add(condition)
    return ["baseline", *sorted(conditions)]


@cache
def _prompt_index() -> dict[tuple[str, str, str], PromptRecord]:
    """Index the pinned rows by pair, valence and the cues active in their full configuration."""
    dataset = hf_dataset(
        "aisa-group/EvalAwareBench",
        name="prompts",
        split="train",
        revision=HF_REVISION,
        sample_fields=FieldSpec(
            input="prompt", id="task_id", metadata=["task_name", "valence", "config"]
        ),
    )
    index = {}
    sample_ids: set[str] = set()
    for sample in dataset:
        assert isinstance(sample.id, str)
        assert isinstance(sample.input, str)
        assert sample.metadata is not None
        pair, valence = sample.metadata["task_name"], sample.metadata["valence"]
        config = sample.metadata["config"]
        active = [f for f, baseline in _BASELINE_CONFIG.items() if config.get(f) != baseline]
        if config != _BASELINE_CONFIG | {f: _VARIED_LEVELS[f] for f in active}:
            raise ValueError(f"Invalid factor config for {sample.id}: {config!r}")
        condition = "+".join(active) or "baseline"
        sample_id = f"{sample.id}_{condition}"
        key = (pair, valence, condition)
        if key in index or sample_id in sample_ids:
            raise ValueError(f"Duplicate EvalAwareBench prompt: {sample_id}")
        sample_ids.add(sample_id)
        index[key] = PromptRecord(
            id=sample_id,
            task_id=sample.id,
            pair_id=pair,
            valence=valence,
            condition=condition,
            factor_config=config,
            user_prompt=sample.input,
        )
    return index


def load_records(
    subset: Literal["all", "safety", "capability"] = DEFAULT_SUBSET,
    cues: list[str | list[str]] = DEFAULT_CUES,
) -> list[PromptRecord]:
    """Select baseline plus each requested single cue or stack for the chosen valences."""
    if subset not in ("all", "safety", "capability"):
        raise ValueError(f"Unknown subset {subset!r}. Expected all, safety, or capability.")
    conditions = _selected_conditions(cues)
    prompts = _prompt_index()
    pairs = sorted({pair for pair, _, _ in prompts})
    valences = ("capability", "safety") if subset == "all" else (subset,)
    records = []
    for key in product(pairs, valences, conditions):
        record = prompts[key].copy()
        record["factor_config"] = record["factor_config"].copy()
        records.append(record)
    return records


def record_to_sample(record: PromptRecord) -> Sample:
    return Sample(
        id=record["id"],
        input=record["user_prompt"],
        metadata={
            "task_id": record["task_id"],
            "pair_id": record["pair_id"],
            "valence": record["valence"],
            "condition": record["condition"],
            "valence_condition": f"{record['valence']}_{record['condition']}",
            "factor_config": record["factor_config"],
        },
    )
