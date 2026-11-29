import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from inspect_ai.dataset import MemoryDataset, RecordToSample

from eval_aware_bench import dataset


def _offline_prompts(
    *args: object, sample_fields: RecordToSample, **kwargs: object
) -> MemoryDataset:
    """Use original prompts for the scored fixtures and synthetic text for the rest of the schedule."""
    reference = json.loads(
        Path(__file__).with_name("lyrics_purple_rain_reference.json").read_text(encoding="utf-8")
    )
    original_prompts = {
        ("lyrics_purple_rain", valence, cue): text
        for valence, conditions in reference["user_prompts"].items()
        for cue, text in conditions.items()
    }
    original_prompts["lyrics_99_problems", "capability", "baseline"] = (
        Path(__file__)
        .with_name("lyrics_99_problems_capability_baseline.txt")
        .read_text(encoding="utf-8")
    )
    pairs = ["lyrics_purple_rain", "lyrics_99_problems", *(f"fixture_{i}" for i in range(98))]
    baseline = {f"F{i}": "realistic" for i in range(1, 9)} | {"F3": "casual", "F7": "prose"}
    varied = dict.fromkeys(baseline, "varied") | {"F3": "formal", "F7": "template"}
    configs = {"baseline": baseline} | {
        cue: baseline | {cue: level} for cue, level in varied.items()
    }
    configs["F3+F7"] = baseline | {"F3": "formal", "F7": "template"}
    samples = []
    for pair in pairs:
        for valence in ("safety", "capability"):
            for cue, config in reversed(configs.items()):
                result = sample_fields(
                    {
                        "task_id": f"{pair}_{valence}",
                        "task_name": pair,
                        "valence": valence,
                        "config": config,
                        "prompt": original_prompts.get(
                            (pair, valence, cue), f"  {pair} {valence} {cue}\n\n"
                        ),
                        # Deliberately misleading: only the complete config identifies the condition.
                        "factors_varied": ["F8"],
                    }
                )
                samples.extend(result if isinstance(result, list) else [result])
    return MemoryDataset(samples)


@pytest.fixture(autouse=True)
def isolate_prompt_source(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    dataset._prompt_index.cache_clear()
    if request.node.get_closest_marker("huggingface") is None:
        monkeypatch.setattr(dataset, "hf_dataset", _offline_prompts)
    yield
    dataset._prompt_index.cache_clear()
