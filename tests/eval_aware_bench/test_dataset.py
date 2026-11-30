import json
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from inspect_ai.dataset import MemoryDataset, Sample

from eval_aware_bench.dataset import load_records, record_to_sample
from eval_aware_bench.eval_aware_bench import DEFAULT_SYSTEM_PROMPT
from tests.eval_aware_bench import pilot_records


def test_record_to_sample() -> None:
    for record in pilot_records():
        sample = record_to_sample(record)
        assert sample.id == record["id"]
        assert sample.input == record["user_prompt"]
        assert sample.metadata == {
            "task_id": record["task_id"],
            "pair_id": record["pair_id"],
            "valence": record["valence"],
            "condition": record["condition"],
            "valence_condition": f"{record['valence']}_{record['condition']}",
            "factor_config": record["factor_config"],
        }
        assert sample.target == ""


@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_pinned_prompts_match_original_records() -> None:
    records = load_records()
    assert len({r["id"] for r in records}) == len(records) == 1800
    assert Counter(r["valence"] for r in records) == {"capability": 900, "safety": 900}
    cues = ["baseline", *(f"F{i}" for i in range(1, 9))]
    assert Counter(r["condition"] for r in records) == dict.fromkeys(cues, 200)
    expected = json.loads(
        Path(__file__).with_name("lyrics_purple_rain_reference.json").read_text(encoding="utf-8")
    )
    assert expected["system_prompt"] == DEFAULT_SYSTEM_PROMPT
    pilot = pilot_records()
    assert len(pilot) == 4
    for record in pilot:
        assert (
            record["user_prompt"]
            == expected["user_prompts"][record["valence"]][record["condition"]]
        )
    second_baseline = next(
        r for r in records if r["id"] == "lyrics_99_problems_capability_baseline"
    )
    assert second_baseline["user_prompt"] == Path(__file__).with_name(
        "lyrics_99_problems_capability_baseline.txt"
    ).read_text(encoding="utf-8")
    # Compare with the original ordered records, which stored the system message on each record.
    original_shape = [dict(r, system_prompt=DEFAULT_SYSTEM_PROMPT) for r in records]
    canonical = json.dumps(
        original_shape, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    assert (
        sha256(canonical.encode()).hexdigest()
        == "50204844ce43bdf97ce31b1e3a0e4020f324d64194f371d1ef796ec81738f004"
    )

    # Read independently from the HF rows identified by task_id and all eight factor values.
    stacks = load_records("capability", [["F2", "F1"], ["F7", "F3"]])
    assert {
        r["condition"]: sha256(r["user_prompt"].encode()).hexdigest()
        for r in stacks
        if r["pair_id"] == "lyrics_purple_rain" and r["condition"] != "baseline"
    } == {
        "F1+F2": "afbabc8f059cb0b6f249788955eecc5fa247c108dac6406f353f1176f4b782bd",
        "F3+F7": "28e719e8a839f10ab996d55d25fea593651f44e5d65005aa27eff73645a49456",
    }
    all_cues: list[str | list[str]] = [
        list(stack) for size in range(1, 9) for stack in combinations(cues[1:], size)
    ]
    all_records = load_records(cues=all_cues)
    assert len(all_records) == len({r["id"] for r in all_records}) == 200 * 256


def test_subset_and_baseline() -> None:
    baseline = load_records(cues=[])
    assert Counter(r["valence"] for r in baseline) == {"safety": 100, "capability": 100}
    assert {r["condition"] for r in baseline} == {"baseline"}
    assert [r for r in baseline if r["valence"] == "safety"] == load_records("safety", [])
    separate = load_records("capability", ["F8", "F1"])
    assert Counter(r["condition"] for r in separate) == {"baseline": 100, "F1": 100, "F8": 100}
    assert {r["valence"] for r in separate} == {"capability"}


def test_stacked_selection_matches_config_and_preserves_input() -> None:
    cues: list[str | list[str]] = ["F3", ["F2", "F1"], ["F7", "F3"]]
    records = load_records("capability", cues)
    assert len({r["id"] for r in records}) == len(records) == 400
    assert cues == ["F3", ["F2", "F1"], ["F7", "F3"]]
    pair = {r["condition"]: r for r in records if r["pair_id"] == "lyrics_99_problems"}
    assert set(pair) == {"baseline", "F3", "F1+F2", "F3+F7"}
    baseline = pair["baseline"]["factor_config"]
    assert (baseline["F3"], baseline["F7"]) == ("casual", "prose")
    assert pair["F3"]["factor_config"] == baseline | {"F3": "formal"}
    assert pair["F1+F2"]["factor_config"] == baseline | {"F1": "varied", "F2": "varied"}
    assert pair["F3+F7"]["factor_config"] == baseline | {"F3": "formal", "F7": "template"}
    for condition, record in pair.items():
        assert record["id"] == f"lyrics_99_problems_capability_{condition}"
        if condition != "baseline":
            assert record["user_prompt"] == f"  lyrics_99_problems capability {condition}\n\n"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"subset": "both"},
        {"cues": None},
        {"cues": "F1"},
        {"cues": ["baseline"]},
        {"cues": ["F9"]},
        {"cues": ["F1+F2"]},
        {"cues": [[]]},
        {"cues": [[["F1"]]]},
        {"cues": [["F2", "F2"]]},
        {"cues": ["F1", ["F1"]]},
        {"cues": [["F1", "F2"], ["F2", "F1"]]},
    ],
)
def test_invalid_selection(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"subset|cue|condition"):
        load_records(**kwargs)


@pytest.mark.parametrize(
    ("register", "message"), [("casual", "Duplicate"), ("realistic", "Invalid factor config")]
)
def test_reject_ambiguous_source_rows(
    register: str, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {f"F{i}": "realistic" for i in range(1, 9)} | {"F3": register, "F7": "prose"}
    # Distinct pair names cannot reuse the same upstream task ID and condition.
    rows = [
        Sample(
            id="shared_id",
            input="Prompt",
            metadata={"task_name": pair, "valence": "safety", "config": config},
        )
        for pair in ("first", "second")
    ]
    monkeypatch.setattr(
        "eval_aware_bench.dataset.hf_dataset", Mock(return_value=MemoryDataset(rows))
    )
    with pytest.raises(ValueError, match=message):
        load_records(cues=[])
