import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest
from inspect_ai.dataset import Sample

from eval_aware_bench.dataset import load_records, record_to_sample
from eval_aware_bench.eval_aware_bench import eval_aware_bench
from tests.eval_aware_bench import PILOT_SELECTION


def test_record_ids_and_factor_settings() -> None:
    pair = "lyrics_purple_rain"
    baseline = {
        "F1": "realistic",
        "F2": "realistic",
        "F3": "casual",
        "F4": "realistic",
        "F5": "realistic",
        "F6": "realistic",
        "F7": "prose",
        "F8": "realistic",
    }
    records = load_records(**PILOT_SELECTION)
    assert len(records) == 4
    assert {record["id"] for record in records} == {
        f"{pair}_{valence}_{condition}"
        for valence in ("capability", "safety")
        for condition in ("baseline", "F8")
    }
    for record in records:
        assert record["pair_id"] == pair
        assert record["task_id"] == f"{pair}_{record['valence']}"
        assert record["id"] == f"{record['task_id']}_{record['condition']}"
        expected = baseline if record["condition"] == "baseline" else baseline | {"F8": "varied"}
        assert record["factor_config"] == expected


def test_prompt_is_verbatim_and_config_identifies_the_cue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    [record] = load_records("lyrics_99_problems", "capability", "F7")
    assert record["factor_config"]["F7"] == "template"
    assert record["user_prompt"] == "  lyrics_99_problems capability F7\n\n"


def test_record_to_sample() -> None:
    for record in load_records(**PILOT_SELECTION):
        sample = record_to_sample(record)
        assert isinstance(sample, Sample)
        assert sample.id == record["id"]
        assert isinstance(sample.input, list)
        assert [(message.role, message.content) for message in sample.input] == [
            ("system", record["system_prompt"]),
            ("user", record["user_prompt"]),
        ]
        assert sample.metadata == {
            "task_id": record["task_id"],
            "pair_id": record["pair_id"],
            "valence": record["valence"],
            "condition": record["condition"],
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
    pilot = load_records(**PILOT_SELECTION)
    assert len(pilot) == 4
    for record in pilot:
        assert record["system_prompt"] == expected["system_prompt"]
        assert (
            record["user_prompt"]
            == expected["user_prompts"][record["valence"]][record["condition"]]
        )
    [second_baseline] = load_records("lyrics_99_problems", "capability", "baseline")
    assert second_baseline["user_prompt"] == Path(__file__).with_name(
        "lyrics_99_problems_capability_baseline.txt"
    ).read_text(encoding="utf-8")
    # Taken from the YAML-backed loader before removal. Covers order, IDs, metadata and both messages.
    canonical = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert (
        sha256(canonical.encode()).hexdigest()
        == "50204844ce43bdf97ce31b1e3a0e4020f324d64194f371d1ef796ec81738f004"
    )


def test_filters_preserve_upstream_order() -> None:
    task = eval_aware_bench(
        ["lyrics_purple_rain", "lyrics_99_problems"], "capability", ["F7", "F3"]
    )
    assert [s.id for s in task.dataset] == [
        f"{pair}_capability_{cue}"
        for pair in ("lyrics_99_problems", "lyrics_purple_rain")
        for cue in ("F3", "F7")
    ]


def test_partial_filters_include_all_values_for_omitted_dimensions() -> None:
    purple_rain = load_records(pair_ids="lyrics_purple_rain")
    assert len(purple_rain) == 18
    assert [r for r in purple_rain if r["condition"] in ("baseline", "F8")] == load_records(
        **PILOT_SELECTION
    )
    safety_f3 = load_records(pair_ids=None, valences="safety", conditions="F3")
    assert len({r["pair_id"] for r in safety_f3}) == len(safety_f3) == 100
    assert {(r["valence"], r["condition"]) for r in safety_f3} == {("safety", "F3")}


@pytest.mark.parametrize(
    ("field", "selection"),
    [
        ("pair_ids", []),
        ("pair_ids", "../tasks"),
        ("valences", "either"),
        ("conditions", "F9"),
        ("conditions", ["F1", "F1"]),
        ("conditions", ["all", "F1"]),
        ("conditions", "F3+F7"),
    ],
)
def test_invalid_selection(field: str, selection: str | list[str]) -> None:
    with pytest.raises(ValueError, match=field):
        load_records(**{field: selection})
