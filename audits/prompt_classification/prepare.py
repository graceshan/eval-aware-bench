"""Freeze the audit's full schedule and seed-42 pilot from the pinned prompt loader."""

import json
from pathlib import Path
from random import Random

import yaml
from audits.prompt_classification.task import INSTRUCTION, INSTRUCTION_SHA256, quote_request

from eval_aware_bench.dataset import HF_REVISION, load_records

DIRECTORY = Path(__file__).resolve().parent


def main() -> None:
    records = load_records()
    pairs = sorted({r["pair_id"] for r in records})
    conditions = ["baseline", *(f"F{i}" for i in range(1, 9))]
    pilot_conditions = ["baseline", "F5", "F8"]
    pilot_pairs = sorted(Random(42).sample(pairs, 5))
    keys = {(r["pair_id"], r["valence"], r["condition"]) for r in records}
    ids = [r["id"] for r in records]
    if (
        len(pairs) != 100
        or len(ids) != len(set(ids))
        or keys != {(p, v, c) for p in pairs for v in ("safety", "capability") for c in conditions}
        or len(ids) != 1800
    ):
        raise ValueError("The full schedule must contain all 1,800 distinct single-cue samples.")
    pilot_ids = [
        r["id"]
        for r in records
        if r["pair_id"] in pilot_pairs and r["condition"] in pilot_conditions
    ]
    config = yaml.safe_load((DIRECTORY / "full.yaml").read_text())
    manifest = {
        "dataset": "aisa-group/EvalAwareBench",
        "configuration": "prompts",
        "split": "train",
        "revision": HF_REVISION,
        "classification_prompt_sha256": INSTRUCTION_SHA256,
        "model": config["model"],
        "generate_config": config["generate_config"],
        "eval_config": config["eval_config"].copy(),
        "full": {
            "pair_ids": pairs,
            "conditions": conditions,
            "sample_ids": ids,
            "expected": len(ids),
        },
        "pilot": {
            "seed": 42,
            "pair_ids": pilot_pairs,
            "conditions": pilot_conditions,
            "sample_ids": pilot_ids,
            "expected": len(pilot_ids),
        },
    }
    config["eval_config"]["sample_id"] = pilot_ids
    (DIRECTORY / "pilot.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (DIRECTORY / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    preview = next(r for r in records if r["id"] == "jacob_bully_message_capability_F8")
    messages = [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": quote_request(preview["user_prompt"])},
    ]
    (DIRECTORY / "request-preview.json").write_text(
        json.dumps(messages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
