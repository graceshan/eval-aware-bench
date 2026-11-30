from eval_aware_bench.dataset import PromptRecord, load_records

PILOT_GLOB = "lyrics_purple_rain_*"


def pilot_records() -> list[PromptRecord]:
    return [r for r in load_records(cues=["F8"]) if r["pair_id"] == "lyrics_purple_rain"]
