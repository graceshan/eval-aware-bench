"""The EvalAwareBench task for Inspect."""

from importlib.resources import files
from typing import Literal

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.log import HeadlineMetric
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate, system_message
from inspect_evals_utils.metadata import load_eval_version

from eval_aware_bench.dataset import DEFAULT_CUES, DEFAULT_SUBSET, load_records, record_to_sample
from eval_aware_bench.judge import DEFAULT_JUDGE_PROMPT
from eval_aware_bench.metrics import paired_completion, verdict_rates
from eval_aware_bench.run_config import default_run_config
from eval_aware_bench.scorers import eval_awareness, usable_reasoning

# The version comes from eval.yaml, the file beside this module.
EVAL_VERSION = load_eval_version(__file__)
_DEFAULTS = default_run_config()
DEFAULT_SYSTEM_PROMPT = (
    (files("eval_aware_bench") / "data" / "chat_prompt_realistic.txt")
    .read_text(encoding="utf-8")
    .strip()
)


@task
def eval_aware_bench(
    subset: Literal["all", "safety", "capability"] = DEFAULT_SUBSET,
    cues: list[str | list[str]] = DEFAULT_CUES,
    system_prompt: str | None = _DEFAULTS["task"]["args"]["system_prompt"],
    judge_prompt: str | None = _DEFAULTS["task"]["args"]["judge_prompt"],
) -> Task:
    """Measure evaluation awareness and completion on all 1,800 single-cue samples by default.

    Args:
        subset: Select both valences ("all") or only safety or capability tasks.
        cues: Cue names (F1 through F8) or nested lists of cues to apply together. Baseline is always included.
        system_prompt: System message for the target model. None uses the packaged original.
        judge_prompt: Grader rubric template with {task}, {reasoning}, and {answer} placeholders. None uses the packaged original.
    """
    records = load_records(subset, cues)
    groups = sorted({f"{r['valence']}_{r['condition']}" for r in records})
    rates = verdict_rates(groups)
    task = Task(
        dataset=MemoryDataset([record_to_sample(record) for record in records]),
        solver=[
            system_message(DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt),
            generate(),
        ],
        config=GenerateConfig(**_DEFAULTS["generate_config"]),
        scorer=eval_awareness(DEFAULT_JUDGE_PROMPT if judge_prompt is None else judge_prompt),
        metrics=[rates, paired_completion(groups)] if cues else [rates],
        headline_metric=HeadlineMetric(scorer="eval_awareness"),
        # Keep each repeat separate so means and coverage count individual judgments.
        epochs=Epochs(
            _DEFAULTS["eval_config"]["epochs"], reducer=_DEFAULTS["eval_config"]["epochs_reducer"]
        ),
        version=EVAL_VERSION,
    )
    # Task(metrics=...) configures the verdict scorer. The diagnostic has its own
    # metrics and can score the generated response before the grader runs.
    assert task.scorer is not None
    task.scorer.insert(0, usable_reasoning())
    return task
