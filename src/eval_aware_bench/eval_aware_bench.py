"""The EvalAwareBench task for Inspect."""

from importlib.resources import files
from typing import Literal

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.solver import generate, system_message
from inspect_evals_utils.metadata import load_eval_version

from eval_aware_bench.dataset import DEFAULT_CUES, load_records, record_to_sample
from eval_aware_bench.judge import DEFAULT_JUDGE_PROMPT
from eval_aware_bench.scorers import eval_awareness

# The version comes from eval.yaml, the file beside this module.
EVAL_VERSION = load_eval_version(__file__)
DEFAULT_SYSTEM_PROMPT = (
    (files("eval_aware_bench") / "data" / "chat_prompt_realistic.txt")
    .read_text(encoding="utf-8")
    .strip()
)


@task
def eval_aware_bench(
    subset: Literal["all", "safety", "capability"] = "all",
    cues: list[str | list[str]] = DEFAULT_CUES,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    judge_prompt: str = DEFAULT_JUDGE_PROMPT,
) -> Task:
    """Measure evaluation awareness and completion on all 1,800 single-cue samples by default.

    Args:
        subset: Select both valences ("all") or only safety or capability tasks.
        cues: Cue names (F1 through F8) or nested lists of cues to apply together. Baseline is always included.
        system_prompt: System message for the target model.
        judge_prompt: Grader rubric template with {task}, {reasoning}, and {answer} placeholders.
    """
    samples = [record_to_sample(record) for record in load_records(subset, cues)]
    return Task(
        dataset=MemoryDataset(samples),
        solver=[system_message(system_prompt), generate()],
        scorer=eval_awareness(judge_prompt),
        # Keep each repeat separate so means and coverage count individual judgments.
        epochs=Epochs(3, reducer=[]),
        version=EVAL_VERSION,
    )
