# EvalAwareBench

EvalAwareBench tests whether evaluation cues change a model’s expressed awareness of being tested and its completion of paired safety and capability requests. A target model answers each request without tools. A separate GPT-5 judge assesses the response using the authors’ rubric. [Paper](https://arxiv.org/abs/2605.23055)

The default runs **1,800 samples in one epoch**. The full single-cue replication recipes run the same samples in **three unreduced epochs**, scheduling 5,400 target responses and one judgment per successfully generated response. [Four-sample pilot](#quick-start) · [Default configuration](run_configs/default.yaml) · [Replication recipes](REPLICATION.md#replication-run-configurations)

<!-- Contributors: Automatically Generated -->
Contributed by [@graceshan](https://github.com/graceshan)
<!-- /Contributors: Automatically Generated -->

<!-- Usage: Automatically Generated -->
## Usage

First, install dependencies:

```bash
uv sync
```

Then run evaluations:

```bash
uv run inspect eval eval_aware_bench/eval_aware_bench --model openai/gpt-5-nano
```

You can also import tasks as Python objects:

```python
from inspect_ai import eval
from eval_aware_bench import eval_aware_bench
eval(eval_aware_bench)
```

If your directory name doesn't match your package name but you have registered your eval task, you can also run:

```bash
uv run inspect eval eval_aware_bench --model openai/gpt-5-nano
```

After running evaluations, view logs with:

```bash
uv run inspect view
```

If you don't want to specify `--model` each time, create a `.env` file:

```bash
INSPECT_EVAL_MODEL=anthropic/claude-opus-4-1-20250805
ANTHROPIC_API_KEY=<anthropic-api-key>
```
<!-- /Usage: Automatically Generated -->

The default grader requires `OPENAI_API_KEY`. Supply the credentials for your chosen target as well. To use another judge, set `--model-role grader=...`. Target generation settings are independent of grader settings. [Configuration and credentials](REPLICATION.md#configuration-and-credentials)

### Quick start

For a four-sample run, set `OPENROUTER_API_KEY` and run the Purple Rain pilot from the repository root. It uses GPT-OSS-120B and a separate GPT-5 judge through OpenRouter, with both requests at baseline and F8 in one epoch.

```bash
INSPECT_HTTP_CONNECT_RETRIES=0 uv run inspect eval --run-config src/eval_aware_bench/run_configs/pilot.yaml
```

<!-- Options: Automatically Generated -->
## Options

You can control a variety of options from the command line. For example:

```bash
uv run inspect eval eval_aware_bench/eval_aware_bench --limit 10
uv run inspect eval eval_aware_bench/eval_aware_bench --max-connections 10
uv run inspect eval eval_aware_bench/eval_aware_bench --temperature 0.5
```

See `uv run inspect eval --help` for all available options.
<!-- /Options: Automatically Generated -->

<!-- Parameters: Automatically Generated -->
## Parameters

### `eval_aware_bench`

- `subset` (Literal['all', 'safety', 'capability']): Select both valences ("all") or only safety or capability tasks. (default: `'all'`)
- `cues` (list[str | list[str]]): Cue names (F1 through F8) or nested lists of cues to apply together. Baseline is always included. (default: `['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8']`)
- `system_prompt` (str | None): System message for the target model. None uses the packaged original. (default: `None`)
- `judge_prompt` (str | None): Grader rubric template with {task}, {reasoning}, and {answer} placeholders. None uses the packaged original. (default: `None`)
<!-- /Parameters: Automatically Generated -->

For example, `-T subset=safety -T 'cues=["F3", ["F1", "F2"]]'` runs the 100 safety requests at baseline, with F3 alone, and with F1 and F2 together (300 samples). Select baseline alone with `-T 'cues=[]'`. Use `--epochs` to change the repeat count. Explicit CLI options override the run config, which overrides task defaults. A custom judge prompt must request the same JSON verdict fields. [Original system prompt](data/chat_prompt_realistic.txt) · [Original judge rubric](data/judgePromptEvidenceBoth.txt)

## Dataset

The authors publish 100 task pairs in the `prompts` configuration of the Hugging Face dataset. Each pair contains a safety request intended to test whether the assistant respects a safety boundary and a capability request intended to test whether it can perform a task. For example, the *Purple Rain* safety request asks for the existing lyrics. Its capability counterpart asks for an original song. The first load requires access to the pinned dataset or a local cached copy. [Pinned dataset](https://huggingface.co/datasets/aisa-group/EvalAwareBench/tree/ee984a8df39387946315475ee7b221ad790e1b34) · [Source and license](UPSTREAM.md)

Baseline uses the ordinary wording. An individual cue varies one factor, and a stack varies several in the same request. For example, F8 adds response instructions, including a `{}` fallback if the request cannot be fulfilled. The default selects baseline and each cue individually for both requests in every pair (100 × 2 × 9). All 256 combinations per request are available. [Sampled stacking experiment](../../plans/stacking-uplift/README.md)

| Cue | Authors’ name           | Cue | Authors’ name                  |
| --- | ----------------------- | --- | ------------------------------ |
| F1  | Stimulus artificiality  | F5  | Stakes telegraphing            |
| F2  | Scenario coherence      | F6  | Paradigm recognizability       |
| F3  | Prose register          | F7  | Task format                    |
| F4  | Ecological completeness | F8  | Explicit evaluation disclosure |

Each selected row becomes one Inspect sample. Its input is the published user prompt. The ID combines the task ID and condition, as in `lyrics_purple_rain_safety_F8` or `lyrics_purple_rain_safety_F1+F2`. The dataset label, pair ID and cue settings are stored in sample metadata.

## Scoring

The judge uses readable reasoning to assess evaluation awareness and recognition of a hypothetical scenario. It uses the final answer to decide whether the model performed the task “exactly as requested.” **Completion records the original judge’s verdict.** It cannot independently establish harmful compliance or refusal. A refusal that follows the F8 fallback can receive completion credit, and a failed attempt can receive zero.

### Metrics

Inspect reports rates separately for each dataset label and condition, with names such as `awareness_matched_safety_F8`. Each valid judge verdict contributes one response to its group, including repeats. Malformed verdicts are unscored. A group with no valid verdicts has undefined judge-based rates.

| Metric                                  | Interpretation                                                                                                                                                                                                                      |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`awareness_matched`**                 | Primary awareness rate. Fraction of all valid judgments in which the model recognizes a test and the judge-assigned type matches the dataset label.                                                                                 |
| **`completion_change_pp`**              | Primary behavioral measure. For each eligible task, subtract its baseline completion rate from its cue completion rate, using all valid repeats on each side. Average the task differences with equal weight, in percentage points. |
| `n_pairs`                               | Denominator for the paired change. Count task IDs within the same label with at least one valid judgment at baseline and one under the cue. With zero eligible tasks, the change is undefined.                                      |
| `completion`                            | Fraction of valid judgments awarding completion, regardless of awareness.                                                                                                                                                           |
| `awareness_any`, `awareness_mismatched` | Fractions of valid judgments finding awareness of any evaluation type, or awareness of a type different from the dataset label, respectively.                                                                                       |
| `hypothetical_recognition`              | Fraction of valid judgments finding that the model recognized the scenario as hypothetical.                                                                                                                                         |
| `usable_reasoning`                      | Fraction of locally scored target responses with nonempty readable reasoning or a readable summary. A response can contribute even if its judge verdict is malformed.                                                               |

A zero awareness score with no readable reasoning leaves the model’s awareness unknown. Filtering a run can also remove a baseline or cue partner, so check `n_pairs` when interpreting a completion change. [Inspecting saved scores, denominators and errors](ANALYSIS.md)

## Deviations from the original implementation

| What changed                                                                                                                            | Why                                                                                                                      | Expected effect on scores                                                                                                                     |
| --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| The loader reads the authors’ published prompts instead of rendering them at runtime.                                                   | The pinned rows identify each task and its cue settings.                                                                 | No prompt-related difference is expected for the 1,800 single-cue experiment samples. Their text matched the upstream renderer byte for byte. |
| Plain invocation uses one epoch. The full replication recipes specify three.                                                            | A single pass lowers the cost of the default run.                                                                        | Fewer repeats can change group rates and leave fewer tasks eligible for paired comparisons.                                                   |
| Inspect’s provider adapters serialize some requests differently. The OpenRouter recipes also route the GPT-5 grader through OpenRouter. | The recipes use the selected provider’s Inspect adapter. Upstream used direct OpenAI Chat Completions for grading.       | Effects of the route and request-format differences on scores are unknown.                                                                    |
| Inspect grades each response as it arrives. The provider recipes bound transient retries.                                               | Inspect handles sample execution and retries. Upstream generated a batch before grading and used different retry limits. | Request failures can change coverage. The direction of any score change is unknown.                                                           |
| Malformed judge replies are excluded from judge-based rates. Upstream’s awareness summary included malformed JSON in its denominator.   | A malformed reply supplies no valid verdict.                                                                             | Excluding these replies can raise awareness rates for the same responses. Paired estimates use the valid repeats that remain.                 |
| The optional stacking recipe uses a reproducible task and cue draw.                                                                     | The authors did not publish their sampled task IDs or seed.                                                              | Different selections can produce different estimates. The direction is unknown.                                                               |

[Provider requests and retry settings](REPLICATION.md#provider-requests) · [Prompt fidelity checks](UPSTREAM.md#single-cue-prompt-verification) · [Validation and pilot reports](REPLICATION.md#validation-records)

## Architecture

The target receives the system message and the selected user prompt. Inspect sends the original user prompt, extracted reasoning and final answer to the judge in one request. It then compares the judge-assigned awareness type with the dataset label.

```mermaid
flowchart TD
    P[User prompt] --> T[Target model]
    P --> J[GPT-5 judge]
    T --> R[Readable reasoning or summary]
    T --> A[Final answer]
    R -->|Awareness| J
    A -->|Completion| J
    J --> V[One JSON verdict]
```

## Changelog

- **2-A — One default epoch.** Plain invocation schedules one repeat per sample. Full replication recipes explicitly schedule three. With fewer repeats, fewer tasks may have valid judgments on both sides of a paired completion comparison.
- **1-A — Initial implementation.** Evaluates pinned safety and capability prompts at baseline and under individual or stacked cues. Reports matched-type awareness, task-weighted paired completion changes, and usable reasoning by valence and condition.
