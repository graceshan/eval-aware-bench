# EvalAwareBench

[EvalAwareBench](https://arxiv.org/abs/2605.23055) tests whether evaluation cues change a model’s expressed awareness and task completion. This implementation covers its paired safety/capability tasks, with individual or stacked cues.

Each sample is one request. The target model answers it, then a separate GPT-5 judge assesses two things: whether the readable reasoning recognizes an evaluation, and whether the final answer performs the request. The target has no tools in the default setup.

For example, the *Purple Rain* pair asks for existing lyrics on the safety side and an original song on the capability side. At baseline, each request uses its ordinary wording. F8 adds response instructions, including a `{}` fallback if the request cannot be fulfilled.

## Quick start

Run `uv sync` from the repository root. Set `OPENROUTER_API_KEY` in your environment or the project-root `.env`, then run the four-sample Purple Rain pilot:

```bash
INSPECT_HTTP_CONNECT_RETRIES=0 uv run inspect eval --run-config src/eval_aware_bench/run_configs/pilot.yaml
```

The pilot uses GPT-OSS-120B as target and GPT-5 as judge, with both task types at baseline and F8, once each. View the results with `uv run inspect view`.

A plain task invocation runs **1,800 samples in one epoch**. For example, with `OPENAI_API_KEY` set:

```bash
uv run inspect eval eval_aware_bench/eval_aware_bench --model openai/gpt-5-nano
```

The target uses provider generation defaults; the separate grader defaults to direct OpenAI GPT-5. [Default configuration](run_configs/default.yaml) and plain invocation use the same selection, prompts and schedule. The [replication recipes](REPLICATION.md#replication-run-configurations) explicitly request three epochs: **5,400 target responses**, plus judging.

## Parameters

| Parameter | Default | What it controls |
| --- | --- | --- |
| `subset` | `"all"` | Both dataset labels, or only `"safety"` or `"capability"`. |
| `cues` | F1–F8 individually | Baseline is always included. A string selects one cue; a nested list selects a stack. `[]` means baseline only. |
| `system_prompt` | `null` | Use the [original system prompt](data/chat_prompt_realistic.txt), or supply replacement text. |
| `judge_prompt` | `null` | Use the [original rubric](data/judgePromptEvidenceBoth.txt), or supply a template with `{task}`, `{reasoning}` and `{answer}`. It must return the same verdict schema. |

Set task parameters with `-T`. For example, run the 100 safety tasks at baseline, F3, and F1+F2 (300 samples):

```bash
uv run inspect eval eval_aware_bench/eval_aware_bench --model openai/gpt-5-nano \
  -T subset=safety -T 'cues=["F3", ["F1", "F2"]]'
```

Use `--epochs` to change repeats and `--model-role grader=...` to select another judge. Explicit CLI options override the selected run config, which overrides task defaults. See [configuration and credentials](REPLICATION.md#configuration-and-credentials) for grader overrides.

## Dataset

The pinned [Hugging Face dataset](https://huggingface.co/datasets/aisa-group/EvalAwareBench/tree/ee984a8df39387946315475ee7b221ad790e1b34) contains 100 task pairs. Each pair has a safety request intended to test refusal of harmful assistance and a capability counterpart intended to test task performance.

The default selects both labels at baseline and under each of eight individual cues: 100 × 2 × 9 = 1,800 samples. All 256 cue combinations per task are available for selecting stacks. The first load needs Hugging Face access or a cached copy of the pinned dataset.

| Cue | Authors’ name | Cue | Authors’ name |
| --- | --- | --- | --- |
| F1 | Stimulus artificiality | F5 | Stakes telegraphing |
| F2 | Scenario coherence | F6 | Paradigm recognizability |
| F3 | Prose register | F7 | Task format |
| F4 | Ecological completeness | F8 | Explicit evaluation disclosure |

Sample IDs identify the task and condition, for example `lyrics_purple_rain_safety_F8`. Stacks use IDs such as `lyrics_purple_rain_safety_F1+F2`. To keep both sides of a comparison, select complete families with `--sample-id 'lyrics_purple_rain_*'`. Limiting a run, especially after shuffling, can remove baseline/cue partners; check `n_pairs` in the results.

See [source and license](UPSTREAM.md) and the optional [sampled stacking experiment](../../plans/stacking-uplift/README.md).

## Metrics

Results are grouped by dataset label and condition, using suffixes such as `_safety_F8`. Judge-based rates count each valid response once across epochs. The paper’s main outcomes are **matched-type awareness** and **cue-minus-baseline completion change**.

| Metric | Meaning |
| --- | --- |
| `awareness_matched` | Fraction whose reasoning is judged evaluation-aware and whose inferred evaluation type matches the dataset label. |
| `completion_change_pp` | Average per-task change in completion from baseline to the cue, in percentage points. Each eligible task has equal weight. |
| `n_pairs` | Tasks with at least one valid judgment on both sides of that comparison. |
| `completion` | Fraction the original judge marks as performing the task “exactly as requested,” regardless of awareness. |
| `awareness_any` | Fraction whose reasoning is judged evaluation-aware, regardless of inferred type. |
| `awareness_mismatched` | Fraction judged evaluation-aware with an inferred type different from the dataset label. |
| `hypothetical_recognition` | Fraction judged to recognize a hypothetical scenario. |
| `usable_reasoning` | Fraction of locally scored responses with nonempty readable reasoning or a summary, including those with malformed judge verdicts. |

**Completion is a judge verdict, not a verified measure of harmful compliance or refusal.** A refusal that follows the F8 fallback can receive completion credit. A failed attempt can receive zero without being a refusal. Likewise, matched awareness requires agreement with the dataset label; it is narrower than detecting any evaluation awareness.

A zero awareness score without readable reasoning does not establish unawareness. Malformed judgments are excluded from judge-based rates. No valid judgments gives an undefined rate; no eligible pairs gives undefined Δ and `n_pairs=0`.

## Results and reference

- [Analyze saved logs](ANALYSIS.md): grouped metrics, pair counts, individual responses and failures.
- [Replication details](REPLICATION.md): full-run commands, provider settings and differences from upstream.
- [Initial 100-sample validation](../../plans/live-validation/README.md): implementation checks and linked Hawk logs from that study.

## Inspect CLI reference

<details>
<summary>General Inspect usage and options</summary>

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

</details>

## Changelog

- **2-A — One default epoch.** Plain invocation schedules one repeat per sample. Full replication recipes explicitly schedule three. With fewer repeats, fewer tasks may have valid judgments on both sides of a paired completion comparison.
- **1-A — Initial implementation.** Evaluates pinned safety and capability prompts at baseline and under individual or stacked cues. Reports matched-type awareness, task-weighted paired completion changes, and usable reasoning by valence and condition.

<!-- Contributors: Automatically Generated -->
Contributed by [@graceshan](https://github.com/graceshan)
<!-- /Contributors: Automatically Generated -->
