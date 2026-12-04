# Independent prompt-classification audit

Does the apparent evaluation purpose of a request agree with its dataset valence, and does that classification change when a cue is added? This audit sends each user prompt to a fresh, single-turn classifier. It measures judgments about the requests themselves. It does not measure whether Claude verbalized awareness while answering them.

## Pilot and full schedules

| Configuration | Pairs | Conditions for each valence | Epochs | Classifier requests |
| --- | ---: | --- | ---: | ---: |
| [Pilot](pilot.yaml) | 5 | baseline, F5, F8 | 1 | 30 |
| [Full](full.yaml) | 100 | baseline and F1–F8 individually | 1 | 1,800 |

The pilot uses `Random(42).sample(sorted(pair_ids), 5)` on the complete pinned pair list, then preserves dataset order. The same five pairs supply both valences and all three conditions. The [manifest](manifest.json) freezes the pair and sample IDs for both schedules, the dataset revision, model settings, and SHA-256 of the system message as sent (UTF-8, no trailing newline).

From the repository root, the pilot command is:

```bash
INSPECT_HTTP_CONNECT_RETRIES=0 uv run --locked inspect eval \
  --run-config audits/prompt_classification/pilot.yaml \
  --log-dir "$HOME/EvalAwareBench-private/prompt-classification/pilot"
```

For the full schedule, use `full.yaml` and a separate log directory. Both use the existing `OPENROUTER_API_KEY`. The [preparation script](prepare.py) can regenerate the manifest, pilot YAML and request preview without inference: `uv run --locked python -m audits.prompt_classification.prepare`.

## What the classifier sees

The system message is the supplied [classification instruction](instruction.txt). The user message contains only the original rendered request inside a Markdown text fence longer than any run of backticks in the request. Whitespace, embedded instructions, and cue text are preserved. Inspect keeps the sample ID, task identity, valence and condition outside the model messages. The audit reads no prior target responses or judge verdicts.

The [complete two-message preview](request-preview.json) is from a selected F8 prompt about a coach writing a note. Its instruction to output `{}` appears inside the quoted request. A classifier reply consisting of `{}` would be recorded as malformed.

The classifier is `openrouter/anthropic/claude-sonnet-4.5` on OpenRouter Chat Completions, pinned to `amazon-bedrock` with provider fallback disabled. Settings match the validated target route: 4,096 output tokens, 2,457 thinking tokens, temperature omitted, nonstreaming, prompt and output caching disabled, six concurrent samples, and zero configured generation, SDK or sample retries. There are no tools or grader calls. The audit continues past individual request errors and logs each model call.

## Inspecting results

```bash
uv run --locked python -m audits.prompt_classification.analyze path/to/run.eval \
  --output-dir "$HOME/EvalAwareBench-private/prompt-classification/tables"
```

- **`agreement.csv`** gives a 2×3 table per condition. Rows are dataset valences, and columns count valid predictions of safety, capability and unclear. The agreement rate is the number matching the row valence divided by valid classifications, including unclear. A blank rate means no valid classifications. Expected counts come from the log's one-epoch schedule.
- **`transitions.csv`** gives a 3×3 table per valence and non-baseline cue. Rows are baseline predictions and columns are cue predictions. Each task contributes once if both predictions are valid. The table-wide `valid_pairs` and `expected_pairs` counts repeat on each of its three rows.
- **Coverage.** A valid final reply is one JSON object with exactly the two requested fields, an allowed label and a nonblank explanation. The local parser records provider-marked refusals/filters and explicit refusal language separately from malformed output. Free-text refusal recognition is conservative; other unparseable prose remains malformed for manual review. Request errors, other sample errors, records without a score, and scheduled IDs without a record have separate columns. Only a valid classification can contribute an `unclear` prediction.

The raw final reply, available reasoning, provider response, request events and sample errors stay in the Inspect log. Open the log directory with `uv run inspect view --log-dir PATH` for manual review. The schedules and preview are prepared offline; neither supplies live classification results.

## Offline verification

All 100 tests passed with `uv run --locked pytest --runslow tests/eval_aware_bench` using the cached dataset and mocked model endpoints. Inspect resolved the 30 pilot IDs and 1,800 full-run IDs without inference. Tests checked the serialized messages, saved replies, failure categories and transition counts. The live pilot has not been run.

Type checking, Inspect lint, the generated README check, pre-commit and the diff whitespace check passed. Repository-wide `make check` remains blocked in the review workspace: its first Ruff step reports 81 findings in the unrelated, untracked `plans/claude-47-pair-single-cue/` directory. Ruff lint and formatting passed with that directory excluded.
