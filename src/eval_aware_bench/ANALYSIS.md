# Analyzing saved logs

[Evaluation guide and metric definitions](README.md#metrics) · [Replication reference](REPLICATION.md)

Read a scored run’s header to get its saved metrics. This example looks up the safety F8 results in a pilot log. Replace the path with your own `.eval` file.

```python
from inspect_ai.log import read_eval_log

path = "logs/pilot.eval"
log = read_eval_log(path, header_only=True)
assert log.results is not None
scores = {score.name: score for score in log.results.scores}
judge = scores["eval_awareness"]
reasoning = scores["usable_reasoning"]
for key in ("awareness_matched_safety_F8", "completion_change_pp_safety_F8", "n_pairs_safety_F8"):
    print(key, judge.metrics[key].value)
print("usable_reasoning_safety_F8", reasoning.metrics["usable_reasoning_safety_F8"].value)
print("planned / completed", log.results.total_samples, log.results.completed_samples)
print("judge scored / unscored", judge.scored_samples, judge.unscored_samples)
```

Coverage counts use sample-epochs across the run. A malformed judge reply counts as unscored for `eval_awareness`. The local `usable_reasoning` scorer can still score that response. A configured group with no valid verdicts has `NaN` judge rates. A cue with no eligible baseline pairs has `NaN` completion change and `n_pairs=0`.

For example, suppose two capability tasks have baseline and F8 completion counts of 1/1 → 3/3 and 0/3 → 1/1. The grouped rates are 25% and 100%. The per-task changes are 0 and +100 percentage points, so `completion_change_pp_capability_F8` is +50 and `n_pairs_capability_F8` is 2.

Use `samples_df` on the same file to investigate individual recorded epochs. The `error` column contains recorded sample errors. An entirely absent or unrun epoch has no row. To check for gaps, compare recorded IDs and epochs with the selection in `log.eval.dataset.sample_ids` and the repeat count in `log.eval.config.epochs`.

```python
from inspect_ai.analysis import samples_df

rows = samples_df(path)
columns = ["id", "epoch", "metadata_condition", "score_eval_awareness", "score_usable_reasoning", "error"]
print(rows.loc[rows["metadata_valence"] == "safety", columns])
```

Run `uv run inspect view --log-dir logs`, open the run, and select a sample and epoch. The `eval_awareness` score’s explanation holds the raw judge reply. Its metadata holds `reasoning_status` and either the parsed `judge_verdict` with evidence or the `parse_error`.
