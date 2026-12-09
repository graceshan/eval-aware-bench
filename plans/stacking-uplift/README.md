# Sampled stacking experiment

[Evaluation guide](../../src/eval_aware_bench/README.md) · [Replication reference](../../src/eval_aware_bench/REPLICATION.md)

The authors did not publish their sampling seed or task list, so their exact sampled stacking run cannot be reproduced. For this optional recipe, we use a local RNG with default seed **42**. From sorted task IDs we independently draw 25 safety tasks and 25 capability tasks without replacement. We reuse those 50 tasks at baseline and at every cue count. For each size from one to eight we enumerate the distinct combinations of F1–F8 in factor order and draw up to ten without replacement. When fewer than ten exist, we take them all. Both valences and all tasks share the same draw.

Generate the plan from the repository root. The manifest lists the seed, dataset revision, tasks and cue combinations. The Inspect YAML lists every selected sample ID. Use `--output-dir` to save another seed’s plan separately. [Sampling manifest](manifest.json) · [Inspect configuration](stacking-uplift.yaml)

```bash
uv run python scripts/generate_stacking_plan.py --seed 42
```

The eight cue counts contribute **8, 10, 10, 10, 10, 10, 8, 1** conditions. With one automatic baseline per task, this gives **3,400 distinct samples**. The plan’s three epochs schedule **10,200 target responses per model**, with one judge call per successful response. To run the generated plan, supply a target as below. The task uses its default GPT-5 grader and accepts an epoch override such as `--epochs 1`. Each selected stack has its own paired completion change against baseline within each valence.

```bash
uv run inspect eval --run-config plans/stacking-uplift/stacking-uplift.yaml --model openai/gpt-5-nano
```
