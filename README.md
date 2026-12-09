# EvalAwareBench

An [Inspect](https://inspect.aisi.org.uk/) implementation of [EvalAwareBench](https://arxiv.org/abs/2605.23055), which tests whether evaluation cues change a model’s expressed awareness and responses. A target model answers a request; a separate GPT-5 judge checks its reasoning for evaluation awareness and its answer for task completion.

The default runs 1,800 prompts once. Paper-replication recipes run them three times.

## Getting started

From the repository root, install dependencies:

```bash
uv sync
```

For a four-sample smoke test, set `OPENROUTER_API_KEY` in your environment or the git-ignored project-root `.env` file. The pilot uses GPT-OSS-120B as the target and GPT-5 as the judge.

```bash
INSPECT_HTTP_CONNECT_RETRIES=0 uv run inspect eval --run-config src/eval_aware_bench/run_configs/pilot.yaml
uv run inspect view
```

See the [evaluation guide](src/eval_aware_bench/README.md) for the dataset, parameters, scores and full-run commands.

## Documentation

- [Evaluation guide](src/eval_aware_bench/README.md)
- [Replication configurations and differences from upstream](src/eval_aware_bench/REPLICATION.md)
- [Analyzing saved logs](src/eval_aware_bench/ANALYSIS.md)
- [Dataset and prompt provenance](src/eval_aware_bench/UPSTREAM.md)
- [Initial 100-sample validation](plans/live-validation/README.md)
- [Development, tests and coding-agent setup](CONTRIBUTING.md)

## Checks

```bash
make check
make test
```

Test markers and optional checks are described in [CONTRIBUTING.md](CONTRIBUTING.md).
