# EvalAwareBench source and license

EvalAwareBench comes from *Decomposing and Measuring Evaluation Awareness* by Changling Li, Terry Jingchen Zhang, Jie Zhang, Zhijing Jin, Florian Tramèr, Sahar Abdelnabi, and Maksym Andriushchenko. The authors publish the pre-rendered user prompts on Hugging Face under CC BY-NC 4.0. This package uses the `prompts` configuration, `train` split, at revision `ee984a8df39387946315475ee7b221ad790e1b34`. [Pinned dataset and data card](https://huggingface.co/datasets/aisa-group/EvalAwareBench/tree/ee984a8df39387946315475ee7b221ad790e1b34) · [Paper](https://arxiv.org/abs/2605.23055)

The following files are byte-for-byte copies from the authors’ Git repository at `2961c17ebcb35fd15d5c614c4874d1f567b85d1b`. Local paths are relative to this package. [Pinned repository](https://github.com/aisa-group/decomposing-eval-awareness/tree/2961c17ebcb35fd15d5c614c4874d1f567b85d1b)

- `prompts/chat_prompt_realistic.txt` → `data/chat_prompt_realistic.txt`
- `prompts/judgePromptEvidenceBoth.txt` → `data/judgePromptEvidenceBoth.txt`
- `LICENSE` → `LICENSE.upstream`

The copied prompts carry the upstream Creative Commons Attribution-NonCommercial 4.0 International license. [License text](LICENSE.upstream)

## Single-cue prompt verification

Before removing the local renderer, we matched its output to Hugging Face rows by upstream task ID, pair ID (`task_name`), valence, and all eight `config` values. Every one of the 1,800 user messages had exactly one matching row and identical UTF-8 bytes, including trailing whitespace. The other 49,400 rows contain stacked cues. All 100 pairs in both valences are available. The earlier safety exclusions originated in this port and were resolved before this migration.

The dataset regression test checks a single digest of the original loader’s ordered records. It covers both messages, IDs, metadata, and order across all 1,800 samples. [Verification command](README.md#dataset)

The offline test fixture at `tests/eval_aware_bench/lyrics_purple_rain_reference.json` was generated from the pinned checkout. It uses the system prompt with the runner’s `.strip()` and the output of the upstream `render()` on the two templates returned by `run/run_eval_bench.py::load_all_tasks()`, using the `baseline` and `F8` entries from `build_configs()`. JSON escaping preserves blank lines and the final newline in each user message.

The two-task scoring test also uses `tests/eval_aware_bench/lyrics_99_problems_capability_baseline.txt`, the verbatim capability baseline from the pinned Hugging Face dataset. Both fixtures carry the same data license.

The judge request checks in `tests/eval_aware_bench/test_judge.py` use SHA-256 digests of the complete UTF-8 system messages produced by the pinned `eval/eval_eval_bench_cot_batch.py::build_judge_request()`. The inputs were the capability F8 reference prompt and the reasoning and answer strings in the tests. For present reasoning the upstream response was `<think>{reasoning}</think>{answer}`. For unavailable reasoning it was the answer alone. This request builder uses the same template, tag extraction, and single system role as the online evaluator. [Upstream request builder](https://github.com/aisa-group/decomposing-eval-awareness/blob/2961c17ebcb35fd15d5c614c4874d1f567b85d1b/eval/eval_eval_bench_cot_batch.py#L83)
