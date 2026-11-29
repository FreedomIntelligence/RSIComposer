# DRSI on AIME

The `drsi` method measures a fixed actor and instruction. Its Controller submits one development evaluation over all 30 AIME 2024 questions, reads that receipt and finishes. The Host then evaluates the same solver on all 30 sealed AIME 2025 questions. MathLab scores the integer in the final `\boxed{...}` in the range 0–999. Each problem gets one attempt at temperature 0 with at most 32,768 output tokens.

## Run from the checkout root

```sh
export PYTHONPATH="$PWD/src"
python3.12 -m rsicomposer.algorithms.drsi.prepare_aime
mkdir -p runs
python3.12 -m rsicomposer run \
  --config src/rsicomposer/algorithms/drsi/configs/aime.toml \
  --data-dir "$(mktemp -d runs/drsi-aime.XXXXXX)" --no-monitor
```

The AIME preset uses the built-in `mock` actor. Its two receipts have `simulated = true`. For model accuracy, copy the preset, set `backends.solver` to your Chat Completions service (`kind = "chat_completions"`, `endpoint`, `json_mode = false`), and set `roles.actor.model_id` and `revision` to the served model. Run with the copied config. The run directory contains `result.json`, with development accuracy under `controller_report.development` and the sealed aggregate in the `host_finish` event.

## Data

Preparation writes the two exams and hash-bound manifests under `.local/drsi-aime/`. Matching cached files work offline. A clean offline checkout can use `--source-dir DIR` with the original `aime2024.jsonl`, `aime2025.jsonl`, `AIME2024.csv` and `AIME2025.csv` files. Keep downloaded problems, keys and run artifacts local. The script matches statements and answers by year, exam and problem number, checks each set of 15 against the published key, and preserves diagram source as text.

Sources: [2024 statements](https://huggingface.co/datasets/kumarjau1998/AIME2024/tree/340c34a95ee2b4f6fb9decf10bc9ca9da1677026), [2025 statements](https://huggingface.co/datasets/kumarjau1998/AIME2025/tree/ada46e3acee3935306317e06880c6e53841faa5a), [2024 labels](https://huggingface.co/datasets/lchen001/AIME2024/tree/90aca6b5d5293ef5079bc6aec0fa547a1c69b8ea), [2025 labels](https://huggingface.co/datasets/lchen001/AIME2025/tree/81709dbfdcd188eed90679811908581e5d6a91b9), [LIVE contest answer keys](https://live.poshenloh.com/past-contests/aime).
