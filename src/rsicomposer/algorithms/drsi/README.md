# DRSI on AIME

The `drsi` method has two modes. The static baseline measures a fixed solver instruction once. Prompt search starts with the same instruction and can revise both the solver prompt and the rule used to propose its successor. Both modes use all 30 AIME 2024 questions for development. On normal completion the Host measures the selected instruction on all 30 sealed AIME 2025 questions. MathLab scores the integer in the final `\boxed{...}` in the range 0–999. Each problem gets one attempt at temperature 0. The fixed and prompt-search presets allow up to 32,768 generated tokens per answer on both splits.

## Prepare the AIME data

```sh
export PYTHONPATH="$PWD/src"
python3.12 -m rsicomposer.algorithms.drsi.prepare_aime
mkdir -p runs
```

The step writes AIME 2024, 2025 and 2026, 30 questions each, and three manifests:

| Manifest | Splits |
| --- | --- |
| `manifest-dev-2024-2025-test-2026.json` | `dev` is AIME 2024 and 2025 (60 questions), `test` is AIME 2026 (30 questions) |
| `manifest-dev-2024-2025.json` | `dev` is AIME 2024 and 2025, no test split |
| `manifest.json` | `dev` is AIME 2024, `test` is AIME 2025 |

The 2026 statements and answers come from two pinned files, and the answers of each paper are checked against a hash of its key. Problem 10 of 2026 AIME II asks for the sum of all possible values of BC (850); another published edition of that problem asks for the greatest value (340).

## Fixed AIME baseline with a served actor

The fixed baseline uses `Qwen/Qwen3.5-9B` on `http://127.0.0.1:8000/v1`. The Controller evaluates the 30 development questions, then the Host evaluates the 30 sealed questions. Each request allows up to 32,768 generated tokens. [Fixed-model preset](configs/aime_chat.toml)

Set `MODEL_DIR` to the local copy of snapshot `c202236235762e1c871ad0ccb60c8ee5ba337b9a` and start vLLM on an available GPU. The 40,960-token context leaves 8,192 tokens for the input and chat template alongside the full answer budget. [Qwen3.5-9B snapshot](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)

```sh
vllm serve "${MODEL_DIR:?set MODEL_DIR to the local model snapshot}" \
  --served-model-name Qwen/Qwen3.5-9B --host 127.0.0.1 --port 8000 \
  --language-model-only --dtype bfloat16 --max-model-len 40960 \
  --max-num-seqs 1 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.30 \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

In another shell at the checkout root, launch the fixed evaluation on the prepared data.

```sh
export PYTHONPATH="$PWD/src"
RUN_DIR=$(mktemp -d runs/drsi-static-qwen35-9b-32768.XXXXXX)
python3.12 -m rsicomposer run --config src/rsicomposer/algorithms/drsi/configs/aime_chat.toml \
  --data-dir "$RUN_DIR" --durable --no-monitor
```

For an offline wiring check, use the mock preset. Its receipts have `simulated = true`. [Smoke-test preset](configs/aime.toml)

| Component | Implementation used in a fixed run |
| --- | --- |
| Controller policy | The static Controller registers the fixed instruction with `math.register`, evaluates it once on the whole `dev` split with `math.evaluate`, selects it with `math.select` and reports its score. |
| Controller Harness and memory | The stock `ResearchControllerHarness` prepares each decision window. Its `DecisionMemory` persists decisions and observed operation receipts in `decision_memory.json`. |
| Domain agent and evaluation | The DRSI Lab speaks the `artifact-search/v1` profile over `MathLab`. It pins each registered solver by content hash, runs it with `InstructionRuntime` and the configured actor, applies the competition-integer verifier, and stores sample traces. After the Controller finishes, the Lab asks the Host to evaluate the selected solver on the sealed split. |
| Host and evidence | The host accounts model calls, enforces split access, and stores shared experience in `experience.sqlite3`. The `--durable` CLI option checkpoints the run for `rsicomposer resume --data-dir "$RUN_DIR" --no-monitor`. |

In `result.json`, `controller_report.development` contains the development accuracy, sample count, simulation flag, call ID and candidate ID. The receipt in the `host_finish` event contains the sealed aggregate, execution metrics and simulation flag. The saved run configuration identifies the actor, scoring inputs and generation limit.

## Prompt search

For development on both years, run the AIME preparation step and use the [AIME 2024 and 2025 development preset](configs/aime_2024_2025_dev.toml). Each instruction is scored on all 60 questions. The Controller selects by total correct out of 60, and the Lab receipt also gives the two yearly scores out of 30.

To search on AIME 2024 and 2025 and measure the result on questions the search never saw, give the Lab `manifest-dev-2024-2025-test-2026.json` with `split_roles = { dev = "dev", test = "sealed" }`. The Controller evaluates only `dev`. After it finishes, the Host measures the selected solver on the 30 AIME 2026 questions and records the totals in the `host_finish` event; the Controller and the proposer never receive them. The Lab option `test_trials` (1 to 16, default 1) is how many answers per question that final measurement takes; with a sampling actor one answer per question is too noisy to compare two solvers. Add `30 × test_trials` to the model-call budget. `test_trials` is not available in `inference_search`. With `monitor_sealed = true` in the run config the Host also measures each new incumbent on the test split while the search runs and shows it in RSIMonitor only; add `30 × test_trials` model calls per expected incumbent. DRSI reports the starting solver as an incumbent only when the first round keeps it.

`initial_instruction = ""` starts a prompt search from the actor with no instruction: the system text is the benchmark's answer format alone and the question is the user message. With `rounds = 0` this measures the model as it is. `inference_search` needs a nonempty starting instruction.

For 20 consecutive rounds on all 60 development problems, use the [fixed-rule preset](configs/aime_2024_2025_fixed20.toml) or the [open-rule preset](configs/aime_2024_2025_open20.toml). Each round starts with the selected solver and rewrite rule from the preceding round. Both presets use the same Host budget.

The [inference settings preset](configs/aime_2024_2025_inference20.toml) runs the open-rule search with a joint solver candidate. Each proposal supplies an instruction, `temperature`, `top_p`, `max_output_tokens`, and `enable_thinking`. The initial settings are 0, 1, 32,768, and false. A candidate receives one answer per problem. A fixed per-problem seed makes stochastic proposals comparable on each item. The Lab registers the instruction and settings as one candidate, grades the final answer text, and records the candidate in the trace. Search reuses a score only for the same instruction and settings. In every mode, `evaluation_concurrency` in the Lab config sets how many problems the actor answers at once; the Lab records the value in the protocol when it is above 1.

For the first closed loop, use the one-round preset. The seed rule proposes two solver instructions from the measured development score. Each distinct candidate is evaluated on the same 30 AIME 2024 questions. A candidate must beat the incumbent to replace it. The Host evaluates the selected solver on AIME 2025. [One-round solver-prompt preset](configs/aime_prompt_only.toml)

Set `framework.method.config.controller.mode = "prompt_search"`. The Controller samples two solver instructions per round from the `decision_maker` model. Both solver-prompt and rule proposals use temperature 0.7. Both start from the same incumbent and see the same history of development measurements. Normally both proposals use the current rewrite rule. In an unlocked round the Controller also asks for a revised rule and uses it for the second proposal. A solver replaces the incumbent on a strict development gain. A new rule is adopted only if its offspring strictly beats both the round's starting solver and the offspring from the current rule. This tests the next proposal from a rule over a one-round horizon. The search reuses a completed evaluation when it encounters the same instruction again.

| `unlock` | When the Controller tries a new rule |
| --- | --- |
| `adaptive` | After `patience` consecutive rounds without a strict solver gain (default 1) |
| `fixed` | The initial rule proposes both solvers throughout the run |
| `always` | Every round |
| `scheduled` | From `unlock_round` onward, counting from 1 (default 2) |

The actor and proposer share the same Qwen3.5-9B service and checkpoint. Each request can generate up to 32,768 tokens. Run from the checkout root after preparing the data. [AIME search preset](configs/aime_search.toml)

```sh
PYTHONPATH=src python3.12 -m rsicomposer run \
  --config src/rsicomposer/algorithms/drsi/configs/aime_search.toml \
  --data-dir "$(mktemp -d runs/drsi-search.XXXXXX)" --durable --no-monitor
```

With three rounds the AIME preset allows up to 249 model calls including the final 30 sealed answers. Duplicate proposals can reduce actual cost. A new solver takes two Lab operations, `register` and `evaluate`; a repeated solver reuses its measurement and takes none. A search of R rounds needs at most 4R + 5 decision steps (17 for three rounds). The presets' `max_decision_steps` cover this. To compare unlock policies, use the same models, data, starting prompts and Host budget, and either the same number of rounds or the same `max_evaluations` (below), and record actual call counts. The Controller report records development measurements, the selected solver, its rewrite rule and the round decisions. The Host accepts the selection only for a solver measured on the whole development split, and the sealed evaluation measures that solver. The sealed score is in the separate Host finish event. A durable run can continue with `rsicomposer resume --data-dir <its-run-directory> --no-monitor`.

### Compare candidates when one evaluation is noisy

With a sampling actor, one 60-problem evaluation of the same instruction varies by several problems from run to run, so a single higher score often is luck, and a lucky score then stays as the bar for every later candidate. Three Controller options address this. With none of them set the search behaves as described above.

| Option | Effect |
| --- | --- |
| `trials` | Every evaluation asks the Lab for this many answers per problem (1 to 16, default 1). A problem's score is its fraction of correct answers and the candidate's score is the mean. Set `actor_temperature` above 0 so the answers differ, and raise `evaluation_concurrency` and the model-call budget by the same factor. Not available in `inference_search`, whose protocol seeds one answer per problem. |
| `remeasure_incumbent` | Each round starts with another evaluation of the incumbent. Its score is the mean over all its evaluations, so a lucky first score moves toward the true one. Adds one evaluation and one decision step per round. |
| `min_gain` | A candidate replaces the incumbent only if it exceeds the incumbent's score by more than this, in units of the primary metric (default 0). The second candidate of a round must still strictly beat the first. |
| `incumbent_trials` | Each new incumbent, the starting solver included, is evaluated once more with this many answers per problem (0 to 16, default 0 = off) before the next round compares candidates with it. It is measured once, not every round, so a measurement that decides many comparisons carries more answers. In a round that needs it, it stands in for the `remeasure_incumbent` evaluation. Not available in `inference_search`. |
| `confirm_trials` | A candidate whose first evaluation strictly beats the incumbent is evaluated once more with this many answers per problem (0 to 16, default 0 = off), and its pooled score is then compared with the incumbent's and `min_gain`. A candidate that does not beat the incumbent costs one evaluation; one that does costs two, so answers go to the comparisons that might change the incumbent. The round record gives the arm's first score as `screen_score` and `confirmed`. Not available in `inference_search`. |

A candidate proposed again reuses its earlier measurement. A score pools the answers of all a candidate's evaluations. The Controller report gives `evaluations`, the number of evaluations a reported score averages, and `trials`, the answers per problem they pool. With `max_evaluations`, a round starts only if the evaluations left cover a pending entry evaluation and both candidates with their confirmations. The selected candidate's score is still the best of many measurements; to report it, measure the selected instruction again in separate runs. A run with `rounds = 0` and that instruction as `initial_instruction` does this: it evaluates the starting instruction once with the same `trials`, selects it and asks for no proposal.

A candidate proposed again costs no evaluation, so two searches of the same number of rounds can spend different amounts. To compare searches at equal cost, give each the same `max_evaluations` and a `rounds` high enough not to end the search first (at most 100). The count covers every evaluation, including the first one and the incumbent's repeats. A round starts only while the evaluations left cover its two candidates and its incumbent evaluation; otherwise the search selects and finishes, so up to two evaluations can stay unused. The Controller report gives `evaluation_budget` with the number used and the limit.

### Judge a new rule over several rounds

By default a new rule is judged in the round that proposed it, on one solver and one evaluation, which is mostly noise when two evaluations of similar solvers differ by a few points. With `rule_trial_rounds` above 1 (at most 100) a new rule stays on trial for that many rounds. In each of them the current rule and the trial rule both propose a solver from the same incumbent, the better solver can replace the incumbent as usual, and no other rule is proposed. A round counts when both solvers are instructions the search had not measured before; the Controller then records the gain: how far the trial rule's solver exceeded the current rule's. A proposal that repeats the incumbent or an earlier instruction, or that is not valid, makes its round count for nothing: a repeat shows nothing about what the rule writes next, and its known score would otherwise enter round after round. After the last round the trial rule is adopted if more than half of the rounds counted and the median gain exceeds `rule_min_gain` (default 0, in units of the primary metric). The median keeps one broken proposal on either side from deciding. A trial costs no evaluation beyond the two solvers each round already has. Each round of a trial has `rule_trial` in the Controller report, with the round's `gain` (null when the round did not count) and, in the last round, all `gains` and the `median_gain`. A search that ends during a trial keeps the current rule.

### Show the proposer what the Lab reported

By default the proposer sees each measured instruction and its score. Two Controller options name the [feedback fields](../../../../docs/components.md#feedback-fields) of the Lab that it also reads. The Host hands the Controller these fields and no others, and the run stops at startup if the Lab does not declare one of them.

| Option | What the Controller does with the fields |
| --- | --- |
| `outcome_fields` | Requests them with every evaluation and counts their values over the items. Each measurement in the proposer's history carries the counts, for example how many answers were `truncated`. |
| `evidence_fields` | Before each round, reads them with `read_feedback` for `evidence_items` (default 4) of the incumbent's lowest-scoring items, a different group each round. The proposer receives the rows as the Lab reported them, with text cut to `evidence_chars` characters (default 1200). With `evidence_per_problem = true` the items come from different problems: each problem's lowest-scoring answer, instead of several answers to one problem. |
| `overview_fields` | Before each round, reads them for every answer of the incumbent's latest evaluation, with text cut to `overview_chars` (default 600). The proposer receives `incumbent_overview`, one entry per problem: the fields all its answers share once, then each answer's score and remaining fields. |

```toml
[framework.method.config.controller]
outcome_fields = ["status"]
evidence_fields = ["input", "output", "status", "predicted"]
```

### Give the proposer the full context

More options decide how much the proposer sees and what it may write:

| Option | Default | What it does |
| --- | --- | --- |
| `history_rows` | 8 | Measured candidates in each request, the most recently evaluated last (at most 200) |
| `history_chars` | 512 | Characters of each earlier instruction shown (at most 2048) |
| `max_candidate_chars` | 2048 | Longest instruction or rule a proposal may be (16 to 2048); a longer one is an invalid proposal |
| `proposer_guidelines` | `""` | Text added to every solver and rule request as fixed guidelines. A rewritten rule cannot remove them, so they keep Self-Reflection from writing, for example, rules about specific development problems |
| `rule_feedback` | `true` | Whether rule requests also carry the Lab feedback (`incumbent_evidence`, `incumbent_overview`); solver requests always do. Per-problem feedback tends to pull a rule toward solving or patching those problems |
| `rule_guidelines` | `""` | Fixed guidelines added to rule requests only, after `proposer_guidelines`; for example what a rule is, so a rewritten rule does not become a solver instruction or a one-time edit |
| `rule_history` | `false` | Rule requests carry `rule_history`: every rewritten rule judged so far, the rule it was compared with, its solvers' gains (or both arms' scores without a trial) and whether it was adopted |

`harness` selects the [agent harness](../../../../docs/components.md#agent-harnesses) the proposer runs on, for example `{name = "native"}` or `{name = "dsh"}`. Each proposal is then the one turn of a fresh session on the `decision_maker` model, so the two arms of a round stay independent samples; without `harness` each proposal is one direct model request at temperature 0.7 with `max_output_tokens` as its reply limit. On a harness the sampling and reply limit are the harness's own options instead, so set them to match, for example `{name = "native", config = {temperature = 0.7, max_output_tokens = 32768}}`. The model calls are accounted by the Host either way.

```toml
[framework.method.config.controller]
overview_fields = ["input", "status", "predicted"]
evidence_fields = ["output", "status", "predicted"]
evidence_per_problem = true
history_rows = 200
history_chars = 2048
max_candidate_chars = 800
proposer_guidelines = "Write strategies that help on problems you have not seen. Never refer to a specific problem, its numbers or a method that only fits it."
```

On AIME 2024 and 2025 (60 problems, three answers each) such a request measured 17,000 Qwen3.5 tokens with 10 candidates in the history and 26,000 with 36, so serve the decision model with a context window that holds the request plus `max_output_tokens` (32,768 by default).

With `trials` above 1 the fields are counted and read per answer. The DRSI math Lab declares `item`, `status`, `predicted`, `output`, `output_tokens`, `seconds`, `input` and `reference`. Leave `reference` out unless the proposer may see the answers: on a development split that is also the reported score, an instruction can then memorize them. Reading evidence, and reading the overview, each add one Lab operation and one decision step per round. The round record in the Controller report lists which items the proposer was shown. The Self-Reflection Controllers below do not read feedback fields yet.

## Self-Reflection on the rewrite rule

The reflection presets treat a change of rewrite rule as a Controller update and test it in nested runs. The parent Controller measures the starting instruction once on the 60 development problems of the [two-year manifest](#prepare-the-aime-data). In each round it asks the `decision_maker` model for a revised rewrite rule, then starts two child Controllers through the Self-Reflection Lab from the same incumbent solver. One child proposes a solver with the current rule and the other with the revised rule. Each child makes one proposal and scores it on all 60 problems.

The revised rule is adopted only if its solver strictly beats both the incumbent and the current rule's solver. A tie or a missing arm keeps the current rule. Otherwise the current rule's solver replaces the incumbent if it scored strictly higher. Formal trials reject simulated backend responses, so these presets need a served model.

| Preset | Rounds | Actor requests |
| --- | --- | --- |
| [Matched pair](configs/aime_reflection_pair.toml) | 1 | Sequential, temperature 0 |
| [Ten rounds](configs/aime_reflection10.toml) | 10 | Sequential, temperature 0 |
| [Ten rounds, batch 8](configs/aime_reflection10_batch8.toml) | 10 | 8 concurrent, temperature 0 |
| [Ten rounds, batch 8, T=0.7](configs/aime_reflection10_t07_batch8.toml) | 10 | 8 concurrent, temperature 0.7 |

The reflection Controllers (`drsi_reflection_parent`, `drsi_reflection_trial`) and their scoring Lab (`drsi_reflection_math`) are built in. Run from the checkout root after preparing the data, with `backends.chat.endpoint` pointing at the served model.

```sh
export PYTHONPATH="$PWD/src"
RUN_DIR=$(mktemp -d runs/drsi-aime-reflection10.XXXXXX)
python3.12 -m rsicomposer run \
  --config src/rsicomposer/algorithms/drsi/configs/aime_reflection10.toml \
  --data-dir "$RUN_DIR" --durable --no-monitor
```

## Measure a finished search's incumbents on the test split

Mode `replay` takes a list of instructions and makes each the incumbent in turn: it registers it, evaluates it once on the development split and reports it as the incumbent, then selects the last one. It proposes nothing. Run it with `monitor_sealed = true` (see [run config](../../../../docs/config.md)) and the Host measures each instruction on the sealed split as it becomes the incumbent, so the board shows how a finished search's incumbents score on the test split, in their original order. A development split of a few problems keeps its own evaluations cheap.

```toml
[framework.method.config.controller]
mode = "replay"
instructions = ["", "First applied instruction", "Second applied instruction"]
labels = ["start", "round 2", "round 9"]
```

## Watch a run in RSIMonitor

The commands above pass `--no-monitor`. To follow a run on the board, omit that flag and put `--data-dir` directly under the directory the Monitor serves (`rsimonitor --runs-dir`); the Monitor reads only what a run publishes while it executes. Every DRSI mode reports each measured solver as a version: the baseline, then `Round N control` and `Round N challenger` in prompt search, or `Round N current rule` and `Round N revised rule` under Self-Reflection. Each version links to its development evaluation, and each round reports whether the incumbent was kept or replaced. The Self-Reflection trials are measured in nested runs; the parent's board shows those evaluations under the `reflect` operation that returned them. Each trial also publishes its own snapshot and appears under the parent in the run list; the `reflect.start` receipt links to it.

## Use the prompt search on another task

`drsi_prompt_search` drives any Lab that publishes the `artifact-search/v1` profile and takes `{"instruction": ...}` candidates; `drsi_inference_search` needs `{"instruction": ..., "inference_settings": ...}` candidates. The Host refuses the pairing at startup if the Lab under the Controller's `lab` alias does not publish the profile. The profile does not fix the candidate shape, so a Lab with another shape, such as GEPA's component-keyed candidate, rejects the first `register`. OPRO's Lab, the shared `PromptSearchLab` and the DRSI Lab qualify.

The Controller registers each new solver as `{"instruction": ...}` and keeps the returned `candidate_id`. It evaluates that ID on the whole development split named by `split` (default `dev`) with `indices: null`, and selects the winner by its ID. It reads the receipt fields the profile defines: `valid`, `scored`, one entry of `scores` per item, and the Lab's declared primary metric in `quality_metrics`. A metric with direction `minimize` works the same way, and a tie keeps the incumbent. The Lab decides what happens after the Controller finishes: for example, its sealed split is evaluated on the selected candidate, or on the selected candidate and the baseline.

The proposer receives `task_description`, the current instruction, the rewrite rule, the Lab's primary metric name and direction, and the development history. Each history entry contains an instruction, its measured score, item count and simulation flag. Give the actor's job and output contract in `task_description` and its starting prompt in `initial_instruction`. For example, a plugin providing a support-ticket routing Lab that publishes the profile could use these sections in its run config.

```toml
[framework.controller]
name = "drsi_prompt_search"

[framework.controller.config]
mode = "prompt_search"
lab = "tickets"
split = "dev"
task_description = "Route each support ticket to a team. Return one of the team labels supplied with the ticket."
initial_instruction = "Choose the team responsible for the ticket and return its label."
rounds = 1
unlock = "fixed"

[framework.labs.tickets]
name = "ticket_routing"  # Name registered by the task's plugin.
```

A Lab built on `SearchRegistry` (`algorithms/shared/search_registry.py`) gets `register` and `select` and the Host invariants; it implements `evaluate`. See [component pairing](../../../../docs/compose.md#pair-a-registered-controller-with-a-lab).

## Data

Preparation writes the two exams and hash-bound manifests under `.local/drsi-aime/`. Matching cached files work offline. A clean offline checkout can use `--source-dir DIR` with the original `aime2024.jsonl`, `aime2025.jsonl`, `AIME2024.csv` and `AIME2025.csv` files. Keep downloaded problems, keys and run artifacts local. The script matches statements and answers by year, exam and problem number, checks each set of 15 against the published key, and preserves diagram source as text.

Sources: [2024 statements](https://huggingface.co/datasets/kumarjau1998/AIME2024/tree/340c34a95ee2b4f6fb9decf10bc9ca9da1677026), [2025 statements](https://huggingface.co/datasets/kumarjau1998/AIME2025/tree/ada46e3acee3935306317e06880c6e53841faa5a), [2024 labels](https://huggingface.co/datasets/lchen001/AIME2024/tree/90aca6b5d5293ef5079bc6aec0fa547a1c69b8ea), [2025 labels](https://huggingface.co/datasets/lchen001/AIME2025/tree/81709dbfdcd188eed90679811908581e5d6a91b9), [LIVE contest answer keys](https://live.poshenloh.com/past-contests/aime).
