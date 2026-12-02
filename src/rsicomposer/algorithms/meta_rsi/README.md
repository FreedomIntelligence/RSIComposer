# MetaRSI-derived workflow

This method implements the [MetaRSI operator/scheduler paradigm](https://arxiv.org/html/2609.06396v2#S4) on RSIComposer. The original paper's weights, training setup, and benchmark gains are **not** reproduced by this project. The default CPU preset is a mechanism test; the optional local Transformers path runs supervised LoRA, not the paper's full training recipe.

RSIComposer discovers this built-in algorithm through the package’s `register(registry)` entry; no `--plugin` flag is needed. Use `framework.method.name = "meta_rsi"` for both scheduling modes. Set `framework.method.config.labs.math.model_driven = true` for model-authored scheduling, and declare the backend that its [decision calls](#model-driven-decision-calls) use. Omitting the flag or setting it to `false` selects the rule-based reference, which needs no backend. The model-driven Controller uses the stock Controller Harness for native cross-term adoption.

The Math Lab and Controller must agree at mount on the operation mode. The rule-based Controller proposes a `parent`, `operator`, `round` and `profile`; a model-driven Lab also requires `strategy`. The paper kernel additionally requires the typed program step, transition guidance and capability epoch, and uses a different release operation signature. These configurations are not interchangeable even when the operation names match. A model-driven Controller and its Lab must also agree on the decision model the Lab serves.

For the paper method on **one domain (AIME)** use the [cold-start protocol and mechanism checklist](AIME.md#paper-method-on-aime). `aime_run_config --paper-kernel` emits a `meta_rsi` config with `model_driven = true` and the paper kernel. The default `meta_rsi` CPU fixture below tests the rule-based reference, not the paper scheduler. These public definitions are v3; use the original framework revision to resume a previous run.

## Run the CPU fixture

Run from the RSIComposer checkout root with Python 3.12+:

```bash
PYTHONPATH=src python -m rsicomposer run \
  --config src/rsicomposer/algorithms/meta_rsi/configs/cpu/meta_rsi.json \
  --data-dir runs/meta-rsi-fixture --no-monitor
```

Use a fresh run directory. No API key, weights, or training packages are needed. The arithmetic engine deliberately has staged capabilities: accuracy goes from 1/3 to 2/3 after the selected Domain Harness change, then to 1 after a **simulated** Model operator. The scheduler comparison starts both arms from the same snapshot: the incumbent Data-first arm gains 0, the Harness-first challenger gains 1/3 in the same one-proposal horizon. The Host adopts the challenger. The vertical proposal-profile and Controller Harness trials retain the incumbent when there is no extra gain or no change in trial actions. An isolated ablation (set `meta_targets` to `["controller_harness"]`) holds policy settings fixed and lets the evidence projection alone change the next action from Data to Harness. The bounded-ledger variant gains 1/3 over the recent-observation variant's 0 and is adopted in that ablation. These synthetic scores are not research results.

## What can actually change

| Surface | Mechanism | What a run can establish |
|---|---|---|
| RSI Policy | Scheduler order (horizontal), and per-operator proposal profile (vertical) | A config diff, two matched receipts, and a Host adoption only after positive excess next-round gain |
| Controller Harness | Projection of development evidence into the policy context: recent observation vs bounded ledger | A separately tested projection; no changes to memory backend, skills, tools, or permissions |
| Domain Harness | Bounded prompt template and optional use of verified training exemplars in that prompt | A different immutable candidate and a measured selection (or rejection); no tool, skill, MCP, or memory-mechanism change |
| Domain Agent | An adapter trained from verified trajectories on a fixed local base model | A positive optimizer-step receipt plus adapter digests in real mode; selection is separate, so training does not imply adoption |

The Data operator generates trajectories on the train cohort, verifies them with the fixed MathLab verifier, and deduplicates them. Neither evaluation labels nor Controller history are training data. A non-regressing Data change with more verified trajectories may be retained even when it has no immediate accuracy gain; this is an enabling state change, not an accuracy gain. Operators mutate only one of data, domain harness, or model. Search scores are diagnostic; development validation determines selection. A tie never adopts a Controller revision.

The parent captures an adapter-free `S1` after warmup. Each meta pair is executed sequentially through SelfReflection in isolated child Applications from the same candidate ID, with equal proposal horizon and allocated budget. The train cohort is the same (portable verified trajectories); child search/validation and parent search/validation/test are disjoint. The parent reads nested **Lab** receipts, checks protocol identity, normal finish, baseline equality, and work completion, and compares excess improvement. Its report separates child budget/observed wall time from task-operator measurements. The native `host.adopt_controller` operation installs a new Controller version with resumable parent state; a successful child job does not adopt by itself. Child applications have no sealed split and cannot recurse into SelfReflection. On normal finish, the Host alone scores baseline and selected candidates on the sealed test, after all decisions are closed.

This is a bounded implementation: the meta comparison excludes Model-RSI and adapter transfer, reuses a small development cohort for meta comparisons, and compares equal requested horizons, not identical compute per operator. Measured wall times include process overhead. The local LoRA engine does not use the provider's model-call/token metering; caps on rows, generated tokens, optimizer steps, and elapsed budgets should be set for the intended machine. A single tiny evaluation set cannot establish statistical significance.

Trial input approval is part of the v2 registered method. At initial binding the parent Lab fixes the three child roles (train, search, validation), their protocols and counts, and hashes of the ordered, interpreted benchmark names, IDs, questions and reference answers. It passes only these aggregate bindings to the Controller. A child Controller version carries the binding to its own Lab: validation uses the rows actually mounted, not a second read of the path. Each trial receipt attests the same binding; returned evaluation roles, counts and protocols must also match. Repointing a manifest at identical frozen data is valid; changing development cohorts or field mappings invalidates the arm, so it cannot support adoption. Checkpoint recovery and Controller replacement retain the original approval. A candidate that first introduces trials into a run without approval only prepares an offer for its own seed call; reviewing a rejected candidate does not choose the run's comparison data.

## Model-driven decision calls

In the model-driven modes (with or without the paper kernel) the model under improvement authors the schedule: which operator runs next, a rewrite of one operator's policy, and the scheduler review after each term. The Controller makes these calls itself, through the host model service. The Math Lab does not decide; it holds the base model and every adapter it trains in its own engine, and serves that engine as a host backend of kind `lab`. A model-driven run config declares that backend and binds `roles.decision_maker` to it:

```json
"backends": {"math_engine": {"kind": "lab"}},
"roles": {"decision_maker": {"backend_id": "math_engine", "model_id": "your-base-model", "revision": "base"}}
```

`aime_run_config` writes this block. You choose the backend ID and `model_id`; the role's `revision` names the Lab's pinned base model. The Lab serves the backend when it is built, and the Controller and the Lab check at mount that they mean the same model: a model-driven Controller does not mount without the block. See [run configuration](../../../../docs/config.md#rolesrole) for `lab` backends.

- **Acting weights.** The Lab's `seed`, `propose`, `diagnose` and `snapshot` receipts state a candidate's weights in `model`: the Lab's ID of an adapter, or `null` for the base model. The working candidate's weights author routes and operator rewrites. With the paper kernel the base model always writes the scheduler review, and only after the Lab's read-only `confirm_release` operation confirms what the review says about the release: its term is the latest release, and the candidate is the one the Lab deployed and still selects, with that decision, as the review's incumbent. If the Lab refuses, no model is called and the review is recorded as rejected with `operation_failed`.
- **Admission.** The first time an adapter has to act, the Controller requests `host.admit_model` with `{"lab": "math", "model": <adapter>, "role": "decision_maker"}`. The Lab's `export_model` describes the adapter, the host activates it at the next checkpoint boundary, and the Controller calls it from then on as revision `<adapter>` of the role's model. Candidates that differ only in data or prompt share an adapter and one admission. The Lab's backend refuses a revision that the host has not activated. With real weights, activation registers the adapter and loads nothing: every call loads the base model and the adapter in a leased rollout worker, as the Lab's own generations do.
- **Decode.** There is one decode: greedy, thinking off, at most 768 new tokens, with the round as seed (the arithmetic fixture engine has no token cap to apply). The request carries these settings and the Lab's backend refuses any other, so the `decode` label in each record names what ran.
- **Record.** `controller_report.policy_decisions` holds one record for each decision: term, round, phase, working candidate, acting candidate, the model called, the decode label, the request and response digests, and the parsed outcome. The record is durable Controller state. The host also journals the full request and response of every call under `model_accounts/` and counts it against `budget.model_calls`.
- **Replay.** A decision call is not a Lab receipt. If a durable run stops inside `decide()`, that decision was not checkpointed; when the run continues from the last checkpoint, `decide()` runs again and repeats its calls. The decode is greedy, so the same reply is expected; if it differs, the run follows the repeated call. The record of the earlier call was never checkpointed, so the log keeps one record for that request, and the Controller refuses to add a second record for a request it has already recorded. The host journal lists both calls.
- **Decision steps.** A decision call runs inside `decide()` and costs no decision step. Each admission costs one, and so does each `confirm_release`. `max_decision_steps` therefore counts Lab and host operations only, and the value that `aime_run_config` emits leaves room for one admission per trained adapter, one `prepare` per proposal and one confirmation per term.

## Model-driven proposal authoring

The Controller also authors each operator's own model requests: the diagnosis and proposal text that a Data, Harness or Model proposal is built from. The Lab runs the operator and gates the result; it does not write the request. The exception is Data with the paper kernel, whose semantic reviews, diagnosis, proposal and revisions the Lab still decodes inside `propose`, with the same weights and decode, until a later change moves them too.

| Mode | Who authors what |
|---|---|
| Model-driven, no paper kernel: Data, Harness, Model | Controller: one proposal per operator, when the Lab will ask for one |
| Paper kernel: Harness | Controller: per search shard a diagnosis and then, if the Lab would accept it, a proposal. The shard formation, replays and choice of the shard winner stay in the Lab |
| Paper kernel: Model | Controller: a diagnosis, then a portfolio of up to two training recipes. Fitting and ranking them stay in the Lab |
| Paper kernel: Data | Lab, inside `propose` (unchanged) |

For that last case the Lab already offers `gate_authored`, which reports for each authored Data draft whether it still needs a review or a revision; the shipped Controller does not use it yet.

**Operation sequence.** For each proposal the Controller authors:

1. It sends `math.prepare` with the `propose` arguments and `split` (`train` for Data, `search` for a paper-kernel Harness, none otherwise). The Lab runs and stores that proposal's one train or search rollout and returns the *brief*: the aggregates, digests and bounds that every request is built from with `authoring.py`. Review items are artifact references. The brief never holds labels or completions.
2. Inside the same `decide()` it builds each request from the brief alone and calls `roles.decision_maker` through the host, with the same weights and decode as its decision calls. The weights are those of the proposal's parent: the base model, or its adapter, which the Controller asks the host to admit first if it has not acted yet. Calls run in the order the Lab consumes them. The Controller parses a diagnosis to decide whether a shard needs a proposal.
3. It sends `math.propose` with `prepare_id` and `authored`, the replies keyed by request binding. The Lab stores each reply in its existing write-once file before deriving anything from it, then caps, parses and checks it under its own bounds exactly as it would its own decode. A prepared `propose` in these modes never decodes: a missing reply is refused, naming its kind and binding. A bare `propose` (no `prepare_id` or `authored`) still decodes in the Lab, so direct Lab callers keep working until that path is removed. The Controller no longer sends one.

The checks that guarded a reply the Lab decoded still run in the Lab, on the supplied reply:
- the response caps
- the diagnosis parse and its shard-signature check
- proposal and portfolio parsing under Lab-computed bounds, including eligible exemplars, recipe choices, duplicate recipes and task materialization
- first-writer-wins storage
- the round bound of 4096 on the decode seed

The host's `lab` backend refuses any decode other than the fixed one.

**Record.** `controller_report.authored_calls` holds one record per authored call: term, round, parent candidate, operator, `prepare_id`, binding, kind, the model called, the decode label, the digests of the request messages and of the (capped) reply, and the seconds taken. After `propose`, each record states whether the Lab `stored` the reply. The Controller refuses a second record for a binding.

**Replay.** As with decision calls, a `decide()` repeated from the last checkpoint repeats its authored calls. The Lab's first-writer-wins files keep a repeated call from forking a proposal. If a file already holds a reply for a binding, that reply wins and the receipt lists the binding in `authored_superseded`. The Controller's record then adopts the Lab's digest and keeps its own as `superseded_response_sha256`. A reply the Lab did not ask for is listed in `authored_unused` and recorded as not stored. That is expected in two cases:
- a model-driven Data proposal authored while the verified recoveries might fill the remaining data capacity, after which the Lab asks for none
- after a superseded diagnosis changed what the Lab asks for

Any other unused reply means the Controller and the Lab disagree about the proposal, and the run stops. If a superseded reply leaves the Lab needing a reply the Controller did not send, `propose` is refused and the attempt is recorded as `operator_failed`.

**Cost.** Each `prepare` costs one decision step: a Data, Harness or Model proposal now takes two Host operations instead of one. Paper Data still takes one. Authored calls cost no decision step. They are host model calls, counted against `budget.model_calls` and journaled under `model_accounts/` as the Controller's. Each call's seconds enter the term's `task_operation_costs` as `models.generate` with phase `author`, and with the paper kernel also the horizontal phase ledger, which covered them when they ran inside `propose`.

## Run with real weights

1. Prepare the adjunct environment (e.g. an isolated Python 3.13 venv) with `torch==2.8.0`, `transformers==4.56.2`, and `peft==0.17.1` for the small CPU example. These are not required dependencies of RSIComposer.
2. Opt in to data preparation. This downloads and verifies the upstream sources from [the pinned OpenAI GSM8K commit](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c), then writes both manifests and provenance. Add `--source-dir` to use a pinned local upstream checkout instead. The destination must not exist.

   ```bash
   PYTHONPATH=src python -m rsicomposer.algorithms.meta_rsi.prepare_gsm8k \
     --output-dir data/meta-rsi-gsm8k
   ```

3. Place verified local Transformers files at `models/smollm2-135m-instruct-12fd25f/` (or override both Lab paths). The example uses [SmolLM2-135M-Instruct at `12fd25f77366fa6b3b4b768ec3050bf629380bac`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). Copy regular files for config, tokenizer, and `model.safetensors` (SHA-256 `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`), not symlinks to a cache. The Lab fingerprints the resulting local model tree and does not fetch weights.
4. Run the [real GSM8K preset](<configs/gsm8k.json>) from the checkout root. Use absolute paths for the two manifests and model directories if launching elsewhere.

   ```bash
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python -m rsicomposer run \
     --config src/rsicomposer/algorithms/meta_rsi/configs/gsm8k.json \
     --data-dir runs/meta-rsi-gsm8k --no-monitor
   ```

### Checked small GSM8K pilot

A real CPU pilot used 16 shared training questions and three examples per development/test cohort (`--train-count 16 --dev-count 3 --sealed-count 3`). Data-RSI yielded no verifier-passing trajectories, so the Model operator was not eligible in that run. The three matched meta comparisons retained the incumbent. The sealed baseline and selected accuracies were both 0/3. This is a reproducibility finding for this small model and setup, not evidence of gains or evidence against the original method.

### Verify just the real adapter path

The [real LoRA smoke preset](<configs/cpu/real_lora_smoke.json>) uses the same pinned base but does **not** require GSM8K preparation. It seeds three labeled trajectories from the arithmetic **train** cohort, which the Lab re-verifies, and proposes one real LoRA update. It does not test self-generated data collection or run meta trials.

```bash
OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python -m rsicomposer run \
  --config src/rsicomposer/algorithms/meta_rsi/configs/cpu/real_lora_smoke.json \
  --data-dir runs/meta-rsi-real-lora --no-monitor
```

On the checked CPU run, the worker completed one optimizer step (one microstep, seven completion tokens used, finite loss 2.72), wrote both hashed adapter files, and evaluated the adapter candidate on search and validation. Validation remained 0/3, so the incumbent was correctly kept. These are mechanism checks, not efficacy results.

If no generated trajectories pass verification, Model-RSI has no input and must not fabricate a training receipt. Check `controller_report.attempts`, nested `evidence_ref` entries, Host final receipts, and the checkpoint's `training.json` / `checkpoint.json` under the run's `meta-rsi/models/` directory. Insufficient evidence retains the incumbent. More samples, seeds, or a larger base model are necessary for a claim about generalization.
