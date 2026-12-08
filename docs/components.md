# Components

This page lists what ships with RSIComposer. `rsicomposer catalog` prints the current
registry; add `--plugin <path>` to include your own registrations.

A run config selects either one **method**, or one **Controller** together with
named **Labs** (see [Compose a system](compose.md)). **Components** are not
selected in the run config; a method's code resolves them by name.

## Methods

A method is a Controller bound to its own Labs. Select one with
`"framework": {"method": {"name": …}}`. The presets are the TOML and JSON files in each
method's `configs/` directory. The **Needs** column lists what the presets
require; check the preset before running it.

| Method | Presets | Needs | Guide |
| --- | --- | --- | --- |
| `drsi` | [AIME static (Qwen3.5-9B)](../src/rsicomposer/algorithms/drsi/configs/aime_chat.toml), [AIME prompt search](../src/rsicomposer/algorithms/drsi/configs/aime_search.toml), [offline smoke test](../src/rsicomposer/algorithms/drsi/configs/aime.toml) | Prepared AIME 2024 and 2025 files. Both experiment presets use a Qwen3.5-9B Chat Completions service with 32,768 output tokens per call. | [README](../src/rsicomposer/algorithms/drsi/README.md) |
| `rest_em`¹ | [`cpu/rest_em`](../src/rsicomposer/algorithms/rest_em/configs/cpu/rest_em.json), [`gsm8k`](../src/rsicomposer/algorithms/rest_em/configs/gsm8k.json), [`math`](../src/rsicomposer/algorithms/rest_em/configs/math.json), [`gsm8k-8gpu`](../src/rsicomposer/algorithms/rest_em/configs/gsm8k-8gpu.json), [`math-8gpu`](../src/rsicomposer/algorithms/rest_em/configs/math-8gpu.json) | `cpu/rest_em`: nothing. Others: CUDA and a local base model; 1 GPU, or 8 GPUs with vLLM | [README](../src/rsicomposer/algorithms/rest_em/README.md) |
| `star`¹ | [`gsm8k`](../src/rsicomposer/algorithms/star/configs/gsm8k.json) | 4 GPUs, local base model, a math dataset manifest with `train`, `dev` and `test` splits | — |
| `ttrl` | [`8gpu`](../src/rsicomposer/algorithms/ttrl/configs/8gpu.json) | 8 GPUs, local base model | — |
| `ttrl_verl` | [`ttrl/configs/paper`](../src/rsicomposer/algorithms/ttrl/configs/paper.json) | 8 GPUs, [TTRL](https://github.com/PRIME-RL/TTRL) checkout and separate environment ([`requirements/seal-ttrl.txt`](../requirements/seal-ttrl.txt)) | — |
| `seal` | [`8gpu`](../src/rsicomposer/algorithms/seal/configs/8gpu.json), [`paper`](../src/rsicomposer/algorithms/seal/configs/paper.json) | 8 GPUs, local base model; `paper` also needs a separate environment ([`requirements/seal-ttrl.txt`](../requirements/seal-ttrl.txt)) | — |
| `opro` | [`evolution`](../src/rsicomposer/algorithms/opro/configs/evolution.json), [`independent_candidates`](../src/rsicomposer/algorithms/opro/configs/independent_candidates.json) | Chat Completions model endpoint, GSM8K files, a math dataset manifest, pinned [OPRO](https://github.com/google-deepmind/opro) checkout | — |
| `gepa` | [`aime.toml`](../src/rsicomposer/algorithms/gepa/configs/aime.toml) | Chat Completions endpoint, pinned [GEPA](https://github.com/gepa-ai/gepa-artifact) and [DSPy](https://github.com/gepa-ai/dspy) checkouts, author's AIME data | [README](../src/rsicomposer/algorithms/gepa/README.md) |
| `promptpg` | [`tabmwp`](../src/rsicomposer/algorithms/promptpg/configs/tabmwp.json) | Model endpoint, pinned [PromptPG](https://github.com/lupantech/PromptPG) checkout and TabMWP files | — |
| `funsearch` | [`evolution`](../src/rsicomposer/algorithms/funsearch/configs/evolution.json), [`frozen_parents`](../src/rsicomposer/algorithms/funsearch/configs/frozen_parents.json) | Model endpoint, `.[funsearch]` (`numpy`), pinned [FunSearch](https://github.com/google-deepmind/funsearch) checkout | — |
| `meta_agent` | [`math`](../src/rsicomposer/algorithms/meta_agent/configs/math.json) | Model endpoint and a math dataset manifest with `search` and `heldout` splits | — |
| `meta_rsi` | [CPU fixture](../src/rsicomposer/algorithms/meta_rsi/configs/cpu/meta_rsi.json), [CPU AIME fixture](../src/rsicomposer/algorithms/meta_rsi/configs/cpu/aime_campaign.json), [LoRA smoke test](../src/rsicomposer/algorithms/meta_rsi/configs/cpu/real_lora_smoke.json), [GSM8K](../src/rsicomposer/algorithms/meta_rsi/configs/gsm8k.json), [AIME campaign](../src/rsicomposer/algorithms/meta_rsi/configs/aime.json) | The arithmetic fixtures need nothing. The LoRA smoke test needs pinned local weights and PyTorch/Transformers/PEFT. GSM8K and AIME also need prepared data. | [README](../src/rsicomposer/algorithms/meta_rsi/README.md), [AIME protocol](../src/rsicomposer/algorithms/meta_rsi/AIME.md) |
| `rrsi` | [`math`](../src/rsicomposer/algorithms/rrsi/configs/math.json) | Model endpoint and a math dataset manifest with `search` and `heldout` splits | — |
| `coding_meta_agent` | [`coding.toml`](../src/rsicomposer/algorithms/coding_meta_agent/configs/coding.toml) | Model endpoint, Docker, Harbor tasks, `.[coding]` | [README](../src/rsicomposer/algorithms/coding_meta_agent/README.md) |
| `reflexion` | [`control`](../src/rsicomposer/algorithms/reflexion/configs/control.json), [`reflection`](../src/rsicomposer/algorithms/reflexion/configs/reflection.json) | Model endpoint, pinned [Reflexion](https://github.com/noahshinn/reflexion) checkout and HumanEval files | [README](../src/rsicomposer/algorithms/reflexion/README.md) |
| `aide` | [`gsm8k`](../src/rsicomposer/algorithms/aide/configs/gsm8k.json) | [AIDE](https://github.com/WecoAI/aideml) checkout and separate environment ([`requirements/aide.txt`](../requirements/aide.txt)), model endpoint | — |
| `ft_agent` | [`gsm8k`](../src/rsicomposer/algorithms/ft_agent/configs/gsm8k.json) | [RD-Agent](https://github.com/microsoft/RD-Agent) and [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) checkouts, three Python environments ([`requirements/ft_agent.txt`](../requirements/ft_agent.txt)), GPUs, a math dataset manifest with `train`, `dev` and `test` splits | — |

¹ ReST^EM and STaR provide their own Labs for sampling, training, and evaluation.
The [reusable Math Lab](#labs) evaluates a fixed actor and does not train it.

`promptpg` trains its example selector on the visible `train` cohort and selects
the best training epoch. The TabMWP `test` cohort is sealed: after the Controller
finishes, the Host scores the selected selector and the random and nearest-example
baselines on it. The PromptPG definitions are version 2.

`meta_rsi` uses rule-based scheduling by default. Set
`framework.method.config.labs.math.model_driven = true` for model-authored scheduling.
The Controller then calls the model under improvement itself, on a `lab` backend
that the Math Lab serves, so the run config also declares that backend and
`roles.decision_maker`; see the
[MetaRSI guide](../src/rsicomposer/algorithms/meta_rsi/README.md#model-driven-decision-calls).
The Controller also authors the model requests each proposal is built from; the
Math Lab gates the replies and decodes none itself
([proposal authoring](../src/rsicomposer/algorithms/meta_rsi/README.md#model-driven-proposal-authoring)).
The Controller decides which candidate is released; the Math Lab checks the
facts of that decision against its own measurements
([release](../src/rsicomposer/algorithms/meta_rsi/README.md#release-in-the-controller)).
The MetaRSI definitions are version 6.

A preset is a starting configuration, not a verified reproduction. Datasets are
not included; prepare the files that each preset names. A dash in the Guide
column means the method has no guide yet; read its `configs/` and
`controller.py`.

Before running a preset for a comparison:

1. Pin the model revision, upstream code commit, dataset splits, scorer, seed,
   and budget in the config.
2. Configure the model endpoints or local model paths. For methods that train
   weights, prepare the training environment and GPU placement.
3. Compare the baseline and the selected candidate with the same protocol. Keep
   the final held-out split out of candidate selection.

Matching a paper's numbers also requires its full protocol and benchmark.

## Controllers

`single_loop` is registered on its own, so a run config can pair it with any
Lab. It calls one Lab operation a fixed number of times and stops on failure;
use it to schedule a pipeline that the Lab implements. Its options are
`operation`, `iterations`, `arguments`, and `stop_on_failure`.

MetaRSI registers the `meta_rsi` (rule-based) and `meta_rsi_model` (model-driven)
Controllers for explicit pairing. Its method binds the `meta_rsi` Lab as `math`
and `self_reflection` as `reflect`. The `drsi_prompt_search` Controller can pair with
any Lab that publishes the `artifact-search/v1` profile and takes `{"instruction": ...}`
candidates, such as the OPRO and DRSI Labs or a task Lab built on the shared search registry. See [the DRSI configuration example](../src/rsicomposer/algorithms/drsi/README.md#use-the-prompt-search-on-another-task).
Loading the method template as a plugin adds `template_prompt_search`.

## Labs

Select a reusable Lab by its registered name under `framework.labs.<alias>.name`.
The alias is what the Controller uses to call it. Before swapping Labs, check that
the new Lab accepts the operations and arguments the Controller sends and returns
the receipt fields it reads. See [Compose a system](compose.md#pair-a-registered-controller-with-a-lab).

Publish a Lab once with `registry.register_lab(name, factory, version=..., validate_config=...)`.
A method can bind the same definition in `MethodDefinition.from_factories`, for example
`labs={'math': registry.lab('math')}`. Both paths record each mounted alias with its
registered name, version, and effective options. Durable resume, portable restore,
and nested workers check those bindings before constructing the Labs. Changing an
independent Lab version requires a new run even when the method version is unchanged.
Both paths run the registered validator at selection and construct the Lab only at
launch. To keep a Lab private, pass its factory directly to the method; the method
owns its version and it does not become available for standalone pairing.

Choose the domain Lab by what the benchmark grades. The same tool, such as a
browser or terminal, can appear in several domains.

| Domain Lab | What the benchmark grades | First benchmark adapters |
| --- | --- | --- |
| [CodingLab](../src/rsicomposer/labs/coding/README.md) | Executable changes in a code workspace or terminal | SWE-bench Verified and Terminal-Bench 2.1 through Harbor |
| [MathLab](../src/rsicomposer/labs/math/README.md) | Correctness of mathematical answers | AIME 2024 and 2025 with exact integer verification |
| [SearchLab](../src/rsicomposer/labs/search/README.md) | Retrieved answers and tables; sources are recorded as evidence | BrowseComp and WideSearch |
| [ComputerUseLab](../src/rsicomposer/labs/computer_use/README.md) | Whether UI actions produced the required application state | WebArena-Infinity real tasks |
| [ProfessionalWorkLab](../src/rsicomposer/labs/professional_work/README.md) | Whether a deliverable satisfies the benchmark's rubric | SkillsBench science, office, and finance through Harbor |

Domain Labs expose `inspect` and `evaluate`. Coding, Math, and Professional Work
also expose `read_trace`; Search and Computer Use return trace artifacts.
[`self_reflection`](../src/rsicomposer/labs/self_reflection/lab.py)
is a framework Lab: it evaluates candidate Controllers in budgeted child runs
using the configured domain Labs.

A method can wrap a shared Lab to add operations specific to its algorithm.
For example, [`coding_meta_agent`](../src/rsicomposer/algorithms/coding_meta_agent/README.md)
uses Coding Lab for task execution and grading, and adds candidate registration
and selection in its own adapter. A method can also provide its own Lab when it
needs a different operation contract, as ReST^EM does for weight training.

To connect data to a Lab, configure its inputs and declare the split roles.
[`DatasetBinding`](../src/rsicomposer/loops/contracts/data.py) gives the host a common
way to record the role, format, provenance, and content fingerprint of each
split. The task format stays with the Lab: coding tasks are directories; math
problems are rows. Keep training and development separate from sealed final
evaluation. When a profile requires a primary metric, the Lab declares its
name and scorer. Metric names do not have to match across Labs.

For a new domain, start with one benchmark and its official task loader,
runtime, and grader. Pin the benchmark revision, task splits, grader and
evaluation settings; return the declared metric in `quality_metrics` and
store detailed evidence as artifacts. Verify a complete task with the official
grader before registering the Lab. A second benchmark can then reuse the Lab's
execution path without changing the RSI policy or the framework core.

### Mount benchmarks on a Lab

A benchmark owns its evaluation protocol: its tasks, verifier and budgets. A Lab
mounts benchmarks and does not own, merge or override that protocol, so how a
benchmark is scored never depends on how it is assembled. Each benchmark's protocol
is hashed into a `protocol_id` that appears in receipts and data bindings: the same
benchmark entry has the same `protocol_id` on one Lab that mounts both SWE-bench
Verified and Terminal-Bench 2.1, on a Lab that mounts one, and on two Lab instances
that mount one each. A budget set on the Lab instead of on a benchmark is rejected.

```toml
[labs.coding]
primary_metric = { aggregate = "benchmark-mean" }   # required when several benchmarks are mounted

[labs.coding.benchmarks.swebench-verified]
manifest = "/data/swebench-verified.json"

[labs.coding.benchmarks."terminal-bench-2.1"]
manifest = "/data/terminal-bench-2.1.json"
max_steps = 96
agent_timeout = 3600
```

Results report each benchmark separately. A Lab forms no cross-benchmark total on
its own: with more than one benchmark, `primary_metric` names one benchmark or a
named aggregate, and assembly fails without it. See the
[Coding](../src/rsicomposer/labs/coding/README.md#connect-a-benchmark) and
[Math](../src/rsicomposer/labs/math/README.md#benchmarks) Labs. The contract is in
[`loops/contracts/benchmark.py`](../src/rsicomposer/loops/contracts/benchmark.py).

### RSI policy and domain agent

A research system has two parts that are easy to confuse because both can be "an agent"
with a "harness":

| | Lives in | What it is | Changed by |
| --- | --- | --- | --- |
| **RSI policy** | the Controller (`ControllerDefinition`: a policy, with its harness and memory) | The researcher. It decides what to try next and which domain agent to adopt. | the method's author |
| **domain agent** | the Lab | What does the domain task and is under study: an instruction, a configuration, a program, an agent source tree or a checkpoint. | the RSI policy |

The RSI policy submits and revises domain agents. The Lab pins each one by content hash,
runs it under a fixed protocol and reports the result. It never decides what to try next
or which domain agent to adopt. It may derive a new immutable domain agent by applying an
operator the RSI policy chose, such as training with a given recipe or applying an
authored change, and pins that one by content hash too. The harness of a coding or math
domain agent (a `step` program, a Harbor agent) is part of the domain agent and is not
the Controller's `ControllerHarness`.

How a domain agent runs on a benchmark's tasks is the benchmark's **runtime**, recorded in
its `protocol_id` next to the budgets, so a benchmark is run the same way wherever it is
mounted. Everything that decides what a score means (generation parameters, seed policy,
trial counts, timeouts, call budgets) is a setting of the runtime, so changing one changes
`protocol_id`, and the recorded settings are the ones that execute. A runtime declares what a
domain agent may set (any other field is rejected), how
it reaches a model, and a trust level: `data`,
`sandboxed-code` (bwrap or a task container) or `host-code` (imported on a worker host).
`host-code` runs only when the Lab config lists `trust = ["host-code"]`. The contract is
in [`loops/contracts/domain_agent.py`](../src/rsicomposer/loops/contracts/domain_agent.py);
see the [Coding](../src/rsicomposer/labs/coding/README.md#plugging-in-a-method-or-coding-agent) and
[Math](../src/rsicomposer/labs/math/README.md#runtimes) runtimes.

### Connect a question-answer benchmark

A benchmark whose rows hold a question and a numeric or symbolic gold answer
needs no code: bind it to the `math` Lab with a dataset manifest, choose each
split's verifier, and rename row keys with `fields`:

```json
{"schema_version": 1, "splits": {
  "dev":  {"file": "dev.jsonl",  "sha256": "<SHA-256>", "count": 200,
           "verifier": "marked_numeric", "fields": {"prompt": "question"}},
  "test": {"file": "test.jsonl", "sha256": "<SHA-256>", "count": 1319,
           "verifier": "marked_numeric", "fields": {"prompt": "question"}}
}}
```

Any Controller that calls `evaluate(split, instruction)` can then search
instructions on it. See [Connect the datasets](../src/rsicomposer/labs/math/README.md#connect-the-datasets).
Other answer formats belong in their own Lab, with their own verifiers.

To write a Lab, start with [`template_math`](../src/rsicomposer/labs/_template/README.md),
a plugin that binds training and development data and runs `evaluate`
synchronously or as a background job.

## Reusable components

A method resolves components with
`registry.resolve_component(kind, name, context, config)`. The kinds are
`agent_harness`, `runtime`, `backend`, and `memory`. Public [Labs](#labs) have their own catalog.

| Kind | Name | Purpose |
| --- | --- | --- |
| `agent_harness` | `native` | Default [agent harness](#agent-harnesses): an in-process session that sends the whole history with each turn and summarizes older turns when it grows past `compact_tokens` |
| `agent_harness` | `dsh` | A [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) session with DSH's own compaction (`.[dsh]`); its shell and file tools are off |
| `runtime` | `python_step` | Runs a domain agent program, `step(problem, history)`, in an isolated Python process. Used by harness-search Labs. `harness` is its older kind name and still resolves. |
| `backend` | `chat_pool` | Pool of Chat Completions clients for batched generation |
| `backend` | `lora` | LoRA training engine |
| `backend` | `trl_sft` | Single-device TRL SFT and PEFT LoRA; currently selectable by ReST^EM |
| `backend` | `verl_sft` | Single-GPU veRL FSDP2 SFT with PEFT LoRA export; selectable by ReST^EM |
| `memory` | `agent_memory` | Default Controller Memory: notes written and retrieved by the decision model |

Other implementations are importable from `rsicomposer.api` without registration:

| Part | Classes |
| --- | --- |
| Policies | `ModelDecisionPolicy` (a model chooses the actions), `agent_decision_factory` (the same policy on a session of any agent harness), `dsh_decision_factory` (an older DSH Controller that calls its own provider directly, `.[dsh]`) |
| Memory | `LangMemMemory` (`.[langmem]`) |
| Model serving | `VLLMBackend`, `SGLangBackend`, `ChatPool` |
| Weight training | `LoRAEngine`, `ParallelLoRAEngine` |

Choose a [model serving binding](config.md#backendsid) in the run config
to send inference requests to a local server or to an endpoint that speaks
OpenAI Chat Completions or Anthropic Messages. For training, the method selects
a registered backend: see [ReST^EM's SFT options](../src/rsicomposer/algorithms/rest_em/README.md#select-a-trainer).

### Agent harnesses

Three things in the framework are called a harness, at three layers:

| | Decides | Lives in |
| --- | --- | --- |
| `ControllerHarness` | what the Controller's decision model sees and which Controller-local tools it may call | the Controller |
| agent harness | how a model-backed agent runs: its session, context compaction and its own tools | any component that runs an agent |
| a domain agent's harness, such as a `step` program | how the agent under study does the task | the domain agent, run by a Lab [runtime](#rsi-policy-and-domain-agent) |

An agent harness is selected in a component's configuration and resolved with
`resolve_agent_harness(registry, context, spec)`:

```json
{"name": "dsh", "config": {"context_window": 131072, "max_output_tokens": 8192}, "trust": []}
```

It opens sessions on the model the host gives it, `context.models.agent_model(role)`:
`generate()` for in-process harnesses and `endpoint()` (an OpenAI-compatible
address on the host's model gateway, streaming included) for a harness that runs
in another process. Either way the call uses the role's route, admission and
ledger, and is attributed to the decision or call in progress; outside one, the
endpoint refuses. A session's `state()` is JSON that the opening component keeps
in its own checkpoint, and `open(..., state=...)` resumes it.

| Option | `native` | `dsh` | Meaning |
| --- | --- | --- | --- |
| `context_window` | 131072 | 131072 | Tokens the model accepts |
| `max_output_tokens` | 8192 | 8192 | Reply limit per call |
| `compact_tokens` | 3/4 of the window left after the reply | same | Compact the history before a request would exceed this |
| `summary_tokens` | 4096 | 4096 | Length limit of the summary that replaces older turns |
| `keep_turns` | 2 | | Most recent turns kept verbatim |
| `retain_tokens` | | `compact_tokens` / 3 | Recent history DSH keeps verbatim |
| `temperature` | provider default | | Sampling temperature |

An agent harness declares `tool_trust`: `none` (text only), `sandboxed` (tools
confined by an isolation provider) or `host` (tools that can reach the host, such
as reading any file, sealed splits included). The selection's `trust` list must
name any level above `none`; both built-ins are `none`.

To plug in another harness, register a factory `(context, config)` whose object
has `tool_trust` and `open(model, *, system, session_id, state=None)` returning a
session with `run(message) -> AgentTurn`, `state()` and `close()`:

```python
def register(registry):
    registry.register_component('agent_harness', 'my_harness', MyHarness, version='1')
```

`agent_decision_factory(registry, spec)` runs the model decision policy on a
session of the selected harness: each decision sends only what changed since the
previous turn, and the session is part of the Controller checkpoint.

### State in a component graph

`ModuleAssembly.from_components(graph, decision='policy', lab='work', ...)`
binds the `work` instance itself as the top-level Lab. A `state_factory` must
supply **one** `lab_execution` adapter for it, including any portable snapshot
checks or files; do not also supply `component:work`. The graph manifest still
records the slot, implementation version, dependencies and binding. In contrast,
the `policy` slot holds a decision *factory*, not the decision endpoint. It and
all other independent slots keep their `component:<slot>` ports (automatic only
when declared stateless); the endpoint keeps its own `decision` adapter.

### Feedback proposals

A trusted method can install one improvement proposer in `ResearchAssembly`. The
processor declares the kinds it can suggest, the category used to query each kind,
and the subjects to which that kind can be attributed. For example:

```python
from rsicomposer.api import ResearchAssembly
from rsicomposer.harnesses.decision.feedback import CallbackFeedbackProcessor, ProposalTarget

def review_retrieval(event, model):
    return {"proposals": [{
        "kind": "retrieval_change", "subject": "index",
        "content": "Compare the current index with a rebuilt index.",
        "applicability": "Use the same corpus and queries.",
        "validation_plan": "Measure both on the frozen development queries.",
        "source_refs": [event.source_refs[0]],
        **({"evaluation_claims": []} if event.candidate_evidence is not None else {}),
    }]}

research = ResearchAssembly(proposer=CallbackFeedbackProcessor(
    review_retrieval, proposal_targets=(ProposalTarget("retrieval_change", "retrieval", ("index",)),)))
```

The `feedback_learning_read` operation with `view="proposals", target="retrieval"`
returns published suggestions in that category. A later decision may cite a
`proposal_id` for attribution; the reference grants no operation, budget, or
permission to update an index. The host still validates the cited evidence,
candidate claims, and validation plan. Declarations are pinned for resume and
snapshot restore. Old dual-slot journals are not migrated.

For a Host-confirmed development measurement, `event.candidate_evidence` names
the measured candidate and supplies its `source_ref`, protocol, exact input
refs, quality metrics and simulation flag. Cite that `source_ref` in both
`source_refs` and the claim's `evaluation_ref`. A tool that merely returns
similar fields is not a measured evaluation; Host-only final evaluations are
not delivered to this processor.

For model-authored proposals use `ModelImprovementProposer(path)` from the same
feedback package. Its defaults are `HARNESS_CHANGE` (subjects `meta_agent`, `lab`)
and `POLICY_TRAINING` (subject `meta_agent` only). Pass
`proposal_targets=(HARNESS_CHANGE,)` for harness-only work. Memory and training
data are separate products, not proposal kinds accepted by this slot.

## Verifiers

A verifier checks a model answer against the reference answer. Each Lab defines
the verifiers for its own answer format. The math Lab's verifiers
(`strict_numeric`, `marked_numeric`, `competition_integer`, `math_verify`) share
one interface and are selected by name; methods that score math answers in their
own Labs import them from `rsicomposer.api`. See
[Math Lab: answer verifiers](../src/rsicomposer/labs/math/README.md#answer-verifiers).
The Coding Lab grades with each benchmark task's own tests.

## Lab profiles

A Lab can declare a profile: a standard set of operations and receipt fields.
A Controller that requires a profile works with any Lab that implements it.

| Profile | For |
| --- | --- |
| `WEIGHT_TRAINING` | Labs that train and evaluate model weights |
| `ROUND_WEIGHT_TRAINING` | Weight training with an explicit round in each call |
| `REFERENCE_WEIGHT_TRAINING` | Round-based weight training that also receives a reference model |
| `ARTIFACT_SEARCH` | Labs that evaluate candidate prompts, harnesses, or other artifacts |
| `PROGRAM_EXECUTION` | Labs that run and score programs |
| `CODING_TASK` | Labs that run coding agents on benchmark tasks |

See [`loops/contracts/profiles.py`](../src/rsicomposer/loops/contracts/profiles.py)
for the operations each profile requires.

### Feedback fields

Besides scores, a Lab can report per-item facts in the `feedback` rows of a
receipt: how an item ended, what the candidate wrote, the item's text. What a
Controller reads of this belongs to its method, so two methods on the same Lab
can read different things.

- **The Lab declares what it can report.** `feedback_fields()` returns a tuple of
  `FeedbackField(name, description, needs)`. `needs` is the split permission the
  field depends on: `results` (per-item results, the default), `inputs` (the
  item's input) or `labels` (its reference answer).
- **The Controller names what it reads.** `required_feedback()` returns
  `{alias: (field, ...)}`; the Host checks it against the Lab at startup. Each
  call then lists the fields it wants in its `feedback` argument.
- **The Host hands over those fields only.** It rejects a field the Lab did not
  declare or the call's split does not show, before the Lab runs, and cuts every
  `feedback` row of the receipt to the fields the call named. A call that names
  none receives no rows. A sealed split reports no per-item feedback at all.

```python
class MyLab:
    def feedback_fields(self):
        return (FeedbackField('status', 'How the item ended'),
                FeedbackField('input', 'The item text', 'inputs'),
                FeedbackField('reference', 'The reference answer', 'labels'))

class MyController:
    def required_feedback(self):
        return {'lab': ('status', 'input')}   # This method never sees the reference.

    def decide(self, window):
        return Decision.invoke(OperationCall('lab.evaluate', {
            'candidate_id': key, 'split': 'dev', 'indices': None, 'feedback': ['status', 'input']}))
```

The shared math search Lab declares `item`, `status`, `predicted`, `output`,
`output_tokens`, `seconds`, `input` and `reference` when a method Lab sets
`reports_feedback = True` (the DRSI Labs do). Its `evaluate` answers a `feedback`
request for every evaluated item, and `read_feedback(split, evaluation, indices,
feedback, max_chars)` answers it for chosen items of a stored evaluation, with
long text cut to its head and tail. A Lab that declares no fields keeps writing
its own `feedback` values, and the Host passes them through unchanged.
