# Concepts

RSIComposer runs recursive self-improvement as a loop between a **Controller** and
one or more **Labs**. The **host** sits between them: it routes every call,
enforces budgets and data-access rules, and stores the results.

```mermaid
flowchart LR
    C["Controller<br/>RSI policy · Harness · Memory"] -- "OperationCall<br/>(e.g. math.evaluate)" --> H[Host]
    H -- call --> L["Lab<br/>benchmark · domain agent · evaluate …"]
    L -- "OperationResult (receipt)" --> H
    H -- "receipts, budget, context" --> C
    H --- S[("Run directory<br/>receipts · artifacts · snapshots")]
```

At each step the Controller receives a decision window and returns a
`Decision`: invoke one or more Lab operations, wait for a running job, or
finish. The host executes the calls, stores each receipt, and passes the
receipts to the Controller at the next step. A run ends when the Controller
finishes or a budget or step limit is reached.

A stop decision closes admission: it does not start a pending Controller swap
or a new sealed evaluation. The host drains or requests cancellation of
already dispatched operations. Cancellation is not proof of shutdown; a cleanup
deadline can leave unresolved work. Python Lab calls, provider callbacks, and
resource teardown are cooperative: a call already entered cannot be force-stopped
by the Runner's clock, and closing the Application can take longer than the
Runner's cleanup deadline. The Python API can return a managed wait before a Lab
supplies a backend job reference; set `wait_for_jobs=True` to drive these waits as
the CLI does. The decision cap limits new Controller decisions, not operations
already admitted by the last decision. With waiting enabled, the host settles
those operations unless a stop policy takes precedence or the remaining work
requires an external action, such as a decision at a paused job checkpoint.

## Terms

| Term | Meaning | In code |
| --- | --- | --- |
| **Run** | One execution of a run config. All its outputs go to one data directory. | `rsicomposer run --config … --data-dir …` |
| **Controller** | Decides what to try next and which domain agent to adopt. It has an RSI policy and may also have a Harness and Memory. | `ControllerDefinition` |
| **RSI policy** | The researcher: the decision logic that proposes and revises domain agents. It can be plain Python or a model that chooses actions. Called Policy in code. | `DecisionPolicy.decide(DecisionInput) -> Decision` |
| **Harness** | The Controller's own: builds the RSI policy's input window and provides Controller-local tools. Without one, the default Harness is used. Not the harness of a domain agent. | `ControllerHarness` |
| **Agent harness** | How a model-backed agent runs: its session, context compaction and any tools of its own. It reaches its model only through the host, so every call is accounted. A component selects one by name (`native` by default, or `dsh` for DeepSeek Harness); the Harness above still decides what the agent sees and may do. | `AgentHarness`, `resolve_agent_harness` |
| **Memory** | Builds text context from past evidence for model-driven Policies. | `ControllerMemory.context(query) -> str` |
| **Lab** | An environment that runs operations against its own data, models, and scorer, and returns receipts. | `describe()`, `execute(call)` |
| **Domain agent** | What a Lab measures: the thing that does the domain task and is under study, such as an instruction, a configuration, a `step` program, a Harbor agent source tree or a checkpoint. The RSI policy submits and revises it; the Lab pins it by content hash and runs it. The Lab may derive a new candidate by applying an operator the RSI policy chose, but never decides what to try or which one to adopt. Any harness it has belongs to it, not to the Controller. | `DomainAgent`, `DomainAgentSpec` |
| **Runtime** | How a Lab runs one domain agent on a benchmark's tasks. It is named in the benchmark entry and recorded in the benchmark's `protocol_id`, with a trust level: `data`, `sandboxed-code` or `host-code`. | `DomainAgentRuntime` |
| **Benchmark** | A frozen task set with its verifier, budgets and runtime. A Lab mounts benchmarks and does not override their protocol. | `Benchmark`, `protocol_id` |
| **Operation** | A named action that a Lab publishes, with a JSON input schema describing its arguments. The schema tells the Controller what to send; the Lab enforces it. The Controller calls the operation as `<lab alias>.<operation>`, for example `math.evaluate`. | `OperationSpec`, `OperationCall` |
| **Receipt** | The result of one operation: status, summary, data, and artifacts. The host stores every receipt; the Controller reads them in `DecisionInput.feedbacks`. | `OperationResult` |
| **Primary metric** | The score a Lab declares and reports in `data['quality_metrics']`. The RSI policy uses it to compare domain agents. | `MetricSpec(name, direction, scorer)` |
| **Split role** | How much of a data split the Controller can see. | `TRAIN`, `TRAIN_UNLABELED`, `DEV`, `SEALED` |
| **Method** | A Controller bound to its own Labs and registered under one name. Most built-in algorithms are methods. | `MethodDefinition`, `registry.register_method` |
| **Registry** | The catalog of methods, Controllers, Labs, and components that a run config can select by name. | `rsicomposer catalog` |
| **Plugin** | Your own Python file or package with a `register(registry)` function, loaded with `--plugin`. | `Registry.load_plugin` |
| **Component** | A reusable part, such as a model backend, Memory, an agent harness or a Lab runtime, that a method resolves by name. | `registry.register_component` |

## Split roles

A Lab declares a role for each data split. The host uses the roles to decide
what the Controller may see.

| Role | Inputs visible | Labels visible | Per-item results | When |
| --- | --- | --- | --- | --- |
| `train` | yes | yes | yes | any time |
| `train_unlabeled` | yes | no | yes | any time |
| `dev` | yes | yes | yes | any time; use for candidate selection |
| `sealed` | no | no | no | only after the Controller finishes |

`train` and `dev` grant the same access; the names record what the data is for.
The Controller may read results from both, and by convention selects on `dev`.

The host reads the split of a call from its `split` argument and applies the
role declared for that name. An operation that reads a declared split must
therefore take a `split` argument. The host cannot see which data an operation
reads without it, so a Lab must never read a sealed split from such an operation.

Select candidates on `dev`. To report a final score, install a grouped Lab that
declares a `sealed` split and supplies a `final_evaluations()` plan naming its
declared evaluation operations. The Controller records what it submits with the
Lab's `select` operation, and the plan measures that selection. A benchmark's
held-out part is sealed even when the method's loop never reads the result:
Reflexion's hidden tests and PromptPG's test cohort are scored this way. A
method that declares only `dev` splits, such as SEAL or TTRL, reports
development measurements and no sealed score. The Host runs that plan on normal final
completion, not between research restarts. Even
aggregate final scores are Host-only, so they cannot affect selection. The run
option `monitor_sealed` also measures each new incumbent on the sealed split
during the run, for the run monitor only ([run configuration](config.md#monitor_sealed)).

## Research and exploration roles

The Controller plays the research role: it plans and selects. Each Lab plays
the exploration role: it runs experiments and returns evidence. The two roles
can use different models, for example a strong model directing the training of
a small one. They can also use the same model, which gives the usual
single-agent self-improvement loop. Both cases use the same interfaces.

The split follows the model roles. Work done by the `decision_maker` model,
such as writing a new prompt, reflecting on a failed minibatch, or sampling new
programs, is research and belongs to the Controller: GEPA, OPRO and FunSearch
generate their candidates there, and Reflexion writes its reflections there.
Work done by the `actor`, or by whatever is being improved, is exploration and
belongs to the Lab, together with the data and the scoring. A Lab never decides
what to try next or which domain agent to adopt. It may derive a new immutable
candidate by applying an operator the Controller chose, such as training with a
given recipe or applying an authored change, and it pins every candidate by
content hash. A setting that prefers some results over others, such as how many
samples to keep per prompt or how many self-edits per document, is an argument
the Controller sends with the operation, not a constant in the Lab. A Lab checks
facts about a request (the candidate exists, it was measured, the data is the
data it published) and refuses what is false; it does not refuse a choice
because another one scored better. Any Controller that speaks its profile can
therefore drive it.
When the decision model is itself a model a Lab trains, the Controller asks the
Host to admit it (`host.admit_model`) and calls it through the model service, so
that decision work stays in the Controller.

The Controller is also replaceable at run time. The
[Self-Reflection Lab](../src/rsicomposer/labs/self_reflection/lab.py) builds
candidate Controllers and tests them in nested runs. The result of a nested run
references the child's evidence and lists the evaluations the child measured. The
current Controller then decides whether to adopt one. The host adopts only after the candidate has
restored and bound its execution view. Controller factories must return their
own Policy and Harness instances. The outgoing Policy and Harness need state
ports for archiving, even when the workspace itself is not durable. Any installed
Memory must also be restorable or rebuildable. A Controller that cannot archive
its components can run but cannot offer adoption. In a durable run, the
Host also checks that the candidate state can be saved before publishing it.

Durable recovery distinguishes a terminal receipt from proof that the whole
interrupted step committed. When the mutation journal is ahead of its
checkpoint, the host can report matching receipt evidence without treating it
as permission to resume automatically. Uncertain non-idempotent work is not
resubmitted. Blocked recovery messages show a limited summary with generation
numbers, receipt status, and hashed call IDs where available. Original objectives,
arguments, and reconciliation evidence remain in the private workspace records.
Stable receipt IDs allow recipients to deduplicate; a deduplicated SQLite row
does not promise exactly-once delivery to external observers.

Host action permissions apply to built-in and custom Controller endpoints that
use the Host's action route, and are restored from durable checkpoints and
portable snapshots. Older state
that omitted permissions does not authorize Controller operations by default.
Arbitrary in-process permission callbacks are supported only for ordinary,
non-durable runs, not as portable or resumable permission policies.

## What a run writes

Each run writes to its data directory. The most useful files are:

| Path | Contents |
| --- | --- |
| `result.json` | Run status, stop reason, effective limits, step receipts, optional exports, and separate `postprocessing` and `cleanup` status |
| `lab_receipts/` | One stored receipt per operation call |
| `artifacts/` and Lab output directories (for example `math-lab/`) | Files that Labs produced, such as generated data, evaluations, and models |
| `snapshots/` | Snapshots for `rsicomposer resume --snapshot`, for methods that support them |

The CLI saves the run summary before attempting the optional Controller report
and automatic snapshot. Their statuses are recorded separately under
`postprocessing`. A failed Controller report is a warning; a failed snapshot
keeps a nonzero exit code. Either way, the completed run and its receipts stay
available. A phase still marked `pending` has no recorded outcome.

The CLI also saves the summary before closing the Application. Check `cleanup.status`
separately from the run's `status`: `completed` means close returned successfully;
`failed` means it raised and the CLI exited nonzero. `pending` means no cleanup outcome
was recorded, for example if the process stopped during close. The summary and
receipts are still available after a cleanup failure. This is distinct from
`shutdown_complete`, the Runner's report at its own stop boundary.

The [Quickstart](quickstart.md#read-the-results) shows how to print the metrics
from `result.json`.