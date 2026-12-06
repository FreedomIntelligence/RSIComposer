# RSIMonitor

RSIMonitor is the optional read-only viewer for RSIComposer experiments. It is an
independent Python distribution with a bundled Vue dashboard and no mandatory
third-party Python runtime dependencies. A run is produced by RSIComposer; the viewer
reads its public snapshot and event journal. The runtime can use `--no-monitor`
to run without publishing observations.

See the [RSIComposer package guide](../rsicomposer/README.md) for method execution and state
recovery, or the [project overview](../../README.md) ([中文](../../README_zh.md))
for the architecture diagram and recent updates. The framework guide includes
the method catalog and adaptation scope.

## Quickstart

Use Python 3.12/3.13 on Linux/macOS. All repository paths and development commands
below assume the repository root as the working directory. The
[GPU example](../../README.md#getting-started) writes a run that the dashboard can open.

```sh
python -m pip install ./src/rsimonitor
rsimonitor --runs-dir runs
```

Open `http://127.0.0.1:8765/` and select a run. The dashboard is built for watching a
running experiment and, second, for comparing runs; it is available in English and
Chinese, in light and dark themes. Search the run list on the left, and tick runs there
to compare them.
Give each experiment a distinct output directory, for example
`rsicomposer run --config config.json --data-dir runs/experiment-002 --experiment-name 'Experiment 002'`.
Point `--runs-dir` at the common parent of these directories. `rsicomposer run` publishes `monitor.json`;
the dashboard follows newly started experiments and displays the observations reported for each run.

It binds to loopback by default and has no authentication or multi-tenant isolation.

The Monitor exposes its versioned scalar wire limits and enums at `/api/schema`.
Evaluation records retain reported split, protocol identity and validated protocol/submission digests.
For application-level integrations, `app.runner.add_observer(observer)` accepts an object with
`on_step(result)` and returns an idempotent detach callback. Each observer receives a detached
step after the execution transaction commits; observation failures warn without replaying work.
The bundled decision endpoint also provides `observed_decisions()` as a detached ledger view.

## Dashboard

Each run has three views. The run list on the left puts live runs first and shows each
run's method, how long a live run has been going and a sparkline of its primary metric.
Hover a run and tick it to compare.

- **Board.** The header says in one sentence what the run is doing (the Controller's latest
  reason and the operation running now, with its timer), then the best score on the selection
  split and its gain over the first evaluation. Cards show decision steps and model calls
  against their limits, operations, evaluation receipts, GPU utilization and memory, and elapsed
  time. A red banner names
  the latest failed operation and opens its receipt. Flags mark a simulated run, degraded
  monitoring and a live run that has published nothing for ten minutes. Below:
  - *Quality* opens with a sentence such as "Best 0.667 (operation #26, round 3), 33.3 pt
    above the first", plots the primary metric of every evaluation receipt per split with a
    dashed best-so-far line on the selection split, and lists first, best, latest and the
    sealed final evaluations that the Host runs after the Controller finishes.
  - *Execution lanes* draw one lane for Controller decisions, one for the Host when it ran
    something (capabilities such as `host.adopt_controller`, sealed evaluations) and one per
    Lab, by order or by time. A faint decision tick means the Controller gave no reason.
  - *Versions* appears when the method reports versions; a row opens the version's published
    text as a line diff against its parent.
  - *Operations* lists every operation, newest first and grouped by round, filterable by Lab,
    evaluations or failures. Selecting one opens its receipt: the Controller decision and
    reason, the call's public arguments, the Lab's receipt summary or error, GPU utilization
    during the operation, the metrics it logged over time (e.g. loss by step), method events,
    samples, artifacts and log lines. When the snapshot window is full, earlier
    operations can be loaded from the event log (name and status only).
- **Metrics.** GPU utilization and memory of the run's own GPUs over time come first. Then every
  reported scalar, grouped by the prefix before the last `/`, with one
  line per reported `series`. The x axis is the reported step, observation order or elapsed
  time; an EMA can be overlaid on the raw line. A chart opens enlarged; drag to zoom,
  double-click to reset.
- **Logs.** The run log, filterable by level, source and text, with links to the
  operation each line belongs to.

**Compare** overlays the primary metric of up to six runs on their selection split, lists
their budgets, first, best and sealed scores, and overlays any metric they share. The
selection is part of the URL (`?compare=a,b#compare`).

The browser tab shows the run's status and best score, and the bell in the toolbar sends a
desktop notification when a live run ends. Keyboard: `1`–`4` switch views, `/` searches,
`j`/`k` move through operations, `Esc` returns to the newest, `?` lists the shortcuts.

## Version lineage

The board lists versions when a method reports them, with parent links only as reported,
and rings the evaluation points of selected or applied versions in the quality chart.
The monitor never infers ancestry from the order of evaluations or changes in scores.
A method can opt in from its Controller:
```python
from rsicomposer.api import report_version, report_version_evaluation, report_version_selection

report_version('candidate-2', label='Candidate 2', round_index=2, parent_ids=('candidate-1',))
report_version_evaluation('candidate-2', evaluation_call_id)
report_version_selection('candidate-2', step=2, action='selected', event_id=decision_id)
```

An evaluation is a completed operation whose receipt carries `quality_metrics`; its
ID is the operation's call ID. A nested run measures inside its child run, so its
result receipt lists the child's scored receipts under `evaluations`. The Monitor
records each of them once, under the parent operation that first returned it, with
the child's call ID as the evaluation ID. A Controller links a version to a nested
measurement with that child call ID.

Use a stable public ID per candidate or attempt. Omit `parent_ids` if ancestry is
unknown, or pass `()` if the version intentionally has no parents. References to
prior decisions can be reported as `source_decision_ids`; they do not become parent
edges. Report each benchmark evaluation by its own call ID. Use `selected` for a
choice, `applied` once it takes effect, and `kept` for an unchanged incumbent.
Selection events can share a step; give independent choices different event IDs
or scopes. These reports do not change the decisions or recovery state.

## Method probes

Add `ObservationProbe` declarations to `MethodDefinition.observation_probes`.
For example, a method that rewrites an instruction can register:

```python
from rsicomposer.api import ObservationProbe, emit_observation

probe = ObservationProbe('my_method.prompt', 'decision', (('round', 'number'),), 'diff', content=True)
# Include probe in the method definition. Emit after a new candidate is recorded:
emit_observation('my_method.prompt', event_id, subject=candidate_id,
                 fields={'round': step}, components={'instruction': new_instruction})
```

Probes declare `decision`, `quality` or `execution`, the public fields they
accept, and a view (`timeline`, `lineage`, `table`, `series`, or `diff`). Use a
candidate or attempt as the `subject` and explicit links for `derived_from`,
`evidence`, `evaluates` and other method relationships. The board lists a method's
events under the operation they belong to (same `call_id`). A `diff` probe with
`content=True` can publish public component text, served by the version endpoint below.
Display text should be free of private inputs and credentials. The viewer never
opens private artifacts or model logs.

The Host appends projected facts to `monitor-events.jsonl`. Its observation
queue is bounded, and overload or probe failures degrade monitoring while the
experiment continues. Monitoring does not call a model or add fields to policy
inputs. The snapshot keeps a recent event window; the event log remains paged.

## Metrics and probes

The quality chart uses evaluation receipts: the Lab's declared primary metric, or
`accuracy`, from each completed evaluation, split by the split it reports. Sealed final
evaluations are shown apart from the trend. Scalars reported any other way appear in the
Metrics view. A metric whose name contains `accuracy`, `ratio` or `pass@` and whose value
lies in [0, 1] is displayed as a percentage.

To chart the incumbent, emit `observe({"incumbent/search/accuracy": score}, step=version_step)`
using `incumbent/<split>/<metric>`. Report step 0 for the initial version and emit a later
point only when a measured candidate takes effect.

```sh
rsicomposer run --plugin src/rsicomposer/labs/_template --plugin src/rsicomposer/algorithms/_template \
  --config src/rsicomposer/algorithms/_template/configs/run.json \
  --probe src/rsicomposer/algorithms/_template/probes.py --data-dir runs/custom-observed
rsimonitor --runs-dir runs
```

Keep probes with their method and load with `--probe path/to/probes.py`:

```python
def register(observations):
    def sample(event):
        receipt = event.get("operation_result") or event.get("feedback") or {}
        return receipt.get("data", {}).get("quality_metrics") or None
    observations.register("quality", sample, on="feedback", every=1)
```

Any code in a run, including training or inference worker processes, can log metrics:
`import rsicomposer; rsicomposer.log({"train/loss": loss, "note": "text"}, step=step)`. Numbers are charted,
text appears in the run log, and worker-process records reach the board within about a second.
Outside a monitored run it is a no-op returning `False`.

Controller/Lab code can also call `observe({"train/loss": measured_loss}, step=optimizer_step)`
or register a probe with `register_probe(name, callback, on="checkpoint", every=2)`
and invoke `trigger_probe("checkpoint", payload)`. Import these from `rsicomposer.api`.
Register each name once per run; remove with `current_observations().remove(name)`.
Host events are `start`, `step`, `feedback` and `finish`. Sampling starts with the
first event, then every N events. Callbacks receive an event copy and return finite
numeric metrics or `None`; keys are prefixed with the probe name.

Monitor callbacks run on the observation worker. Keep them short; schedule
expensive evaluation as an explicit Lab operation. Browser refreshes never trigger
probes or adopt candidates. Host-launched workers can use `rsicomposer.log()` with the
inherited observation environment; other subprocesses return measurements through
Lab receipts or progress. Observations append to the run's `observations.jsonl`; snapshots retain
the latest 10,000 points. The default axis is observation order; actual reported
steps and elapsed time are also selectable. Probe failures remain visible in
status/logs while the method continues running.

Built static assets ship with the repository. After editing the chart frontend,
run `npm ci && npm run build` in `src/rsimonitor/frontend/`. Node is a development
dependency only.

## Run discovery and HTTP API

`--runs-dir` points at the parent of run directories, each containing a public
snapshot. Directory names identify runs in the viewer:

```text
runs/
  experiment-001/monitor.json
  experiment-002/monitor.json
```

The viewer reads immediate children; point it at the common parent rather than
at an individual run. Unrelated directories without a snapshot are skipped.

A nested run (a Self-Reflection or MetaRSI trial that a Lab starts through `NestedRun`)
publishes its own snapshot when its parent is monitored, in the directory NestedRun gives it:
`experiment-001/nested_runs/<job>/child/monitor.json`, where `<job>` is 32 hex digits derived
from the call that started it. The viewer lists it under its parent as `experiment-001~<job>`
(one `~<job>` per level, at most three) with `parent_run_id` set to the parent and
`parent_call_id` to that call, so the board links the parent's operation to the child and back.
The parent still reports what each child measured among its own evaluations. Links inside a run
directory are never followed.
Reported project metadata groups runs into projects. A run with an unsupported
or invalid snapshot appears unavailable rather than being interpreted as a
successful experiment.

Compatible `monitor.json` files from different framework revisions can share
this directory. New views populate only when a run reports the associated data.
When present, `call_id` identifies one operation and joins its stage, evaluation,
samples and metrics; `decision_id` links it to the issuing decision. A decision
can issue more than one operation. Host-only final evaluations publish aggregate
quality metrics without per-item samples or restricted artifact references.
Programmatic consumers should use the `split` reported on each evaluation rather
than treating the original closed list of evaluation split names as an enum.

Three facts describe who did what. Each operation row in `decisions` carries `actor`
(`lab`, or `host` for a Host capability such as `host.adopt_controller` and for a sealed
final evaluation, whose `phase` is `host_finish`) and `lab`, the alias of the Lab that ran
it. `controller_decisions` holds one row per Controller decision as the Host recorded it:
`decision_id`, `kind` (`invoke`, `wait`, `finish`, `control`), the Controller's `reason`
when it gave one, `call_ids`, `controller_version`, `timestamp` and `status` (`admitted`,
or `rejected` with an `error`). The same decisions are appended to the event journal as
`host.decision` facts. `budget` reports `decision_steps` (`used` and `limit` for the
current Runner invocation, so it restarts on resume) and `model_calls` (`attempted` and
`limit` from the run's Host budget, cumulative for the run; calls of a nested run count once
it settles). A sealed final evaluation has no Controller decision. Snapshots written before
these fields existed still open; the board then rebuilds decision ticks from operation rows
and labels the decision count as approximate. Each row of `/api/runs` also has a `summary`
with the method, the budget, the last 24 primary-metric values on the selection split and the
latest GPU readings.

`devices` holds GPU telemetry of the run's own GPUs: `interval_seconds`, `source` and per GPU
`index`, `name`, `memory_total_mib` and up to 240 `samples` of `[elapsed_seconds,
utilization_percent, memory_used_mib, power_w]` on the run clock. A full window merges
neighbouring samples in pairs (mean time, utilization and power; higher memory), so the block
always spans the whole run, finer for recent readings. The producer reads
`nvidia-smi` every 30 seconds (`RSICOMPOSER_MONITOR_GPU_INTERVAL` changes it, `0` turns it off)
for the GPUs in `CUDA_VISIBLE_DEVICES`, or in the run config's local resource pools when that
is unset; it never samples other GPUs of a shared machine. A missing or failing `nvidia-smi`
stops sampling with one warning in the run log; the run itself is unaffected. Each GPU row also
carries `device_key`, the first 16 hex digits of the SHA-256 of the GPU UUID. When two runs
report the same key while both were running (for example runs that call one inference server
and so sample its GPUs), each `/api/runs` summary lists the other in `gpu_shared_with` and the
board marks the utilization as shared: it is their combined load. A nested run is part of its
parent and is not counted as a sharer.
Viewing a run does not exercise the framework's checkpoint or restore protocol.
Continuing a durable run in place preserves the history in its existing
`monitor.json`. A portable execution snapshot does not bundle that public file.

| GET/HEAD endpoint | Response |
| --- | --- |
| `/` | Dashboard entry page |
| `/api/schema` | Public wire contract, limits and enums |
| `/api/projects` | Project groups and run summaries |
| `/api/runs` | Run summaries |
| `/api/runs/<directory-name>` | Projected public run snapshot |
| `/api/runs/<directory-name>/events?cursor=0&category=decision` | A bounded event page with optional category and next cursor |
| `/api/runs/<directory-name>/versions/<version-id>` | Explicitly published version and parent text (loopback only) |

JSON responses support ETags. Write methods are rejected. The run directory is
never exposed as a general file server, so artifact files and internal journals
cannot be fetched by guessing their paths. The producer and viewer keep matching
copies of `monitor_contract.json`; protocol changes must update both.

Override the local port or use an absolute runs path with:

```sh
rsimonitor --runs-dir /absolute/path/to/runs --host 127.0.0.1 --port 8766
```

For a viewer on a remote machine, forward its loopback port from your local machine:

```sh
ssh -N -L 8765:127.0.0.1:8765 user@remote-host
```

Then open the local dashboard at `http://127.0.0.1:8765/`. The server has no
built-in authentication or multi-tenant isolation. Browser requests are checked
for local/same-origin access; any remote access needs an appropriate deployment
boundary. Refreshing the viewer never starts training, resumes a run or adopts a
candidate. Displayed metrics and evaluation outcomes come from reported evidence.

## Source layout

| Path | Responsibility |
| --- | --- |
| `server.py` | Run discovery, public projection, read-only HTTP API and static delivery |
| `monitor_contract.json` | Versioned wire limits shared with the producer |
| `frontend/` | Vue application (`app/` state, model and copy; `components/`; `pages/`), hand-written SVG charts and build tooling |
| `static/` | Committed browser assets served by the Python package |
| `pyproject.toml` | Independent distribution and `rsimonitor` console entry point |

## Develop and package

Build the standalone wheel from the repository root:

```sh
python -m pip wheel --no-deps --wheel-dir dist/monitor ./src/rsimonitor
```

To try the viewer locally, open a run from the [GPU Quickstart](../../README.md#getting-started).

After a frontend edit, rebuild and include the generated `static/app` assets in
the same change. Use Node 24 and run `npm ci` followed by `npm run build` in
`src/rsimonitor/frontend/`. Installing or serving the Python wheel needs no
Node toolchain and does not rebuild the frontend. The only runtime dependency of the
bundle is Vue; charts are hand-written SVG. UI copy is keyed by its Chinese text with
English in `frontend/app/messages.js`; `python3 frontend/scripts/i18n_keys.py frontend`
(from `src/rsimonitor`) lists missing or unused entries.

The viewer's package metadata uses this README. Installing `rsimonitor` does not
install `rsicomposer`; run production and run inspection can use separate environments.

## Troubleshooting

- **No runs listed:** check that `--runs-dir` is the parent directory and that
  child runs contain `monitor.json`. A fresh viewer can start before runs exist.
- **Run unavailable:** check snapshot validity, supported schema and public size
  limits from `/api/schema`. A partially written snapshot is retried on later reads.
- **No curves or samples:** inspect what the run actually reported. Scalar metrics
  are supported; media observations are not drawn.
- **Frontend changes are missing:** rebuild `frontend/` and reinstall the viewer
  if it is running from a wheel rather than the checkout.

## License

Apache-2.0; see [LICENSE](LICENSE). The built script starts with the license texts of
the npm packages it bundles (Vue), and `static/lucide.min.js` keeps its ISC header.
