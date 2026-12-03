# Reflexion

`reflexion` runs the programming loop of
[Reflexion](https://arxiv.org/abs/2303.11366) on the official HumanEval release,
with the prompts of the authors' generator at the commit pinned in
[`protocol.py`](protocol.py).

For each task the Lab writes internal tests (`tests`) and a program
(`implement`) with the `actor` model and runs the internal tests in the Host's
process isolation (`execute`). When they fail and attempts remain, the
Controller writes a verbal reflection on the failed program and its test
feedback with the `decision_maker` model, using the author generator's
reflection prompt and decode. It stores the reflection as an artifact and
passes the reference to the next `implement`. After the last attempt, or once
the internal tests pass, the Controller records that program as the task's
final one (`select`); the Lab checks only that it wrote the program for that
task and that the task has no other selection.

The hidden HumanEval tests are held out. The Lab declares the task prompts as
the `prompts` split (`train_unlabeled`: inputs without labels, which the actor
and the reflection read; `tests` and `implement` name it in their `split`
argument) and the hidden tests as the `sealed` split `hidden`. The Controller
never sees a hidden-test verdict: once it finishes, the Host runs the Lab's
`final_evaluations()` plan, a single `evaluate` with `split: hidden`, which runs
the hidden tests of every selected program. Its receipt carries
`quality_metrics` `success_rate` (the primary metric), `correct` and `examples`;
the per-task verdicts stay in its Host-only evidence artifact. The Host refuses
`evaluate` on the sealed split while the Controller runs. The Controller's report
lists, per task, the attempts and whether the internal tests passed.

The two presets differ only in the Controller's `condition`:
[`reflection`](configs/reflection.json) reflects before each retry and
[`control`](configs/control.json) (`without_reflection`) retries without one.
Both bind `actor` and `decision_maker` to the same model, as in the paper, and
both pass the same seed to the Controller and the Lab. Every model call has its
own seed, `seed + task * 100 + attempt * 5 + phase`, with phases 0 (`tests`),
1 (`implement`) and 2 (reflection), so the two conditions sample the calls they
share identically. Both configs are validated before launch: an unknown option or a value of the
wrong type or range is rejected.

Model calls are counted where they are made, and the Host accounts all of them.
The Lab's `max_model_calls` covers its own calls: one `tests` and up to
`max_iters` `implement` calls per task, 192 for 64 tasks and two attempts. The
Controller makes at most `count * (max_iters - 1)` reflection calls. A run-wide
`budget.model_calls`, if set, bounds their sum.

A reflection survives an interruption with the Controller's checkpoint: the
pending `implement` call carries its reference, and the Host checkpoints the
Controller state with that call before the operation starts. A run that stops
before that checkpoint repeats the reflection call with the same seed; no
operation has seen the earlier reflection.

Clone `noahshinn/reflexion` at the pinned commit to `external/reflexion`, with
its Python dependencies installed, and run a preset against a Chat Completions
endpoint:

```sh
PYTHONPATH=src python -m rsicomposer run --durable \
  --config src/rsicomposer/algorithms/reflexion/configs/reflection.json --data-dir runs/reflexion-reflection
```

Generated programs run under bubblewrap (`bwrap`) on Linux or `sandbox-exec` on
macOS.
