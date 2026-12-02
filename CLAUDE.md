# RSIComposer

A modular runtime for recursive self-improvement (RSI) research. A Controller
decides what to try, Labs run experiments and return receipts, and the host
routes calls, enforces budgets and split rules, and stores evidence.

Source lives in `src/rsicomposer`. Import framework interfaces from
`rsicomposer.api`. Run `tools/check_layers.py` and `tools/check_plugin_api.py`
before proposing structural changes.

## Run and evaluation data

Never generate synthetic run, evaluation, or monitor data. Do not write scripts
that fabricate `monitor.json` snapshots, metric histories, decision records, or
benchmark scores, even when labelled simulated.

When a fixture is needed:

- Run the real CPU quickstart and use its output:
  `rsicomposer run --config src/rsicomposer/algorithms/rest_em/configs/cpu/rest_em.json --data-dir <dir>`
- Or use a static fixture already checked into `tests/`.

Everything under `runs/` must be the product of an actual run. A directory
there holding only a `monitor.json`, with no `config.json`, `experience.sqlite3`
or `artifacts/`, is a red flag — report it rather than adding more.

Reporting results: state which benchmark, which split, how many samples, and
whether the model was real or `mock`. A preset is a starting point, not a
verified reproduction of a paper. Say so when results are preliminary.
