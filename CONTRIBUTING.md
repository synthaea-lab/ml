# Contributing to Synthaea ML

This guide covers what is specific to this repository. The organization-wide
[contributing guide](https://github.com/synthaea-lab/.github/blob/main/CONTRIBUTING.md) states
the rules that hold everywhere: issues, the Developer Certificate of Origin, licensing and
conduct.

## Development setup

Install the package with the `dev` extra, which pins the linter and type-checker versions the
checks are run with:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows, use `py -m venv .venv` and `.venv\Scripts\activate`.

### The agent binary

The features are computed by the agent, not by this repository: `synthaea_ml.rust_features`
runs `agent ml-features`. Build it in the agent checkout and point `SYNTHAEA_AGENT` at it (or
put `agent` on the `PATH`):

```bash
(cd ../agent && cargo build --release -p agent)
export SYNTHAEA_AGENT=$PWD/../agent/target/release/agent
```

It needs neither an install nor a configuration file. A test that asks for features is skipped
without it, unless `SYNTHAEA_REQUIRE_SIBLINGS=1`.

### Sibling checkouts

Some tests read files owned by other public repositories: the Rust parity fixtures in
[agent](https://github.com/synthaea-lab/agent) (`crates/ml/tests/fixtures`) and the scenario
definitions and capture scripts in [scenarios](https://github.com/synthaea-lab/scenarios)
(`scenarios/`, `ml-capture/`). Model records bind to scenario files by content hash, so
provenance checks need them too. Clone them next to this repository:

```bash
cd ..
git clone https://github.com/synthaea-lab/agent
git clone https://github.com/synthaea-lab/scenarios
```

To keep them elsewhere, set `SYNTHAEA_ROOT` to the directory that contains the `agent/` and
`scenarios/` checkouts. A test whose sibling is missing is skipped; set
`SYNTHAEA_REQUIRE_SIBLINGS=1` to make it fail instead, which is how the checks run before a
merge.

## Checks

Run from the repository root:

```bash
ruff check .
mypy
pytest tests
```

All three must pass, with the siblings present and `SYNTHAEA_REQUIRE_SIBLINGS=1`, on Linux,
Windows and macOS. Lint and type-check exceptions in `pyproject.toml` only ever shrink: fix
the finding instead of adding an entry.

## Changing features and fixtures

A feature is defined once, in the agent's `ml` crate, and pinned there by its golden files
(`crates/ml/tests/fixtures/`). This repository asks the agent for the vectors
(`synthaea_ml.rust_features`) and keeps only the static names in `synthaea_ml/feature_names.py`,
which `tests/test_rust_features.py` checks against `agent ml-features names`. Changing a feature
is a change to the agent, its goldens and the models trained on it: retrain them, and update
`feature_names.py` if a name moved. The scorer goldens the agent tests against are written by
the scripts in `tests/fixtures/generators/` (see the [fixtures README](tests/fixtures/README.md)).
Never regenerate a golden to make a failing test pass.

## Models and datasets

- A new registry version needs a model card and the `model_record.json` its trainer writes.
  `python -m synthaea_ml.export.verify_onnx` must pass for it with
  `SYNTHAEA_STRICT_PROVENANCE=1`.
- A new baseline goes under `datasets/baselines/` with a `manifest.json` written by
  `python -m synthaea_ml.data.manifest write`. Raw captures and labeled traces are not
  committed.

## Exploratory work

Notebooks and one-off scripts stay out of this repository until they matter. Anything
load-bearing graduates into `synthaea_ml/` with tests; nothing exploratory is imported by the
package or run by the checks.
