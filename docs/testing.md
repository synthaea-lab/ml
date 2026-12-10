# Testing

The suite under [`tests/`](../tests) is plain pytest. It has three jobs: pin the Python side of
every seam with the agent (the calls to `agent ml-features`, canonical command line, inference,
attribution), pin the bytes of everything a gate hashes, and exercise each entry point end to end
on synthetic data. The features come from the agent binary (`SYNTHAEA_AGENT`, see
[CONTRIBUTING.md](../CONTRIBUTING.md#the-agent-binary)); a test that asks for them is skipped
without it, unless `SYNTHAEA_REQUIRE_SIBLINGS=1`.
CI runs it on Linux, Windows and macOS ([development.md](development.md#continuous-integration)).

```bash
pytest tests                       # everything
pytest tests/test_rust_features.py -q
SYNTHAEA_REQUIRE_SIBLINGS=1 pytest tests   # as CI runs it
```

## What the suite covers

| Area | Tests |
| --- | --- |
| Features (the agent's) | `test_rust_features`, `test_mutation_parity`, `test_canonical`, `test_attribution_golden` |
| Rarity snapshots | `test_rarity` |
| Data | `test_jsonl`, `test_jsonl_readers`, `test_baselines`, `test_hashing`, `test_manifest`, `test_manifest_cli` |
| Training | `test_trainers`, `test_train_behavior`, `test_train_correlation`, `test_train_site_model`, `test_training_pipeline`, `test_training_config`, `test_training_floor`, `test_trainer_artifacts` |
| Site rarity floors | `test_rarity_floor`, `test_rarity_global_floor`, `test_site_rarity_messages`, `test_site_rarity_record` |
| Calibration | `test_calibrate_conformal`, `test_calibrate_llr` |
| Evaluation | `test_scenario_replay`, `test_robustness`, `test_robustness_snapshot`, `test_robustness_cli`, `test_mutations_cmdline`, `test_mutations_lineage`, `test_mutations_prng`, `test_t1_lineage_gain`, `test_odd_parent_scenarios`, `test_case_labels` |
| Registry | `test_training_record`, `test_training_record_golden`, `test_record_codec`, `test_verify_onnx`, `test_verify_provenance` |
| Structure | `test_import_direction`, `test_cli_entry_points`, `test_cli_logging` |

The training and evaluation tests use synthetic captures, baselines and corpora built by
[`tests/helpers.py`](../tests/helpers.py) and the fixtures in
[`tests/conftest.py`](../tests/conftest.py). They prove the pipeline runs and what it writes, not
how well a model detects anything.

Two structural tests guard the package shape:
[`test_cli_entry_points.py`](../tests/test_cli_entry_points.py) requires every module with a
`__main__` block to be a console script and every `main` to take `argv` and return the exit
status; [`test_import_direction.py`](../tests/test_import_direction.py) keeps the training
scripts out of `verify_onnx` and the lineage-gain tool ([architecture.md](architecture.md#dependency-direction)).

## Golden fixtures

A golden is a file of inputs and the exact outputs the reference implementation produces. The
feature goldens live in the agent (`crates/ml/tests/fixtures/`), next to the only extractors: they
were written by the Python extractors this repository used to keep and are kept there as
snapshots. This repository writes the goldens that pin the training runtime to the agent's
scorer. The [fixtures README](../tests/fixtures/README.md) maps each golden to its generator and
the tests that read it.

| Seam | Golden | Lives in |
| --- | --- | --- |
| Common-set snapshot format | `common_set_snapshot_golden.json` | this repository |
| Mutated feature vectors | `mutation_parity_golden.jsonl` | this repository |
| Attribution | `isoforest_small.onnx`, `attribution_golden.json` | the agent's `crates/ml/tests/fixtures/` |
| T0 inference | `cmdline_scorer.onnx`, `scorer_golden.json` | the agent |
| T2 inference | `correlation_scorer.onnx`, `correlation_scorer_golden.jsonl` | the agent |
| T1 inference | `t1_scorer.onnx`, `t1_scorer_golden.jsonl` | the agent |

The inference goldens pin the agent's `Forest` scores to onnxruntime's in Python for the same
model and the same features. The attribution golden pins the agent's tree-path attribution to
the independent Python reference in [`tests/attribution_reference.py`](../tests/attribution_reference.py),
which parses the ONNX file with the `onnx` package. The fixture models are trained on synthetic
vectors: they pin agreement between the two sides, not detection quality.

### Regenerating a golden

Each generator in [`tests/fixtures/generators/`](../tests/fixtures/generators) resolves its paths
from its own location and runs from any directory; the ones that compute features need the agent
binary:

```bash
python tests/fixtures/generators/gen_scorer_golden.py
```

Generators that write into the agent find it through `SYNTHAEA_ROOT`. Regenerate only on a
deliberate change to a model recipe, a mutator or a wire format, and open the matching pull
request on the agent at the same time. Never regenerate to make a failing test pass.

## Sibling checkouts

Some tests read files owned by other public repositories: the agent's
`crates/ml/tests/fixtures/` (attribution) and its binary (the features), and the scenarios repository's `scenarios/` sidecars
and `ml-capture/odd-parents/` scripts (robustness, site floors, lineage gain, odd-parent
declarations). [`synthaea_ml/siblings.py`](../synthaea_ml/siblings.py) locates them under
`SYNTHAEA_ROOT`, which defaults to the parent of this repository:

```text
<root>/
    ml/          this repository
    agent/
    scenarios/
```

A test whose sibling is missing is skipped through [`tests/siblings.py`](../tests/siblings.py),
unless `SYNTHAEA_REQUIRE_SIBLINGS=1`, in which case collection fails. CI checks out both siblings
(sparse: the agent's ML fixtures, the scenarios' `scenarios/` and `ml-capture/`) and sets the
variable, so a parity test can never go quietly missing there.

## Writing a test

- Prefer synthetic inputs built in `tmp_path`. Do not commit real captures as test data.
- A builder used by several modules goes in `helpers.py`; one that needs pytest state goes in
  `conftest.py` as a fixture.
- A test that needs a sibling uses `needs(repo, *parts)` from `tests/siblings.py`, never a bare
  `skipif`, so CI's strict mode applies to it.
- Tests may use `assert`, `/tmp` paths and seeded non-cryptographic randomness; the lint
  exceptions for `tests/**` in `pyproject.toml` allow exactly that.
