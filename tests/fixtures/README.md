# tests/fixtures

Inputs and golden data for the tests here and for the agent's
[`ml` crate](https://github.com/synthaea-lab/agent/tree/main/crates/ml). The features are the
agent's (`agent ml-features`, through `synthaea_ml.rust_features`), so their goldens live in the
agent (`crates/ml/tests/fixtures/`); this directory keeps the captures the tests feed it and the
goldens this repository writes.

Each golden is written by a script in `generators/`. Regenerate only on a deliberate change to a
model recipe, a mutator or a wire format, never to make a failing test pass. A generator resolves
its paths from its own location, so it runs from any directory; the ones that compute features
need the agent binary (`SYNTHAEA_AGENT`):

```bash
python tests/fixtures/generators/gen_mutation_parity_golden.py
```

## Files in this directory

| File | Written by | Read by |
| --- | --- | --- |
| `capture_events.jsonl` | the former `gen_capture_correlation_golden.py`, kept as an input (the agent has a copy) | `test_rust_features.py` |
| `t1_events.jsonl` | the former `gen_t1_golden.py`, kept as an input (the agent has a copy) | `test_calibrate_llr.py`, `gen_t1_scorer_golden.py` |
| `common_set_snapshot_golden.json` | `gen_common_set_snapshot_golden.py` | `crates/ml/tests/common_set_snapshot_golden.rs`, the server's snapshot builder test |
| `mutation_parity_golden.jsonl` | `gen_mutation_parity_golden.py` (mutators here, features from the agent) | `test_mutation_parity.py` |

The goldens of the feature extractors (`features_golden.jsonl`, `capture_correlation_golden.jsonl`,
`t1_golden.jsonl`, `lineage_golden.jsonl`, `rarity_golden.jsonl`, `behavior_golden.jsonl`) were
written here by the Python extractors this repository used to keep. They moved to the agent as
snapshots of the values when the extractors were deleted.

## Goldens written into the agent

These generators write into the agent's `crates/ml/tests/fixtures/`, found through the
sibling checkout described in [CONTRIBUTING.md](../../CONTRIBUTING.md#sibling-checkouts):

| Generator | Writes |
| --- | --- |
| `gen_attribution_golden.py` | `isoforest_small.onnx`, `attribution_golden.json` |
| `gen_scorer_golden.py` | `cmdline_scorer.onnx`, `scorer_golden.json` |
| `gen_correlation_scorer_golden.py` | `correlation_scorer.onnx`, `correlation_scorer_golden.jsonl` |
| `gen_t1_scorer_golden.py` | `t1_scorer.onnx`, `t1_scorer_golden.jsonl`; reads `t1_events.jsonl` through the agent |
