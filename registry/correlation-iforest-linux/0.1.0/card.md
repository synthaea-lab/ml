# correlation-iforest-linux 0.1.0 — Model Card

- **Tier**: T2 (per-process behavioral anomaly, correlation window) · **Family**: Isolation
  Forest (skl2onnx export, 8 features)
- **Status**: **shippable** — the first registry model to pass `verify_onnx` with
  `SYNTHAEA_STRICT_PROVENANCE=1` (runtime + provenance). Loaded by the agent's
  `CorrelationScorer` and proven in the lab. One ship-criterion is deferred: a robustness
  card (see *Robustness* below).

## What it scores

One process incarnation's correlation window: the eight behavioral features
`spawn_count, connect_count, filewrite_count, unique_daddr_count, unique_dport_count,
has_full_chain, span_s, event_count` (`synthaea_ml.features.correlation`). The model is
**benign-only and unsupervised**: it learns the shape of normal process behavior and scores
how far a window departs from it.

Its output is **never an alert on its own**. The agent maps the score to a bounded
log-odds term (`score_to_llr`, clamped to `[-0.25, +0.5]` since agent#465) and feeds it to the
correlator's Bayesian belief (`update_belief_with_ml`). The alert threshold is +2.0, so the
model cannot cross it alone and cannot kill or quarantine by itself.

It **can still tip a process over the threshold** when the hand-calibrated evidence is already
within 0.5 of it. Before the cap (then +3.0) it did so on `dnf`, `pip`, `npm` and a Chromium
helper (about +1.3 from the hand-made terms plus +1.06 to +1.16 from the model). The cap keeps
those at about 1.8, a margin and not a guarantee: the closest processes measured offline reach
1.7. The model has no measured separation between benign and malicious processes (24 benign and
0 malicious processes flagged out of 1 200 scored), so it adds no detection today.

## Training data

- **Dataset**: `linux-debian12-rig-2026-12-01` (`linux__dev__dda820158d14__2026-12-01`),
  14,352 benign correlation vectors, `sha256:9a4c4c9d7d85…` (bound in the record).
- **Capture**: `agent capture-events` (redacted) on the rig `debian12` VM (Debian 13 trixie,
  kernel 6.1.0-17-amd64), agent `e3d0ef10`, ~10 min of scripted benign activity — builds,
  archives, `git`, `exec`-chains, and multi-destination localhost clients. Raw capture:
  `captures/runs/2026-12-01-debian12-benign-correlation` (`sha256:3bfab3ed…`).
- **Reproducible**: the baseline is content-hashed; the model rebuilds from it with
  `train_correlation.py` and the hyperparameters below.

## Hyperparameters

`IsolationForest(n_estimators=100, contamination=0.02, random_state=42)`
(`training.config.CORRELATION_FOREST`). `contamination` 0.02: a normal process's behavioral
counts cluster tightly near zero, so the benign cluster separates more cleanly than on the
text features (0.05).

## Evaluation

- **Conformal threshold**: −0.0170, calibrated for ≤5.0 false positives / endpoint / day on a
  held-out calibration set of 4,306 benign vectors. A score at or above it contributes no
  evidence, so the FP budget is enforced on the device.
- **Out-of-distribution guard**: per-feature `[min, max]` from training, +5% margin. The
  broadened capture sets realistic benign ranges (e.g. `spawn_count` [−0.10, +2.10] covers
  `exec`-chains; `unique_daddr_count` [−0.15, +3.15]; `unique_dport_count` [−0.10, +2.10]). A
  window outside the ranges returns **no score**, never "benign".
- **Scenario replays** (agent running this model on `debian12`, linux 6.1.0-17-amd64 x86_64):
  `beacon` **passed** (T1071/T1041, T1571), `dropper-chain` **passed** (T1105,
  T1105/T1059/T1071, T1571). Deploying the model does not regress rule/correlator detection.
- **Lab proof**: the model loads (`ML correlation scorer loaded`), scores every process
  in-distribution (**0 OOD rejections** across the three scenarios), and the benign corpus is
  not killed. Evidence: `rig/reports/2026-12-02-debian12-ml-correlation-v2.md`.

## Robustness

**No card: nothing to evade yet.** The T2 mutators exist
(`evaluation/mutations/correlation.py`), but a card needs samples the model detects. On
captures of `beacon` and `dropper-chain` taken on 2026-12-07 (rig `debian12`, agent
`3682da7b`), no process of either scenario scored below the threshold (-0.0170) and none was
out of range: the `curl` of the full dropper chain scored +0.020, the beaconing `nc` clients
about +0.12. The detections of these scenarios come from the rules and the correlator. This is
tolerable for T2 because the scorer cannot raise an alert or act on its own, which is a
statement about the +2.0 threshold, not about a belief the hand-made terms already brought
close to it (see above). A card is tracked in #78.

## Known limitations

- **Single-host dev baseline.** One `debian12` capture of a `dev` workload. Other platforms
  and workloads (desktop, server-idle) will shift the benign ranges; recalibrate per
  deployment (the T3 fleet tier curates per-site corpora for this).
- **LLR gain is provisional.** The agent's `score_to_llr` gain (×20) awaits calibration on a
  labeled multi-event corpus; the cap bounds its influence until then.
- **Benign-only anomaly model.** Blatant anomalies past the training range are refused as OOD,
  not scored — by design; the rules catch those. The model earns its keep in the gray zone.

## Parity fixtures

Rust/Python feature parity is pinned by `crates/ml/tests/capture_parity.rs` (correlation
aggregator vs a real capture) and the T2 scoring parity by
`crates/ml/tests/correlation_scorer.rs`, including the `MIN_EVENT_COUNT` (3) gate.
