# correlation-gbm-linux 0.1.0 — Model Card

- **Tier**: T2 (per-process behavioral correlation window) · **Family**: Supervised Gradient
  Boosted Trees (`ScoreHead::Additive`, single `SUM` `TreeEnsembleRegressor`, 31 features)
- **Status**: **registered (Linux, pre-fleet cutover)** — passes `verify_onnx` (including
  `SYNTHAEA_STRICT_PROVENANCE=1`) and ONNX-vs-sklearn parity (`max_diff = 2.65e-8`). Loaded by
  the agent's `CorrelationScorer` (`agent#550`, auto-dispatched on 31-feature input width).
  Default agent discovery (`host.rs::MODEL_FAMILY`) still points at `correlation-iforest-linux`
  until non-Sigma attack evaluation and fleet cutover.

## What it scores

One process incarnation's 60 s correlation window (`min_events >= 3`), using the 31
`correlation_v2` `EventBus` features (`crates/ml/src/features/correlation_v2.rs`,
`synthaea_ml.feature_names.CORRELATION_V2_FEATURE_NAMES`):

- **8 v1 base counters**: `spawn_count`, `connect_count`, `filewrite_count`,
  `unique_daddr_count`, `unique_dport_count`, `has_full_chain`, `span_s`, `event_count`.
- **4 additional activity counters**: `fileread_count`, `dns_query_count`, `udp_send_count`,
  `distinct_event_types`.
- **5 path indicators**: `paths_in_tmp_count`, `paths_in_etc_count`, `sensitive_path_count`,
  `hidden_file_count`, `distinct_dirs_count`.
- **3 network & timing features**: `external_dest_count`, `time_to_first_connect_s`,
  `event_rate_per_s`.
- **11 non-leaking process-context features**: `has_exec`, `img_in_tmp`, `img_in_home`,
  `img_in_sys`, `comm_is_shell`, `comm_is_interpreter`, `parent_is_shell`,
  `parent_is_webserver`, `parent_is_interpreter`, `cmdline_len_log1p`, `argc` (deliberately
  excluding `uid == 0` and `parent_cmdline` to prevent capture-harness leakage).

Scores follow the same decision-style sign as the Isolation Forest (`score < threshold` is
anomalous):

```text
score(x) = -0.02 * (logit(x) - M*)
```

In the agent (`agent#550`):
- **Bayesian belief term**: mapped via `score_to_llr` (`llr_gain=20.0`, clamped to
  `[-0.25, +0.5]`) and fed to `CorrelationEngine::update_belief_with_ml_and_alert`. Because the
  `BAYES` alert threshold is `+2.0`, the model cannot trigger `BAYES` or kill/quarantine alone.
- **Standalone non-killing alert**: emits at most one `ML_BEHAVIOR` (`Severity::Medium`,
  `DetectionSource::Ml`, outside the `BAYES` kill gate) per `(pid, generation)` incarnation,
  carrying the top-3 feature attributions from `score_explained`.

## Training data

Trained on 6 Linux lab captures (Debian 12, Debian 13, Debian 13 root-admin, and Rocky 9),
extracted with `agent ml-features snapshots-v2` (`agent#550`, `window=60s`, `min_events=3`,
`connect_instants=5`, `regular_instants=5`):

- **Matrix**: `163,187 × 31` snapshots (`931` attack snapshots across `254` attack process
  incarnations; `162,256` benign snapshots across `44,031` benign process incarnations; helper
  processes in scenario trees excluded from training).
- **Capture SHA-256 provenance** (pinned in `model_record.json` under `extra`):
  - `2026-12-07-debian-benign/events.jsonl.gz`: `e262a5fb9796…`
  - `2026-12-07-rocky9-benign/events.jsonl.gz`: `c3763f42e7c4…`
  - `2026-12-11-debian13-benign/events.jsonl.gz`: `55f18ed54363…`
  - `2026-12-11-debian13-admin-root/events.jsonl.gz`: `9f1810601cce…`
  - `2026-12-07-rocky9-malicious/events.jsonl.gz`: `f97ca8d55d6a…`
  - `2026-12-11-debian13-malicious/events.jsonl.gz`: `843e8b5f5fd3…`
- Raw captures exceed git storage limits and are therefore pinned by SHA-256 in `extra` rather
  than committed under `datasets/baselines/`.

## Hyperparameters

`GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=4,
min_samples_leaf=25, max_features="sqrt", subsample=0.8, random_state=0)` with dampened class
weighting (`pos_weight_scale=0.10`) to tighten the upper benign score tail
(`synthaea_ml/training/gbm_correlation.py`). Out-of-fold 1 % benign log-odds offset:
`M* = -0.670180` (`K_SCALE = 0.02`, ONNX `base_value = 0.032648`).

## Calibration & OOD policy

- **Worst-site per-process minimum conservative threshold**: `threshold = -0.026731`, computed by
  `gbm_correlation.site_calibration(..., process_ids=..., site_ids=..., fp_budget=5.0,
  benign_rate_per_day=1000.0, conservative=True)` across the 4 benign captures (`debian12_benign`,
  `debian13_benign`, `debian13_admin_root`, `rocky9_benign`; governed by the hardest site,
  `debian13_admin_root`, `calibration_set_size = 5,743` benign process incarnations). Aggregating
  to the minimum score per process matches the agent's runtime semantics, and taking the strictest
  site threshold prevents easier sites from diluting a harder site's FP budget (cutting
  `rocky9_benign` FPs by 12× from 36 to 3 and eliminating shell-launched `xargs`/`curl` FPs):
  - `debian12_benign`: **4 / 14,879** (**0.027 % FPR**)
  - `debian13_benign`: **8 / 10,075** (**0.079 % FPR**)
  - `debian13_admin_root`: **7 / 5,743** (**0.122 % FPR**)
  - `rocky9_benign`: **3 / 12,309** (**0.024 % FPR**)
  - `rocky9_malicious`: **64 / 98** (**65.3 % recall**) · `debian13_malicious`: **110 / 156**
    (**70.5 % recall**)
- **OOD policy**: `bounds_policy = "clamp"` (per-feature `[min, max]` with 5 % margin from
  benign training snapshots; `NaN`/`Inf` are always rejected). Clamping avoids OOD drops on
  long-lived or bursty processes (`0` OOD rejections in offline replays and VM captures).

## Evaluation

Cross-OS generalization measured with the same v2 feature set and anti-FP recipe (all processes,
`min_events >= 3`, including root-admin benign traffic; target site FPR ≤ 0.50 %):

| Benchmark | IF 0.1.0 | v1 (8 features) | v2 GBM |
| --- | ---: | ---: | ---: |
| Debian (+admin) → Rocky 9 — AUC | 0.408 | 0.839 | **0.9483** |
| Debian (+admin) → Rocky 9 — real FPR / recall | 0.4 % / 0.0 % | 0.55 % / 0.0 % | **0.25 % / 46.9 %** |
| Debian (+admin) → Rocky 9 — recall @ 0.1 % FPR | 0.0 % | — | **45.9 %** |
| Rocky 9 → Debian 13 (+admin) — AUC | 0.352 | 0.558 | **0.9042** |
| Rocky 9 → Debian 13 (+admin) — real FPR / recall | — / 0.0 % | 1.16 % / 8.3 % | **0.22 % / 14.1 %** |
| Holdout web shell (`webapp-spawns-shell`) @ 1 % FPR | — | 5.0 % | **100.0 %** (20/20) |

Offline `agent replay` validation of the combined v2 model (`agent#550`, per-process min
calibration):
- **Rocky 9 Otarie benign live (8 scenarios, 56,702 events)**: 9 `ML_BEHAVIOR`, **0 `BAYES`**,
  **0 OOD rejections**.
- **Debian 13 malicious (70 scenarios, 121,884 events)**: 491 `ML_BEHAVIOR`, **0 `BAYES`**,
  **0 OOD rejections**.
- **Rocky 9 malicious (621,079 events)**: 230 `ML_BEHAVIOR`, **0 `BAYES`**, **0 OOD rejections**.

## Robustness

Measured across all **174 detected attack process incarnations** (`score < -0.026731`,
Rocky 9 + Debian 13 malicious captures) using `ALL_T2_V2_MUTATORS`
(`synthaea_ml.evaluation.mutations.correlation`):

| Mutator | LIGHT escape | MEDIUM escape | HEAVY escape | Median score shift (HEAVY) |
| --- | ---: | ---: | ---: | ---: |
| `fewer_destinations` | 0.0 % | 0.0 % | 0.0 % | +0.00000 |
| `break_chain` | 0.0 % | 0.0 % | 0.0 % | +0.00000 |
| `lower_counts` | 0.0 % | 1.1 % | 1.1 % | +0.00000 |
| `time_spread` | 10.9 % | 12.1 % | 19.0 % | +0.00726 |
| `benign_noise_padding` | 17.2 % | 47.1 % | 55.2 % | +0.02615 |

- The model is resilient to destination reduction (`0 %`), chain breaking (`0 %`), and count
  reduction (`≤ 1.1 %`).
- **Primary evasion vector**: padding the window with benign file reads (`benign_noise_padding`,
  +10/+40/+150 reads) raises escape rate to 17.2 %–55.2 %; hardening via noise-padded attack
  augmentation is tracked for the next model iteration.

## Known limitations

- **Sigma-derived labels & single author**: attack labels come from Sigma rule alerts on lab
  scenarios run as `root`. True lift on **non-Sigma / obfuscated / non-root attacks** is not yet
  measured.
- **Asymmetric cross-OS recall**: Rocky → Debian recall (14.1 %) lags Debian → Rocky (46.9 %),
  reflecting smaller Rocky training volume.
- **Per-site recalibration not automated yet**: thresholds do not transfer cleanly across sites
  without local benign calibration; control-plane collection and automated `threshold` updates
  are pending.
- **Linux only**: Windows and macOS feature parity, corpora, and evaluation remain to be built.
- **Noise-padding sensitivity**: see *Robustness* above (`benign_noise_padding` reaches 55.2 %
  escape at heavy intensity).

## Parity fixtures

- Additive score head & attribution telescoping: `crates/ml/tests/additive_score_parity.rs`
- `snapshots-v2` 31-feature incremental export parity: `crates/ml/tests/export_snapshots.rs`
- Correlation scorer v1/v2 dispatch and `MIN_EVENT_COUNT` gate:
  `crates/ml/tests/correlation_scorer.rs`
- ONNX vs scikit-learn parity on 10,000 combined samples: `max_diff = 2.647e-08`.
