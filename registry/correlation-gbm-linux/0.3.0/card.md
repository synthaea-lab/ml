# correlation-gbm-linux 0.3.0 — Model Card

- **Tier**: T2 (per-process behavioral correlation window) · **Family**: Supervised Gradient
  Boosted Trees (`ScoreHead::Additive`, single `SUM` `TreeEnsembleRegressor`, 31 features)
- **Status**: **registered (Linux, v0.3.0 startup-filter & site-balanced hardening)** — passes
  `verify_onnx` (including `SYNTHAEA_STRICT_PROVENANCE=1`) and ONNX-vs-sklearn parity
  (`max_diff = 3.525e-8`).

## What changed from 0.2.0

1. **Zero-signal startup attack snapshot filtering (`filter_startup_attack_snapshots`)**:
   - Excludes early `snapshots-v2` attack rows taken right after `exec` + shared-library reads
     (zero `connect`, `filewrite`, `udp`, `dns`, `/tmp`, `hidden_file`, `parent_is_webserver`,
     and `sensitive_path_count < 2`) from the positive training class (`1,149 → 563` attack
     snapshots before adversarial augmentation).
   - Eliminates the shortcut where launching an interpreter (`python3`, `python`) from a shell
     (`parent_is_shell=1`) was scored as anomalous before any behavioral activity occurred.
2. **Site-balanced benign weighting (`compute_benign_site_weights`, `power=0.5`, `max_boost=20.0`)**:
   - Rebalances benign training weights across sites so small interactive/dev-CI captures
     (`debian13_dev_ci_benign`, `ubuntu2604_benign`) are not drowned 100:1 by large background
     daemon captures.
   - Applied identically during 5-fold out-of-fold `M*` calibration and final model fitting.
3. **Zero false positives across unseen 3-OS benign validation (`test-3os-20261217`)**:
   - **0 / 3,365** benign process incarnations flagged across all 38 unseen benign scenario runs
     on Debian 13, Fedora 43, and Rocky 9 (`benign-pip-install`: `0`, `benign-initramfs-build`:
     `0`, vs `28 / 3,365` with the unfiltered `0.2.0` recipe).
   - **0 / 9** ancillary `cat` harness hits on Fedora 43 (`ld-preload-hijack`, `ld-audit-hijack`,
     `ld-preload-evasion`, `lineage-thread-exec`).

## Training data

Trained on the same 9 Linux lab captures across 4 distributions (Debian 12, Debian 13, Rocky 9,
Ubuntu 26.04) as `0.2.0`, extracted with `agent ml-features snapshots-v2` (`window=60s`,
`min_events=3`, `connect_instants=5`, `regular_instants=5`):

- **Matrix**: `162,400 × 31` augmented snapshots (`159,585` benign snapshots across `43,331`
  benign process incarnations; `563` behavioral attack snapshots expanded to `2,815` via
  adversarial augmentation, covering `308` raw attack process incarnations).
- All 9 raw capture SHA-256 hashes are pinned in `model_record.json` under `extra`.

## Calibration & OOD policy

- **Worst-site per-process minimum conservative threshold**: `threshold = -0.049050`
  (`M* = -0.995253`, `K_SCALE = 0.02`, `bounds_policy = "clamp"`, calibrated across the 4
  full-size benign sites `>= 5,000` processes, governed by `debian13_admin_root`,
  `calibration_set_size = 5,743` benign process incarnations):
  - `debian12_benign`: **0 / 14,879** (**0.00 % FPR**)
  - `rocky9_benign`: **0 / 12,309** (**0.00 % FPR**)
  - `debian13_benign`: **2 / 10,075** (**0.02 % FPR**)
  - `debian13_admin_root`: **8 / 5,743** (**0.14 % FPR**)
  - `debian13_dev_ci_benign`: **0 / 172** (**0.00 % FPR**)
  - `ubuntu2604_benign`: **0 / 153** (**0.00 % FPR**)
- **Attack recall (evaluated on all raw attack process incarnations, unfiltered)**:
  - `rocky9_malicious`: **47 / 98** (**47.96 %**)
  - `debian13_malicious`: **43 / 156** (**27.56 %**)
  - `debian13_stealth_attacks`: **32 / 54** (**59.26 %**)
- **Cross-OS hardened AUC** (per-process, unfiltered raw attack sets):
  Debian+Ubuntu → Rocky **0.8305**, Rocky → Debian+Ubuntu **0.8206** (lower raw AUC than `0.2.0`
  reflects intentionally refusing to score zero-behavior single-exec Sigma-only commands as
  behavioral anomalies).

## Robustness

Measured across all **122 detected attack process incarnations** (`score < -0.049050`) using
`ALL_T2_V2_MUTATORS`:

| Mutator | LIGHT escape | MEDIUM escape | HEAVY escape |
| --- | ---: | ---: | ---: |
| `FewerDestinationsMutator` | 0.0 % | 0.0 % | 0.0 % |
| `LowerCountsMutator` | 0.0 % | 1.6 % | 1.6 % |
| `TimeSpreadMutator` | 3.3 % | 3.3 % | 3.3 % |
| `BreakChainMutator` | 5.7 % | 5.7 % | 5.7 % |
| `BenignNoisePaddingMutator` | 4.9 % | 3.3 % | 0.8 % |

## Known limitations

- **Linux only**: Windows and macOS feature parity, corpora, and models remain to be built.
- **Single-exec / zero-behavior commands**: pure command-line attacks that perform no network,
  file-write, `/tmp`, or multi-sensitive-path behavior are intentionally left to Layer 1 / Sigma
  rules rather than T2 behavioral correlation.

## Parity fixtures

- Additive score head & attribution telescoping: `crates/ml/tests/additive_score_parity.rs`
- `snapshots-v2` 31-feature incremental export parity: `crates/ml/tests/export_snapshots.rs`
- Correlation scorer v1/v2 dispatch, `MIN_EVENT_COUNT` gate, and threshold-centered LLR:
  `crates/ml/tests/correlation_scorer.rs`
- ONNX vs scikit-learn parity on 10,000 combined samples: `max_diff = 3.525e-8`.
