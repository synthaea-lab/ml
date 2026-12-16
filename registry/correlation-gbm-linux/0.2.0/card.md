# correlation-gbm-linux 0.2.0 — Model Card

- **Tier**: T2 (per-process behavioral correlation window) · **Family**: Supervised Gradient
  Boosted Trees (`ScoreHead::Additive`, single `SUM` `TreeEnsembleRegressor`, 31 features)
- **Status**: **registered (Linux, v0.2.0 multi-OS & stealth corpus expansion)** — passes
  `verify_onnx` (including `SYNTHAEA_STRICT_PROVENANCE=1`) and ONNX-vs-sklearn parity
  (`max_diff = 2.065e-8`).

## What changed from 0.1.0

1. **Expanded multi-OS benign corpus (+2 captures)**:
   - `2026-12-16-debian13-dev-ci-benign`: non-root developer/CI workload (`git`, `gcc`, `python3`,
     `curl` localhost, `find`/`xargs`, `timeout`, `pip3`, `npm`).
   - `2026-12-16-ubuntu2604-benign`: Ubuntu 26.04 LTS (kernel `7.0.0-44-generic`) dev/system
     benign workload — adding a 4th Linux distribution alongside Debian 12, Debian 13, and Rocky 9.
2. **Added slow/stealthy non-root attack corpus (+1 capture)**:
   - `2026-12-16-debian13-stealth-attacks`: non-root `python3` and `perl` recon/exfil, hidden
     `/tmp` dropper chains, and noise-padded slow beacons (`54` attack process incarnations).
3. **Stronger recall & robustness across all attack families**:
   - `rocky9_malicious` recall: `50.0% → 53.1%`
   - `debian13_malicious` recall: `37.2% → 47.4%` (`+10.2 pts`)
   - `debian13_stealth_attacks` recall: `20.4% → 81.5%` (`4×` lift on non-root stealth attacks)
   - All 4 full-size benign calibration sites remain at **≤ 0.10 % FPR**.

## Training data

Trained on 9 Linux lab captures across 4 distributions (Debian 12, Debian 13, Rocky 9, Ubuntu
26.04), extracted with `agent ml-features snapshots-v2` (`window=60s`, `min_events=3`,
`connect_instants=5`, `regular_instants=5`):

- **Matrix**: `164,709 × 31` snapshots (`1,185` attack snapshots across `308` attack process
  incarnations; `163,524` benign snapshots across `44,362` benign process incarnations).
- All 9 raw capture SHA-256 hashes are pinned in `model_record.json` under `extra`.

## Calibration & OOD policy

- **Worst-site per-process minimum conservative threshold**: `threshold = -0.020340`
  (`M* = -0.563134`, `K_SCALE = 0.02`, `bounds_policy = "clamp"`, calibrated across the 4
  full-size benign sites `>= 5,000` processes, governed by `debian13`,
  `calibration_set_size = 10,247` benign process incarnations):
  - `debian12_benign`: **7 / 14,879** (**0.05 % FPR**)
  - `rocky9_benign`: **5 / 12,309** (**0.04 % FPR**)
  - `debian13_benign`: **8 / 10,075** (**0.08 % FPR**)
  - `debian13_admin_root`: **6 / 5,743** (**0.10 % FPR**)
  - `debian13_dev_ci_benign`: **3 / 172** (**1.74 % FPR**)
  - `ubuntu2604_benign`: **3 / 153** (**1.96 % FPR**)
- **Attack recall**:
  - `rocky9_malicious`: **52 / 98** (**53.06 %**)
  - `debian13_malicious`: **74 / 156** (**47.44 %**)
  - `debian13_stealth_attacks`: **44 / 54** (**81.48 %**)
- **Cross-OS hardened AUC**: Debian+Ubuntu → Rocky **0.8864**, Rocky → Debian+Ubuntu **0.9120**.

## Live multi-OS validation (unseen VM captures)

Evaluated via `agent replay` (with 109 Sigma rules) on fresh unseen eBPF captures collected on
two distinct OS VMs:

- **Debian 13 (`edr-lab-debian`, kernel `6.1.0-57`)**:
  - Unseen benign dev/system (`2,154` events): **0 `BAYES`**, **0 OOD**, 2 `ML_BEHAVIOR` (`python3`).
  - Unseen non-root stealth attacks (`perl` + `python3` recon/exfil): `0.1.0` caught only `perl`
    (1/2); **`0.2.0` caught `perl` (`-0.0430`), `python3` (`-0.0392`), and `/tmp` staging
    (`-0.0311`)** — **0 OOD**.
- **Ubuntu 26.04 LTS (`edr-lab-ubuntu`, kernel `7.0.0-44`)**:
  - Unseen benign dev/system (`2,892` events): **0 `BAYES`**, **0 OOD**, 2 `ML_BEHAVIOR` (`python3`).
  - Unseen non-root stealth attacks (`perl` + `python3` recon/exfil): `0.1.0` caught only `perl`
    (1/2); **`0.2.0` caught `perl` (`-0.0418`), `python3` (`-0.0384`), and `/tmp` staging
    (`-0.0315`)** — identical cross-OS detection, **0 OOD**.

## Robustness

Measured across all **170 detected attack process incarnations** (`score < -0.020340`) using
`ALL_T2_V2_MUTATORS`:

| Mutator | LIGHT escape | MEDIUM escape | HEAVY escape |
| --- | ---: | ---: | ---: |
| `FewerDestinationsMutator` | 0.0 % | 0.0 % | 0.0 % |
| `BreakChainMutator` | 0.0 % | 0.0 % | 0.0 % |
| `LowerCountsMutator` | 0.0 % | 1.2 % | 1.2 % |
| `TimeSpreadMutator` | 1.2 % | 1.2 % | 1.2 % |
| `BenignNoisePaddingMutator` | 11.2 % | 1.2 % | 1.2 % |

## Known limitations

- **Linux only**: Windows and macOS feature parity, corpora, and models remain to be built.
- **Small Ubuntu / dev-CI capture sizes**: `ubuntu2604_benign` (153 processes) and
  `debian13_dev_ci_benign` (172 processes) are short workloads; longer multi-hour dev/container
  captures will further tighten `python3` dev-server scores. Per-site automatic recalibration
  (`server#142`, `agent#555`) adjusts site thresholds automatically in production.

## Parity fixtures

- Additive score head & attribution telescoping: `crates/ml/tests/additive_score_parity.rs`
- `snapshots-v2` 31-feature incremental export parity: `crates/ml/tests/export_snapshots.rs`
- Correlation scorer v1/v2 dispatch and `MIN_EVENT_COUNT` gate:
  `crates/ml/tests/correlation_scorer.rs`
- ONNX vs scikit-learn parity on 10,000 combined samples: `max_diff = 2.065e-08`.
