# correlation-gbm-linux 0.4.0 — Model Card

- **Tier**: T2 (per-process behavioral correlation window) · **Family**: Supervised Gradient
  Boosted Trees (`ScoreHead::Additive`, single `SUM` `TreeEnsembleRegressor`, 31 features)
- **Status**: **registered (Linux, v0.4.0 Fedora 43 + 3-OS enriched corpus)** — passes
  `verify_onnx` (including `SYNTHAEA_STRICT_PROVENANCE=1`) and ONNX-vs-sklearn parity
  (`max_diff = 2.825e-8`).

## What changed from 0.3.0

1. **Tightened startup attack filtering (`has_behavioral_signal`)**:
   - Requires `filewrite_count >= 2.0` or `sensitive_path_count >= 3.0` (or `connect`/`udp`/
     `dns`/`tmp`/`hidden_file`/`parent_is_webserver`) so startup NSS/PAM reads
     (`sensitive_path_count == 2`, `filewrite_count <= 1`) are excluded from the positive class.
2. **Enriched multi-OS training corpus (11 captures + `test-3os-20261217`)**:
   - Added two fresh Fedora 43 (`7.2.9-101.fc43.x86_64`) captures:
     `2026-12-22-fedora43-benign-dev` (`10,677` benign snapshots across 436 `benign-workload.sh`
     jobs plus `venv`/`pip`, `git`, `gcc`, `ssh-keygen`, `semanage`, `dnf`, `podman`) and
     `2026-12-22-fedora43-behavioral-attacks` (`252` filtered behavioral attack snapshots across
     multi-step recon+exfil, dropper chain, slow beacon, UDP exfil, `LD_PRELOAD`, symlink cred
     exfil, and `pwrite`/`writev`+exfil).
   - Added `test-3os-20261217` (Debian 13, Fedora 43, Rocky 9) while holding out
     `test-full-20261218` completely out-of-sample.
   - Training totals: `180,725` benign snapshots across `49,420` processes; `3,339` filtered
     attack snapshots across `1,596` processes.
3. **Out-of-sample 3-OS improvement (`test-full-20261218`)**:
   - **Benign**: **0 / 4,047 (0.000 % FPR)** across 38 unseen benign scenario runs (`min = -0.040449`).
   - **Attack scenario recall** (vs `0.3.0`):
     - Debian 13: **18 / 80 (22.5 %)** (vs `17 / 80`, `21.2 %`)
     - Fedora 43: **14 / 83 (16.9 %)** (vs `12 / 83`, `14.5 %`)
     - Rocky 9: **24 / 81 (29.6 %)** (vs `17 / 81`, `21.0 %`)

## Calibration & OOD policy

- **Worst-site per-process minimum conservative threshold (`fp_budget = 3.0`)**:
  `threshold = -0.041932` (`M* = -0.706358`, `K_SCALE = 0.02`, `bounds_policy = "clamp"`,
  `calibration_set_size = 2,724`).

## Robustness

Measured across **249 detected attack snapshots** on unseen `test-full-20261218` using
`ALL_T2_V2_MUTATORS`:

| Mutator | LIGHT escape | MEDIUM escape | HEAVY escape |
| --- | ---: | ---: | ---: |
| `TimeSpreadMutator` | 4.4 % | 1.2 % | 0.8 % |
| `FewerDestinationsMutator` | 0.0 % | 0.0 % | 1.6 % |
| `BreakChainMutator` | 3.2 % | 3.2 % | 3.2 % |
| `LowerCountsMutator` | 0.4 % | 7.6 % | 8.0 % |
| `BenignNoisePaddingMutator` | 8.4 % | 15.7 % | 7.6 % |

## Known limitations

- **Linux only**: Windows and macOS feature parity, corpora, and models remain to be built.
- **Single-exec / minimal-behavior commands**: pure command-line attacks or single-write
  commands (`filewrite_count <= 1`, `sensitive_path_count <= 2`, and no network, `/tmp`,
  hidden-file, or webserver-parent signal) are excluded from T2 training and intentionally left
  to Layer 1 / Sigma rules rather than T2 behavioral correlation.
