# Evaluation

A model is not shipped on its training loss. This page covers the three evaluations in
[`synthaea_ml/evaluation/`](../synthaea_ml/evaluation): scenario replay (did the agent raise the
alerts a scenario expects), robustness (how far an attacker-style rewrite moves a known-bad
sample's score), and the lineage-gain measurement (does a feature block earn its place).

## Scenario replay

A scenario in the [scenarios repository](https://github.com/synthaea-lab/scenarios) is a script
plus a YAML sidecar listing the alerts it must raise, each with a `technique`, a `rule`, a
`min_count` and a `tolerance` ([sidecar format](https://github.com/synthaea-lab/scenarios/blob/main/docs/sidecar-format.md)).
[`scenario_replay.run_replay`](../synthaea_ml/evaluation/scenario_replay.py) turns a sidecar and
the `alerts.ndjson` of a run against it into a `ScenarioReplayResult`:

1. [`load_expected_detections`](../synthaea_ml/evaluation/scenario_replay.py) reads the sidecar
   with `yaml.safe_load`. `name`, `expected_detections` and all four keys of every entry are
   required; a missing key raises `KeyError`.
2. Alert lines are counted by their `technique` string. Blank and unparsable lines are skipped,
   since `alerts.ndjson` is an append-only log that may end on a torn line.
3. For each expected detection with a non-zero count, an observation is recorded with that count
   and the expected `rule`. Alerts carry no rule identifier, so the rule is copied, not observed;
   two expected entries with the same technique would share one count.
4. [`compute_passed`](../synthaea_ml/registry/records.py): every expected detection must be
   observed with `min_count <= count <= min_count + tolerance`. An over-count fails, as an
   under-count does.

The result also records the sidecar's SHA-256, the time, and the environment
(`platform.system()`, `platform.release()`, `platform.machine()`). Techniques that fired but are
not expected are ignored.

`run_replay` does not run the scenario; it starts from an `alerts.ndjson` produced elsewhere.

### Recording a replay

A replay validates the agent running a trained model, so it is recorded after training, not by
the trainers: deploy the model on a lab machine, run the scenario there (the rig's scenario
runner), bring its `alerts.ndjson` back, and run
[`synthaea-ml-record-replay`](cli.md#synthaea-ml-record-replay). It reads the sidecar from the
`scenarios` sibling checkout, the directory the provenance gate checks against, and adds the
result to the record's `scenario_replays`. A rerun in the same environment (OS, kernel, arch)
replaces the replay it repeats; runs on other machines are kept beside it. A failed replay is
recorded too: the record states what the run showed, and the gate decides what ships. The
provenance gate re-verifies every recorded replay ([registry.md](registry.md#provenance-gate)).

## Robustness

[`run_robustness_evaluation`](../synthaea_ml/evaluation/robustness.py) measures evasion cost: take
samples the model detects, rewrite them the way an attacker cheaply could, and see how many
escape. It produces one `RobustnessCard` per scenario.

### Samples under test

- With an events source (`--robustness-events` on the trainers): every exec record in the file.
  The file may be the agent's wire format (flattened first) or a baseline. At tier T1, each exec's
  `correlation_features` is computed over the whole file as one window, filtered by
  `(pid, process_generation)`.
- Without one, or if it holds no exec record: one synthetic command line per expected detection
  of the scenario, chosen by technique (a `curl ... | sh` for T1071, a `base64 -d` pipeline for
  T1059, a `wget` to `/tmp` for T1105, a generic one otherwise).

At tier T2 the samples are the correlation vectors of the processes in the events source, which
is mandatory: there is no synthetic fallback.

The sidecar must list at least one expected detection.

### Mutators

Every mutator works on the raw record before canonicalization, returns a copy, runs at three
intensities (light, medium, heavy), and draws from a seeded PRNG. Heavier must mean harder to
detect, never easier.

| Tier | Mutators in use |
| --- | --- |
| T0 | [`PathSubstitutionMutator`](../synthaea_ml/evaluation/mutations/cmdline.py) (`/bin/` and `/usr/bin/`, `/tmp/` and `/var/tmp/`, ...), [`ArgumentReorderMutator`](../synthaea_ml/evaluation/mutations/cmdline.py) (argv[0] stays fixed) |
| T1 | The same command-line mutators. The parent is not in the T1 vector, so a lineage mutator could only report a flattering zero. |
| T2 | [Correlation-vector mutators](../synthaea_ml/evaluation/mutations/correlation.py): activity spread over time, fewer distinct destinations, broken spawn/connect/write chain, lower counts. |

Three more command-line mutators exist but are disabled: base64-encoding tokens, splitting tokens
with shell quotes and padding with comments are shell-level evasions, and the sensors capture argv
after the shell has parsed it, so they produce argv values that cannot occur. They belong in a
future mutator of `sh -c` payloads. The [lineage mutators](../synthaea_ml/evaluation/mutations/lineage.py)
(fake parent name, parent path moved to system directories, lineage removed) serve the lineage
measurement and its tests.

The PRNG is [Knuth's 64-bit LCG](../synthaea_ml/evaluation/mutations/prng.py), with the same
constants as the Rust robustness tests. The draws depend on the loop order (sample, then mutator,
then intensity), and each result records the PRNG state after its mutation, so a result can be
reproduced individually. A mutation that raises `ValueError` is skipped.

### The card

For each mutation, both scores are recorded with their difference. A sample is **detected** when
its score is at or below the threshold (default 0, the forest's decision boundary; the trainers
and the site rarity floor pass each model's calibrated threshold), and a mutation **escaped** when the original was
detected and the mutated score is above the threshold.

| Field | Meaning |
| --- | --- |
| `escape_rate` | Escaped results over results whose original was detected |
| `median_score_degradation` | Median of `mutated - original` over all results; positive moved toward benign |
| `worst_case_degradation` | Largest such difference |
| `mutation_results` | Every result: class, intensity, both scores, delta, threshold, escaped, PRNG state |
| `scenario_yaml_sha256`, `tested_at` | Binding to the sidecar, and when it ran |

If no sample was detected before mutation, the evaluation raises `ValueError`: an escape rate on
nothing is undefined, and the usual cause is a benign file passed as the events source.
[`tests/test_robustness_snapshot.py`](../tests/test_robustness_snapshot.py) pins a full card.
The provenance gate re-checks `scenario_yaml_sha256` against the sidecar on disk, so a card
computed against a scenario that has since changed fails it ([registry.md](registry.md#provenance-gate)).

### The gate

[`robustness_cli`](../synthaea_ml/evaluation/robustness_cli.py) reads the cards of a version's
`model_record.json`:

```bash
synthaea-ml-robustness verify --model-dir registry/cmdline-iforest-linux/0.2.0 --check-regression
synthaea-ml-robustness report --model-dir registry/cmdline-iforest-linux/0.2.0 --output robustness.md
```

`verify` fails a scenario whose escape rate exceeds `--max-escape-rate` (default 0.15) or whose
median degradation exceeds `--max-median-degradation` (default 0.20). With `--check-regression`
it also compares each scenario with the same scenario in the previous version, and fails an
escape-rate increase above `--max-regression-increase` (default 0.05). The previous version is
the previous patch directory, else a version of the previous minor, else of the previous major; a
missing or unreadable one is a warning, not a failure. A record with no card does not pass. The
exit status is 0 on pass, 1 on failure.

`report` writes Markdown: per scenario, the three metrics and the first ten mutation results.

## Lineage gain

[`t1_lineage_gain`](../synthaea_ml/evaluation/t1_lineage_gain.py) answers one question: does
adding the six [lineage features](features.md#lineage) to the T1 vector detect more at the same
false-positive budget? It is the measurement behind the T1 vector having no lineage block, and the
tool to re-run on better data.

- **Benign:** one or more behavior datasets (`events.jsonl` and manifest), reduced to distinct
  23-feature vectors (T1 then lineage). At least 20 are required.
- **Malicious:** a capture of a scenario run. Only the process tree of the runner counts: its
  incarnation first seen within 30 s before `--start-ns`, and every process first seen inside the
  window whose parent incarnation is already in the tree, excluding the runner itself. Background
  processes that ran during the window are not labeled malicious. The capture workloads write the
  three values to `run.json`.
- **Method:** for each of `--seeds` splits (default 20) of the benign vectors into 50% train, 25%
  calibration and 25% test, fit `BEHAVIOR_FOREST` with that seed on 17 and on 23 columns,
  calibrate each to the trainer's FP budget, and measure the detection rate on the malicious
  vectors, the false-positive rate on the benign test rows, and the ROC AUC.
- **Output:** a JSON report with the means and standard deviations per variant, the paired gain
  (23 minus 17) for AUC and detection, the number of seeds on which lineage is not worse, and the
  counts of distinct benign and malicious vectors.

```bash
synthaea-ml-t1-lineage-gain \
    --benign-dataset <benign-dataset-dir> \
    --malicious-capture <malicious-run>/events.jsonl \
    --root-pid 4242 --start-ns 1762700000000000000 --end-ns 1762700300000000000 \
    --output t1_lineage_gain.json
```

Report a gain with the vector counts next to it, and separately for scenarios whose parent is odd
by name, odd by path, and ordinary: a lineage gain can only show where the parent is unusual. The
report is not written into a model record.

## T2 separation

[`t2_separation`](../synthaea_ml/evaluation/t2_separation.py) answers the question that decides
whether the correlation model (T2) is worth keeping: **at a fixed share of flagged benign
processes, how many attack processes does it flag?** The AUC alone does not say it. A model is
usable when it catches many attacks while flagging almost no benign process, because a flagged
benign process is what pushed `dnf`, `pip` and `npm` towards an alert before the ML term was
capped.

- **Per instant.** The agent scores a process while it runs and keeps the strongest ML term it
  sees, so a process counts as flagged when *any* of its snapshots scores below the threshold, and
  its score is its lowest. The snapshots are the agent's (`agent ml-features snapshots`, see
  [features.md](features.md#correlation)). A measure on each process's last vector misses a process
  that looked odd mid-run.
- **As the agent scores.** A snapshot outside `feature_bounds` or with fewer than 3 events is not
  scored; its process stays in the denominator.
- **Attack processes.** With the alert log of a replay of the capture, only the processes the
  rules named are *attack* processes; the other members of a scenario's tree (`cat`, `grep`, the
  shell) are *tree* and reported apart, as they look benign.
- **Folds.** Each scenario goes to a fold by a hash of its name, so all its runs share one. The
  tool fits nothing: with a fixed model the folds only show the spread. A later training holds one
  out, because scoring a model on the scenarios it was fitted to measures the simulation.

```bash
synthaea-ml-t2-separation --model-dir registry/correlation-iforest-linux/0.1.0 \
    --benign debian13=benign/events.jsonl rocky=rocky-benign/events.jsonl \
    --malicious debian13=mal/events.jsonl:mal/run1.json,mal/run2.json:mal/alerts.ndjson \
    --folds 5 --output t2_separation.json
```

**Reference, model 0.1.0** (2026-12-11; benign: Debian 12, Debian 13 and Rocky 9.7 captures,
38,675 processes; malicious: Debian 13 and Rocky 9.7 scenario captures, 254 attack processes and
2,952 tree processes). At the shipped threshold (-0.017) 0.4 % of the benign processes and none of
the attack processes are flagged. At 1 % of benign flagged the model flags 5.5 % of the attack
processes (1.1 % of the tree), by fold 7.7, 6.1, 0.0, 8.3 and 0.0 %; at 5 %, 21.7 %; at 0.1 %,
none. AUC 0.705 (tree 0.628). Measured on the last vector of each process the figures were the
same within a point (AUC 0.706, 6.0 % at 1 %), so the per-instant measure changes nothing for
this model on these captures: any later model is compared with this table, not with a guess.
The attack processes are few, of a lab's simulations and close to benign behaviour: read the
recall as an order of magnitude, not as a rate in production.
