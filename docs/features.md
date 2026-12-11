# Features

The features are defined once, in the agent's
[`crates/ml`](https://github.com/synthaea-lab/agent/tree/main/crates/ml) (and its correlator for the
behaviour vector), and this repository asks the agent for them: `agent ml-features`, called by
[`synthaea_ml/rust_features.py`](../synthaea_ml/rust_features.py). A model is trained on the
numbers the agent computes when it scores, and there is no second copy to drift. The agent pins
each extractor with a golden file in `crates/ml/tests/fixtures/`; changing a feature means
changing the agent, its golden and every model trained on it.

The binary is `$SYNTHAEA_AGENT`, else `agent` on the `PATH` (`cargo build --release -p agent` in
the agent checkout; no install or configuration file needed). Values are float32, the precision
the model is scored in. [`feature_names.py`](../synthaea_ml/feature_names.py) holds the names as
constants, for the code that needs them at import time without an agent;
`tests/test_rust_features.py` checks them against `agent ml-features names`.

| Vector | Width | Scores | Used by | `rust_features` |
| --- | ---: | --- | --- | --- |
| command line | 9 | One command line | T0, T1, site models | `cmdline_features`, `cmdline_vector` |
| correlation | 8 | One pid's event window | T2, T1 | `correlation_vectors`, `correlation_snapshots`, `incarnation_records` |
| T1 | 17 | One process incarnation | T1 | `incarnation_records`, `t1_vector(s)` |
| lineage | 6 | The parent of an exec | Lineage-gain measurement only | `lineage_features`, `lineage_vector` |
| rarity | 2 | The executed image against the fleet's common set | `train_site_rarity` | `rarity_features` |
| behaviour | 9 | One pid's window, for likelihood-ratio calibration | `calibrate_llr` | `behavior_vectors` |

The batch calls start one child process per call and are meant for building a dataset; the
`*_vector` calls go through a child kept open for the run (and cached), for the robustness
evaluation, which scores thousands of mutated strings one at a time.

Until 2026-12 every extractor also existed here in Python, held equal to the Rust one by golden
files. On the 97 lab captures of 2026-12-10 the two agreed to `1e-4` relative everywhere except
the behaviour vector's `is_suspicious_path`, which the Python copy did not set for `/tmp/`,
`/var/tmp/` and `/dev/shm/` (44 of 11,350 vectors): the LLR table calibrated on Linux captures
before then used that older definition. On the three captures of 2026-12-07, the datasets the
old Python path and the agent build are equal as float32 (behaviour feature 5 aside), and the T0,
T1 and T2 trainers write byte-identical models from either, with `PYTHONHASHSEED` fixed (skl2onnx
orders the file's opset imports by hash). The Python extractors were then deleted: the models in
the registry need no retraining for it. A dataset regenerated through the agent writes its
numbers in float32 form, so it is a new file with a new sha256 even where the values are equal.

## Command line

The input is the [canonical command line](datasets.md#the-canonical-command-line) (argv tokens each
followed by `\0` on Linux, the flat string on Windows; `ml_cmdline_from_record` builds it):

| # | Name | Definition |
| ---: | --- | --- |
| 0 | `length` | Characters, NUL separators included |
| 1 | `entropy` | Shannon entropy over characters, in bits (summed in f64 in a fixed order, then rounded once to f32) |
| 2 | `suspicious_token_count` | How many entries of `SUSPICIOUS_TOKENS` occur as substrings (each counted once) |
| 3 | `token_count` | Non-empty NUL-separated tokens |
| 4 | `max_token_length` | Length of the longest token |
| 5 | `shell_metachar_count` | Occurrences of any of `` \|;&$`()<> `` |
| 6 | `digit_ratio` | ASCII digits `0`-`9` over length; Unicode digits do not count, as in Rust's `is_ascii_digit` |
| 7 | `is_suspicious_win_path` | 1.0 if a `SUSPICIOUS_WIN_PATHS` entry occurs, case-insensitively (`\AppData\`, `\Temp\`, `\Downloads\`, `%temp%`, ...) |
| 8 | `is_legit_win_path` | 1.0 if a `LEGIT_WIN_PATHS` entry occurs, case-insensitively (`\Windows\System32\`, `\Program Files\`, ...) |

The token lists are matched as plain substrings of the whole string, without tokenizing
(`str::contains`). They are a known weakness, as any static list is: an attacker
who reads them can avoid them.

## Correlation

The vector of one process over a correlation window of a capture (`agent ml-features
correlation` cuts the window at the pid's last event; `incarnations` at the incarnation's):

| # | Name | Definition |
| ---: | --- | --- |
| 0 | `spawn_count` | `exec` events |
| 1 | `connect_count` | `connect` events only |
| 2 | `filewrite_count` | `fileopen` events with write intent |
| 3 | `unique_daddr_count` | Distinct destinations over `connect` and `network_flow` |
| 4 | `unique_dport_count` | Distinct destination ports over `connect` and `network_flow` |
| 5 | `has_full_chain` | 1.0 if `spawn_count`, `connect_count` and `filewrite_count` are all at least 1 |
| 6 | `span_s` | Last minus first event time, in seconds |
| 7 | `event_count` | Events of the process in the window |

- **Write intent** is the agent's `schema::has_write_intent`: the 2-bit access mode
  (`flags & O_ACCMODE`) is `O_WRONLY` or `O_RDWR`, or `O_CREAT` or `O_TRUNC` is set
  (`O_RDONLY | O_TRUNC` empties the file on Linux,
  [agent#233](https://github.com/synthaea-lab/agent/issues/233)). The invalid access mode `0o3`
  is not a write; the kernel refuses it.
- **Incarnations.** As in the correlator: two known, different `process_generation` stamps never
  mix; a missing stamp on either side cannot disprove identity, so captures without stamps
  behave as pid-only.
- **Event types.** Only `exec`, `connect`, `file_open` and `network_flow` contribute, so `span_s`
  and `event_count` are computed over that subset.

## T1

The T1 vector is the 9 command-line features of an exec record followed by the 8 correlation
features carried on the record as `correlation_features` (`rust_features.t1_vector`; the agent's
`incarnation_records` also writes it as `features`). A record without `correlation_features`
scores as an empty window (eight zeros), which keeps the context fixed when a mutation test
rewrites only the command line. A context of the wrong length raises `ValueError`.

There is no lineage block in the shipped T1 vector. Six lineage columns were measured on lab
captures with the [lineage-gain evaluation](evaluation.md#lineage-gain): they raised detection of
attacks with an unusual parent and lowered it for the large majority whose lineage is ordinary,
because an Isolation Forest spends random splits on columns that do not separate (a paired AUC
change of about -0.08, worse on every split). The agent judges the parent with rules instead.
The lineage extractor stays, golden-tested in the agent, so the measurement can be repeated on
better data.

## Lineage

The vector reads `parent_comm` and `parent_image_path` from an exec record; `agent ml-features
names` lists the word lists (`lineage_lists`):

| # | Name | Definition |
| ---: | --- | --- |
| 0 | `has_parent_lineage` | Either field is present |
| 1 | `parent_comm_is_shell` | Basename of `parent_comm` equals a `SHELL_COMMS` entry, case-insensitively |
| 2 | `parent_comm_is_webserver` | Same, against `WEBSERVER_COMMS` (`nginx`, `httpd`, `w3wp.exe`, `node`, `java`, ...) |
| 3 | `parent_comm_is_office` | Same, against `OFFICE_COMMS` |
| 4 | `parent_path_is_system` | `parent_image_path` contains a `SYSTEM_PATHS` entry, case-insensitively |
| 5 | `parent_path_is_suspicious` | Same, against `SUSPICIOUS_PATHS` (`/tmp/`, `/dev/shm/`, `\AppData\`, ...) |

Name matches compare the whole basename (`cmd.exe` matches `C:\Windows\System32\cmd.exe`, `cmd`
does not); path matches are substrings.

## Rarity

The rarity feature asks whether the executed image is on the fleet's **common set**: the image
hashes executed on at least K hosts of the tenant, published by the control plane as a snapshot.
A device can test membership in a snapshot but cannot count hosts, so the model input is derived
from the snapshot, never from a host count:

| # | Name | Definition |
| ---: | --- | --- |
| 0 | `rarity_known` | 1.0 when a snapshot exists, it covers at least `min_hosts` hosts, and the event carries a valid SHA-256 (64 hex characters, case-insensitive) |
| 1 | `image_in_common_set` | 1.0 when known and the hash is in the common set; 0.0 when known means rare or new on this fleet |

Without `rarity_known`, every binary on a freshly enrolled fleet, whose snapshot is empty, would
look rare. When the evidence is withheld both values are 0. For training, the snapshot in force at
each event is rebuilt from the corpus ([datasets.md](datasets.md#site-corpora)) and handed to the
agent with each request (`rarity_features`). No agent scorer loads an 11-feature model yet.

## Behavior

The agent correlator's `BehaviorVector`, the per-pid vector behind its Bayesian belief
(`agent ml-features behavior`, one vector per window of `window` seconds from a process's first
event). It is not a model input: it is
the vector `calibrate_llr` bins to estimate likelihood ratios ([calibration.md](calibration.md#likelihood-ratio-calibration)).

| # | Name | Definition |
| ---: | --- | --- |
| 0-2 | `has_exec`, `has_connect`, `has_filewrite` | 1.0 if at least one such event (write intent as above) |
| 3 | `time_exec_to_connect_ms` | First connect minus first exec, in ms, floored at 0; 0 if either is absent |
| 4 | `time_exec_to_filewrite_ms` | Same for the first write |
| 5 | `is_suspicious_path` | The first exec's `image_path` contains `appdata`, `\temp\`, `downloads`, `desktop`, `\public\`, `/tmp/`, `/var/tmp/` or `/dev/shm/`, ASCII case-insensitively |
| 6 | `connect_count` | `connect` events |
| 7 | `distinct_dports` | Distinct destination ports of `connect` events |
| 8 | `dest_is_external` | 1.0 if a destination is outside 0.0.0.0, 10/8, 172.16/12, 192.168/16 and 127/8, or an IPv6 one outside loopback, `::`, `fe80::/10`, `fc00::/7` and `ff00::/8` (an IPv4-mapped address counts as its IPv4) |

An empty window yields nine zeros.

## Sanity samples

[`data/sanity_samples.py`](../synthaea_ml/data/sanity_samples.py) holds a few fixed
command lines per platform (benign ones from the baseline, a short malicious `base64 -d`, and a
known false positive on Linux, a container health check with `curl`). The T0 trainers print
their scikit-learn scores after fitting, and `verify_onnx` scores them through onnxruntime. They
are a sniff test and the ONNX oracle input, not a quality gate.

## Changing a feature

1. Change the extractor in the agent and update its golden file there; a change to the
   behaviour vector also needs a new LLR calibration (`calibrate_llr`).
2. Update [`feature_names.py`](../synthaea_ml/feature_names.py) if a name or the width moved;
   `test_rust_features.py` fails until it matches the agent.
3. Retrain every model that uses the vector, with the agent binary that has the change: its
   recorded feature names and bounds no longer describe what the extractor produces.
