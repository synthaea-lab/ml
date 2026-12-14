"""The names of the feature columns, in the order the agent computes them.

Only the labels: the values come from the agent (`synthaea_ml.rust_features`). They are written
down here because trainers and calibrations need a column index at import time, when no agent
may be around. `tests/test_rust_features.py` checks every list against `agent ml-features names`,
so a column the agent renames, adds or reorders fails the suite instead of silently shifting.
"""

from __future__ import annotations

CMDLINE_FEATURE_NAMES = [
    "length",
    "entropy",
    "suspicious_token_count",
    "token_count",
    "max_token_length",
    "shell_metachar_count",
    "digit_ratio",
    "is_suspicious_win_path",
    "is_legit_win_path",
]
"""The 9 command-line features (T0)."""

CORRELATION_FEATURE_NAMES = [
    "spawn_count",
    "connect_count",
    "filewrite_count",
    "unique_daddr_count",
    "unique_dport_count",
    "has_full_chain",
    "span_s",
    "event_count",
]
"""The 8 correlation features of one process's window (T2 v1)."""

CORRELATION_V2_FEATURE_NAMES = [
    "spawn_count",
    "connect_count",
    "filewrite_count",
    "unique_daddr_count",
    "unique_dport_count",
    "has_full_chain",
    "span_s",
    "event_count",
    "fileread_count",
    "dns_query_count",
    "udp_send_count",
    "distinct_event_types",
    "paths_in_tmp_count",
    "paths_in_etc_count",
    "sensitive_path_count",
    "hidden_file_count",
    "distinct_dirs_count",
    "external_dest_count",
    "time_to_first_connect_s",
    "event_rate_per_s",
    "has_exec",
    "img_in_tmp",
    "img_in_home",
    "img_in_sys",
    "comm_is_shell",
    "comm_is_interpreter",
    "parent_is_shell",
    "parent_is_webserver",
    "parent_is_interpreter",
    "cmdline_len_log1p",
    "argc",
]
"""The 31 extended correlation features of one process's window (T2 v2)."""

T1_FEATURE_NAMES = [*CMDLINE_FEATURE_NAMES, *CORRELATION_FEATURE_NAMES]
"""The 17 behaviour features (T1): the command line, then the window context."""

LINEAGE_FEATURE_NAMES = [
    "has_parent_lineage",
    "parent_comm_is_shell",
    "parent_comm_is_webserver",
    "parent_comm_is_office",
    "parent_path_is_system",
    "parent_path_is_suspicious",
]
"""The 6 parent-lineage flags, measured and left out of T1."""

RARITY_FEATURE_NAMES = ["rarity_known", "image_in_common_set"]
"""The 2 fleet-rarity features."""
