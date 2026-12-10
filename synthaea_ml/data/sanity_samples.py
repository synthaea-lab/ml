"""Sanity samples every model is checked against: command lines for the T0 cmdline
scorer, per platform, and behavioral vectors for the T2 correlation scorer.

Two readers: each trainer prints the scikit-learn scores of these samples after fitting (a
sniff test, not a gate), and `synthaea_ml.export.verify_onnx` uses them as its parity oracle
against the shipped ONNX models. They live here, below both, so the export layer does not have
to import a training script to get them. Keep the keys and shape stable, or update
`verify_onnx` in the same change.
"""

from __future__ import annotations

# Linux - mirror of WINDOWS_SANITY_SAMPLES.
# Benign: taken as-is from the captured baseline. Suspicious: the isolated `base64 -d`
# exec event captured in the lab on 2026-08-24 (see the contamination comment on
# `training.config.CMDLINE_FOREST`)
# and the Docker healthcheck documented as a known false positive (docs/PLAN.md) -
# included here to track it, not because it necessarily has to score as an anomaly.
LINUX_SANITY_SAMPLES: dict[str, str] = {
    "benign (whoami)": "whoami\0",
    "benign (lab script)": "bash\0/tmp/benign_activity.sh\0",
    "benign (modprobe)": "/sbin/modprobe\0-q\0--\0binfmt-0090\0",
    "suspicious (base64 decode)": "base64\0-d\0",
    "known FP (curl health)": "curl\0-f\0http://backend:8000/api/health/\0",
}

# Windows - distinguishes legitimate vs suspicious cmdlines.
# The benign cmdlines reflect the ETW format (full image path, few arguments).
# The malicious cmdlines simulate encoded payloads or suspicious paths (AppData).
WINDOWS_SANITY_SAMPLES: dict[str, str] = {
    "benign (svchost)": "C:\\Windows\\System32\\svchost.exe",
    "benign (powershell)": "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
    "suspicious (AppData)": (
        "C:\\Users\\user\\AppData\\Roaming\\Microsoft\\WindowsApps\\RuntimeBroker.exe"
    ),
    "suspicious (base64 ps)": "powershell.exe -EncodedCommand ZWNobyBoZWxsbw==",
    "suspicious (Temp)": "C:\\Users\\user\\AppData\\Local\\Temp\\payload.exe",
}

# Correlation (T2) behavioral vectors, platform-independent: the eight features are the same
# on every OS, so there is one set. Order matches `features.correlation.FEATURE_NAMES`
# (spawn_count, connect_count, filewrite_count, unique_daddr_count, unique_dport_count,
# has_full_chain, span_s, event_count). Two benign shapes (a quiet process and an ordinary
# network client) and two suspicious ones (a full dropper chain and a multi-destination scan),
# so `verify_onnx` sees both a `normal` and an `ANOMALY` verdict from a correlation model.
CORRELATION_SANITY_SAMPLES: dict[str, list[float]] = {
    "benign (quiet process)": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0],
    "benign (network client)": [1.0, 2.0, 0.0, 1.0, 1.0, 0.0, 3.0, 3.0],
    "suspicious (full dropper)": [1.0, 4.0, 3.0, 1.0, 2.0, 1.0, 1.5, 8.0],
    "suspicious (multi-dest scan)": [1.0, 20.0, 0.0, 15.0, 15.0, 0.0, 4.0, 21.0],
}
