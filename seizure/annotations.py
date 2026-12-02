"""Parse CHB-MIT ``chbXX-summary.txt`` files into seizure intervals."""
from __future__ import annotations

import re
from pathlib import Path

# The 18 bipolar channels present in (nearly) every CHB-MIT recording,
# in the order used by Shoeb & Guttag (2010).
CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]

_FILE_RE = re.compile(r"^File Name:\s*(\S+)")
_START_RE = re.compile(r"^Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds")
_END_RE = re.compile(r"^Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds")


def patient_id(case: str) -> str:
    """chb21 is chb01 recorded 1.5 years later, so both map to the same patient."""
    return "chb01" if case == "chb21" else case


def parse_summary(path: Path) -> dict[str, list[tuple[int, int]]]:
    """Return {edf file name: [(start_s, end_s), ...]} for every file listed."""
    seizures: dict[str, list[tuple[int, int]]] = {}
    current = None
    pending_start = None
    for raw in Path(path).read_text(errors="replace").splitlines():
        line = raw.strip()
        if m := _FILE_RE.match(line):
            current = m.group(1)
            seizures.setdefault(current, [])
            pending_start = None
        elif (m := _START_RE.match(line)) and current:
            pending_start = int(m.group(1))
        elif (m := _END_RE.match(line)) and current and pending_start is not None:
            seizures[current].append((pending_start, int(m.group(1))))
            pending_start = None
    return seizures
