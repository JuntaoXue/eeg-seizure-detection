"""Convert CHB-MIT EDF files into a filtered, resampled cache of .npy arrays.

Each EDF becomes ``<out>/<case>/<file>.npy``: float16, shape (18, n_samples) at
128 Hz, band-passed 0.5-40 Hz with a 60 Hz notch. ``<out>/index.json`` lists every
cached file with its seizure intervals and per-channel standard deviation.

    python -m seizure.preprocess --raw ~/Desktop/chb-mit-scalp-eeg-database-1.0.0 --out data/cache
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import signal

from .annotations import CHANNELS, parse_summary, patient_id

RAW_FS = 256
OUT_FS = 128


def _pick_channels(labels: list[str]) -> list[int] | None:
    norm = [l.strip().upper() for l in labels]
    idx = []
    for ch in CHANNELS:
        # Duplicated labels (e.g. T8-P8 listed twice) may come back as "T8-P8-0".
        hits = [i for i, l in enumerate(norm) if l == ch or l == f"{ch}-0"]
        if not hits:
            return None
        idx.append(hits[0])
    return idx


def _process(edf: Path, out_dir: Path, seizures: list[tuple[int, int]]) -> dict:
    import pyedflib

    rec = {"case": edf.parent.name, "patient": patient_id(edf.parent.name), "file": edf.name,
           "seizures": seizures}
    with pyedflib.EdfReader(str(edf)) as r:
        labels = r.getSignalLabels()
        idx = _pick_channels(labels)
        if idx is None:
            return {**rec, "skipped": "missing one of the 18 standard channels"}
        fs = {r.getSampleFrequency(i) for i in idx}
        if fs != {RAW_FS}:
            return {**rec, "skipped": f"unexpected sampling rate {sorted(fs)}"}
        x = np.stack([r.readSignal(i) for i in idx]).astype(np.float64)

    sos = signal.butter(4, [0.5, 40.0], btype="bandpass", fs=RAW_FS, output="sos")
    x = signal.sosfiltfilt(sos, x, axis=1)
    b, a = signal.iirnotch(60.0, 30.0, fs=RAW_FS)
    x = signal.filtfilt(b, a, x, axis=1)
    x = signal.resample_poly(x, OUT_FS, RAW_FS, axis=1)
    x = np.clip(x, -1e4, 1e4).astype(np.float16)

    dst = out_dir / rec["case"] / (edf.stem + ".npy")
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, x)
    return {**rec, "path": str(dst.relative_to(out_dir)), "n_samples": int(x.shape[1]),
            "fs": OUT_FS, "std": x.astype(np.float32).std(axis=1).round(4).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="CHB-MIT root folder (contains chb01 ... chb24)")
    ap.add_argument("--out", type=Path, default=Path("data/cache"))
    ap.add_argument("--cases", nargs="*", help="only these cases, e.g. chb01 chb02 (default: all)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    raw, out = args.raw.expanduser(), args.out
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.json"
    done = {}
    if index_path.exists():
        for r in json.loads(index_path.read_text())["files"] + json.loads(index_path.read_text())["skipped"]:
            done[(r["case"], r["file"])] = r

    cases = args.cases or sorted(p.name for p in raw.glob("chb[0-9][0-9]") if p.is_dir())
    jobs = []
    for case in cases:
        summ = parse_summary(raw / case / f"{case}-summary.txt")
        for edf in sorted((raw / case).glob("*.edf")):
            key = (case, edf.name)
            if key in done and ("skipped" in done[key] or (out / done[key]["path"]).exists()):
                continue
            jobs.append((edf, summ.get(edf.name, [])))

    print(f"{len(done)} files already cached, {len(jobs)} to process")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process, edf, out, sz): edf for edf, sz in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            done[(rec["case"], rec["file"])] = rec
            note = f"SKIPPED ({rec['skipped']})" if "skipped" in rec else f"{len(rec['seizures'])} seizure(s)"
            print(f"[{i}/{len(jobs)}] {rec['case']}/{rec['file']}: {note}", flush=True)
            if i % 25 == 0 or i == len(jobs):
                _write_index(index_path, done)
    _write_index(index_path, done)

    files = [r for r in done.values() if "skipped" not in r]
    hours = sum(r["n_samples"] for r in files) / OUT_FS / 3600
    n_sz = sum(len(r["seizures"]) for r in files)
    print(f"cached {len(files)} files, {hours:.1f} h, {n_sz} seizures; "
          f"skipped {sum('skipped' in r for r in done.values())} files -> {index_path}")


def _write_index(path: Path, done: dict) -> None:
    recs = sorted(done.values(), key=lambda r: (r["case"], r["file"]))
    path.write_text(json.dumps({
        "channels": CHANNELS, "fs": OUT_FS,
        "files": [r for r in recs if "skipped" not in r],
        "skipped": [r for r in recs if "skipped" in r],
    }, indent=1))


if __name__ == "__main__":
    main()
