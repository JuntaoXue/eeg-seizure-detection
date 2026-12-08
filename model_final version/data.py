#!/usr/bin/env python3
"""CHB-MIT benchmark preprocessing and memory-mapped PyTorch dataset.

Preprocessing follows CBraMod's released process1/process2 recipe at commit
b9e961003214326972c567eff390e75b0287e32a. Source and applicable third-party
license: https://github.com/wjq-learning/CBraMod and THIRD_PARTY_LICENSE.txt.

The historical benchmark's boundary-based labels, extra positive windows,
short-window resampling and chb01/chb21 train/validation overlap are retained.
The cache uses float32 microvolts / 100, shape [N, 16, 2000].
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import resample
import torch
from torch.utils.data import Dataset

CHANNELS = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8",
            "T8-P8", "P8-O2", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
            "FP2-F4", "F4-C4", "C4-P4", "P4-O2"]
PARAMETERS = [("01", "01", 2, 46, 0), ("02", "01", 2, 35, 0),
              ("03", "01", 2, 38, 0), ("05", "01", 2, 39, 0),
              ("06", "01", 2, 24, 0), ("07", "01", 2, 19, 0),
              ("08", "02", 3, 29, 0), ("10", "01", 2, 89, 0),
              ("11", "01", 2, 99, 0), ("14", "01", 2, 42, 0),
              ("20", "01", 2, 68, 0), ("21", "01", 2, 33, 0),
              ("22", "01", 2, 77, 0), ("23", "06", 7, 20, 0),
              ("24", "01", 3, 21, 0), ("04", "07", 1, 43, 1),
              ("09", "02", 1, 19, 1), ("15", "02", 1, 63, 1),
              ("16", "01", 2, 19, 0), ("18", "02", 1, 36, 1),
              ("19", "02", 1, 30, 1)]
PROTOCOL_ID = "cbramod-chbmit-public-code-b9e9610-v1"
SPLITS = ("train", "val", "test")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def summary_reference(summary, selected):
    """Same loop/order as process1.start_process, including duplicate names."""
    channels, valid, indices = [], [], []
    block = 0
    for line in Path(summary).read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "Channels" and words[1] == "changed:":
            block += 1
        if words[0] == "Channel" and block == selected and words[2] not in ("-", "."):
            name = words[2] + "-2" if words[2] in channels else words[2]
            if name not in channels:
                channels.append(name)
            valid.append(name)
            indices.append(int(words[1][:-1]) - 1)
    return channels, valid, indices


def summary_metadata(summary, filename):
    """Transcription of process1.process_metadata; offsets are sec*256 - 1."""
    lines = Path(summary).read_text().splitlines()
    metadata, times = {}, []
    for i, line in enumerate(lines):
        words = line.split()
        if len(words) == 3 and words[2] == filename:
            j = i + 1
            while lines[j].split()[0] != "Number":
                j += 1
            seizures = int(lines[j].split()[-1])
            if seizures > 0:
                j = i + 1
                for _ in range(seizures):
                    while True:
                        words = lines[j].split()
                        if words[0] == "Seizure" and "Start" in words:
                            start = int(words[-2]) * 256 - 1
                            end = int(lines[j + 1].split()[-2]) * 256 - 1
                            j += 1
                            break
                        j += 1
                    times.append((start, end))
            metadata["seizures"] = seizures
            metadata["times"] = times
    return metadata


def edf_header(path):
    """Read standard EDF headers for shape planning, without loading signals."""
    with Path(path).open("rb") as f:
        h = f.read(256)
        ns = int(h[252:256])
        n_records = int(h[236:244])
        duration = float(h[244:252])
        header_bytes = int(h[184:192])
        rest = f.read(header_bytes - 256)
    labels = [rest[16*i:16*(i+1)].decode("latin1").strip() for i in range(ns)]
    samples = [int(rest[216*ns+8*i:216*ns+8*(i+1)]) for i in range(ns)]
    if n_records < 0:
        payload = Path(path).stat().st_size - header_bytes
        n_records, remainder = divmod(payload, 2 * sum(samples))
        if remainder:
            raise ValueError(f"Malformed EDF length {path}")
    return {"labels": labels, "samples": [n_records * n for n in samples],
            "rates": [n / duration for n in samples], "data_records": n_records}


def window_rows(n_samples, seizures):
    """Return starts, label, extra flag, seizure index, and original length."""
    rows = []
    for start in range(0, n_samples, 2560):
        if n_samples - start < 2560:
            continue
        label = int(any(start < a < start + 2560 or start < b < start + 2560
                        for a, b in seizures))
        rows.append((start, label, 0, -1, 2560))
    for idx, (a, b) in enumerate(seizures):
        for start in range(max(0, a - 256), min(b + 256, n_samples), 1280):
            rows.append((start, 1, 1, idx, min(2560, n_samples - start)))
    return rows


def build_plan(raw, download_manifest):
    raw = Path(raw)
    records, missing = [], []
    expected = {f["path"] for f in download_manifest["files"] if f["path"].endswith(".edf")}
    for patient, reference, start, end, summary_index in PARAMETERS:
        case = "chb" + patient
        summary = raw / case / f"{case}-summary.txt"
        channels, valid, reference_indices = summary_reference(summary, summary_index)
        if not set(CHANNELS) <= set(channels):
            raise ValueError(f"Selected summary lacks benchmark channels for {case}")
        numbers = sorted(set([int(reference)] + list(range(start, end + 1))))
        for number in numbers:
            filename = f"{case}_{number:02d}.edf"
            relative = f"{case}/{filename}"
            path = raw / relative
            if not path.exists():
                if relative in expected:
                    raise FileNotFoundError(f"Required benchmark EDF missing: {path}")
                missing.append(relative)
                continue
            header = edf_header(path)
            # A reference that appears in the processing range is overwritten.
            is_reference = number == int(reference) and not start <= number <= end
            indices = reference_indices if is_reference else [i for i, label in enumerate(header["labels"]) if label in valid]
            if not indices:
                raise ValueError(f"Official code has stale/unbound clean_dict when no channels match: {relative}")
            selected = {}
            for index in indices:
                label = header["labels"][index]
                key = label + "-2" if label in selected else label
                selected[key] = index
            if not is_reference:
                selected = {k: v for k, v in selected.items() if k in channels}
            if not selected:
                raise ValueError(f"Official record has no retained channels: {relative}")
            n_samples = header["samples"][next(iter(selected.values()))]
            channel_indices = [selected.get(ch) for ch in CHANNELS]
            for index in channel_indices:
                if index is not None and (header["samples"][index] != n_samples or header["rates"][index] != 256):
                    raise ValueError(f"Unexpected shape/rate for {relative}")
            # Reference records bypass zero-fill; missing channels fail process2.
            if is_reference and any(i is None for i in channel_indices):
                raise ValueError(f"Official reference missing benchmark channel: {relative}")
            metadata = summary_metadata(summary, filename)
            seizures = metadata.get("times", [])
            rows = window_rows(n_samples, seizures)
            split = "test" if case in ("chb23", "chb24") else "val" if case in ("chb21", "chb22") else "train"
            records.append({"path": relative, "case": case, "split": split,
                            "is_reference": is_reference, "n_samples": n_samples,
                            "channel_indices": channel_indices,
                            "zero_filled_channels": [ch for ch, index in zip(CHANNELS, channel_indices) if index is None],
                            "seizures_raw": seizures, "summary_seizure_count": metadata.get("seizures"),
                            "samples": len(rows), "positive": sum(r[1] for r in rows),
                            "extra_samples": sum(r[2] for r in rows),
                            "short_extra_samples": sum(r[4] < 2560 for r in rows)})
    records.sort(key=lambda x: x["path"])
    if {r["path"] for r in records} != expected:
        raise ValueError("Actual record list differs from download manifest")
    offsets = Counter()
    for idx, record in enumerate(records):
        record["record_index"] = idx
        record["offset"] = offsets[record["split"]]
        offsets[record["split"]] += record["samples"]
    return records, missing, dict(offsets)


def load_record(raw, record):
    import pyedflib
    with pyedflib.EdfReader(str(Path(raw) / record["path"])) as reader:
        signal = np.zeros((16, record["n_samples"]), dtype=np.float64)
        for row, index in enumerate(record["channel_indices"]):
            if index is not None:
                signal[row] = reader.readSignal(index)
    return signal


def transform_window(window):
    # Cast only AFTER FFT and scaling to match the official loader's to_tensor.
    return (resample(window, 2000, axis=-1) / 100).astype(np.float32)


def process_record(job):
    raw, cache, record = job
    started = time.time()
    signal = load_record(raw, record)
    target = np.load(Path(cache) / f"{record['split']}_X.npy", mmap_mode="r+")
    rows = window_rows(record["n_samples"], record["seizures_raw"])
    offset = record["offset"]
    # Batch only equal-length full windows; incomplete extra windows retain their
    # actual length and are individually stretched by scipy's FFT resampling.
    for begin in range(0, len(rows), 32):
        batch = rows[begin:begin + 32]
        if all(row[4] == 2560 for row in batch):
            inputs = np.stack([signal[:, row[0]:row[0] + 2560] for row in batch])
            target[offset + begin:offset + begin + len(batch)] = transform_window(inputs)
        else:
            for local, row in enumerate(batch):
                target[offset + begin + local] = transform_window(signal[:, row[0]:row[0] + 2560])
    target.flush()
    check = np.asarray(target[offset:offset + len(rows)])
    if not np.isfinite(check).all():
        raise ValueError(f"Non-finite prepared values: {record['path']}")
    digest = hashlib.sha256(check.tobytes()).hexdigest()
    return {"path": record["path"], "samples": len(rows), "sha256_float32": digest,
            "seconds": time.time() - started, "zero_filled_channels": record["zero_filled_channels"]}


def prepare(raw, cache, download_manifest_path, workers=4, plan_only=False):
    raw, cache = Path(raw), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    download_manifest = json.loads(Path(download_manifest_path).read_text())
    records, missing, counts = build_plan(raw, download_manifest)
    plan_signature = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    splits = {}
    for split in SPLITS:
        subset = [r for r in records if r["split"] == split]
        splits[split] = {"samples": counts[split], "positive": sum(r["positive"] for r in subset),
                         "recordings": len(subset), "cases": sorted({r["case"] for r in subset}),
                         "extra_samples": sum(r["extra_samples"] for r in subset)}
    manifest = {"protocol_id": PROTOCOL_ID, "official_repository": "https://github.com/wjq-learning/CBraMod",
                "official_commit": "b9e9610", "status": "planned", "channels": CHANNELS,
                "source_rate": 256, "target_rate": 200, "window_seconds": 10,
                "normalization": "microvolts / 100 after scipy.signal.resample(each window, 2000)",
                "dtype": "float32", "shape_per_window": [16, 2000], "splits": splits,
                "total_samples": sum(counts.values()), "paper_reported_samples": 326993,
                "matches_paper_reported_sample_count": sum(counts.values()) == 326993,
                "total_recordings": len(records), "plan_signature": plan_signature,
                "download_manifest_sha256": sha256(download_manifest_path),
                "records": records, "missing_enumerated_recordings": missing,
                "excluded_existing_recordings": download_manifest.get("excluded_existing_recordings", []),
                "protocol_notes": ["Public-code train/val/test split is chb01-20 / chb21-22 / chb23-24.",
                    "process1 omits chb12, chb13, chb17 and selected named/suffixed recordings.",
                    "chb01 and chb21 are the same person: training/validation identity overlap is preserved and documented; test chb23/24 are separate.",
                    "Base-window labels test seizure boundaries only, exactly as official process2.",
                    "Seizure-dependent extra positive windows are included in all three splits.",
                    "Short extra windows are FFT-resampled to 2000 samples without padding.",
                    "Window ordering is deterministic by recording/base/extras rather than filesystem enumeration; membership and values are unchanged."]}
    save_json(cache / "plan.json", manifest)
    print(json.dumps({"splits": splits, "total_samples": manifest["total_samples"],
                      "paper_samples_match": manifest["matches_paper_reported_sample_count"]}), flush=True)
    if plan_only:
        return manifest
    state_path = cache / "prepare_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"plan_signature": plan_signature, "done": {}}
    if state["plan_signature"] != plan_signature:
        raise ValueError("Cache plan changed; use a different output directory")
    for split in SPLITS:
        x_path = cache / f"{split}_X.npy"
        if x_path.exists():
            x = np.load(x_path, mmap_mode="r+")
            if x.shape != (counts[split], 16, 2000) or x.dtype != np.float32:
                raise ValueError(f"Existing array incompatible: {x_path}")
        else:
            if state["done"]:
                raise ValueError(f"Completed cache missing data array: {x_path}")
            x = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32, shape=(counts[split], 16, 2000))
        del x
        labels = np.empty(counts[split], dtype=np.int64)
        metadata = {"record_index": np.empty(counts[split], dtype=np.int32),
                    "start_raw": np.empty(counts[split], dtype=np.int64),
                    "kind": np.empty(counts[split], dtype=np.int8),
                    "seizure_index": np.empty(counts[split], dtype=np.int16),
                    "raw_length": np.empty(counts[split], dtype=np.int16)}
        for record in records:
            if record["split"] != split:
                continue
            rows = np.asarray(window_rows(record["n_samples"], record["seizures_raw"]), dtype=np.int64)
            sl = slice(record["offset"], record["offset"] + record["samples"])
            labels[sl] = rows[:, 1]
            metadata["record_index"][sl] = record["record_index"]
            for key, column in [("start_raw", 0), ("kind", 2), ("seizure_index", 3), ("raw_length", 4)]:
                metadata[key][sl] = rows[:, column]
        np.save(cache / f"{split}_y.npy", labels)
        np.savez_compressed(cache / f"{split}_metadata.npz", **metadata)
    jobs = [(str(raw), str(cache), r) for r in records if r["path"] not in state["done"]]
    print(f"Prepared {len(state['done'])} recordings already; processing {len(jobs)}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_record, job): job[2]["path"] for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            state["done"][result["path"]] = result
            save_json(state_path, state)
            print(json.dumps({"completed": len(state["done"]), "total": len(records), **result}), flush=True)
    if set(state["done"]) != {r["path"] for r in records}:
        raise RuntimeError("Not all recordings completed")
    manifest["status"] = "complete"
    manifest["prepared_at_unix"] = time.time()
    manifest["source_sha256"] = {Path(__file__).name: sha256(__file__)}
    for split in SPLITS:
        manifest["splits"][split]["label_sha256"] = sha256(cache / f"{split}_y.npy")
        manifest["splits"][split]["metadata_sha256"] = sha256(cache / f"{split}_metadata.npz")
    manifest["per_record_float32_sha256"] = {k: v["sha256_float32"] for k, v in state["done"].items()}
    save_json(cache / "manifest.json", manifest)
    print("PREPARE_COMPLETE", flush=True)
    return manifest


class BenchmarkDataset(Dataset):
    def __init__(self, cache, split):
        if split not in ("train", "val", "test"):
            raise ValueError(split)
        self.cache = Path(cache)
        self.split = split
        manifest = json.loads((self.cache / "manifest.json").read_text())
        if manifest.get("status") != "complete":
            raise ValueError("Benchmark preprocessing is not complete")
        self.manifest = manifest
        self._open()
        if self.x.shape != (len(self.y), 16, 2000) or self.x.dtype != np.float32:
            raise ValueError(f"Invalid benchmark array shape/dtype: {self.x.shape}/{self.x.dtype}")
        if len(self.y) != manifest["splits"][split]["samples"]:
            raise ValueError("Array count differs from manifest")

    def _open(self):
        self.x = np.load(self.cache / f"{self.split}_X.npy", mmap_mode="r")
        self.y = np.load(self.cache / f"{self.split}_y.npy", mmap_mode="r")

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("x", None)
        state.pop("y", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        # Copy only this window: torch must not receive a read-only mmap view.
        return torch.from_numpy(np.array(self.x[index], copy=True)), int(self.y[index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download-manifest", type=Path, default=Path(__file__).with_name("download_manifest.json"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    prepare(args.raw, args.cache, args.download_manifest, args.workers, args.plan_only)


if __name__ == "__main__":
    main()
