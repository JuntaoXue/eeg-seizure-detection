"""Windowing, normalisation and patient-wise folds over the preprocessed cache."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Recording:
    case: str
    patient: str
    file: str
    path: Path
    n_samples: int
    fs: int
    seizures: list[tuple[int, int]]
    std: np.ndarray

    @property
    def hours(self) -> float:
        return self.n_samples / self.fs / 3600

    def seizure_mask(self) -> np.ndarray:
        m = np.zeros(self.n_samples, dtype=bool)
        for s, e in self.seizures:
            m[int(s * self.fs):int(e * self.fs)] = True
        return m


def load_index(cache: Path) -> list[Recording]:
    idx = json.loads((cache / "index.json").read_text())
    return [Recording(r["case"], r["patient"], r["file"], cache / r["path"], r["n_samples"], r["fs"],
                      [tuple(s) for s in r["seizures"]], np.asarray(r["std"], dtype=np.float32))
            for r in idx["files"]]


def windows(rec: Recording, win_s: float, stride_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Window start samples and seizure fraction for each window of one recording."""
    w, st = int(win_s * rec.fs), int(stride_s * rec.fs)
    if rec.n_samples < w:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    starts = np.arange(0, rec.n_samples - w + 1, st, dtype=np.int64)
    if not rec.seizures:
        return starts, np.zeros(len(starts), dtype=np.float32)
    csum = np.concatenate([[0], np.cumsum(rec.seizure_mask())])
    frac = (csum[starts + w] - csum[starts]) / w
    return starts, frac.astype(np.float32)


def patient_folds(recs: list[Recording], n_folds: int) -> list[list[str]]:
    """Group patients into folds, balancing seizure counts (n_folds >= #patients gives LOPO)."""
    n_sz: dict[str, int] = {}
    for r in recs:
        n_sz[r.patient] = n_sz.get(r.patient, 0) + len(r.seizures)
    patients = sorted(n_sz, key=lambda p: (-n_sz[p], p))
    n_folds = min(n_folds, len(patients))
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    load = [0] * n_folds
    for p in patients:  # greedy: give the next-largest patient to the lightest fold
        i = min(range(n_folds), key=lambda k: (load[k], len(folds[k])))
        folds[i].append(p)
        load[i] += n_sz[p]
    return [sorted(f) for f in folds]


def channel_scale(recs: list[Recording]) -> np.ndarray:
    """Per-channel scale fitted on training recordings only (median of per-file stds)."""
    return np.median(np.stack([r.std for r in recs]), axis=0).clip(min=1e-3)


class WindowDataset(Dataset):
    """Items are (recording index, start sample, label); returns a (1, C, T) tensor."""

    def __init__(self, recs: list[Recording], items: np.ndarray, labels: np.ndarray,
                 win_samples: int, scale: np.ndarray, clip: float = 20.0):
        self.recs, self.items, self.labels = recs, items, labels
        self.win, self.scale, self.clip = win_samples, scale[:, None].astype(np.float32), clip
        self._mm: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.items)

    def _array(self, i: int) -> np.ndarray:
        if i not in self._mm:
            self._mm[i] = np.load(self.recs[i].path, mmap_mode="r")
        return self._mm[i]

    def __getitem__(self, k: int):
        ri, s = self.items[k]
        x = np.asarray(self._array(int(ri))[:, s:s + self.win], dtype=np.float32) / self.scale
        x = np.clip(x, -self.clip, self.clip)
        return torch.from_numpy(x)[None], int(self.labels[k])


def training_pool(recs: list[Recording], win_s: float, pos_stride_s: float, neg_stride_s: float,
                  min_frac: float = 0.5):
    """Positive windows (dense stride) and negative windows (sparse stride)."""
    pos, neg = [], []
    for i, r in enumerate(recs):
        st, fr = windows(r, win_s, pos_stride_s)
        pos += [(i, s) for s in st[fr >= min_frac]]
        st, fr = windows(r, win_s, neg_stride_s)
        neg += [(i, s) for s in st[fr == 0]]
    return np.array(pos, dtype=np.int64).reshape(-1, 2), np.array(neg, dtype=np.int64).reshape(-1, 2)


def eval_items(recs: list[Recording], win_s: float, stride_s: float, min_frac: float = 0.5):
    """All windows of the given recordings at a fixed stride, with labels."""
    items, labels = [], []
    for i, r in enumerate(recs):
        st, fr = windows(r, win_s, stride_s)
        items.append(np.stack([np.full(len(st), i), st], axis=1))
        labels.append((fr >= min_frac).astype(np.int64))
    return np.concatenate(items), np.concatenate(labels)
