"""Train and evaluate EEGViT on CHB-MIT with patient-wise cross-validation.

For each fold, the fold's patients are the test set and never touch training. The
other patients are split into training patients and a few validation patients:

* Training uses every seizure window (1 s stride) plus a fresh random draw of
  non-seizure windows each epoch (``--neg-ratio`` negatives per positive).
* Validation patients pick the best epoch (window AUPRC) and the decision threshold:
  the threshold with the highest event sensitivity at or below ``--target-fph``
  false alarms per hour, after ``--smooth``-window moving-average smoothing.
* Test patients are scored on every window of their continuous recordings.

    python -m seizure.train_eegvit --cache data/cache --out runs/eegvit --folds 5
    python -m seizure.train_eegvit --folds 23            # leave-one-patient-out
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import (WindowDataset, channel_scale, eval_items, load_index, patient_folds,
                   training_pool)
from .eegvit import EEGViT
from .metrics import detections, event_metrics, smooth, window_metrics


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, recs, items, labels, args, scale, device) -> np.ndarray:
    ds = WindowDataset(recs, items, labels, int(args.win * recs[0].fs), scale)
    dl = DataLoader(ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    model.eval()
    out = []
    for x, _ in dl:
        out.append(torch.softmax(model(x.to(device)), dim=1)[:, 1].float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def per_recording(recs, items, prob, k):
    """Split flat predictions back into per-recording, smoothed probability sequences."""
    return {i: smooth(prob[items[:, 0] == i], k) for i in range(len(recs))}


def choose_threshold(recs, sprob, args) -> tuple[float, dict]:
    hours = sum(r.hours for r in recs)
    best = None
    for th in np.unique(np.round(np.concatenate([np.linspace(0.05, 0.99, 95),
                                                 np.linspace(0.991, 0.9999, 20)]), 4)):
        det = fa = tot = 0
        for i, r in enumerate(recs):
            m = event_metrics(detections(sprob[i] >= th, args.win, args.eval_stride), r.seizures)
            det += m["detected"]; fa += m["false_alarms"]; tot += m["n_seizures"]
        sens, fph = (det / tot if tot else 0.0), fa / hours
        key = (fph <= args.target_fph, sens if fph <= args.target_fph else -fph, -th)
        if best is None or key > best[0]:
            best = (key, th, {"val_event_sensitivity": sens, "val_fa_per_h": fph})
    return float(best[1]), best[2]


def run_fold(fold_id, test_pats, all_recs, args, device, out_dir, rng):
    train_val = [r for r in all_recs if r.patient not in test_pats]
    test = [r for r in all_recs if r.patient in test_pats]
    tv_pats = sorted({r.patient for r in train_val})
    # Validation patients: those with at least 2 seizures, rotated by fold.
    cand = [p for p in tv_pats if sum(len(r.seizures) for r in train_val if r.patient == p) >= 2]
    val_pats = [cand[(fold_id * args.n_val_patients + j) % len(cand)] for j in range(args.n_val_patients)]
    train = [r for r in train_val if r.patient not in val_pats]
    val = [r for r in train_val if r.patient in val_pats]
    print(f"\n=== fold {fold_id}: test {test_pats} | val {val_pats} | train {len(tv_pats) - len(val_pats)} patients")

    scale = channel_scale(train)
    win = int(args.win * train[0].fs)
    pos, neg = training_pool(train, args.win, args.pos_stride, args.neg_stride)
    print(f"training pool: {len(pos)} seizure windows, {len(neg)} non-seizure windows")
    # Per-epoch model selection: every validation seizure window + sparse non-seizure windows.
    v_pos, v_neg = training_pool(val, args.win, args.pos_stride, args.val_neg_stride)
    v_items = np.concatenate([v_pos, v_neg])
    v_labels = np.concatenate([np.ones(len(v_pos), np.int64), np.zeros(len(v_neg), np.int64)])

    model = EEGViT(n_channels=len(scale), n_samples=win, temporal_kernel=args.temporal_kernel,
                   patch_rows=args.patch_rows, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.step_size, gamma=0.1)
    loss_fn = nn.CrossEntropyLoss()

    best_score, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        n_neg = min(len(neg), args.neg_ratio * len(pos))
        items = np.concatenate([pos, neg[rng.choice(len(neg), n_neg, replace=False)]])
        labels = np.concatenate([np.ones(len(pos), np.int64), np.zeros(n_neg, np.int64)])
        dl = DataLoader(WindowDataset(train, items, labels, win, scale), batch_size=args.batch_size,
                        shuffle=True, num_workers=args.num_workers, drop_last=True)
        model.train()
        tot, n = 0.0, 0
        for b, (x, y) in enumerate(dl):
            if args.max_batches and b >= args.max_batches:
                break
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        vp = predict(model, val, v_items, v_labels, args, scale, device)
        vm = window_metrics(v_labels, vp, (vp >= 0.5).astype(int))
        history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_auroc": vm["auroc"],
                        "val_auprc": vm["auprc"], "seconds": round(time.time() - t0, 1)})
        print(f"epoch {epoch:2d}  loss {tot / max(n, 1):.4f}  val AUROC {vm['auroc']:.3f}  "
              f"AUPRC {vm['auprc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        score = vm["auprc"] if np.isfinite(vm["auprc"]) else -tot
        if score > best_score:
            best_score, best_state = score, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    if args.save_models:
        torch.save(best_state, out_dir / f"fold{fold_id}_eegvit.pt")

    # Threshold on validation patients, at the evaluation stride.
    vi, vl = eval_items(val, args.win, args.eval_stride)
    v_sprob = per_recording(val, vi, predict(model, val, vi, vl, args, scale, device), args.smooth)
    th, th_info = choose_threshold(val, v_sprob, args)
    print(f"threshold {th:.4f} (val: {th_info['val_event_sensitivity']:.0%} seizures, "
          f"{th_info['val_fa_per_h']:.2f} FA/h)")

    # Test.
    ti, tl = eval_items(test, args.win, args.eval_stride)
    tprob = predict(model, test, ti, tl, args, scale, device)
    t_sprob = per_recording(test, ti, tprob, args.smooth)
    np.savez_compressed(out_dir / f"fold{fold_id}_test_predictions.npz", items=ti, labels=tl, prob=tprob,
                        files=np.array([f"{r.case}/{r.file}" for r in test]))
    rows = []
    for p in test_pats:
        idx = [i for i, r in enumerate(test) if r.patient == p]
        mask = np.isin(ti[:, 0], idx)
        sp = np.concatenate([t_sprob[i] for i in idx])
        wm = window_metrics(tl[mask], tprob[mask], (sp >= th).astype(int))
        ev = {"n_seizures": 0, "detected": 0, "false_alarms": 0, "latencies": []}
        for i in idx:
            m = event_metrics(detections(t_sprob[i] >= th, args.win, args.eval_stride), test[i].seizures)
            for k in ev:
                ev[k] += m[k]
        hours = sum(test[i].hours for i in idx)
        rows.append({"fold": fold_id, "patient": p, "hours": round(hours, 2), "threshold": th,
                     "n_seizures": ev["n_seizures"], "seizures_detected": ev["detected"],
                     "event_sensitivity": ev["detected"] / ev["n_seizures"] if ev["n_seizures"] else float("nan"),
                     "false_alarms": ev["false_alarms"], "fa_per_h": ev["false_alarms"] / hours,
                     "median_latency_s": float(np.median(ev["latencies"])) if ev["latencies"] else float("nan"),
                     **{f"win_{k}": v for k, v in wm.items()}})
        r = rows[-1]
        print(f"  {p}: {r['seizures_detected']}/{r['n_seizures']} seizures, {r['fa_per_h']:.2f} FA/h, "
              f"window AUROC {r['win_auroc']:.3f}, F1 {r['win_f1']:.3f}")
    (out_dir / f"fold{fold_id}_history.json").write_text(json.dumps(
        {"test": test_pats, "val": val_pats, "threshold": th, **th_info, "epochs": history}, indent=1))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, default=Path("runs/eegvit"))
    ap.add_argument("--folds", type=int, default=5, help="patient-grouped folds (>= 23 gives leave-one-patient-out)")
    ap.add_argument("--only-folds", type=int, nargs="*", help="run only these fold indices")
    ap.add_argument("--patients", nargs="*", help="restrict the whole experiment to these patients (for quick tests)")
    ap.add_argument("--n-val-patients", type=int, default=2)
    # Windowing / sampling
    ap.add_argument("--win", type=float, default=4.0, help="window length (s)")
    ap.add_argument("--pos-stride", type=float, default=1.0)
    ap.add_argument("--neg-stride", type=float, default=4.0)
    ap.add_argument("--eval-stride", type=float, default=2.0, help="window stride for threshold tuning and testing")
    ap.add_argument("--val-neg-stride", type=float, default=32.0,
                    help="non-seizure stride for the per-epoch validation check (sparser = faster)")
    ap.add_argument("--neg-ratio", type=int, default=4, help="non-seizure windows per seizure window, per epoch")
    # Model / optimisation (defaults follow the EEGViT reference: Adam 1e-4, StepLR(6, 0.1), 15 epochs, batch 64)
    ap.add_argument("--no-pretrained", action="store_true", help="randomly initialised ViT (EEGViT_raw)")
    ap.add_argument("--temporal-kernel", type=int, default=16)
    ap.add_argument("--patch-rows", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--step-size", type=int, default=6)
    ap.add_argument("--max-batches", type=int, default=0, help="cap batches per epoch (0 = no cap; for smoke tests)")
    # Post-processing
    ap.add_argument("--smooth", type=int, default=3, help="moving-average length in windows")
    ap.add_argument("--target-fph", type=float, default=1.0, help="max false alarms/h when picking the threshold")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-models", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    recs = load_index(args.cache)
    if args.patients:
        recs = [r for r in recs if r.patient in set(args.patients)]
    folds = patient_folds(recs, args.folds)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(
        {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "fold_patients": folds,
         "device": str(device)}, indent=1))
    print(f"{len(recs)} recordings, {sum(r.hours for r in recs):.0f} h, "
          f"{sum(len(r.seizures) for r in recs)} seizures, {len(folds)} folds, device {device}")

    rows = []
    for f, pats in enumerate(folds):
        if args.only_folds is not None and f not in args.only_folds:
            continue
        rows += run_fold(f, pats, recs, args, device, args.out, rng)
        with open(args.out / "results_per_patient.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

    n_sz = sum(r["n_seizures"] for r in rows)
    det = sum(r["seizures_detected"] for r in rows)
    hrs = sum(r["hours"] for r in rows)
    fa = sum(r["false_alarms"] for r in rows)
    mean = lambda k: float(np.nanmean([r[k] for r in rows]))
    summary = {
        "patients": len(rows), "hours": round(hrs, 1),
        "event_sensitivity_pooled": det / n_sz if n_sz else float("nan"),
        "fa_per_h_pooled": fa / hrs if hrs else float("nan"),
        "event_sensitivity_mean_over_patients": mean("event_sensitivity"),
        "fa_per_h_mean_over_patients": mean("fa_per_h"),
        "window_auroc_mean": mean("win_auroc"), "window_f1_mean": mean("win_f1"),
        "window_sensitivity_mean": mean("win_sensitivity"), "window_precision_mean": mean("win_precision"),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n=== summary ===")
    print(f"seizures detected: {det}/{n_sz} ({summary['event_sensitivity_pooled']:.1%}), "
          f"false alarms: {summary['fa_per_h_pooled']:.2f}/h over {hrs:.0f} h")
    print(f"mean per patient: window AUROC {summary['window_auroc_mean']:.3f}, F1 {summary['window_f1_mean']:.3f}")
    print(f"results -> {args.out}")


if __name__ == "__main__":
    main()
