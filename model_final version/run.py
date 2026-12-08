"""Train, evaluate, or run inference with the STFT + EEGViT + CLS model.

"""
import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import auc, balanced_accuracy_score, confusion_matrix, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader
from torch.torch_version import TorchVersion

from data import BenchmarkDataset
from model import Model

COUNTS = {"train": (286964, 1894), "val": (23065, 100), "test": (16964, 252)}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def autocast(args):
    if args.amp == "none":
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16)


def scores(labels, probability, logits):
    """Window metrics at p > 0.5; AUC-PR is trapezoidal area, not AP."""
    y, p = np.asarray(labels, dtype=np.int64), np.asarray(probability, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or z.shape != y.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Metrics require aligned binary arrays with both classes")
    if not np.isfinite(p).all() or not np.isfinite(z).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Nonfinite logits or invalid probabilities")
    precision, recall, _ = precision_recall_curve(y, p, pos_label=1)
    matrix = confusion_matrix(y, p > 0.5, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel().tolist()
    return {"balanced_accuracy": float(balanced_accuracy_score(y, p > 0.5)),
            "auc_pr": float(auc(recall, precision)), "auroc": float(roc_auc_score(y, p)),
            "loss": float(np.mean(np.logaddexp(0, z) - y * z)),
            "recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else None,
            "confusion_matrix": matrix.tolist(), "n_samples": len(y), "n_positive": int(y.sum()),
            "threshold": 0.5, "threshold_rule": "probability > 0.5",
            "pr_definition": "auc(recall, precision)"}


def load_split(args, split):
    dataset = BenchmarkDataset(args.cache, split)
    if dataset.manifest.get("protocol_id") != "cbramod-chbmit-public-code-b9e9610-v1":
        raise ValueError("Cache uses a different data protocol")
    if (len(dataset), int(np.asarray(dataset.y).sum())) != COUNTS[split]:
        raise ValueError(f"Unexpected {split} sample counts; use data.py preprocessing")
    return dataset


def loader(dataset, args, train=False, generator=None):
    return DataLoader(dataset, batch_size=args.batch_size if train else args.eval_batch_size,
                      shuffle=train, drop_last=False, num_workers=args.num_workers,
                      pin_memory=args.device.startswith("cuda"), worker_init_fn=seed_worker,
                      persistent_workers=False, generator=generator)


@torch.no_grad()
def evaluate_model(model, batches, args):
    model.eval()
    labels, probabilities, logits = [], [], []
    for x, y in batches:
        with autocast(args):
            output = model(x.to(args.device, non_blocking=True)).float()
            z = output[:, 1] - output[:, 0]
        labels.append(torch.as_tensor(y).numpy())
        probabilities.append(z.sigmoid().cpu().numpy())
        logits.append(z.cpu().numpy())
    result = {"labels": np.concatenate(labels).astype(np.int64),
              "probability": np.concatenate(probabilities).astype(np.float32),
              "logits": np.concatenate(logits).astype(np.float32)}
    result["sample_index"] = np.arange(len(result["labels"]), dtype=np.int64)
    return result, scores(result["labels"], result["probability"], result["logits"])


def restore(checkpoint, device):
    # Historical metadata contains TorchVersion, a known string subclass.
    with torch.serialization.safe_globals([TorchVersion]):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Model(seed=int(saved.get("seed", 3407)), pretrained=False)
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device), saved


def scheduler_for(optimizer, args, steps):
    warmup, total = int(args.warmup_epochs * steps), args.epochs * steps

    def factor(step):
        if warmup and step < warmup:
            return max(1e-8, (step + 1) / warmup)
        progress = min(1, (step - warmup) / max(1, total - warmup))
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(args):
    seed_all(args.seed)
    model = Model(checkpoint_path=args.pretrained, seed=args.seed, pretrained=True).to(args.device)
    metadata = model.metadata()
    write_json(args.out / "model.json", metadata)
    training = loader(load_split(args, "train"), args, True, torch.Generator().manual_seed(args.seed))
    validation = loader(load_split(args, "val"), args)
    optimizer = torch.optim.AdamW(model.parameter_groups(args.lr, args.head_lr),
                                  weight_decay=args.weight_decay, fused=args.device.startswith("cuda"))
    scheduler = scheduler_for(optimizer, args, len(training))
    best, reference, bad, best_epoch, history = -math.inf, -math.inf, 0, 0, []
    seed_all(args.seed)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total, count = 0.0, 0
        for step, (x, y) in enumerate(training):
            seed_all((args.seed + 1000003 * epoch + 1009 * step) % (2**32 - 1))
            optimizer.zero_grad(set_to_none=True)
            with autocast(args):
                output = model(x.to(args.device, non_blocking=True)).float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    output[:, 1] - output[:, 0], y.to(args.device, dtype=torch.float32))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite gradient")
            optimizer.step()
            scheduler.step()
            loss_total += float(loss.detach()) * len(y)
            count += len(y)
            if (step + 1) % 200 == 0:
                print(json.dumps({"epoch": epoch, "step": step + 1, "steps": len(training),
                                  "train_loss": loss_total / count}), flush=True)
        prediction, metrics = evaluate_model(model, validation, args)
        value = metrics["auroc"]
        if value > best:
            best, best_epoch = value, epoch
            saved = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                     "model_metadata": metadata, "seed": args.seed, "epoch": epoch,
                     "validation": metrics, "selection_metric": "validation_auroc",
                     "selection_direction": "max", "selection_value": value}
            torch.save(saved, args.out / "best.pt.tmp")
            (args.out / "best.pt.tmp").replace(args.out / "best.pt")
            np.savez_compressed(args.out / "validation_predictions.npz", **prediction)
            del saved
        if value > reference and value >= reference + args.min_delta:
            reference, bad = value, 0
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": loss_total / count, "validation": metrics,
                        "best_epoch": best_epoch, "bad_epochs": bad, "train_samples": count})
        write_json(args.out / "history.json", history)
        print(json.dumps(history[-1]), flush=True)
        if bad >= args.patience:
            break
    checkpoint = args.out / "best.pt"
    lock = {"seed": args.seed, "best_epoch": best_epoch, "trained_epochs": len(history),
            "selection_metric": "validation_auroc", "best_validation_auroc": best,
            "stop_reason": "early_stopping" if bad >= args.patience else "max_epochs",
            "checkpoint_sha256": file_hash(checkpoint)}
    write_json(args.out / "training_complete.json", lock)
    del model, optimizer, scheduler, training, validation
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    # Test EEG is first accessed after checkpoint selection has been locked.
    evaluate_checkpoint(args, checkpoint, lock)


def evaluate_checkpoint(args, checkpoint, lock=None):
    checkpoint_sha = file_hash(checkpoint)
    if lock is not None and checkpoint_sha != lock["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed after training completed")
    model, saved = restore(checkpoint, args.device)
    prediction, metrics = evaluate_model(model, loader(load_split(args, "test"), args), args)
    np.savez_compressed(args.out / "test_predictions.npz", **prediction)
    result = {**(lock or {}), "test": metrics, "validation": saved.get("validation"),
              "best_epoch": saved.get("epoch"), "checkpoint_sha256": checkpoint_sha,
              "complete": True, "single_run": True, "metric_units": "fractions [0,1]",
              "task": "10-second window classification; not seizure-event detection"}
    write_json(args.out / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


@torch.no_grad()
def predict_file(args):
    values = np.load(args.input, mmap_mode="r", allow_pickle=False)
    if values.ndim == 2:
        values = values[None]
    if values.ndim != 3 or tuple(values.shape[1:]) != (16, 2000) or not len(values):
        raise ValueError("Input must be [16,2000] or [N,16,2000] in microvolts/100")
    if not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all():
        raise ValueError("Input must contain finite floating-point EEG values")
    model, _ = restore(args.checkpoint, args.device)
    model.eval()
    logits, probabilities = [], []
    for begin in range(0, len(values), args.eval_batch_size):
        x = torch.from_numpy(np.array(values[begin:begin + args.eval_batch_size], dtype=np.float32, copy=True))
        with autocast(args):
            output = model(x.to(args.device)).float()
        z = output[:, 1] - output[:, 0]
        logits.append(z.cpu())
        probabilities.append(z.sigmoid().cpu())
    logits = torch.cat(logits)
    probability = torch.cat(probabilities).numpy()
    np.savez_compressed(args.out / "predictions.npz", logits=logits.numpy(), probability=probability,
                        predicted_class=(probability > 0.5).astype(np.int64))
    write_json(args.out / "prediction_summary.json", {"windows": len(values), "positive_predictions": int((probability > 0.5).sum()),
               "threshold": 0.5, "units_expected": "microvolts/100", "checkpoint_sha256": file_hash(args.checkpoint)})
    print(f"Saved {len(values)} predictions to {args.out / 'predictions.npz'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "evaluate", "predict"), required=True)
    parser.add_argument("--cache", type=Path, help="Cache directory produced by data.py")
    parser.add_argument("--pretrained", type=Path, help="Google model.safetensors, with adjacent config.json")
    parser.add_argument("--checkpoint", type=Path, help="Trained best.pt checkpoint")
    parser.add_argument("--input", type=Path, help="Preprocessed EEG .npy for prediction")
    parser.add_argument("--out", type=Path, required=True, help="New output directory; existing directories are refused")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("none", "bf16"), default=None)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=float, default=1)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--clip-norm", type=float, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.mode in ("train", "evaluate") and args.cache is None:
        parser.error("--cache is required for train/evaluate")
    if args.mode == "train" and args.pretrained is None:
        parser.error("--pretrained is required for training")
    if args.mode in ("evaluate", "predict") and args.checkpoint is None:
        parser.error("--checkpoint is required for evaluate/predict")
    if args.mode == "predict" and args.input is None:
        parser.error("--input is required for prediction")
    if min(args.epochs, args.patience, args.batch_size, args.eval_batch_size, args.threads) < 1 or args.num_workers < 0:
        parser.error("Epoch, patience, batch, worker, or thread settings are invalid")
    if min(args.lr, args.head_lr, args.clip_norm) <= 0 or min(args.min_delta, args.weight_decay) < 0:
        parser.error("Optimization settings are invalid")
    if not 0 <= args.warmup_epochs < args.epochs or not 0 <= args.min_lr_ratio <= 1:
        parser.error("Warmup must be shorter than training; min-lr-ratio must be in [0,1]")
    args.device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if torch.device(args.device).type not in ("cpu", "cuda"):
        parser.error("Use cpu or cuda for this reproducible runner")
    args.amp = args.amp or ("bf16" if args.device.startswith("cuda") else "none")
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available() or (args.amp == "bf16" and not torch.cuda.is_bf16_supported()):
            parser.error("Requested CUDA device or bfloat16 support is unavailable")
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "configuration.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    if args.mode == "train":
        train(args)
    elif args.mode == "evaluate":
        evaluate_checkpoint(args, args.checkpoint)
    else:
        predict_file(args)


if __name__ == "__main__":
    main()
