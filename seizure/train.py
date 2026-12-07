"""
Uses the existing public CHB-MIT data protocol. The chosen validation metric
selects the checkpoint; test inference requires a completed-training record.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
from sklearn.metrics import auc, balanced_accuracy_score, confusion_matrix, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, Dataset


EXPECTED_COUNTS = {"train": 286964, "val": 23065, "test": 16964}
EXPECTED_POSITIVES = {"train": 1894, "val": 100, "test": 252}
METRICS = ("balanced_accuracy", "auc_pr", "auroc")


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_copy(source: Path, destination: Path):
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode() + b"\0")
        digest.update(str(value.dtype).encode() + b"\0")
        digest.update(str(tuple(value.shape)).encode() + b"\0")
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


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


def step_seed(seed, epoch, step):
    # Per-step keys make restarted optimization reproducible. No labels enter the seed.
    return (int(seed) + 1000003 * int(epoch) + 1009 * int(step)) % (2**32 - 1)


def rng_state(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "loader_generator": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(value, generator):
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    generator.set_state(value["loader_generator"])
    if value["cuda"] is not None:
        torch.cuda.set_rng_state_all(value["cuda"])


@dataclass
class EarlyStopping:
    patience: int = 2
    min_delta: float = 1e-4
    best_loss: float = math.inf
    best_epoch: int = 0
    reference_loss: float = math.inf
    bad_epochs: int = 0

    def update(self, loss, epoch):
        if not math.isfinite(loss):
            raise ValueError("Nonfinite validation loss")
        improved = loss < self.best_loss
        if improved:
            self.best_loss, self.best_epoch = float(loss), int(epoch)
        significant = loss < self.reference_loss and loss <= self.reference_loss - self.min_delta
        if significant:
            self.reference_loss, self.bad_epochs = float(loss), 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience


@dataclass
class AUROCEarlyStopping:
    patience: int = 2
    min_delta: float = 1e-4
    best_auroc: float = -math.inf
    best_epoch: int = 0
    reference_auroc: float = -math.inf
    bad_epochs: int = 0

    def update(self, auroc, epoch):
        if not math.isfinite(auroc) or not 0 <= auroc <= 1:
            raise ValueError("Invalid validation AUROC")
        improved = auroc > self.best_auroc
        if improved:
            self.best_auroc, self.best_epoch = float(auroc), int(epoch)
        significant = auroc > self.reference_auroc and auroc >= self.reference_auroc + self.min_delta
        if significant:
            self.reference_auroc, self.bad_epochs = float(auroc), 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience


def selection_definition(args):
    if args.selection_metric == "validation_auroc":
        return {"metric": "validation_auroc", "direction": "max", "validation_key": "auroc"}
    return {"metric": "validation_bce_loss", "direction": "min", "validation_key": "loss"}


def selection_description(args):
    if args.selection_metric == "validation_auroc":
        return "maximum observed full-validation AUROC; strict higher AUROC updates best; min_delta controls patience"
    return "minimum observed full-validation BCE; strict lower loss updates best; min_delta controls patience"


def make_stopping(args, state=None):
    cls = AUROCEarlyStopping if args.selection_metric == "validation_auroc" else EarlyStopping
    return cls(**state) if state is not None else cls(args.patience, args.min_delta)


def selection_fields(args, stopping):
    definition = selection_definition(args)
    suffix = "auroc" if args.selection_metric == "validation_auroc" else "loss"
    best = getattr(stopping, "best_" + suffix) if stopping.best_epoch else None
    reference = getattr(stopping, "reference_" + suffix) if stopping.best_epoch else None
    return {"selection_metric": definition["metric"], "selection_direction": definition["direction"],
            "best_validation_value": best, "best_validation_" + suffix: best,
            "patience_reference_" + suffix: reference}


def binary_logit(logits):
    if logits.ndim == 2 and logits.shape[-1] == 2:
        return logits[:, 1] - logits[:, 0]
    if logits.ndim == 2 and logits.shape[-1] == 1:
        return logits[:, 0]
    if logits.ndim == 1:
        return logits
    raise ValueError(f"Expected binary logits, got {tuple(logits.shape)}")


def metrics(y, probability, logits=None):
    """Public CBraMod metric conventions, not average_precision_score."""
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    probability = np.asarray(probability, dtype=np.float64).reshape(-1)
    if len(y) != len(probability) or not len(y) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Invalid binary labels/predictions")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Invalid probabilities")
    predicted = probability > 0.5
    precision, recall, _ = precision_recall_curve(y, probability, pos_label=1)
    result = {"balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
              "auc_pr": float(auc(recall, precision)),
              "auroc": float(roc_auc_score(y, probability)),
              "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
              "n_samples": len(y), "n_positive": int(y.sum()), "threshold": 0.5,
              "threshold_rule": "probability > 0.5", "pr_definition": "auc(recall, precision)"}
    if logits is not None:
        logits = np.asarray(logits, dtype=np.float64).reshape(-1)
        if len(logits) != len(y) or not np.isfinite(logits).all():
            raise ValueError("Invalid logits")
        result["loss"] = float(np.mean(np.logaddexp(0, logits) - y * logits))
    return result


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]
        return x, y, index


def loader(dataset, args, *, train=False, generator=None):
    return DataLoader(IndexedDataset(dataset),
                      batch_size=args.batch_size if train else args.eval_batch_size,
                      shuffle=train, drop_last=False, num_workers=args.num_workers,
                      pin_memory=str(args.device).startswith("cuda"),
                      persistent_workers=False, worker_init_fn=seed_worker, generator=generator)


def load_split(args, split):
    if args.data_module_dir:
        sys.path.insert(0, str(args.data_module_dir))
    from benchmark_data import BenchmarkDataset
    dataset = BenchmarkDataset(args.cache, split)
    labels = np.asarray(dataset.y)
    if not args.allow_fixture:
        if len(dataset) != EXPECTED_COUNTS[split] or int(labels.sum()) != EXPECTED_POSITIVES[split]:
            raise ValueError(f"Unexpected {split} benchmark counts")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(f"Both classes required in {split}")
    x, _ = dataset[0]
    if tuple(x.shape) != (16, 2000) or not torch.isfinite(x).all():
        raise ValueError(f"Invalid input in {split}")
    return dataset


def autocast(args):
    if args.amp == "none":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    return torch.autocast(device_type=torch.device(args.device).type, dtype=dtype)


def make_model(args, pretrained=True):
    from model import Model
    seed_all(args.seed)
    return Model(checkpoint_path=args.checkpoint if pretrained else None, seed=args.seed,
                 pretrained=pretrained, checkpoint_revision=args.checkpoint_revision).to(args.device)

def make_optimizer(model, args):
    groups = model.parameter_groups(args.lr, args.head_lr)
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    actual = [id(p) for group in groups for p in group["params"]]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Optimizer groups omit or duplicate trainable parameters")
    pretrained_names = set(model.pretrained_parameter_names())
    named_parameters = dict(model.named_parameters())
    if not pretrained_names or not pretrained_names <= named_parameters.keys():
        raise ValueError("Model lists missing or invalid pretrained parameter names")
    pretrained = {id(named_parameters[name]) for name in pretrained_names
                  if named_parameters[name].requires_grad}
    for group in groups:
        ids = {id(p) for p in group["params"]}
        if ids & pretrained and not ids <= pretrained:
            raise ValueError("Pretrained parameters mixed with the new CNN/head")
        expected_lr = args.lr if ids <= pretrained else args.head_lr
        if group["lr"] != expected_lr:
            raise ValueError("Incorrect learning rate for CNN or pretrained encoder")
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay,
                            fused=args.fused_adamw and str(args.device).startswith("cuda"))

def make_scheduler(optimizer, args, steps_per_epoch):
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)

    def factor(step):
        if warmup_steps and step < warmup_steps:
            return max(1e-8, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def training_loss(model, x, y, args):
    with autocast(args):
        logits = binary_logit(model(x).float())
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y.float())
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite training loss")
    return loss

@torch.no_grad()
def predict(model, dataloader, args):
    model.eval()
    labels, probabilities, logits_out, indices = [], [], [], []
    for x, y, index in dataloader:
        with autocast(args):
            logits = binary_logit(model(x.to(args.device, non_blocking=True)).float())
        logits = logits.float()
        logits_out.append(logits.cpu().numpy())
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(torch.as_tensor(y).numpy())
        indices.append(torch.as_tensor(index).numpy())
    result = {"labels": np.concatenate(labels).astype(np.int64),
              "probability": np.concatenate(probabilities).astype(np.float32),
              "logits": np.concatenate(logits_out).astype(np.float32),
              "sample_index": np.concatenate(indices).astype(np.int64)}
    if not np.array_equal(result["sample_index"], np.arange(len(result["labels"]))):
        raise ValueError("Prediction order differs from the unshuffled benchmark")
    return result, metrics(result["labels"], result["probability"], result["logits"])


def save_predictions(path, prediction):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **prediction)
    os.replace(temporary, path)


def runtime(args):
    torch.set_num_threads(args.threads)
    if str(args.device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if args.amp == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requested bfloat16 is unavailable")
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def check_deadline(args):
    if args.deadline_unix and time.time() >= args.deadline_unix:
        raise TimeoutError("The experiment's fixed runtime budget was reached")


def write_status(args, value):
    atomic_json(args.out / "status.json", value)
    print(json.dumps(value, allow_nan=False), flush=True)


def configuration(args):
    # Execution-only options can change for resume or evaluation. Scientific
    # choices and numerical precision cannot silently change mid-experiment.
    excluded = {"mode", "out", "deadline_unix", "log_every", "speed_batches", "speed_warmup_batches",
                "data_module_dir", "checkpoint", "cache", "device", "num_workers", "threads"}
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
            if key not in excluded}


def setup_provenance(args):
    args.out.mkdir(parents=True, exist_ok=True)
    record = {"protocol": "CBraMod released CHB-MIT code; fixed 16-channel 10-second windows",
              "seed": args.seed, "model": "STFT-EEGViT-Base-CLS", "configuration": configuration(args),
              "checkpoint_selection": selection_description(args),
              "selection": selection_definition(args),
              "test_usage": "test label files may be hashed/copied for integrity; test EEG inference and metrics occur only after the selected validation checkpoint is locked",
              "sampler": "all training windows once per epoch, shuffled; no class weighting",
              "dropout_rng": "seed + 1000003*epoch + 1009*step, modulo 2**32-1",
              "classifier": "CLS token -> Linear(768,1000) -> Dropout(0.1) -> Linear(1000,2); no MIL",
              "model_checkpoint_sha256": file_hash(args.checkpoint),
              "model_config_sha256": file_hash(args.checkpoint.with_name("config.json")),
              "data_hashes": {name: file_hash(args.cache / name) for name in
                              ("manifest.json", "train_y.npy", "val_y.npy", "test_y.npy")},
              "source_hashes": {path.name: file_hash(path) for path in Path(__file__).parent.glob("*.py")},
              "versions": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "scikit-learn")},
              "metric_units": "fractions [0,1]", "single_run": True}
    target = args.out / "training_provenance.json"
    if target.exists():
        old = json.loads(target.read_text())
        for key in ("configuration", "model_checkpoint_sha256", "model_config_sha256", "data_hashes", "source_hashes"):
            if old[key] != record[key]:
                raise ValueError(f"Resume would change {key}; create a separate experiment instead")
        return old
    atomic_json(target, record)
    shutil.copyfile(args.cache / "manifest.json", args.out / "cache_manifest.json")
    destination = args.out / "provenance"
    destination.mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        shutil.copyfile(args.cache / f"{split}_y.npy", destination / f"{split}_y.npy")
        metadata = args.cache / f"{split}_metadata.npz"
        if metadata.exists():
            shutil.copyfile(metadata, destination / metadata.name)
    sources = destination / "source"
    sources.mkdir(exist_ok=True)
    for source in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(source, sources / source.name)
    return record


def validate_training_lock(args):
    folder = args.out
    lock_path = folder / "training_complete.json"
    if not lock_path.exists():
        raise ValueError("Test evaluation blocked: training has not completed")
    lock = json.loads(lock_path.read_text())
    if lock.get("seed") != args.seed:
        raise ValueError("Training lock belongs to a different experiment")
    definition = selection_definition(args)
    if any(lock["selection"].get(key) != definition[key] for key in ("metric", "direction")):
        raise ValueError("Training lock selection metric differs from the requested experiment")
    if file_hash(folder / "best.pt") != lock["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed after training was locked")
    return lock


def train_model(args, train_set, validation_set):
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "training_complete.json").exists():
        return validate_training_lock(args)
    model = make_model(args, pretrained=True)
    metadata = model.metadata()
    if (folder / "model.json").exists() and json.loads((folder / "model.json").read_text()) != metadata:
        raise ValueError("Model initialization changed during resume")
    atomic_json(folder / "model.json", metadata)
    optimizer = make_optimizer(model, args)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = loader(train_set, args, train=True, generator=generator)
    val_loader = loader(validation_set, args)
    scheduler = make_scheduler(optimizer, args, len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16")
    stopping = make_stopping(args)
    selection = selection_definition(args)
    history, start_epoch, best_filename = [], 1, None
    seed_all(args.seed)
    if (folder / "last.pt").exists():
        saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        if saved.get("selection_metric", "validation_bce_loss") != args.selection_metric:
            raise ValueError("Resume would change selection metric")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        stopping = make_stopping(args, saved["early_stopping"])
        history, start_epoch = saved["history"], saved["epoch"] + 1
        best_filename = saved["best_filename"]
        restore_rng(saved["rng"], generator)
        if best_filename:
            atomic_copy(folder / best_filename, folder / "best.pt")
            atomic_copy(folder / f"validation_epoch_{stopping.best_epoch:03d}.npz",
                        folder / "validation_predictions.npz")
        atomic_json(folder / "history.json", history)
    for epoch in range(start_epoch, args.epochs + 1):
        if stopping.should_stop:
            break
        check_deadline(args)
        started = time.perf_counter()
        model.train()
        loss_total, samples, order_hash = 0.0, 0, hashlib.sha256()
        for step, (x, y, index) in enumerate(train_loader):
            check_deadline(args)
            seed_all(step_seed(args.seed, epoch, step))
            x = x.to(args.device, non_blocking=True)
            y = y.to(args.device, dtype=torch.float32, non_blocking=True)
            order_hash.update(np.asarray(index, dtype="<i8").tobytes())
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, x, y, args)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("Nonfinite gradient norm")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            n = len(y)
            samples += n
            loss_total += float(loss.detach()) * n
            if (step + 1) % args.log_every == 0:
                write_status(args, {"stage": "training", "seed": args.seed, "epoch": epoch,
                                    "step": step + 1, "steps": len(train_loader),
                                    "train_loss": loss_total / samples,
                                    "best_epoch": stopping.best_epoch,
                                    **selection_fields(args, stopping),
                                    "samples_per_second": samples / (time.perf_counter() - started)})
        prediction, validation = predict(model, val_loader, args)
        selection_value = validation[selection["validation_key"]]
        improved = stopping.update(selection_value, epoch)
        if improved:
            best_filename = f"selected_epoch_{epoch:03d}.pt"
            atomic_save(folder / best_filename, {"model": cpu_state(model), "model_metadata": metadata,
                                                 "seed": args.seed, "epoch": epoch,
                                                 "validation": validation,
                                                 "selection_metric": selection["metric"],
                                                 "selection_direction": selection["direction"],
                                                 "selection_value": selection_value})
            save_predictions(folder / f"validation_epoch_{epoch:03d}.npz", prediction)
        entry = {"epoch": epoch, "train_loss": loss_total / samples,
                 "train_samples": samples, "validation": validation,
                 "best_epoch": stopping.best_epoch, **selection_fields(args, stopping),
                 "bad_epochs": stopping.bad_epochs,
                 "seconds": time.perf_counter() - started, "learning_rates": scheduler.get_last_lr(),
                 "train_order_sha256": order_hash.hexdigest()}
        history.append(entry)
        atomic_save(folder / "last.pt", {"model": cpu_state(model), "optimizer": optimizer.state_dict(),
                                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                                         "rng": rng_state(generator), "early_stopping": asdict(stopping),
                                         "selection_metric": selection["metric"],
                                         "selection_direction": selection["direction"],
                                         "selection_value": selection_fields(args, stopping)["best_validation_value"],
                                         "best_filename": best_filename, "history": history, "epoch": epoch})
        atomic_copy(folder / best_filename, folder / "best.pt")
        atomic_copy(folder / f"validation_epoch_{stopping.best_epoch:03d}.npz", folder / "validation_predictions.npz")
        atomic_json(folder / "history.json", history)
        write_status(args, {"stage": "epoch_complete", "seed": args.seed, **entry})
    if not history or best_filename is None:
        raise RuntimeError("Training produced no completed epoch")
    lock = {"seed": args.seed, "best_epoch": stopping.best_epoch,
            **selection_fields(args, stopping), "trained_epochs": history[-1]["epoch"],
            "patience": args.patience, "min_delta": args.min_delta, "max_epochs": args.epochs,
            "stop_reason": "early_stopping" if stopping.should_stop else "max_epochs",
            "checkpoint_sha256": file_hash(folder / "best.pt"),
            "selection": {"metric": selection["metric"], "direction": selection["direction"],
                          "value": selection_fields(args, stopping)["best_validation_value"],
                          "candidate_epochs": [entry["epoch"] for entry in history]},
            "locked_at_unix": time.time()}
    atomic_json(folder / "training_complete.json", lock)
    del model, optimizer, scheduler, scaler
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    return lock


def restore_model(args):
    saved = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
    model = make_model(args, pretrained=False)
    model.load_state_dict(saved["model"], strict=True)
    return model, saved

def evaluate_locked(args):
    lock = validate_training_lock(args)
    check_deadline(args)
    # First construction/access of test EEG happens only after the lock check.
    test_loader = loader(load_split(args, "test"), args)
    write_status(args, {"stage": "test_evaluation", "seed": args.seed})
    model, saved = restore_model(args)
    prediction, test_metrics = predict(model, test_loader, args)
    save_predictions(args.out / "test_predictions.npz", prediction)
    del model
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    restored, _ = restore_model(args)
    repeated, repeated_metrics = predict(restored, test_loader, args)
    difference = float(np.max(np.abs(prediction["probability"] - repeated["probability"])))
    if difference > 1e-6 or not np.array_equal(prediction["labels"], repeated["labels"]):
        raise ValueError("Restored checkpoint predictions differ")
    for key in (*METRICS, "loss"):
        if not math.isclose(test_metrics[key], repeated_metrics[key], abs_tol=1e-8, rel_tol=0):
            raise ValueError(f"Restored {key} differs")
    atomic_json(args.out / "restore_verification.json",
                {"passed": True, "best_epoch": saved["epoch"],
                 "selection_metric": lock["selection"]["metric"],
                 "selection_direction": lock["selection"]["direction"],
                 "selection_value": lock["best_validation_value"],
                 "max_probability_difference": difference, "restored_metrics": repeated_metrics})
    result = {**lock, "validation": saved["validation"], "test": test_metrics,
              "complete": True, "checkpoint_selection": selection_description(args),
              "single_run": True, "not_a_five_seed_mean": True,
              "sample_standard_deviation": None, "metric_units": "fractions [0,1]",
              "task": "10-second window classification; not seizure-event sensitivity or false alarms/hour"}
    atomic_json(args.out / "result.json", result)
    atomic_json(args.out / "summary.json", result)
    write_status(args, {"stage": "complete", "seed": args.seed, "best_epoch": lock["best_epoch"],
                        "selection_metric": lock["selection"]["metric"],
                        "selection_direction": lock["selection"]["direction"],
                        "best_validation_value": lock["best_validation_value"]})
    return result

def preflight(args, train_set):
    cuda = str(args.device).startswith("cuda")
    check_deadline(args)
    model = make_model(args, pretrained=True)
    atomic_json(args.out / "preflight_model.json", model.metadata())
    optimizer = make_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16")
    dl = loader(train_set, args, train=True, generator=torch.Generator().manual_seed(args.seed))
    model.train()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    elapsed, samples = [], 0
    batches = iter(dl)
    wall_started = None
    for step in range(args.speed_batches + args.speed_warmup_batches):
        check_deadline(args)
        if step == args.speed_warmup_batches:
            # Start before fetching the first measured batch so wall speed
            # includes memmap reads, worker waits, transfers, and updates.
            wall_started = time.perf_counter()
        try:
            x, y, _ = next(batches)
        except StopIteration:
            break
        seed_all(step_seed(args.seed, 1, step))
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = training_loss(model, x.to(args.device), y.to(args.device, dtype=torch.float32), args)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
        scaler.step(optimizer)
        scaler.update()
        if cuda:
            torch.cuda.synchronize()
        if step >= args.speed_warmup_batches:
            elapsed.append(time.perf_counter() - started)
            samples += len(y)
    if not elapsed:
        raise ValueError("Not enough preflight samples")
    wall_seconds = time.perf_counter() - wall_started
    compute_speed = samples / sum(elapsed)
    wall_speed = samples / wall_seconds
    result = {"samples_per_second": wall_speed,
                    "wall_samples_per_second": wall_speed,
                    "compute_samples_per_second": compute_speed,
                    "measured_wall_seconds": wall_seconds,
                    "measured_compute_seconds": sum(elapsed),
                    "estimated_seconds_per_training_epoch": len(train_set) / wall_speed,
                    "measured_batches": len(elapsed), "measured_samples": samples,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None}
    # Release all graphs before a later training invocation.
    del loss, x, y, model, optimizer, scaler, batches, dl
    if cuda:
        torch.cuda.empty_cache()
    value = {"passed": True, "measurement": result,
         "maximum_training_hours_excluding_validation": result["estimated_seconds_per_training_epoch"] * args.epochs / 3600}
    atomic_json(args.out / "preflight.json", value)
    print(json.dumps(value), flush=True)
    return value



def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "train", "evaluate"), default="train")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-revision", default="3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-module-dir", type=Path)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--selection-metric", choices=("validation_bce_loss", "validation_auroc"),
                        default="validation_auroc", help="Metric used for both checkpoint selection and early stopping")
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    parser.add_argument("--fused-adamw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--deadline-unix", type=float)
    parser.add_argument("--speed-batches", type=int, default=10)
    parser.add_argument("--speed-warmup-batches", type=int, default=3)
    parser.add_argument("--allow-fixture", action="store_true", help="Explicitly allow non-benchmark counts for tests")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.patience < 1 or args.min_delta < 0 or args.batch_size < 1 or args.log_every < 1:
        parser.error("Invalid training settings")
    if args.eval_batch_size < 1 or args.num_workers < 0 or args.threads < 1 or args.speed_batches < 1 or args.speed_warmup_batches < 0:
        parser.error("Invalid batch, worker or preflight settings")
    if args.lr <= 0 or args.head_lr <= 0 or args.weight_decay < 0 or args.clip_norm <= 0:
        parser.error("Invalid optimization settings")
    if not 0 <= args.warmup_epochs < args.epochs or not 0 <= args.min_lr_ratio <= 1:
        parser.error("Warmup must be shorter than training; min-lr-ratio must be in [0,1]")
    return args


def main(argv=None):
    args = parse_args(argv)
    runtime(args)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "preflight":
            preflight(args, load_split(args, "train"))
            return 0
        setup_provenance(args)
        if args.mode == "train":
            train_set, validation_set = load_split(args, "train"), load_split(args, "val")
            train_model(args, train_set, validation_set)
            del train_set, validation_set
        evaluate_locked(args)
        return 0
    except TimeoutError as error:
        write_status(args, {"stage": "budget_limit", "message": str(error), "resume_supported": True})
        return 75
    except BaseException as error:
        write_status(args, {"stage": "failed", "error_type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
