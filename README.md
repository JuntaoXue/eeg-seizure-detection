# EEG Seizure Detection Using Deep Learning

Class project for CSCI 6366 — Neural Networks and Deep Learning.

## Project Overview

This project investigates supervised deep-learning methods for detecting epileptic seizures in multichannel electroencephalography (EEG) recordings. We aim to classify short EEG segments as seizure or non-seizure using expert annotations and compare a simple baseline with neural-network models.

Our focus is seizure detection, not prediction before seizure onset. This is an educational research project intended to explore model performance and limitations, not a system for clinical use.

## Team Members

| Name | GitHub Username |
| --- | --- |
| Juntao Xue | [@JuntaoXue](https://github.com/JuntaoXue) |
| Mohamad Koubeissi | [@mkoubeissi](https://github.com/mkoubeissi) |

Both team members will contribute to data preparation, model development, evaluation, and the final report. Specific responsibilities will be agreed upon as the project progresses.

## Dataset

We selected the **CHB-MIT Scalp EEG Database**, the alternative dataset identified in our proposal, because of its public availability and suitability for this project. It provides EEG recordings and seizure annotations for developing and evaluating seizure-detection methods.

- Original dataset source: https://physionet.org/content/chbmit/1.0.0/
- Our original proposal considered the Temple University Hospital EEG Seizure Corpus (TUSZ), subject to access and storage constraints: https://isip.piconepress.com/projects/nedc/html/tuh_eeg/

Raw EEG files are stored locally and are not included in this repository. Users should obtain the data from the official source and follow its usage and citation requirements. The exact subset used in our experiments will be documented after inspecting the available recordings.

## Initial Work and Current Status

Completed so far:

- Prepared the project proposal and defined the seizure-detection task.
- Identified candidate baseline and deep-learning approaches.
- Created the GitHub repository.
- Downloaded CHB-MIT data to local storage for initial exploration.

Data inspection, preprocessing, model training, and evaluation are planned next. No experimental results are available yet.

## Planned Approach

### Data Preparation

- Inspect EEG files, channel configurations, sampling rates, and seizure annotations.
- Select a consistent set of channels and standardize sampling rates where needed.
- Divide recordings into fixed-length windows and assign labels using seizure start and end annotations.
- Document window length, overlap, and the rule used to label windows that partially overlap a seizure.
- Keep patients separate across training, validation, and test sets to prevent data leakage.
- Fit any learned normalization parameters using training data only.
- Address class imbalance between seizure and non-seizure segments.

### Models

We plan to begin with logistic regression using extracted EEG features as a baseline, then explore EEGNet and a CNN–Vision Transformer (CNN–ViT) approach. These are candidate models from our proposal; the final selection will depend on implementation feasibility and available computing resources.

### Evaluation

We plan to report sensitivity (recall), precision, and F1 score, alongside confusion matrices and learning curves. We will also evaluate seizure events and false alarms per hour, with the event-matching and postprocessing rules documented explicitly. Our analysis will examine both missed seizures and false alarms.

## Running the EEGViT pipeline

The model is EEGViT (Yang & Modesitt, KDD 2023): a temporal convolution filter bank feeding an ImageNet-pretrained ViT-Base with a depthwise patch embedding. It is adapted here to 18 bipolar channels × 4 s windows at 128 Hz. See `seizure/eegvit.py` for the exact changes. Published results to compare against are in [docs/method_and_baselines.md](docs/method_and_baselines.md) and [docs/model_ranking.html](docs/model_ranking.html).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

1. Preprocess the raw EDF files. This writes a cache of about 16 GB to `data/cache` and takes roughly 7 minutes on an M3 Pro. Each recording is reduced to the 18 standard bipolar channels, band-pass filtered at 0.5–40 Hz, notch-filtered at 60 Hz, and resampled to 128 Hz.

```bash
.venv/bin/python -m seizure.preprocess --raw ~/Desktop/chb-mit-scalp-eeg-database-1.0.0 --out data/cache
```

2. Train and evaluate with patient-wise cross-validation. chb01 and chb21 count as one patient. The first run downloads the ViT weights (about 350 MB).

```bash
.venv/bin/python -m seizure.train_eegvit --cache data/cache --out runs/eegvit --folds 5
```

Useful options:
- `--folds 23` for leave-one-patient-out
- `--only-folds 0` to run a single fold
- `--epochs`, `--neg-ratio`, `--target-fph`
- `--no-pretrained` for a randomly initialised ViT

Outputs in `runs/eegvit/`:
- `results_per_patient.csv`: event sensitivity, false alarms per hour, latency, and window AUROC, F1, precision and recall
- `summary.json`
- per-fold training history and test predictions

**Compute cost:** ViT-Base has 86M parameters. On an Apple M3 Pro (MPS), one training step with a batch of 64 takes about 0.9 s, and inference runs at about 240 windows/s. One fold with the default settings (15 epochs, 4 non-seizure windows per seizure window) takes several hours, so a full 5-fold run is best left overnight or moved to a CUDA GPU (e.g., Colab). Lower `--epochs` or `--neg-ratio` for quicker experiments.

## Planned Deliverables

- Reproducible Python scripts or notebooks for data exploration, preprocessing, training, and evaluation.
- Baseline and deep-learning model comparisons.
- Learning curves, confusion matrices, and an analysis of detection errors.
- A final report describing the methods, results, and limitations.
