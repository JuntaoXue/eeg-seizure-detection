# EEG Seizure Detection Using Deep Learning

Class project for CSCI 6366 — Neural Networks and Deep Learning.

## Project Overview

This project investigates supervised deep-learning methods for detecting epileptic seizures in multichannel electroencephalography (EEG) recordings. We aim to classify short EEG segments as seizure or non-seizure using expert annotations and compare a simple baseline with neural-network models.

Our focus is seizure detection, not prediction before seizure onset. 

## Team Members

| Name | GitHub Username |
| --- | --- |
| Juntao Xue | [@JuntaoXue](https://github.com/JuntaoXue) |
| Mohamad Koubeissi | [@mkoubeissi](https://github.com/mkoubeissi) |

Both team members will contribute to data preparation, model development, evaluation, and the final report. 

## Dataset

We selected the **CHB-MIT Scalp EEG Database**, the alternative dataset identified in our proposal, because of Juntao is unable to access the temple university dataset for this project. It provides EEG recordings and seizure annotations for developing and evaluating seizure-detection methods.

- Original dataset source: https://physionet.org/content/chbmit/1.0.0/
- Our original proposal considered the Temple University Hospital EEG Seizure Corpus (TUSZ), subject to access and storage constraints: https://isip.piconepress.com/projects/nedc/html/tuh_eeg/

Raw EEG files are stored locally and are not included in this repository. 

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

We plan to begin with logistic regression using extracted EEG features as a baseline, then explore EEGNet and a CNN–Vision Transformer (CNN–ViT) approach. These are candidate models from our proposal.

### Evaluation

We plan to report recall, precision, and F1 score, alongside confusion matrices and learning curves. We will also evaluate seizure events and false alarms per hour, with the event-matching and postprocessing rules documented explicitly. Our analysis will examine both missed seizures and false alarms.

## Running the EEGViT pipeline

The model is EEGViT (Yang & Modesitt, KDD 2023): a temporal convolution filter bank feeding an ImageNet-pretrained ViT-Base with a depthwise patch embedding. It is adapted here to 18 bipolar channels × 4 s windows at 128 Hz. See `seizure/eegvit.py` for the exact changes. Published results to compare against are in [docs/method_and_baselines.md](docs/method_and_baselines.md) and [docs/model_ranking.html](docs/model_ranking.html).


## Planned Deliverables

- Reproducible Python scripts or notebooks for data exploration, preprocessing, training, and evaluation.
- Baseline and deep-learning model comparisons.
- Learning curves, confusion matrices, and an analysis of detection errors.
- A final report describing the methods, results, and limitations.
