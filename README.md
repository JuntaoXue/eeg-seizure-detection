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

## Planned Deliverables

- Reproducible Python scripts or notebooks for data exploration, preprocessing, training, and evaluation.
- Baseline and deep-learning model comparisons.
- Learning curves, confusion matrices, and an analysis of detection errors.
- A final report describing the methods, results, and limitations.
