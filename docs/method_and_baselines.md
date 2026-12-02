# Modeling method and published baselines (CHB-MIT)

The companion chart is [model_ranking.html](model_ranking.html); open it in a browser.

## 1. What the local data looks like

Local copy: `~/Desktop/chb-mit-scalp-eeg-database-1.0.0` (43 GB).

- 24 cases (chb01–chb24) from 23 people: **chb21 is chb01 recorded 1.5 years later**. Keep both in the same fold.
- 686 EDF files, 142 of which contain seizures. Seizure start and end times are in `chbXX/chbXX-summary.txt`.
- Seizures per case range from 3 (chb02, chb07, chb11, chb17, chb19, chb22) to 40 (chb12), about 198 in total.
- Sampling rate is 256 Hz. Use the 18 standard bipolar channels from Shoeb & Guttag (FP1-F7 … CZ-PZ). Some cases (e.g., chb12–chb15) change montage or add channels between files.

## 2. Published results, ranked

These are event-level results: a seizure counts as detected if any alarm overlaps it.

| Rank | Model | Setting | Seizures detected | False alarms / h | Source |
|---|---|---|---|---|---|
| 1 | CNN, 22 ch (Zhao 2021; re-implemented) | Patient-specific | 97.8% | 1.25 | [EpiDeNet, Table II](https://arxiv.org/abs/2309.07135) |
| 2 | S-transform + Transformer | Patient-specific | 96.6% | 0.38 | [Zhong et al. 2024](https://www.mdpi.com/1424-8220/24/1/77) |
| 3 | SVM + filter-bank features | Patient-specific | 96% | 0.083 (median) | Shoeb & Guttag 2010 (PDF in the dataset folder) |
| 4 | Wavelet + Bi-GRU † | Patient-specific | 93.9% | 0.31 | cited in Zhong et al. |
| 5 | EpiDeNet, 4 channels | Patient-specific | 91.2% | 2.24 | [Ingolfsson et al. 2023](https://arxiv.org/abs/2309.07135) |
| 6 | Rational decomposition + LGBP † | Patient-specific | 91.1% | 0.35 | cited in Zhong et al. |
| 1 | CNN + BiLSTM on EEG images | **Cross-patient** (LOPO) | 85% | 0.80 | [Thodoroff et al. 2016](https://arxiv.org/abs/1608.00220) |
| 2 | CNN-Transformer + belief matching ‡ | **Cross-patient** (trained on TUH) | 67.8% | 0.42 | [Peh et al. 2022](https://arxiv.org/abs/2208.00025) |
| 3 | Encevis (commercial) | **Cross-patient** | 67% | 0.32 | cited in Thodoroff et al. |
| 4 | REVEAL (commercial) | **Cross-patient** | 61% | 1.38 | Shoeb & Guttag 2010 |

† These numbers are quoted secondhand in Zhong et al. 2024; check the original papers before citing.
‡ These numbers come from the arXiv HTML summary; check them against the PDF tables before citing.

**How to read this table:**

- **Compare models only within the same setting.** Patient-specific models train on the test patient's own seizures. Cross-patient models must generalize to people they've never seen, which is much harder.
- **Ignore the 98–99% "accuracy" figures common in other papers.** They're usually window-level numbers from random splits, where neighboring seconds of the same recording appear in both train and test. EpiDeNet re-ran one such model with proper leave-one-out evaluation, and its window sensitivity fell from a reported 99.81% to 82.77%. Shoeb & Guttag warn about the same leakage.
- **Your README splits by patient, so you're in the cross-patient setting.** A realistic goal is about 65–85% of seizures detected at under about 1 false alarm per hour. Beating REVEAL and Encevis would be a good result; approaching Thodoroff et al. would be very good.

## 3. Recommended method

### Data pipeline (shared by all models)
1. Parse every `*-summary.txt` file into a table: file, seizure start, seizure end.
2. Load each EDF with `mne` (or `pyedflib`), keep the 18 common bipolar channels, and skip any file that lacks them. Band-pass filter at 0.5–40 Hz and notch-filter at 60 Hz.
3. Cut 4 s windows. Use a 1 s stride for seizure periods (more positive examples) and a 4 s stride elsewhere. Label a window as seizure if at least 50% of it falls inside an annotated seizure. Write down this rule in your report.
4. Normalize each channel with a z-score using statistics from the training patients only.
5. Cross-validation: **leave-one-patient-out**, with chb01 and chb21 merged into one patient. If that's too slow, use 5–6 folds grouped by patient. Within the training patients, hold out one or two patients for early stopping and threshold tuning.
6. Class imbalance: seizures are under 1% of windows. Train on balanced mini-batches (or use a class-weighted loss), but evaluate on the full, continuous test recordings.

### Models, in order
| Step | Model | Input | Why |
|---|---|---|---|
| A | **Logistic regression** (then LightGBM/XGBoost) | Shoeb-style features: energy in 8 bands (0.5–25 Hz) × 18 channels, stacked over 3 consecutive 2 s epochs, plus line length and variance | A cheap, strong, interpretable baseline. It matches the reference paper that ships with the dataset. |
| B | **EEGNet** | Raw 18 × 1024 window (4 s at 256 Hz) | A compact CNN (a few thousand parameters) that works well with limited data. Use the standard `braindecode` or PyTorch implementation. |
| C | **CNN–Transformer ("CNN-ViT")** | Split the 4 s window into 1 s patches. A small 1D-CNN embeds each patch, then a 2–4-layer transformer encoder processes the patch sequence. Optionally use longer context (e.g., 8 × 4 s) | This is your proposed model. It's the same design family as Peh et al. and Zhong et al. Keep it small, since there are only about 200 seizures. |

### Post-processing and evaluation (needed to compare with the table above)
- Smooth the window probabilities (moving average, or k-of-n voting). EpiDeNet's 3-window majority vote cut false alarms by about 2×.
- Merge consecutive positive windows into events. Count a seizure as detected if any event overlaps it. Count every event that overlaps no seizure as a false alarm.
- Report **window-level** sensitivity, precision, F1 and AUROC, and **event-level** sensitivity, false alarms per hour and detection latency, for each held-out patient and averaged across patients.
- Plot the per-patient results. Some patients (e.g., chb12, chb13, chb15) are known to be hard, and that makes good material for the error-analysis section of your report.

### Optional extension
Fine-tune the cross-patient model on one or two seizures from the test patient, then test on the remaining seizures. This lets you compare against the patient-specific rows as well. Thodoroff et al. used this kind of transfer learning.

## 4. Sources
- Shoeb & Guttag, *Application of Machine Learning to Epileptic Seizure Detection*, ICML 2010. The PDF is included in the dataset folder.
- Thodoroff, Pineau & Lim, *Learning Robust Features using Deep Learning for Automatic Seizure Detection*, MLHC 2016 — https://arxiv.org/abs/1608.00220
- Ingolfsson et al., *EpiDeNet: An Energy-Efficient Approach to Seizure Detection for Embedded Systems*, 2023 — https://arxiv.org/abs/2309.07135
- Zhong et al., Stockwell-transform + Transformer seizure detection, Sensors 24(1):77, 2024 — https://www.mdpi.com/1424-8220/24/1/77 (check the exact title on the page)
- Peh et al., *Six-center Assessment of CNN-Transformer with Belief Matching Loss for Patient-independent Seizure Detection in EEG*, 2022 — https://arxiv.org/abs/2208.00025
- Lawhern et al., *EEGNet: A Compact Convolutional Neural Network for EEG-based Brain–Computer Interfaces*, J. Neural Eng. 2018 — https://arxiv.org/abs/1611.08024
