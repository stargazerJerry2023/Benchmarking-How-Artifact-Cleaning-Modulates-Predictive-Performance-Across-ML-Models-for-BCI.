# Benchmarking How Artifact Cleaning Modulates Predictive Performance Across ML Models for BCI

**Course:** BU CS 506 – Data Science Tools & Applications
**Group Members:** Khushi Patel, Matthew Ortega, Gerardo Vega
**Presentation video:** _ADD YOUTUBE LINK HERE_
**Full report notebook:** [`Report.ipynb`](Report.ipynb)

---

## 0. How to build and run

**Supported environment:** Python 3.10–3.12 on Linux or macOS (tested in GitHub Actions on Ubuntu, Python 3.10/3.11/3.12). Needs `make` and about 2 GB of free disk space for the PhysioNet recordings. On Windows, use WSL, or run the `pip`/`python` commands below by hand.

```bash
git clone <this repo>
cd Benchmarking-How-Artifact-Cleaning-Modulates-Predictive-Performance-Across-ML-Models-for-BCI.

make install   # creates .venv and installs requirements.txt
make test      # unit tests on synthetic data (~1 min, no download)
make run       # downloads PhysioNet the first time, then runs all three pipelines
make report    # executes Report.ipynb: re-runs the three pipelines, then redraws tables and charts
# or simply (install + test + report):
make all
```

| Command | What it runs | Output |
| --- | --- | --- |
| `make baseline` | `baseline_signal_processing.py` | `original_pipeline_option_b_results.json` |
| `make single-band` | `single_band_signal_processing.py` | `improved_pipeline_option_b_results.json` |
| `make advanced` | `advanced_signal_processing.py` | `filterbank_pipeline_results.json` |
| `make report` | `Report.ipynb` | tables and `report_*.png` charts |
| `make clean` | removes `.venv` and caches | |

**About the data download:** the first run downloads the EEG files for 105 subjects into `~/mne_data`, which is the slow part. Later runs reuse those files and take minutes. Every cross-validation split uses `random_state=0`, so rerunning gives the same numbers.

**Without make:**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
python baseline_signal_processing.py
python single_band_signal_processing.py
python advanced_signal_processing.py
```

### Repository layout

```
eeg_preprocessor.py              shared constants + notch / Butterworth filters + data loader
baseline_signal_processing.py    cleaning comparison: raw vs notch vs bandpass vs both (CSP + LDA)
single_band_signal_processing.py 15-channel tangent-space models on one 8–30 Hz band (5 variants)
advanced_signal_processing.py    final model: 5-band filter bank + tangent space + shrinkage LDA
*_results.json                   saved results that the report reads
Report.ipynb                     full report: re-runs the pipelines, prints tables, draws figures
report_*.png                     figures used below
tests/                           pytest unit tests (run by GitHub Actions)
.github/workflows/tests.yml      CI workflow
Makefile, requirements.txt       build / install
```

### Testing

`make test` (or `pytest -q tests`) runs 18 tests. None of them download data. They check that:
- the notch filter removes 60 Hz and keeps 10 Hz, and the 8–30 Hz bandpass keeps mu/beta while removing 2 Hz drift and 60 Hz line noise;
- the bandpass makes the notch redundant, which explains why "State 5" equals "State 3" in the results;
- filters never modify their input;
- Euclidean alignment makes each run's mean covariance the identity matrix;
- the tangent-space features have the expected size, with and without delay embedding;
- the CSP+LDA and filter-bank models score ≥90% on easily separable synthetic trials and stay near chance on pure noise;
- the saved result JSON files are well formed (105 subjects, percentages in range).

GitHub Actions runs the same tests on every push and pull request.

### How to contribute

1. Fork the repo or create a branch, then run `make install && make test`.
2. Put shared signal-processing code in `eeg_preprocessor.py` so every pipeline uses the same filters.
3. A new pipeline should write its own `*_results.json` with the same keys (`mean`, `std`, `median`, `above_50_count`, `total_subjects`). That way `Report.ipynb` and `tests/test_results.py` can read it.
4. Add a test in `tests/` for any new transformer or filter, using synthetic data so CI stays fast.
5. Open a pull request. The CI workflow must pass.

---

## 1. Project description

Brain-computer interfaces (BCIs) are being tested for Parkinson's disease, motor impairment, seizure disorders and more. A motor-imagery BCI records EEG and tries to tell which movement a person is imagining. The relevant signal is the sensorimotor mu (7–13 Hz) and beta (15–30 Hz) rhythm, and EEG buries it under artifacts: eye blinks (EOG), muscle activity (EMG), sweat drift, and 60 Hz power-line noise. Cleaning has its own risk. Some filters distort phase or remove part of the mu/beta signal that encodes intent (McFarland & Wolpaw, 2017; Marissens Cueva et al., 2025).

**Question:** How much does each cleaning step actually change classification accuracy? Once the signal is clean, how much more can a better spatial model add?

## 2. Goals

- Measure the change in accuracy from each cleaning step (raw → 60 Hz notch → 8–30 Hz bandpass → both) with one fixed classifier.
- Reach **80% mean accuracy on left- vs right-hand motor imagery** across PhysioNet subjects. 50% is chance.
- Explain the subjects who do not reach the target ("BCI illiteracy", usually estimated at 15–30% of users).

## 3. Data collection

- **Source:** [PhysioNet EEG Motor Movement/Imagery Database](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk et al., 2004): 109 subjects, 64 channels, 160 Hz, 14 runs each, recorded with BCI2000.
- **Why this dataset:** it is public, large (109 people), and has both real and imagined movements. It is also a standard benchmark, so we can compare against published results (section 9).
- **How it is collected in code:** every pipeline calls `mne.datasets.eegbci.load_data(subject, runs)`. This downloads the EDF files from PhysioNet on first use and caches them. No manual download is needed.
- **Runs used:** we score two binary tasks separately. In this dataset, T1/T2 mean different things in different runs, so pooling them would mix labels.

| Task | Imagined runs (tested) | Real-movement runs (extra training only) | Class 0 (T1) | Class 1 (T2) |
| --- | --- | --- | --- | --- |
| Left vs right hand | 4, 8, 12 | 3, 7, 11 | Left fist | Right fist |
| Fists vs feet | 6, 10, 14 | 5, 9, 13 | Both fists | Both feet |

Rest (T0) is dropped. Each subject has about 45 imagined trials per task (~22 per class).

## 4. Data cleaning

Implemented in `eeg_preprocessor.py` and in the `load_*` functions of each pipeline:

| Step | Why | Code |
| --- | --- | --- |
| Exclude subjects 88, 92, 100, 104 | Known wrong timing or malformed files in PhysioNet | `EXCLUDE` |
| Standardise channel names, resample to 160 Hz | Some files use different naming conventions; makes every subject identical | `eegbci.standardize`, `raw.resample` |
| Skip runs without both T1 and T2, wrap each subject in try/except | Missing or partial annotations would otherwise crash the run or create one-class data | `valid_keys` check |
| **60 Hz IIR notch** (Q = 30, zero-phase) | Removes power-line noise | `apply_notch_filter` |
| **4th-order Butterworth bandpass 8–30 Hz** (zero-phase `sosfiltfilt`) | Keeps mu + beta, removes slow sweat/DC drift (< 8 Hz), most eye-blink energy (0.5–6 Hz), and high-frequency muscle noise | `apply_butterworth_bandpass` |
| Pre-cue baseline subtraction (−0.5 to 0 s) | Removes remaining DC offset (baseline pipeline) | `mne.Epochs(baseline=...)` |
| **Euclidean alignment** per run | Re-centres each run so the mean spatial covariance is the identity matrix. This reduces run-to-run drift in electrode impedance and noise level | `euclidean_align` |
| Shrinkage covariance (OAS) | Only ~36 training trials per fold, so raw covariances are noisy | `sklearn.covariance.oas` |

## 5. Feature extraction

- **Baseline:** epochs from −0.5 to 2.0 s on **C3, Cz, C4**, followed by **Common Spatial Patterns (CSP)**. CSP finds two spatial filters that maximise the variance difference between classes. The features are the log-variances of the filtered signals.
- **Advanced:** epochs from 0.5 to 2.5 s after the cue on **15 channels** around the motor cortex (FC3–FC4, C3–C4, CP3–CP4). For each trial and each band, we compute the 15×15 spatial covariance matrix and project it into **tangent space** (Riemannian geometry). That gives a 120-number vector per band that describes how the channels co-vary.
- **Filter bank (final):** the same tangent-space features computed separately in five fixed sub-bands (8–12, 12–16, 16–20, 20–24, 24–30 Hz), for 600 features per trial. The bands were fixed before looking at test data.
- **Tried and dropped:** delay embedding (a 25 ms lagged copy of each channel, 465 features). It scored lower (section 7), which is likely overfitting with about 36 training trials.

## 6. Model training and evaluation

- **Classifiers:** CSP + LDA (baseline). For the advanced pipelines: tangent space + StandardScaler + **shrinkage LDA** (`solver="lsqr", shrinkage="auto"`), and a linear SVM variant. Shrinkage LDA is the usual choice when there are many features and few trials.
- **Evaluation:** within each subject, **5-fold stratified cross-validation repeated 3 times** (15 train/test splits, `random_state=0`, identical splits for every method). Each subject's accuracy is the mean over those 15 tests. Tables report the mean, standard deviation and median across 105 subjects, plus how many subjects scored ≥ 50% and ≥ 80%.
- **Real-movement data** (when used) is added **only to the training split**. The test trials are always imagined movement, so nothing leaks into the test set.

## 7. Results

### 7.1 Does cleaning help? (CSP + LDA, 3 channels)

![Cleaning comparison](report_baseline_cleaning.png)

| Cleaning | Hands mean | Hands ≥50% | Fists/feet mean | Fists/feet ≥50% |
| --- | ---: | ---: | ---: | ---: |
| State 0 – Raw | 55.2% | 71/105 | 53.3% | 68/105 |
| State 1 – Notch 60 Hz | 55.2% | 75/105 | 53.6% | 67/105 |
| State 3 – Bandpass 8–30 Hz | **58.3%** | 79/105 | **57.7%** | 75/105 |
| State 5 – Notch + bandpass | 58.3% | 79/105 | 57.7% | 75/105 |

The **bandpass is the cleaning step that matters**: +3.2 points on hands and +4.4 on fists vs feet. The notch alone does nothing, and notch + bandpass is identical to bandpass alone, because 60 Hz is already outside the 8–30 Hz pass band. `tests/test_preprocessing.py::test_bandpass_makes_notch_redundant` confirms this.

### 7.2 A better spatial model on the cleaned signal (15 channels, 8–30 Hz)

![Advanced models](report_advanced_models.png)

| Model | Hands mean | Fists/feet mean |
| --- | ---: | ---: |
| Spatial tangent space + shrinkage LDA | **67.1%** | 72.8% |
| + real-movement training | 67.0% | **74.1%** |
| 25 ms delay embedding | 65.6% | 70.7% |
| Delay + real-movement training | 66.9% | 72.4% |
| Delay + real-movement training + linear SVM | 65.2% | 70.8% |

### 7.3 Final model: five-band filter bank

| Task | Mean ± SD | Median | ≥50% | ≥80% | Mean of the ≥80% group |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left vs right hand | **67.8% ± 12.6** | 65.9% | 101/105 | 23/105 | 86.3% |
| Fists vs feet | **74.7% ± 15.7** | 77.8% | 96/105 | 48/105 | 89.0% |

![Accuracy steps](report_accuracy_steps.png)

**Summary:** cleaning raised accuracy by about 3–4 points. Switching from 3 channels + CSP to 15 channels + tangent space raised it by about 9–17 more. The filter bank added less than 1 point to the mean, though it raised the fists-vs-feet median to 77.8%. **No condition reaches an 80% mean across all 105 subjects**, but 23 subjects (hands) and 48 subjects (fists vs feet) individually reach 80%.

## 8. Plan vs. what we built

### 7.4 Pushing toward 80%: longer windows, more channels, cross-subject pooling
(`transfer_learning_experiment.py`, all 105 subjects, same 5×3 CV)

Following the transfer-learning literature (He & Wu 2020; Zanini et al. 2018), each run is
Euclidean-aligned so subjects share one feature space, and we compared training on each
person's own trials ("own") with adding every other subject's trials ("pooled").

| Setting | Hands own | Hands pooled | Fists/feet own | Fists/feet pooled |
| --- | ---: | ---: | ---: | ---: |
| 15 ch, 0.5–2.5 s (reproduces sec. 7.3) | 67.0% | 65.9% | 74.8% | 69.2% |
| 15 ch, 0.5–4.0 s | 68.8% | 65.4% | 76.3% | 69.5% |
| 21 ch, 0.5–2.5 s | 67.9% | 65.6% | 75.7% | 70.2% |
| 21 ch, 0.5–4.0 s | **69.6%** | 65.6% | **76.6%** | 69.8% |

- Using more of each trial (3.5 s instead of 2 s) and 21 channels is the best setting on both
  tasks: hands 69.6% (22/105 people ≥ 80%) and fists vs feet 76.6% (median 77.8%,
  48/105 people ≥ 80%), about +2 points over the filter-bank model in section 7.3.
- Pooling other subjects lowers the mean by 1–7 points. Motor-imagery patterns differ
  enough between people that a model trained mostly on others ignores the individual.
  This is why published ~80% results from pooled deep-learning models (section 9) are a
  different setting from ours.
- No setting reaches an 80% mean. Roughly half the subjects already exceed 80% on fists vs
  feet; the gap comes from low-performing ("BCI-inefficient") subjects, not from cleaning.

| Proposal | Status |
| --- | --- |
| State 0 raw, State 1 notch, State 3 bandpass, State 5 combined | Built and evaluated on 105 subjects |
| State 2 ICA eye-blink removal | Not built. The 8–30 Hz bandpass already removes most blink energy (0.5–6 Hz) |
| State 4 sweat / DC drift | Covered by the bandpass (< 8 Hz removed) and baseline subtraction. Not measured on its own |
| Measuring artifact power removed (µV, SNR) | Not built. We report the change in accuracy, not the change in artifact power |
| Logistic regression, decision tree, XGBoost, 1D-CNN | Replaced by CSP+LDA and tangent-space+LDA/SVM, which are the standard strong baselines for small-trial motor imagery (section 9) |
| K-Means to find "BCI-illiterate" subjects | Replaced by counting subjects above 50% / 80% per subject |
| Fists vs feet | Added. It was not in the proposal |

## 9. Comparison with published results and why we did not reach 80%

### How we compare

| Study | Task / setup | Reported |
| --- | --- | --- |
| **This project** (filter bank TS + sLDA) | PhysioNet L vs R hand, per-subject 5×3 CV, 15 ch | **67.8% accuracy** |
| **This project** (CSP+LDA, bandpass) | same, 3 ch | 58.3% accuracy |
| MOABB benchmark (Chevallier et al., 2024): CSP+LDA | PhysionetMI L vs R, per-subject 5-fold, all channels | 65.8 ROC-AUC |
| MOABB: TS+SVM (best) / TS+LR | same | 68.2 / 67.3 ROC-AUC |
| MOABB: EEGNet / ShallowConvNet | same | 59.6 / 65.2 ROC-AUC |
| MOABB: TS+SVM | PhysionetMI right hand vs feet | 94.3 ROC-AUC |
| Wang et al., 2020 (EEGNet) / Dose et al. (CNN) | PhysioNet L vs R, **one model trained on all subjects**, 64 ch | 82.4% / 80.4% accuracy |

- **Left vs right hand: our final model performs at the level of the best per-subject methods in MOABB** (67.8% vs. 65.8–68.2). Our baseline CSP+LDA (58.3%) is lower than MOABB's CSP+LDA, most likely because we used only 3 channels and MOABB used all of them. This matches our own finding that more channels helped far more than cleaning did. MOABB reports ROC-AUC rather than accuracy. The two are on the same 50–100 scale for balanced two-class data, but they are not identical, so the comparison is approximate.
- Deep-learning papers that report ~80% on PhysioNet train **one model on trials pooled from all subjects** with all 64 channels. That setup gives the model thousands of training trials instead of ~36. It is a different evaluation from ours, so those numbers are not a fair target for a per-subject model.
- Our fists-vs-feet result (74.7%) is well below MOABB's right-hand-vs-feet (~94). The tasks differ: MOABB pairs a single hand from one set of runs with feet from another, while ours compares both fists vs feet within the same runs. Classes recorded in different runs can be easier to separate for reasons unrelated to the movement, which may inflate cross-run comparisons. We have not tested this.

### Why 80% is out of reach for the average subject

1. **Very few trials per subject.** About 45 imagined trials per task, so each training fold has about 36. A model with 120–600 features cannot be estimated precisely from that, which is why shrinkage helped and delay embedding (more features) hurt.
2. **BCI inefficiency is a property of the users, not the code.** In the literature, 15–30% of users cannot produce separable motor-imagery rhythms, and in a large screening study 40% of novices did not reach 70% control (Sannelli et al., 2019). Our per-subject spread matches this: hands SD is 12.6 points, 23 subjects average 86.3%, and the rest pull the mean down.
3. **Untrained subjects, one session.** PhysioNet subjects did imagery without feedback training. Most published ≥80% results come from trained users or multi-session data.
4. **Cleaning cannot add information that isn't there.** Our results show filtering helps by only about 3–4 points. The bigger gains come from spatial modelling, and after that the limit is the subject's own signal.
5. **Short windows.** We used 2–2.5 s of each ~4 s trial. Longer windows or the full 64 channels may add a few points.

## 10. Limitations and future work

- Artifact power was not measured directly (µV removed, SNR), and the ICA blink step was not built.
- The first two result files store only summary statistics, not per-subject scores, so the ≥80% count exists only for the filter-bank run.
- Next steps: all 64 channels; cross-subject or transfer learning (pooling subjects, as the ~80% deep-learning papers do); measuring artifact power before and after each filter.

## References

- Chevallier, S. et al. (2024). The largest EEG-based BCI reproducibility study for open science: the MOABB benchmark. arXiv:2404.15319. Results: https://moabb.neurotechx.com/docs/paper_results.html
- Dose, H. et al. (2018). An end-to-end deep learning approach to MI-EEG signal classification for BCIs. *Expert Systems with Applications*, 114, 532–542.
- Marissens Cueva, V., Bougrain, L., Lotte, F., & Rimbert, S. (2025). Reliable predictor of BCI motor imagery performance using median nerve stimulation. *Journal of Neural Engineering*, 22(1), 016012.
- McFarland, D. J., & Wolpaw, J. R. (2017). EEG-based brain-computer interfaces. *Current Opinion in Biomedical Engineering*, 4, 194–200.
- Sannelli, C. et al. (2019). A large scale screening study with a SMR-based BCI: Categorization of BCI users and differences in their SMR activity. *PLOS ONE*, 14(1), e0207351.
- Schalk, G. et al. (2004). BCI2000: A general-purpose brain-computer interface system. *IEEE Trans. Biomed. Eng.*, 51(6), 1034–1043. Dataset: https://physionet.org/content/eegmmidb/1.0.0/
- Wang, X. et al. (2020). An accurate EEGNet-based motor-imagery brain-computer interface for low-power edge computing. arXiv:2004.00077.
