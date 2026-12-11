# Benchmarking How Artifact Cleaning Modulates Predictive Performance Across ML Models for BCI

**Course:** BU CS 506 – Data Science Tools & Applications
**Group Members:** Khushi Patel, Matthew Ortega, Gerardo Vega
**Presentation video:** [![Watch the demo video](https://img.youtube.com/vi/yrDAapvpboI/0.jpg)](https://www.youtube.com/watch?v=yrDAapvpboI)
**Full report notebook:** [`Report.ipynb`](Report.ipynb)

---

## How to Build and Run this Test Set

**Supported environment:** Python 3.10–3.12 on Linux or macOS (tested in GitHub Actions on Ubuntu, Python 3.10/3.11/3.12). You will need `make` and about 2 GB of free disk space for the PhysioNet recordings. On Windows, use WSL, or run the `pip`/`python` commands below by hand.

```bash
git clone <this repo>
cd Benchmarking-How-Artifact-Cleaning-Modulates-Predictive-Performance-Across-ML-Models-for-BCI.

make install   # creates .venv and installs requirements.txt
make test      # unit tests on synthetic data (1 min, no download)
make run       # downloads PhysioNet the first time, then runs three pipelines
make report    # executes Report.ipynb: re-runs three pipelines, redraws tables and charts. Option two, (install + test + report):
make all
```

| Command | What it runs | Output |
| --- | --- | --- |
| `make baseline` | `baseline_signal_processing.py` | `original_pipeline_option_b_results.json` |
| `make single-band` | `single_band_signal_processing.py` | `improved_pipeline_option_b_results.json` |
| `make advanced` | `advanced_signal_processing.py` | `filterbank_pipeline_results.json` |
| `make report` | `Report.ipynb` | tables and `report_*.png` charts |
| `make clean` | removes `.venv` and caches | |

**About the data download:** The first run will download  electroencephalogram (EEG) data from 105 subjects into `~/mne_data`. Expect this process to be slow. The later runs reuse those files, and take less time. To make sure the splits are randomized, yet identical in reproduction through different parties, each cross-validation split utilizes `random_state=0`, so rerunning gives the same numbers.

**If you want to proceed without make use:**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
python baseline_signal_processing.py
python single_band_signal_processing.py
python advanced_signal_processing.py
```

### The Repository layout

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
**What we built, and why**

Three scripts do the work. They do not feed each other. Each one trains during cross-validation and writes its own summary. There is no later step that combines the two accuracies into one prediction.

eeg_preprocessor.py loads a recording, resamples it to 160 Hz, and can leave it raw, notch out 60 Hz, keep 8–30 Hz, or do both. Both scoring scripts import the sampling rate, the excluded subjects, and the filters from this file.

baseline_signal_processing.py is the cleaning comparison. It keeps three motor channels, C3, Cz, and C4, cuts each trial from 0.5 seconds before the cue to 2.0 seconds after it, and subtracts a baseline. It classifies with Common Spatial Patterns plus linear discriminant analysis. We chose this model because it is the standard simple benchmark for two-class motor imagery, so a gain from filtering is easy to see. It repeats that model on four versions of the signal: raw, 60 Hz notch, 8–30 Hz bandpass, and notch plus bandpass.

advanced_signal_processing.py asks a second question: once the signal is limited to the motor band, does the pattern across channels beat the three-channel benchmark? It keeps 15 channels around the motor area, cuts each trial from 0.5 to 2.5 seconds after the cue, recenters each run, and classifies a covariance pattern (tangent space) with shrinkage linear discriminant analysis. The first advanced run used one 8–30 Hz band and five models: spatial, spatial plus real-movement training, a 25 ms delay, that delay plus real-movement training, and the delay with a linear support-vector machine.

We then changed this script to the single best idea from that run. The motor band is split into five fixed bands, 8–12, 12–16, 16–20, 20–24, and 24–30 Hz, chosen before seeing the test trials. Each trial uses a shrinkage covariance. The classifier stays the spatial tangent-space model. Real-movement trials are added only for fists versus feet, because the first advanced run showed that they did not help hands.

The five models named in the proposal were not the ones we ran. Logistic regression, decision trees, XGBoost, a 1D convolutional network, and K-Means are not in the code. The finished classifiers are Common Spatial Patterns plus linear discriminant analysis, and a linear support-vector machine.



### Testing our Components 

Using fake data, we tested if each component we implemented into the code performs its intended purpose before touching real patient data.Fake EEG data is generated by adding pure sine waves at known frequencies of 2, 10 12, 20 nd 60 Hz, run it through the filter, and measure how mcuh frequency survives.  `make test` (or `pytest -q tests`) runs 20 tests to check if the data can remove the noise without damaging brain signal and if our methods impact the data negatively. None of them download data. Instead, they verify if:
- The notch filter removes 60 Hz from power-line and keeps the 10 Hz, the start of the motor signal (10-20hz)
- The 8–30 Hz bandpass keeps mu/beta (10-20Hz) motor signal but removing 2 Hz sweat/movement drift & 60 Hz line noise
- The bandpass makes the notch redundant. Tested by passing bandpass only, than with bandpass + notch and checking the outputs;
- Filters don't modify their input. Checked by saving a copy of the signal, filtering it and chekcing if the orignal is unchanged so we know one filter is not modifying the origanal
- Euclidean alignment transforms each run's mean covariance into the identity matrix. This is a means to recenter the runs so the averge patterns becomes a neutral baseline, the identiy matrix. EEG data can differ between runs because of electrode contact, sweat, and noise level so levelling it to the identity matric equalizez unrelated channels. We aligned fake trials, computed the average covariance, and then verified it equalled the identity so we know each latter step isn't built on misalignd data 
- The tangent-space features have the expected size, with and without delay embedding. This is because covaraince matricies cannot go directly into an LDA classifed that needs a flat list of numbers. Tangent converts the matrices in to vectors. The 15 channel matrix turns into 120 numbers from the 15x15 matrix. The five frequency bands should give 600 numbers. We fed in data withou a known number of channels and bands and checked the output length with a time-shifted delay embedding as well, so we catch if channels are being missed by reading a wrong size. 
- The CSP+LDA and filter-bank models score ≥90% on easily separable synthetic trials while remaining near chance on pure noise. We made the fake trials of Class=0 louder on one channel and Class =1 on to replicate how left and right imagery show up on opposing sides of the cerebral cortex. This is to verify the model can learn this pattern. We added in noise to make sure the model can differentiate and knows not to classify the noise and that it is not cheating with out test data. 
- The saved result JSON files are well formed (105 subjects, percentages in range).We opened each results .json and checked it has both tasks subjects perentates. This is to check all subjects were loaded and included in the report and the bandpass beats the raw data. 

GitHub Actions runs the same tests on every push and pull request.

### How to contribute

1. Fork the repo or create a branch, then run `make install && make test`.
2. Put shared signal-processing code in `eeg_preprocessor.py` so every pipeline uses the same filters.
3. A new pipeline should write its own `*_results.json` with the same keys (`mean`, `std`, `median`, `above_50_count`, `total_subjects`). That way `Report.ipynb` and `tests/test_results.py` can read it.
4. Add a test in `tests/` for any new transformer or filter, using synthetic data so CI stays fast.
5. Open a pull request. The CI workflow must pass.

---

## 1. Project description

Brain-computer interfaces (BCIs) are promising interventions for individuals who have lost the ability to speak or move due to illness or injury. They are being tested for treatment in Parkinson's disease, motor impairment, seizure disorders and currently used in clinical trials for ALS, paralysis, and stroke. They work by reading electrical signals from the brain and decoding them using software, then simulating action, motor, or sensory neurons to perform an action. This is how BCIs are able to translate a thought into the manipulation of a cursor or even driving a car. Because the brain activity is based on electrical synapses, we are able to modulate it as an electrical circuit. 
While we have cracked the code on how to modulate our physiology, the challenge of deciphering noisy brain signals are still a major hurdle. Roughly, 15-30% of BCSI users struggle to achieve reliable control and the signals suffer from heavy noise. These result in BCI systems confining to the laboriatory space and clinical testing, hardly making it to market for everyday use. Most of the major physiological distortions in EEG data come from physiological distortions from artifacts such as eye blinks and saccades (EOG), muscle clenching (EMG), sweating, facial/jaw clenching etc. Additionally, environmental powerline noise at 60Hz masks high-frequency neural dynamics. The problem with simply extracting these frequency bands is that some components may distort phase relationships (McFarland & Wolpaw, 2017), alter waveform morphology (Neural Engineering Monograph, 2024), and accidentally attenuate sensorimotor mu (7–13 Hz) and beta (15–30 Hz) rhythms that encode motor imagery intent (Marissens Cueva et al., 2025; McFarland & Wolpaw, 2017). 
This repository aims to identify a benchmark for signal processing by applying filters and testing the classification of data before and after treatment of each of these artifacts. We intend to utilize a Digital Signal Processing (DSP) pipeline that inputs raw EEG data from a PhysioNet dataset that reads from 64 electrodes EEG scans (64-channel). Our project establishes a systematic artifact ablation benchmarking system to evaluate how isolated artifact removal steps impact classification performance across five distinct machine learning paradigms. By quantifying the Signal-to-Noise Ratio (SNR) gain, we expect for this repository to inform better feature extraction and noise suppression to inform BCI design.



**Central Question:** How much does each cleaning step actually change classification accuracy? Once the signal is clean, how much more can a better spatial model add?


## 2. Objectives
Cleaning EEG data to eliminate leaks into the data from eyeblinks, muscle tension, sweat, and even power outlets could potentially damage useful signals. The signals we care about are between mu 8-13 Hz and beta 13-30 Hz for movement.  The goal is to evaluate a sharp way to clean the data and measure how much an elimination of each factor actually helps or harms the signal. 
For context, two-class motor imagery BCIs sit around 75-80% accuracy. On this very data set, 82.43% accuracy was reached using EEHnet on a two class task by using one model training on all the data pooled together (Wang et al., 2020). What was interesting was that about 15-30% of participants couldn’t produce readable data, a term called “BCI illiteracy” (Vidaurre & Blankertz, 2010). 
We set out to answer three questions in particular. 
### 1. Are we losing important data through “cleaning” and which steps matter the most if they are relevant? 
If we run the EEG data through four steps of cleaning while keeping the same channels, trials, train/test splits, and classifiers how does the accuracy change? The steps we remove step by step are outlined below:
- **Power-line hum (60 Hz):** In the US, electricity slips back and forth 60 times per second (60Hz). EEGs are sensitive to this electrical field. Two approaches can be made to eliminate this powerline hum. A notch filter removes only 60Hz and a bandpass filter keeps only the Hz we are interested in. In this case, motor imagery falls between 8-30Hz so we care to keep that. Our objective is to check if removing notch, bandpass, or using both results in the best accuracy using ablation. 
- **Eye blinks and eye movements:** Eyeblinks generate large voltage changes on the magnitude of 100-200 microvolts that can distort and mask the signals EEG wants to read for motor-imagery on the order of tens. Eye blinks are slow and typically around 6Hz, however, the beginning and end of a blink tend to be faster bleeding into the 8-30 Hz range of interest.  Because most of this energy is below 6 Hz, the bandpass removes most of it.The ICA is often used to separate eyeblinks but we want to test to see if this step is needed at all with the bandpass. This dataset uses electrodes that sit at C3 Cz and C4 far from the eyes so we hypothesize a bandpass should suffice. 
- **Muscle tension:** Movement from the muscles in the face, such as frowning, swallowing, and tensing the neck can stimulate the facial nerves and get picked up by the EEG. This is called EMG noise. Unlike eyeblinks, these are fast, ranging from 20Hz to 100 Hz. Because they overlap with beta rhythm ( 13-30Hz) these are difficult to differentiate. We want to test if without measuring muscle power separately, which would entail a dataset with 20-300Hz not max 80Hz, we could eliminate significant distortions through bandpass. While the bandpass filter would contain the 20-30Hz, we u- **Sweat and slow drift:** While sweating is not brain activity, the release of salty moisture could actually cause a galvanic drift that influences the skin's electrical response. Mostly below 0.5 Hz, it pushes the signal away from zero and distorts the power base. Baseline subtraction was applied in all four conditions. We measured the effect of bandpass. 
### 2. Hitting 80% on the left vs right hand?
Our goal was to reach 80% accuracy on our target because of the benchmark of BCI usability. We calculated this by averaging across all the used subjects. We intend to test different effects via stronger models, more channels, longer trial windows and borrowing data from other subjects. We also tried a second task, both fists vs both feet.


### 3. Evaluating whether shortcomings are from the method or person 
Because an average isn't as telling, we tracked the median and how many people reach 50% and 80%. This is to elucidate whether some people are BCI illiterate or if the algorithm is faulty. 


## 3. Data collection

- **Source:** [PhysioNet EEG Motor Movement/Imagery Database](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk et al., 2004):109 subjects, 64 channels, 160 Hz, 14 runs each, recorded with BCI2000.
- **Why this dataset:** it is public, large (109 people), and has both real and imagined movements. It has a standard benchmark, so we can compare against published results.
- **How it is collected in code:** every pipeline calls `mne.datasets.eegbci.load_data(subject, runs)`. This downloads the EDF files from PhysioNet on first use and caches them. That way no manual download is needed.
- **Runs used:** There are several tasks involved in the dataset.For each run, the recording labels using T1, T2, and T0(rest) to indicate teh run task the individual is performaing. Because T1/T2 could be a variety of tasks,the model scores to two tasks seperately. Left v Rigth hand taks were tested on 4, 8, 12 imagined and both fist and both feed tasks were tested on 6, 10, 14 imagined for example.The real movement data was used as extra training data and the model was tested on the imaginary data because that is what a BCI would need to pick up on. Here is a full list of the split. 

| Task | Imagined runs (tested pile) | Real-movement runs (extra training only) | (T1) |  (T2) |
| --- | --- | --- | --- | --- |
| Left vs right hand | 4, 8, 12 | 3, 7, 11 | Left fist | Right fist |
| Fists vs feet | 6, 10, 14 | 5, 9, 13 | Both fists | Both feet |

The rest (T0) is dropped. Each subject has about 45 imagined trials per task, with about 22 per class.

## 4. Data cleaning

Implemented in `eeg_preprocessor.py` and in the `load_*` functions of each pipeline:

| Step | Why | Code |
| --- | --- | --- |
| Remove subjects 88, 92, 100, 104 | Wrong timings or malformed files in PhysioNet files| `EXCLUDE` |
| Standardise channel names (C3 C4 Cz), resample to 160 Hz | Some files had inconsistent channel names. The 160 Hz resample means to highest frequency is 80z and it standarizes the number of datapoints per trial | `eegbci.standardize`, `raw.resample` |
| Skip runs without both T1 and T2, wrap each subject in try/except | Missing or partial annotations can  crash the run | `valid_keys` check |
| **60 Hz IIR notch** (Q = 30, zero-phase) | Removes electricity power-line noise | `apply_notch_filter` |
| **4th-order Butterworth bandpass 8–30 Hz** (zero-phase `sosfiltfilt`) | Keeps mu + beta, removes slow sweat/DC drift (< 8 Hz), most eye-blink energy (0.5–6 Hz), and high-frequency muscle noise | `apply_butterworth_bandpass` |
| Pre-cue baseline subtraction (−0.5 to 0 s) | Removes remaining DC offset (baseline pipeline) | `mne.Epochs(baseline=...)` |
| **Euclidean alignment** per run | Realigns each run's center so the mean spatial covariance is the identity matrix.This reduces drift between runs in electrode impedance and noise level | `euclidean_align` |
| Shrinkage covariance (OAS) | Because each person only ~36 training trials per fold (4/5 of 45) there is not a lot of data. The shrinkage helps with relying less on random chance by preventing overfitting. It blends the estimate with a default guess so strong consistent patterns pull past the default. | `sklearn.covariance.oas` |

## 5. Feature extraction

- **Baseline:** epochs from −0.5 to 2.0 s on **C3, Cz, C4**, followed by **Common Spatial Patterns (CSP)**. CSP finds two spatial filters that maximise the variance difference between classes. The features are the log-variances of the filtered signals.
- **Advanced:** epochs from 0.5 to 2.5 s after the cue on **15 channels** around the motor cortex (FC3–FC4, C3–C4, CP3–CP4). For each trial and each band, we compute the 15×15 spatial covariance matrix and project it into **tangent space** (Riemannian geometry). That gives a 120-number vector per band that describes how the channels co-vary.
- **Filter bank (final):** the same tangent-space features computed separately in five fixed sub-bands (8–12, 12–16, 16–20, 20–24, 24–30 Hz), for 600 features per trial. The bands were fixed before looking at test data.
- **Tried and dropped:** delay embedding (a 25 ms lagged copy of each channel, 465 features). It scored lower (section 7), which is likely overfitting with about 36 training trials.

## 6. Model training and evaluation

- **Classifiers:** CSP + LDA (baseline). After cleaning, we sought to choose a good classification pipeline, the advanced pipeline. We used tangent space to turn matricies into lists.This was followed by StandardScaler to rescale the features so they are sorted by utility not dominance by size. We then used Shrinkage LDA (`solver="lsqr", shrinkage="auto"`), and a linear SVM variant. Linear discriminant analysis (LDA) finds a
  single direction that best separates two classes (T1 T2). The Shrinkage component(`shrinkage="auto"`)
  keeps it from accepting patterns that only appear by chance. We tried a linear SVM in
  place of LDA, but it scored slightly lower. Because we only have 36 training trials per fold but 120-600 features we chose a simple model to avoid overfitting that could arise from complex models like XGBoost or neural networks. 

- **Evaluation:** within each subject, **5-fold stratified cross-validation repeated 3 times** (15 train/test splits, `random_state=0`, identical splits for every method). Each subject's accuracy is the mean over those 15 tests. Tables report the mean, standard deviation and median across 105 subjects, plus how many subjects scored ≥ 50% and ≥ 80%.
- **Real-movement data** was ony  is added to the training split. The test trials were always imagined movement.

## 7. Results

### 7.1 Does cleaning help? (CSP + LDA, 3 channels)

![Cleaning comparison](report_baseline_cleaning.png)

*Figure 1. Mean accuracy across 105 subjects for the baseline model (CSP + LDA on C3, Cz,
C4) after each cleaning step. Kept consistent are the cleaning changes: the model, channels, trials and splits. Blue bars show left- vs right-hand imagery and orange bars show both fists vs both feet. The dashed line marks chance (50%) and the dotted line marks our 80% target.

| Cleaning | Hands mean | Hands ≥50% | Fists/feet mean | Fists/feet ≥50% |
| --- | ---: | ---: | ---: | ---: |
| State 0 – Raw | 55.2% | 71/105 | 53.3% | 68/105 |
| State 1 – Notch 60 Hz | 55.2% | 75/105 | 53.6% | 67/105 |
| State 3 – Bandpass 8–30 Hz | **58.3%** | 79/105 | **57.7%** | 75/105 |
| State 5 – Notch + bandpass | 58.3% | 79/105 | 57.7% | 75/105 |

We found that the **bandpass is the cleaning step that matters**: +3.2 points on hands and +4.4 on fists vs feet. The notch alone does nothing, and notch + bandpass is identical to bandpass alone. We assume this is because 60 Hz is already outside the 8–30 Hz pass band. `tests/test_preprocessing.py::test_bandpass_makes_notch_redundant` confirms this.

### 7.2 Improving the cleaned signal with an advanced spatial model (15 channels, 8–30 Hz)

![Advanced models](report_advanced_models.png)

Figure 2. Mean accuracy across 105 subjects for five spatial models, using the same
8–30 Hz bandpass-cleaned signal from 15 motor-cortex channels.The Blue show left- vs
right-hand imagery and orange bars show both fists vs both feet. The dashed line marks
chance (50%) and the dotted line marks our 80% target.

| Model | Hands mean | Fists/feet mean |
| --- | ---: | ---: |
| Spatial tangent space + shrinkage LDA | **67.1%** | 72.8% |
| + real-movement training | 67.0% | **74.1%** |
| 25 ms delay embedding | 65.6% | 70.7% |
| Delay + real-movement training | 66.9% | 72.4% |
| Delay + real-movement training + linear SVM | 65.2% | 70.8% |


When we moved from 3 channels to to 15 channels
plus tangent space, it raised the accuracy by about 9 points on hands and 15 on fists vs feet. Training on real-movement trials helped fists vs feet (+1.3 points) but not hands. Delay embedding worsened the score. The SVM did not beat LDA. All bars stay below the 80% target.
### 7.3 Final model: five-band filter bank

| Task | Mean ± SD | Median | ≥50% | ≥80% | Mean of the ≥80% group |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left vs right hand | **67.8% ± 12.6** | 65.9% | 101/105 | 23/105 | 86.3% |
| Fists vs feet | **74.7% ± 15.7** | 77.8% | 96/105 | 48/105 | 89.0% |

![Accuracy steps](report_accuracy_steps.png)
              **Summary Chart**

 The cleaning alone raised accuracy by about 3–4 points. The improvements of switching from 3 channels + CSP to 15 channels + tangent space raised it by about 9–17 more. The filter bank is method that splits 8–30 Hz into five narrower bands so the model can weight each frequency range separately instead of one 8-30Hz block.Shrinkage LDA then decides what matters most.This helps identitfy and enhance the strongest motor signals per person, as a people's motor signals can have sligtht variation to their morphology. This added less than 1 point to the mean (fists-vs-feet median: 77.8%). **No condition reaches an 80% mean across all 105 subjects**, but 23 subjects (hands) and 48 subjects (fists vs feet) individually reached 80%.

## 8. How we compared to the objectives 

### 7.4 The pushing toward 80% meant longer windows, more channels, cross-subject pooling
(`transfer_learning_experiment.py`, all 105 subjects, same 5×3 CV)

After the filter bank (section 7.3), our best models reached 67.8% on hands and 74.7% on
fists vs feet, still short of the 80% target in Objective 2. 
Looking back, we saw three places our model could be working subpar to influence these resutls. These included a short time window of 2 seconds, few channels, and little training data. We tested a 3.5-second window (0.5–4.0 s).We tested whether borrowing other people's trials help. We also tested 21 channels by adding the next ring of motor-area electrodes
Secondly, pooling has its own caveates. Head shaps adn contact can make EEGs across persons look slighyl different. This means we cant plainly add each person's trials to another's. Instead, we followed a transfer-learning paper (He & Wu, 2020; Zanini et al., 2018) which used **Euclidean
alignment** to re-centre each recording so its average channel pattern becomes the same
neutral baseline across the board for everyone. After alignment, different people's trials are in a shared feature space that can be combined. While the earlier models already aligned each run, this enables us to pool it .

Now that we can pool, for every setting, we compared training on each person's individual trials with the addition of every other subject's trials, the pooled data. 


| Setting | Hands own | Hands pooled | Fists/feet own | Fists/feet pooled |
| --- | ---: | ---: | ---: | ---: |
| 15 ch, 0.5–2.5 s (reproduces sec. 7.3) | 67.0% | 65.9% | 74.8% | 69.2% |
| 15 ch, 0.5–4.0 s | 68.8% | 65.4% | 76.3% | 69.5% |
| 21 ch, 0.5–2.5 s | 67.9% | 65.6% | 75.7% | 70.2% |
| 21 ch, 0.5–4.0 s | **69.6%** | 65.6% | **76.6%** | 69.8% |

**Here were the Results of our experimentation:**

- Implementing more time into the trials (3.5 s instead of 2 s) and 21 channels is the best setting on both tasks: hands 69.6% (22/105 people ≥ 80%) and fists vs feet 76.6% (median 77.8%,48/105 people ≥ 80%), about +2 points over the filter-bank model in section 7.3.
- When we trained each person's model on their own plus everyone else's the brought down the accuracy.  Pooling other subjects lowers the mean by 1–7 points. We think this may be because in the pooled version each person's model learns from  36 of their own trials and about 9,000 trials from 104 other people. It is learning from what the average person's brain does, which distracts from an individual person's baseline. This also means our results are not directly comparable to published ~80% results on PhysioNet. We realzie those studies use deep neural networks and a a different way of counting accuracy. We did not test that setup, so we cannot say which of these differences explains their higher scores.
- No setting reaches an 80% mean however about half the subjects already exceed 80% on fists vs feet. None of our improvements (the filter bank, longer windows, more channels) changed how many people reach 80%. Instead, they only helped people who were already in the middle. The pattern fits the "BCI-inefficient" users described in the literature which was estimated 15–30% of people, whose brain signals change too little during motor imagery. We assume better cleaning is unlikely to close the gap, since the bandpass added only 3–4 points.

Our plan changed as we learned more about the data and the table below outlines those finding and adaptations. 

| Proposal | Status |
| --- | --- |
| State 0 raw, State 1 ( 60Hz) notch, State (8–30 Hz) bandpass bandpass, State 5 ( combined) | Built and evaluated on 105 subjects |
| State 2 ICA eye-blink removal | Not built. Not needed. The 8–30 Hz bandpass already removes most blink energy (0.5–6 Hz) |
| State 4 sweat / DC drift | Covered by the bandpass (< 8 Hz removed) and baseline subtraction. Not measured on its own |
| Measuring artifact power removed (µV, SNR) | We measured each cleaning step's effect on accuracy instead of on artifact power |
| Logistic regression, decision tree, XGBoost, 1D-CNN | Replaced by CSP + LDA and tangent space + shrinkage LDA / SVM | With only ~36 training trials per person per fold, complex models overfit.  |
| K-Means to find "BCI-illiterate" subjects | Replaced by counting subjects above 50% / 80% per subject. This shows low performers directly, without an extra model  |
| Fists vs feet | Added. It was not in the proposal | 
Motor channels C3, Cz, C4 | Expanded to 15, then 21 channels. Adding channels gave the largest accuracy gain in the project |
| - |  Added: second task, both fists vs both feet | To see whether our findings hold beyond left vs right hand |
| — | Added: filter bank, Euclidean alignment, real-movement training | To push accuracy toward 80% after cleaning |
| — |  Added: transfer-learning experiment (longer windows, more channels, cross-subject pooling) | To test the main ideas from the literature for closing the gap to 80% (section 7.4) |
| — |  Added: Makefile, unit tests, GitHub Actions workflow | For reproducibility and testing |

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

- **Left vs right hand: our final model performs at the level of the best per-subject methods in MOABB** (67.8% vs. 65.8–68.2). Our baseline CSP+LDA (58.3%) is lower than MOABB's CSP+LDA, likely because we used only 3 channels. MOSABB uses all. This aligns with our finding that more channels results in better scores. Also, MOABB reports ROC-AUC rather than accuracy,  they are not identical.
- Our model is a per-subject model so its difficult to compare to deep-learning papers. We recognize the reported ~80% on PhysioNet train **one model on trials pooled from all subjects** with all 64 channels. We use about 36 training trials verse their setup of about thousands. We recognize these numbers may not be the fair target.
- An interesting finding was that our fists-vs-feet result (74.7%) is below MOABB's right-hand-vs-feet (~94). We realize, the tasks differ. MOABB pairs a single hand from one set of runs with feet from another. We compare both fists vs feet within the same runs. Classes recorded in different runs can be easier to differentiate because of the non-movement characteristics of electrode contact, sweat, background noise etc. This method may be inflating cross-run comparisons. We have not tested this, but believe it to be a reasonable consideration. 

### Is 80% is out of reach for a typical  subject on this data?

1. ** Few trials per subject.** Shrinkage helped and delay embedding worsened the score. With about 45 imagined trials per task and a training fold of 36, its difficult for a model with 120–600 features to be estimated precisely from that. 

2. **The numbers align with rates of BCI inefficiency.** In research papers, 15–30% of users are BCI illerate, their brain signals cannot be read. In fact, in a substantial screening study, 40% of novices did not reach  70% control (Sannelli et al., 2019). Our per-subject spread matches this data. For hands, SD is 12.6 points, 23 subjects average 86.3%, and the rest pull the mean down.
3. **Untrained subjects with no feedback.** PhysioNet subjects followed on-screen cues (a
target on the left/right or top/bottom of the screen) and received no feedback on how
well they were doing (Schalk, 2009). Studies show that motor-imagery performance does improve with feedback training across sessions for low performers (Meng & He, 2019). It may help the subjects who pull our average down, and the fact that our dataset comes from party with no feedback, it may not be right to equate it to a dataset that does.

4. **Cleaning at large doesn't add information that isn't there.** Our results show filtering helps by only about 3–4 points. This is quite minimal compared to the larger gains come from spatial modelling, and after that the limit is the subject's own signal.

5. **Short windows.** We used 2–2.5 s of each ~4 s trial. Longer windows or the full 64 channels may add a few points.

## 10. Limitations and future work

- Artifact power was not measured directly (µV removed, SNR), and the ICA blink step was not built. Implementing these four measurements and steps could result in minor improvments through we believe it may not result in a drastic change because the bandpass covers much of its range. 
- Our result files save only summary numbers (mean, standard deviation, median and how many
subjects pass 50%), not each subject's individual score. The ≥80% count was added later, so it exists only for the filter-bank and transfer-learning runs. It would be neat to be abel to check if the same subjects were  low performers across every method This would mean saving each subjects work or keeping record of it.
- Next steps: Use all 64 channels, cross-subject or transfer learning (pooling subjects similar to deep-learning approaches in the 80% papers), measure artifact **power** before and after each filter.

## References

- Blankertz, B. et al. (2008). The Berlin Brain-Computer Interface: Accurate performance from first-session in BCI-naïve subjects. *IEEE Transactions on Biomedical Engineering*, 55(10), 2452–2462.
Chevallier, S. et al. (2024). The largest EEG-based BCI reproducibility study for open science: the MOABB benchmark. arXiv:2404.15319. Results: https://moabb.neurotechx.com/docs/paper_results.html
- Dose, H. et al. (2018). An end-to-end deep learning approach to MI-EEG signal classification for BCIs. *Expert Systems with Applications*, 114, 532–542.
- Marissens Cueva, V., Bougrain, L., Lotte, F., & Rimbert, S. (2025). Reliable predictor of BCI motor imagery performance using median nerve stimulation. *Journal of Neural Engineering*, 22(1), 016012.
- McFarland, D. J., & Wolpaw, J. R. (2017). EEG-based brain-computer interfaces. *Current Opinion in Biomedical Engineering*, 4, 194–200.
- Sannelli, C. et al. (2019). A large scale screening study with a SMR-based BCI: Categorization of BCI users and differences in their SMR activity. *PLOS ONE*, 14(1), e0207351.
- Meng, J., & He, B. (2019). Exploring training effect in 42 human subjects using a non-invasive sensorimotor rhythm based online BCI. *Frontiers in Human Neuroscience*, 13, 128.
- Schalk, G. et al. (2004). BCI2000: A general-purpose brain-computer interface system. *IEEE Trans. Biomed. Eng.*, 51(6), 1034–1043. Dataset: https://physionet.org/content/eegmmidb/1.0.0/
- Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). *PhysioNet*. https://doi.org/10.13026/C28G6P

- Wang, X. et al. (2020). An accurate EEGNet-based motor-imagery brain-computer interface for low-power edge computing. arXiv:2004.00077.
We used CLAUDE to help structure the README tables and debug our code. 