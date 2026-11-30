"""
PhysioNet EEGBCI Baseline Pipeline (Separate Paradigm Evaluation)
Evaluates baseline CSP + LDA separately on:
  - Left vs. Right Hands ([4, 8, 12])
  - Fists vs. Feet ([6, 10, 14])
across all preprocessing states with 5x3 Repeated Stratified K-Fold cross-validation.
"""
from joblib import Parallel, delayed
import mne
from mne.datasets import eegbci
from mne.io import read_raw_edf
from mne.decoding import CSP
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import RepeatedStratifiedKFold
import numpy as np
import json

from testPhysioNetPrep import FILTER_MODES, SFREQ, EXCLUDE

mne.set_log_level("WARNING")

SUBJECTS = range(1, 110)

# Task Paradigms (Option B: Separate Binary Evaluations)
PARADIGMS = {
    "Hands_Left_vs_Right": [4, 8, 12],
    "Fists_vs_Feet": [6, 10, 14],
}

MOTOR_CHANNELS = ['C3', 'Cz', 'C4'] 
TMIN, TMAX = -0.5, 2.0             
BASELINE = (-0.5, 0)               

STATES = [
    ("State 0 (Raw Baseline)", "raw"),
    ("State 1 (Notch 60Hz)", "notch"),
    ("State 3 (Butterworth 8-30Hz)", "bandpass"),
    ("State 5 (Combined DSP)", "both"),
]


def load_subject_original(sub, runs, mode):
    """Safely loads, filters, epochs, and returns binary (X, y) arrays for a single paradigm."""
    try:
        fnames = eegbci.load_data(sub, runs, update_path=False)
        X_runs, y_runs = [], []

        for f in fnames:
            raw = read_raw_edf(f, preload=True, verbose=False)
            eegbci.standardize(raw)
            raw.resample(SFREQ)
            raw = FILTER_MODES[mode](raw)

            events, event_id = mne.events_from_annotations(raw, verbose=False)
            
            # Binary check for T1 and T2 within this specific task paradigm run
            valid_keys = [k for k in ("T1", "T2") if k in event_id]
            if len(valid_keys) < 2:
                continue
                
            keep = {k: event_id[k] for k in valid_keys}
            
            epochs = mne.Epochs(
                raw, events, keep, tmin=TMIN, tmax=TMAX,
                baseline=BASELINE, preload=True, verbose=False
            )
            if len(epochs) == 0:
                continue
                
            epochs.pick(MOTOR_CHANNELS)

            X_runs.append(epochs.get_data())
            # Strict binary label mapping (T1 -> 0, T2 -> 1)
            labels = np.array([list(keep.keys()).index(next(k for k, v in keep.items() if v == ev[-1])) for ev in epochs.events])
            y_runs.append(labels)

        if not X_runs:
            return None

        return np.concatenate(X_runs), np.concatenate(y_runs)
    except Exception as e:
        print(f"Subject {sub} failed: {e}")
        return None


def score_subject_original(X, y):
    """Trains a baseline CSP + LDA model and evaluates accuracy via cross-validation."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    
    # CSP n_components needs to match channel count constraint (max channel count - 1 or default 2)
    n_comp = min(2, X.shape[1] - 1) if X.shape[1] > 1 else 1
    
    clf = Pipeline([
        ("csp", CSP(n_components=n_comp, reg=None, log=True, norm_trace=False)),
        ("lda", LinearDiscriminantAnalysis()),
    ])

    accs = []
    for tr, te in cv.split(X, y):
        m = clf.fit(X[tr], y[tr])
        accs.append((m.predict(X[te]) == y[te]).mean())

    return np.mean(accs)


if __name__ == "__main__":
    subs = [s for s in SUBJECTS if s not in EXCLUDE]
    print("Running Original Pipeline (Separate Paradigm Evaluation - Option B)")

    final_summary = {}

    for paradigm_name, runs in PARADIGMS.items():
        print()
        print(f"Evaluating Paradigm: {paradigm_name} (Runs {runs})")
        print()

        paradigm_summary = {}

        for state_name, mode in STATES:
            loaded = Parallel(n_jobs=-1)(
                delayed(load_subject_original)(s, runs, mode) for s in subs
            )
            data = [r for r in loaded if r is not None]

            if not data:
                print(f"[{state_name}] -> No valid data loaded across subjects.")
                continue

            sc = np.array(
                Parallel(n_jobs=-1)(delayed(score_subject_original)(X, y) for X, y in data)
            )

            sc_pct = sc * 100

            resp = sc_pct[sc_pct >= 50.0] 
            resp_mean = float(resp.mean()) if len(resp) > 0 else 0.0

            paradigm_summary[state_name] = {
                "mean": float(sc_pct.mean()),
                "std": float(sc_pct.std()),
                "median": float(np.median(sc_pct)),
                "above_50_count": int((sc_pct >= 50.0).sum()),
                "total_subjects": int(len(sc_pct)),
                "responsive_mean": resp_mean
            }

            print(
                f"[{state_name}] -> All Mean: {sc_pct.mean():.2f}% (+/- {sc_pct.std():.2f}%) "
                f"| Median: {np.median(sc_pct):.2f}% "
                f"| >=50%: {(sc_pct >= 50.0).sum()}/{len(sc_pct)}"
            )

        final_summary[paradigm_name] = paradigm_summary

    with open("original_pipeline_option_b_results.json", "w") as f:
        json.dump(final_summary, f, indent=4)
    print("\nSaved benchmark results to 'original_pipeline_option_b_results.json'")

    print("\nBenchmark Complete")

