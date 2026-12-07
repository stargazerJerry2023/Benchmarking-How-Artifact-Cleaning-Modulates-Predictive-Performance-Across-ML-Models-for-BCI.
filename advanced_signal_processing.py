"""
PhysioNet EEGBCI filter-bank evaluation:
  - Left vs. Right Hands, imagery runs [4, 8, 12]
  - Fists vs. Feet, imagery runs [6, 10, 14], with executed runs [5, 9, 13] added to training
  - Five fixed bands, shrinkage covariance, spatial tangent space, shrinkage LDA
"""
from joblib import Parallel, delayed
import mne
from mne.datasets import eegbci
from mne.io import read_raw_edf
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import oas
from sklearn.model_selection import RepeatedStratifiedKFold
import numpy as np
import json

from eeg_preprocessor import apply_butterworth_bandpass, SFREQ, EXCLUDE

mne.set_log_level("WARNING")

# SEPARATE TASKS)
SUBJECTS = range(1, 110)

# Task Paradigms
PARADIGMS = {
    "Hands_Left_vs_Right": {
        "imagery": [4, 8, 12],
        "exec": [3, 7, 11]
    },
    "Fists_vs_Feet": {
        "imagery": [6, 10, 14],
        "exec": [5, 9, 13]
    }
}

CHANNELS = [                   
    'FC3', 'FC1', 'FCz', 'FC2', 'FC4',
    'C3', 'C1', 'Cz', 'C2', 'C4',
    'CP3', 'CP1', 'CPz', 'CP2', 'CP4'
]
TMIN, TMAX = 0.5, 2.5
BANDS = [(8, 12), (12, 16), (16, 20), (20, 24), (24, 30)]
BAND_IDX = tuple(range(len(BANDS)))
MODEL_NAME = "Filter-bank spatial TS + shrink LDA"


def euclidean_align(X_run):
    """Re-centers run trials so mean spatial covariance equals Identity."""
    covs = np.array([np.cov(x) for x in X_run])
    R_mean = covs.mean(axis=0)
    w, V = np.linalg.eigh(R_mean)
    R_inv_sqrt = (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T
    return np.einsum('ij,njt->nit', R_inv_sqrt, X_run)


def load_runs(sub, runs, align=True):
    """Safely loads runs, handling missing annotations without crashing."""
    fnames = eegbci.load_data(sub, runs, update_path=False)
    X_runs, y_runs = [], []

    for f in fnames:
        raw = read_raw_edf(f, preload=True, verbose=False)
        eegbci.standardize(raw)
        raw.resample(SFREQ)
        raw.pick(CHANNELS)

        events, event_id = mne.events_from_annotations(raw, verbose=False)
        
        # Binary check for T1 and T2 within this specific task paradigm run
        valid_keys = [k for k in ("T1", "T2") if k in event_id]
        if len(valid_keys) < 2:
            continue
            
        keep = {k: event_id[k] for k in valid_keys}

        band_data = []
        for lo, hi in BANDS:
            r = apply_butterworth_bandpass(raw, lo, hi)
            ep = mne.Epochs(
                r, events, keep, tmin=TMIN, tmax=TMAX,
                baseline=None, preload=True, verbose=False
            )
            if len(ep) == 0:
                continue
            X_band = ep.get_data() * 1e6
            if align:
                X_band = euclidean_align(X_band)
            band_data.append(X_band)

        if not band_data:
            continue

        X_runs.append(np.stack(band_data, axis=1).astype(np.float32))
        
        # Strict binary label mapping (T1 -> 0, T2 -> 1)
        labels = np.array([list(keep.keys()).index(next(k for k, v in keep.items() if v == ev[-1])) for ev in ep.events])
        y_runs.append(labels)

    if not X_runs:
        raise ValueError("No valid epochs found for this subject and run set.")

    return np.concatenate(X_runs), np.concatenate(y_runs)


def load_subject_paradigm(sub, imagery_runs, exec_runs, use_exec):
    try:
        Xi, yi = load_runs(sub, imagery_runs, align=True)
        if use_exec:
            Xe, ye = load_runs(sub, exec_runs, align=True)
        else:
            Xe, ye = None, None
        return Xi, yi, Xe, ye
    except Exception as e:
        print(f"Subject {sub} failed: {e}")
        return None


class SpatioTemporalTangentSpace(BaseEstimator, TransformerMixin):
    def __init__(self, band_idx=BAND_IDX, delay=0):
        self.band_idx = band_idx
        self.delay = delay

    def _embed_and_cov(self, Xb):
        covs = []
        d = self.delay
        for x in Xb:
            if d > 0:
                x_aug = np.vstack([x[:, d:], x[:, :-d]])
            else:
                x_aug = x
            c = oas(x_aug.T)[0]
            covs.append(c / np.trace(c))
        return np.stack(covs)

    @staticmethod
    def _log_euclidean_mean(C):
        logs = []
        for c in C:
            w, V = np.linalg.eigh(c)
            logs.append((V * np.log(np.maximum(w, 1e-12))) @ V.T)
        mean_log = np.mean(logs, axis=0)
        w, V = np.linalg.eigh(mean_log)
        return (V * np.exp(w)) @ V.T

    def fit(self, X, y=None):
        self.isqrts_ = []
        for b in self.band_idx:
            C = self._embed_and_cov(X[:, b].astype(np.float64))
            ref = self._log_euclidean_mean(C)
            w, V = np.linalg.eigh(ref)
            self.isqrts_.append((V / np.sqrt(np.maximum(w, 1e-12))) @ V.T)
        return self

    def transform(self, X):
        n = X.shape[2] * (2 if self.delay > 0 else 1)
        iu = np.triu_indices(n)
        scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))

        band_vecs = []
        for b, isqrt in zip(self.band_idx, self.isqrts_):
            C = self._embed_and_cov(X[:, b].astype(np.float64))
            vecs = []
            for c in C:
                M = isqrt @ c @ isqrt
                w, V = np.linalg.eigh(M)
                L = (V * np.log(np.maximum(w, 1e-12))) @ V.T
                vecs.append(L[iu] * scale)
            band_vecs.append(np.array(vecs))

        return np.concatenate(band_vecs, axis=1)


def make_filterbank_spatial():
    return Pipeline([
        ("ts", SpatioTemporalTangentSpace(BAND_IDX, delay=0)),
        ("scale", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    ])


def score_subject(Xi, yi, Xe, ye, use_exec):
    """Scores one subject. Executed trials are added to training only."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    accs = []
    for tr, te in cv.split(Xi, yi):
        Xtr, ytr = Xi[tr], yi[tr]
        if use_exec and len(np.unique(ye)) == len(np.unique(yi)):
            Xtr = np.concatenate([Xtr, Xe])
            ytr = np.concatenate([ytr, ye])
        m = make_filterbank_spatial().fit(Xtr, ytr)
        accs.append((m.predict(Xi[te]) == yi[te]).mean())
    return np.mean(accs)


if __name__ == "__main__":
    subs = [s for s in SUBJECTS if s not in EXCLUDE]
    final_summary = {}

    for paradigm_name, runs_dict in PARADIGMS.items():
        print()
        print(f"Evaluating Paradigm: {paradigm_name}")
        print()

        use_exec = paradigm_name == "Fists_vs_Feet"
        loaded = Parallel(n_jobs=-1)(
            delayed(load_subject_paradigm)(s, runs_dict["imagery"], runs_dict["exec"], use_exec)
            for s in subs
        )
        data = [r for r in loaded if r is not None]
        print(f"Loaded {len(data)}/{len(subs)} subjects for {paradigm_name}")

        if not data:
            continue
        results = Parallel(n_jobs=-1)(
            delayed(score_subject)(*d, use_exec) for d in data
        )

        sc_pct = np.array(results) * 100
        reached_80 = sc_pct[sc_pct >= 80.0]
        resp = sc_pct[sc_pct >= 50.0]
        summary = {
            "mean": float(sc_pct.mean()),
            "std": float(sc_pct.std()),
            "median": float(np.median(sc_pct)),
            "above_50_count": int((sc_pct >= 50.0).sum()),
            "above_80_count": int((sc_pct >= 80.0).sum()),
            "total_subjects": int(len(sc_pct)),
            "responsive_mean": float(resp.mean()) if len(resp) else 0.0,
            "above_80_mean": float(reached_80.mean()) if len(reached_80) else 0.0,
            "used_executed_training": use_exec,
        }
        final_summary[paradigm_name] = {MODEL_NAME: summary}

        print(
            f"[{MODEL_NAME}] -> All Mean: {sc_pct.mean():.2f}% (+/- {sc_pct.std():.2f}%) "
            f"| Median: {np.median(sc_pct):.2f}% "
            f"| >=50%: {(sc_pct >= 50.0).sum()}/{len(sc_pct)} "
            f"| >=80%: {(sc_pct >= 80.0).sum()}/{len(sc_pct)}"
        )

    with open("filterbank_pipeline_results.json", "w") as f:
        json.dump(final_summary, f, indent=4)

    print("\nSaved filter-bank results to 'filterbank_pipeline_results.json'")
    print("\nBenchmark Complete")
