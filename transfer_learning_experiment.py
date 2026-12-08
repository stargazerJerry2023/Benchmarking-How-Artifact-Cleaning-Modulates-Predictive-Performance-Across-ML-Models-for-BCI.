"""
Pushing toward 80%: cross-subject transfer learning with Euclidean alignment.

Why this should help
--------------------
Our per-subject models only get ~36 training trials per fold, which is the
main bottleneck (see README section 9). The literature gets past it by
*borrowing trials from other subjects*:

  * He & Wu (2020), "Transfer learning for brain-computer interfaces:
    a Euclidean space data alignment approach", IEEE TBME 67(2).
    Euclidean alignment (EA) whitens each run so its mean covariance is the
    identity. After EA, different people's data live in the same space,
    so they can be pooled.
  * Zanini et al. (2018), "Transfer learning: a Riemannian geometry framework
    with applications to BCIs", IEEE TBME 65(5). Re-centring covariances at
    the identity, then tangent space, then a classifier trained across subjects.
  * Deep-learning papers that reach ~80-82% on PhysioNet (Dose et al. 2018,
    Wang et al. 2020) also train on trials pooled across all subjects.

What this script does
---------------------
For every subject it builds 5-band tangent-space features at the identity
reference (valid because of EA). Then, for the SAME 5x3 cross-validation
splits used everywhere else in the project, it trains shrinkage LDA on:

  own   : the subject's own training trials only (reproduces our earlier model)
  pooled: the subject's own training trials + ALL trials of every other subject

The test trials are always the subject's own held-out imagined trials, and
no test trial is ever used for training or alignment of the training data.
NOTE: EA is computed per run on all of that run's trials (unlabelled), as in
He & Wu (2020). Labels never touch the alignment.

It also compares a 2 s window (0.5-2.5 s, as before) with a 3.5 s window
(0.5-4.0 s), and 15 vs 21 motor channels.

Run:  python transfer_learning_experiment.py          (all 105 subjects)
      python transfer_learning_experiment.py --quick  (first 10 subjects, smoke test)
Output: transfer_learning_results.json
"""
import argparse
import json

import mne
import numpy as np
from joblib import Parallel, delayed
from mne.datasets import eegbci
from mne.io import read_raw_edf
from sklearn.covariance import oas
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from advanced_signal_processing import euclidean_align
from eeg_preprocessor import EXCLUDE, SFREQ, apply_butterworth_bandpass

mne.set_log_level("WARNING")

PARADIGMS = {
    "Hands_Left_vs_Right": {"imagery": [4, 8, 12], "exec": [3, 7, 11]},
    "Fists_vs_Feet": {"imagery": [6, 10, 14], "exec": [5, 9, 13]},
}
CH15 = ["FC3", "FC1", "FCz", "FC2", "FC4",
        "C3", "C1", "Cz", "C2", "C4",
        "CP3", "CP1", "CPz", "CP2", "CP4"]
CH21 = ["FC5"] + CH15[:5] + ["FC6", "C5"] + CH15[5:10] + ["C6", "CP5"] + CH15[10:] + ["CP6"]
BANDS = [(8, 12), (12, 16), (16, 20), (20, 24), (24, 30)]
EPOCH_TMIN, EPOCH_TMAX = 0.5, 4.0
WINDOWS = {"2s": (0.5, 2.5), "3.5s": (0.5, 4.0)}
CHANNEL_SETS = {"15ch": CH15, "21ch": CH21}


# ---------------------------------------------------------------- features
def tangent_features(X):
    """X: (trials, channels, times), already EA-aligned -> log-cov upper triangle.

    After EA the mean covariance of every run is ~identity, so the identity is
    used as the shared tangent-space reference for all subjects.
    """
    n = X.shape[1]
    iu = np.triu_indices(n)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    out = np.empty((len(X), len(iu[0])))
    for i, x in enumerate(X):
        c = oas(x.T.astype(np.float64))[0]
        w, V = np.linalg.eigh(c)
        out[i] = ((V * np.log(np.maximum(w, 1e-12))) @ V.T)[iu] * scale
    return out


def run_features(band_epochs, ch_idx, t_slice):
    """band_epochs: list over bands of (trials, all_channels, times) for ONE run."""
    feats = []
    for Xb in band_epochs:
        Xr = Xb[:, ch_idx, t_slice]
        feats.append(tangent_features(euclidean_align(Xr)))
    return np.concatenate(feats, axis=1)


# ---------------------------------------------------------------- loading
def load_subject(sub, runs):
    """Returns {config: (F, y)} for one subject and run set, or None."""
    fnames = eegbci.load_data(sub, runs, update_path=False)
    per_cfg = {}
    for f in fnames:
        raw = read_raw_edf(f, preload=True, verbose=False)
        eegbci.standardize(raw)
        raw.resample(SFREQ)
        raw.pick(CH21)
        events, event_id = mne.events_from_annotations(raw, verbose=False)
        if not all(k in event_id for k in ("T1", "T2")):
            continue
        keep = {"T1": event_id["T1"], "T2": event_id["T2"]}

        band_epochs, y = [], None
        for lo, hi in BANDS:
            ep = mne.Epochs(apply_butterworth_bandpass(raw, lo, hi), events, keep,
                            tmin=EPOCH_TMIN, tmax=EPOCH_TMAX, baseline=None,
                            preload=True, verbose=False)
            if len(ep) < 4:
                break
            band_epochs.append(ep.get_data() * 1e6)
            y = (ep.events[:, -1] == keep["T2"]).astype(int)
        if len(band_epochs) != len(BANDS):
            continue

        for ch_name, chans in CHANNEL_SETS.items():
            ch_idx = [CH21.index(c) for c in chans]
            for w_name, (a, b) in WINDOWS.items():
                s0 = int(round((a - EPOCH_TMIN) * SFREQ))
                s1 = int(round((b - EPOCH_TMIN) * SFREQ))
                F = run_features(band_epochs, ch_idx, slice(s0, s1))
                per_cfg.setdefault(f"{ch_name}_{w_name}", []).append((F, y))

    if not per_cfg:
        return None
    return {k: (np.concatenate([F for F, _ in v]), np.concatenate([y for _, y in v]))
            for k, v in per_cfg.items()}


def load_all(sub, paradigm):
    try:
        imag = load_subject(sub, paradigm["imagery"])
        exe = load_subject(sub, paradigm["exec"])
        if imag is None:
            return None
        return sub, imag, exe
    except Exception as e:  # missing file, bad annotation, ...
        print(f"Subject {sub} failed: {e}")
        return None


# ---------------------------------------------------------------- evaluation
def make_model():
    return Pipeline([("scale", StandardScaler()),
                     ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])


POOLED_SHRINKAGE = 0.1  # fixed shrinkage toward the diagonal for the pooled LDA


def class_stats(F, y):
    """Sufficient statistics for LDA: count, sum and sum of outer products per class."""
    return np.array([[(y == c).sum(), F[y == c].sum(0), F[y == c].T @ F[y == c]]
                     for c in (0, 1)], dtype=object)


def lda_from_stats(st):
    """Two-class shrinkage LDA from summed statistics -> (w, b)."""
    n = np.array([st[c][0] for c in (0, 1)], dtype=float)
    mu = [st[c][1] / n[c] for c in (0, 1)]
    W = sum(st[c][2] - n[c] * np.outer(mu[c], mu[c]) for c in (0, 1)) / (n.sum() - 2)
    d = np.sqrt(np.maximum(np.diag(W), 1e-12))
    R = W / np.outer(d, d)                                   # work on the correlation scale
    R = (1 - POOLED_SHRINKAGE) * R + POOLED_SHRINKAGE * np.eye(len(d))
    w = np.linalg.solve(R, (mu[1] - mu[0]) / d) / d
    b = -w @ (mu[0] + mu[1]) / 2 + np.log(n[1] / n[0])
    return w, b


def _own_subject(own, extra):
    """Per-subject model (sklearn shrinkage LDA), same as the earlier pipelines."""
    Fi, yi = own
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    accs = []
    for tr, te in cv.split(Fi, yi):
        Xtr, ytr = Fi[tr], yi[tr]
        if extra is not None:
            Xtr, ytr = np.concatenate([Xtr, extra[0]]), np.concatenate([ytr, extra[1]])
        accs.append((make_model().fit(Xtr, ytr).predict(Fi[te]) == yi[te]).mean())
    return 100 * np.mean(accs)


def evaluate(data, cfg, use_exec, pooled):
    """data: list of (sub, imag_dict, exec_dict). Returns per-subject accuracies (%).

    Same 5x3 CV splits on each subject's own imagined trials as the rest of
    the project. 'pooled' adds every OTHER subject's trials to training.
    """
    def own_extra(entry):
        _, _, exe = entry
        if use_exec and exe is not None and cfg in exe:
            return exe[cfg]
        return None

    if pooled:
        # statistics of everything each subject could contribute to someone else
        contrib = []
        for e in data:
            F, y = e[1][cfg]
            ex = own_extra(e)
            if ex is not None:
                F, y = np.concatenate([F, ex[0]]), np.concatenate([y, ex[1]])
            contrib.append(class_stats(F, y))
        total = sum(contrib)

    if not pooled:
        # own-only models are independent per subject -> run them in parallel
        return np.array(Parallel(n_jobs=-1)(
            delayed(_own_subject)(entry[1][cfg], own_extra(entry)) for entry in data))

    accs = []
    for i, entry in enumerate(data):
        Fi, yi = entry[1][cfg]
        ex = own_extra(entry)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
        fold_acc = []
        for tr, te in cv.split(Fi, yi):
            st = total - contrib[i] + class_stats(Fi[tr], yi[tr])
            if ex is not None:
                st = st + class_stats(*ex)
            w, b = lda_from_stats(st)
            pred = (Fi[te] @ w + b > 0).astype(int)
            fold_acc.append((pred == yi[te]).mean())
        accs.append(100 * np.mean(fold_acc))
    return np.array(accs)


def summarize(sc):
    return {"mean": float(sc.mean()), "std": float(sc.std()), "median": float(np.median(sc)),
            "above_50_count": int((sc >= 50).sum()), "above_80_count": int((sc >= 80).sum()),
            "total_subjects": int(len(sc))}


def main(quick=False):
    subjects = [s for s in range(1, 110) if s not in EXCLUDE]
    if quick:
        subjects = subjects[:10]
    results = {}
    for pname, paradigm in PARADIGMS.items():
        print(f"\n=== {pname} ===")
        loaded = Parallel(n_jobs=-1)(delayed(load_all)(s, paradigm) for s in subjects)
        data = [d for d in loaded if d is not None]
        print(f"Loaded {len(data)}/{len(subjects)} subjects")
        use_exec = pname == "Fists_vs_Feet"
        results[pname] = {}
        for cfg in [f"{c}_{w}" for c in CHANNEL_SETS for w in WINDOWS]:
            for pooled in (False, True):
                name = f"{'pooled' if pooled else 'own'} | {cfg}"
                sc = evaluate(data, cfg, use_exec, pooled)
                results[pname][name] = summarize(sc)
                r = results[pname][name]
                print(f"{name:<22} mean {r['mean']:5.1f}%  median {r['median']:5.1f}%  "
                      f">=80%: {r['above_80_count']}/{r['total_subjects']}", flush=True)
    out = "transfer_learning_results_quick.json" if quick else "transfer_learning_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="first 10 subjects only")
    main(ap.parse_args().quick)
