"""Tests for the cleaning filters in eeg_preprocessor.py (no PhysioNet download needed)."""
import mne
import numpy as np
import pytest

from eeg_preprocessor import (
    EXCLUDE,
    FILTER_MODES,
    SFREQ,
    apply_butterworth_bandpass,
    apply_notch_filter,
)


def make_raw(freqs, seconds=10.0, n_channels=3):
    """A fake recording that is a sum of pure sine waves at the given frequencies."""
    t = np.arange(int(seconds * SFREQ)) / SFREQ
    signal = sum(np.sin(2 * np.pi * f * t) for f in freqs) * 1e-5  # ~10 microvolts
    data = np.tile(signal, (n_channels, 1))
    info = mne.create_info(["C3", "Cz", "C4"][:n_channels], SFREQ, ch_types="eeg")
    return mne.io.RawArray(data, info, verbose=False)


def amplitude_at(raw, freq):
    """Amplitude of the spectrum at one frequency, measured on the middle of channel 0."""
    x = raw.get_data()[0]
    x = x[len(x) // 4: -len(x) // 4]  # skip filter edge effects
    spectrum = np.abs(np.fft.rfft(x)) / len(x)
    freqs = np.fft.rfftfreq(len(x), 1 / SFREQ)
    return spectrum[np.argmin(np.abs(freqs - freq))]


def test_constants():
    assert SFREQ == 160.0
    # Subjects 88, 92, 100 have known timing problems in PhysioNet; 104 is malformed.
    assert {88, 92, 100, 104} == set(EXCLUDE)


def test_notch_removes_60hz_and_keeps_10hz():
    raw = make_raw([10, 60])
    out = apply_notch_filter(raw)
    assert amplitude_at(out, 60) < 0.05 * amplitude_at(raw, 60)
    assert amplitude_at(out, 10) > 0.9 * amplitude_at(raw, 10)


def test_bandpass_keeps_motor_band_and_removes_outside():
    raw = make_raw([2, 12, 20, 60])
    out = apply_butterworth_bandpass(raw, 8, 30)
    # mu (12 Hz) and beta (20 Hz) survive
    assert amplitude_at(out, 12) > 0.9 * amplitude_at(raw, 12)
    assert amplitude_at(out, 20) > 0.9 * amplitude_at(raw, 20)
    # slow drift (2 Hz) and line noise (60 Hz) are removed
    assert amplitude_at(out, 2) < 0.05 * amplitude_at(raw, 2)
    assert amplitude_at(out, 60) < 0.05 * amplitude_at(raw, 60)


def test_bandpass_makes_notch_redundant():
    """Explains why 'State 5 (Combined)' equals 'State 3 (Bandpass)' in the results."""
    raw = make_raw([12, 60])
    bandpass_only = FILTER_MODES["bandpass"](raw).get_data()
    both = FILTER_MODES["both"](raw).get_data()
    mid = slice(bandpass_only.shape[1] // 4, -bandpass_only.shape[1] // 4)
    np.testing.assert_allclose(both[:, mid], bandpass_only[:, mid], atol=2e-7)


@pytest.mark.parametrize("mode", ["notch", "bandpass", "both"])
def test_filters_do_not_modify_input(mode):
    raw = make_raw([10, 60])
    before = raw.get_data().copy()
    FILTER_MODES[mode](raw)
    np.testing.assert_array_equal(raw.get_data(), before)


def test_filter_modes_cover_all_cleaning_states():
    assert set(FILTER_MODES) == {"raw", "notch", "bandpass", "both"}
