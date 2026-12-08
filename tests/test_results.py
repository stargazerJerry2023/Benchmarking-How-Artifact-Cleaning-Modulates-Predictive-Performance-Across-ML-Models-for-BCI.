"""Sanity checks on the saved result files the report and README read from."""
import json

import pytest

RESULT_FILES = [
    "original_pipeline_option_b_results.json",
    "improved_pipeline_option_b_results.json",
    "filterbank_pipeline_results.json",
]
TASKS = {"Hands_Left_vs_Right", "Fists_vs_Feet"}


@pytest.mark.parametrize("name", RESULT_FILES)
def test_result_file_is_well_formed(root, name):
    data = json.loads((root / name).read_text())
    assert set(data) == TASKS
    for task, conditions in data.items():
        assert conditions, f"{name}: {task} has no conditions"
        for cond, row in conditions.items():
            assert 0 <= row["mean"] <= 100
            assert row["std"] >= 0
            assert row["total_subjects"] == 105  # 109 minus the 4 excluded subjects
            assert 0 <= row["above_50_count"] <= row["total_subjects"]
            if "above_80_count" in row:
                assert row["above_80_count"] <= row["above_50_count"]


def test_bandpass_beats_raw_in_baseline(root):
    data = json.loads((root / RESULT_FILES[0]).read_text())
    for task in TASKS:
        assert data[task]["State 3 (Butterworth 8-30Hz)"]["mean"] > data[task]["State 0 (Raw Baseline)"]["mean"]
