# Benchmarking artifact cleaning for motor-imagery BCI (BU CS 506)
#
#   make install   create .venv and install every dependency
#   make test      run the unit tests (no download needed, ~1 min)
#   make run       download PhysioNet (first time only) and run all three pipelines
#   make transfer  cross-subject transfer-learning experiment (pushes toward 80%)
#   make report    execute Report.ipynb (it re-runs the pipelines itself, then draws the charts)
#   make all       install + test + report
#   make clean     remove the virtual environment and caches

PYTHON ?= python3
VENV   := .venv
BIN    := $(VENV)/bin
PY     := $(BIN)/python

.PHONY: all install test run baseline single-band advanced transfer report clean

all: install test report

$(PY):
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip

install: $(PY)
	$(PY) -m pip install -r requirements.txt

test: install
	$(PY) -m pytest -q tests

baseline: install
	$(PY) baseline_signal_processing.py

single-band: install
	$(PY) single_band_signal_processing.py

advanced: install
	$(PY) advanced_signal_processing.py

transfer: install
	$(PY) transfer_learning_experiment.py

run: baseline single-band advanced

report: install
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=-1 Report.ipynb

clean:
	rm -rf $(VENV) __pycache__ tests/__pycache__ .pytest_cache
