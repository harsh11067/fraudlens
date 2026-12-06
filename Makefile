# FraudLens — one command per stage. `make all` runs everything on FraudLens-Synth;
# `make ieee all-ieee` does the same on the real IEEE-CIS data (needs a Kaggle login).
PY      ?= .venv/bin/python
export PYTHONWARNINGS = ignore

.PHONY: setup data ieee train evaluate export web serve test all all-ieee clean-results

setup:            ## python venv (reuses a system torch if present; otherwise install torch for your CUDA first) + front-end deps
	python3 -m venv --system-site-packages .venv
	$(PY) -m pip install -q "numpy>=1.26" "pandas>=2" "pyarrow>=14" "scikit-learn>=1.3" scipy pyyaml fastapi "uvicorn[standard]" python-multipart pytest httpx
	$(PY) -c "import torch" || $(PY) -m pip install -q torch
	$(PY) -c "import site, os; open(os.path.join(site.getsitepackages()[0], 'fraudlens.pth'), 'w').write(os.path.abspath('src'))"
	cd web && npm install

data:             ## simulate FraudLens-Synth (if no IEEE files) and build the sealed chronological split
	@test -f data/raw/ieee/train_transaction.csv || $(PY) -m fraudlens.data.synth
	$(PY) -m fraudlens.data.build_splits

ieee:             ## download IEEE-CIS (accept the competition rules on kaggle.com first; `kaggle auth login`)
	mkdir -p data/raw/ieee
	kaggle competitions download -c ieee-fraud-detection -p data/raw/ieee
	cd data/raw/ieee && unzip -o ieee-fraud-detection.zip && rm -f ieee-fraud-detection.zip

train:            ## experiment matrix: search, V0-V4 x 5 seeds, RTD pretraining, label efficiency, sanity models
	$(PY) scripts/run_experiments.py 8

evaluate:         ## pre-register (git commit) -> ONE sealed-test run -> web export
	$(PY) -m fraudlens.evaluation.evaluate preregister
	$(PY) -m fraudlens.evaluation.evaluate test
	$(PY) -m fraudlens.evaluation.export_web

web:              ## build the front-end into web/dist (served by the API server)
	cd web && npm run build

serve:            ## http://127.0.0.1:8000  (fully offline)
	$(PY) -m fraudlens.server.app

test:
	$(PY) -m pytest -q

all: data train evaluate web test

all-ieee: clean-results ieee data train evaluate web test

clean-results:    ## remove trained models and results (keeps raw data)
	rm -rf artifacts/models artifacts/sealed artifacts/splits artifacts/selected.json data/processed \
	       reports/runs.csv reports/experiments.* reports/results.* reports/preregistration.md reports/web
