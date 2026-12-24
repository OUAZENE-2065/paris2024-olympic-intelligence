PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: setup data train experiments sweep app test lint sync-wandb clean

setup:            ## create env + install everything
	conda create -y -p .venv python=3.11 && .venv/bin/pip install -r requirements-dev.txt

data:             ## download Kaggle dataset (KAGGLE_API_TOKEN in .env) + build warehouse
	$(PY) -m olympics.data.download && $(PY) -m olympics.data.loader

experiments:      ## run every experiment suite (results -> artifacts/reports, runs -> W&B)
	$(PY) -u scripts/exp_medal.py && $(PY) -u scripts/exp_country.py && $(PY) -u scripts/exp_sport.py

train:            ## train + register the 4 production models
	$(PY) -u scripts/train.py

sweep:            ## launch a W&B Bayesian sweep (needs WANDB_API_KEY)
	wandb sweep configs/sweep_lightgbm.yaml

app:              ## run the Gradio app on :7860
	$(PY) app.py

test:
	$(PY) -m pytest -q tests

lint:
	$(PY) -m ruff check src scripts tests app.py

sync-wandb:       ## push offline runs to wandb.ai once WANDB_API_KEY is set
	.venv/bin/wandb sync --sync-all wandb/

clean:
	rm -rf catboost_info .pytest_cache .ruff_cache
