---
title: Paris 2024 Olympic Intelligence
emoji: 🏅
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: true
short_description: Olympic analytics + 4 ML models + live W&B monitoring
---

# 🏅 Paris 2024 · Olympic Intelligence Platform

End-to-end ML and analytics on the **Paris 2024 Olympic Games** dataset: a multi-tab **Gradio** app that
combines descriptive analytics with **four machine-learning models**, all tracked, versioned and
monitored with **Weights & Biases**.

| | |
|---|---|
| 📊 **Analytics** | KPIs, medal donut, standings, animated medal race, choropleth, sunburst/treemap hierarchy, athlete profile cards, semantic bio search, age/gender/height distributions, Gantt schedule, venue map |
| 🥇 **PodiumNet** | stacked ensemble (LightGBM · XGBoost · ExtraTrees · LogReg → LR meta-learner): calibrated P(medal) with live SHAP, model agreement, what-if curves, batch CSV scoring |
| 🌐 **MedalCast** | exposure-offset Poisson GBMs + bottom-up athlete signal → country medal forecasts with **conformal 80/90 % intervals** |
| 🧬 **SportMatch** | "which sport fits your body?" + nearest-neighbour athlete twins |
| 🗺️ **Archetypes** | K-Means clustering of the 45 disciplines with auto-named archetypes |
| 📡 **MLOps** | W&B experiment runs, Optuna + native W&B sweeps, dataset/model artifacts, Model Registry, live inference logging, PSI drift, user feedback, in-app monitor |
| 🤖 **API + MCP** | REST endpoints and an MCP server, so LLM agents can call the models |

![Overview](docs/screenshots/01_overview.png)

## 📚 Documentation

| File | Contents |
|---|---|
| [architecture.md](architecture.md) | system, data, ML, MLOps, app and deployment architecture |
| [experiments.md](experiments.md) | 15 experiments with full result tables, including the negative results |
| [features.md](features.md) | every feature (⭐ = beyond the brief) |
| [explore.md](explore.md) | 30-minute guided tour + video-demo script |

## 🚀 Quick start

```bash
make setup                   # conda env in .venv (Python 3.11) + requirements-dev.txt
cp .env.example .env         # fill KAGGLE_API_TOKEN, WANDB_API_KEY, WANDB_ENTITY
make data                    # Kaggle download + parquet warehouse
make experiments             # optional: re-run every experiment (≈ 25 min)
make train                   # train + register the 4 production models (≈ 70 s)
make app                     # http://localhost:7860
make test                    # 13 tests
```

Without `WANDB_API_KEY`, all runs are stored offline in `./wandb/`. Run `make sync-wandb` once a key is set.

### Environment variables (`.env`)
| Variable | Purpose |
|---|---|
| `KAGGLE_API_TOKEN` | dataset download |
| `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT` | tracking (default project `paris2024-olympics`) |
| `WANDB_MODE` | force `online` / `offline` / `disabled` |
| `GRADIO_SHARE=1` | public gradio.live link |
| `GRADIO_MCP=0` | disable the MCP server |
| `DISABLE_WANDB=1` | no W&B inference run (local JSONL logging only) |

## ☁️ Deploy to Hugging Face Spaces
1. Create a **Gradio** Space and push this repository (the front-matter above configures it).
   `artifacts/models/podiumnet.joblib` is 30 MB, so track it with Git LFS:
   `git lfs track "*.joblib" "*.parquet"`.
2. Add the Space **secrets** `WANDB_API_KEY` and `WANDB_ENTITY`.
3. The Space installs `requirements.txt` (runtime only) and runs `app.py`. Trained models and the
   processed warehouse are committed, so no Kaggle credentials are needed at runtime.

## 🧱 Project structure
```
app.py · Makefile · requirements*.txt · configs/sweep_lightgbm.yaml
src/olympics/{data, features, models, analytics, monitoring, tracking, ui}/ · services.py
scripts/{exp_medal, exp_country, exp_sport, train, sweep}.py
tests/ · artifacts/{models, reports, figures} · docs/screenshots · examples/
```

## 📈 Headline results
* Random CV inflates AUC from **0.68 to 0.88**, because teammates leak labels. Every model uses group-aware CV.
* A custom **leakage-aware target encoder** lifts XGBoost from 0.691 to **0.712** AUC.
* PodiumNet: CV AUC **0.73** / ECE **0.02**; hold-out precision@100 **0.57** (3.2× the base rate).
* MedalCast: MAE **2.54** medals per NOC. Conformal coverage **79 % / 89 %** for 80 % / 90 % targets.
* SportMatch: balanced accuracy **3.5×** chance.

## 👥 Team
* **Ouazene Abdelmohsen**
* **Daho Bachir Abderrahmen Rayan**

## 🔗 Links
* W&B project: <https://forge.coreweave.com/wandb/ouazene-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris2024-olympics>
* Live app: `http://localhost:7860` (or deploy to Render / run with `GRADIO_SHARE=1`)
* Dataset: <https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games>
