# 🏅 Paris 2024 · Olympic Intelligence Platform — Full Documentation

> **Complete technical reference**: project overview, team & live links, architecture, data layer,
> machine-learning models, all 15 experiments, features, MLOps, visual design system, deployment,
> and verification results.

---

## 0. Project Info & Live Links

| Item | Value |
|---|---|
| **Team** | **Ouazene Abdelmohsen** & **Daho Bachir Abderrahmen Rayan** |
| **GitHub Repository** (public) | <https://github.com/OUAZENE-2065/paris2024-olympic-intelligence> |
| **Live Gradio App** (Render) | <https://paris2024-olympic-intelligence.onrender.com/> |
| **Weights & Biases Project** | <https://forge.coreweave.com/wandb/ouazene-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris2024-olympics/workspace> |
| **Dataset Source** | <https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games> |

---

## 1. System Architecture

```text
                         ┌───────────────────────────── OFFLINE (training) ─────────────────────────────┐
 Kaggle API              │                                                                              │
 (KAGGLE_API_TOKEN) ──► data/raw/*.csv ──► loader.py ──► data/processed/*.parquet  ("warehouse")       │
                         │                     │  clean · type · parse lists · geo-enrich               │
                         │                     ▼                                                         │
                         │           features/build.py ──► FeatureStore (NOC + discipline lookups)      │
                         │                     │                                                         │
                         │      ┌──────────────┼──────────────┬───────────────────┐                     │
                         │      ▼              ▼              ▼                   ▼                     │
                         │  M1 PodiumNet   M2 MedalCast   M3 SportMatch   M4 Archetypes                 │
                         │  (athlete clf)  (NOC counts)   (multiclass)    (clustering)                  │
                         │      │              │              │                   │                     │
                         │      └──── artifacts/models/*.joblib, reference.json, model_card.json ─┐     │
                         │                                                                         │     │
                         │   scripts/exp_*.py  ── 15 experiment runs ──►  W&B (runs, tables, sweep) │     │
                         │   scripts/train.py  ── dataset + model artifacts ──► W&B Model Registry ◄┘     │
                         └──────────────────────────────────────────────────────────────────────────────┘
                                                        │ joblib artifacts
                         ┌──────────────────────────── ONLINE (serving) ──────────────────────────────┐
                         │  app.py ─► olympics.ui.app (Gradio Blocks, 7 tabs, 9 AI sub-views)          │
                         │                 │                                                           │
                         │                 ▼                                                           │
                         │  services.py  (single inference layer, lazy model loading)                  │
                         │     ├─ UI callbacks          ├─ REST  /gradio_api/...                        │
                         │     └─ MCP tools (/gradio_api/mcp/) for LLM agents                          │
                         │                 │                                                           │
                         │                 ▼                                                           │
                         │  monitoring/logger.py ─► logs/inference.jsonl  +  W&B "inference" run       │
                         │        latency · inputs · outputs · 👍/👎 feedback · PSI drift               │
                         └──────────────────────────────────────────────────────────────────────────────┘
```

### Design principles
1. **One source of truth per concern.** Raw parsing lives only in `loader.py`; feature logic only in `features/build.py`; every prediction (UI, REST, MCP, batch) goes through `services.py`.
2. **Train/serve parity.** The *same* `athlete_features()` function plus a persisted `FeatureStore` builds features at training time and for a hypothetical athlete typed into the UI.
3. **Honest evaluation first.** Pre-Games features only, group-aware cross-validation, leakage-aware encoders, and an untouched 20 % group hold-out.
4. **MLOps must never break ML.** W&B helpers swallow tracking errors; with no API key everything is recorded offline under `./wandb/` and can be synced later.

### Repository layout
```text
MiniProject/
├── app.py                      # Render / HF Spaces / local entry point
├── DOCUMENTATION.md            # this consolidated technical reference
├── README.md                   # repository landing page & quick start
├── requirements.txt            # runtime deps (Gradio app)
├── requirements-dev.txt        # runtime + training, HPO, SHAP, tests, lint
├── Makefile                    # setup · data · experiments · train · app · test · sync-wandb
├── .env / .env.example         # WANDB_API_KEY, WANDB_PROJECT, WANDB_ENTITY, KAGGLE_API_TOKEN
├── configs/sweep_lightgbm.yaml # native W&B Bayesian sweep definition
├── src/olympics/
│   ├── config.py               # paths, env loading, W&B mode resolution
│   ├── data/                   # download.py · loader.py (warehouse) · geo.py (NOC/ISO3/venues)
│   ├── features/build.py       # FeatureStore, athlete_features, country_frame
│   ├── models/                 # common.py · medal.py (PodiumNet) · country.py (MedalCast) · sport.py
│   ├── analytics/charts.py     # Plotly dark-theme figures, race_frame(), global filter logic
│   ├── monitoring/logger.py    # InferenceMonitor, PSI, reference distributions
│   ├── tracking/wandb_utils.py # fault-tolerant W&B wrapper (runs, tables, artifacts, registry)
│   ├── services.py             # inference layer shared by UI / REST / MCP
│   └── ui/                     # app.py (layout + callbacks + API tools) · style.py · about.md
├── scripts/                    # exp_medal.py · exp_country.py · exp_sport.py · train.py · sweep.py
├── tests/test_core.py          # 13 unit + integration tests
├── artifacts/                  # models/ (joblib, parquet, json) · reports/ · figures/
├── data/processed/             # committed parquet warehouse (3.9 MB; no Kaggle token needed to serve)
├── docs/screenshots/           # UI screenshots
└── examples/batch_example.csv  # sample file for batch-scoring UI
```

---

## 2. Data Layer

### Source
Kaggle `piterfm/paris-2024-olympic-summer-games` (13 CSVs + 45 per-discipline result files). Processed parquet tables are committed in `data/processed/` so the app runs without Kaggle credentials.

| Table | Rows | Used for |
|---|---:|---|
| `athletes` | 11,113 | profiles, features, targets |
| `medallists` | 2,315 | per-athlete medal counts (target) |
| `medals` | 1,044 | event-level medals (analytics, NOC targets) |
| `medals_total` | 92 | official standings |
| `schedules` | 3,895 | Gantt, heatmap, venue sessions, # medal events per discipline |
| `venues` | 35 | venue map (coordinates geocoded by project) |
| `teams` / `coaches` / `technical_officials` | 1,698 / 974 / 1,021 | team membership, delegation features |
| `nocs`, `events`, `torch_route` | 224 / 329 / 73 | lookups |

### Cleaning & enrichment (`src/olympics/data/loader.py`)
- **Sentinel values:** `height == 0` (54 % of rows) and `weight == 0` (97 %) → `NaN`. Weight is unusable as a model feature; height is missing *by discipline* (not at random), captured via `height_missing`.
- **Malformed lists:** `"['Judo']"` and un-quoted `"[Athletics]"` variants both parsed by `parse_list`.
- **Derived columns:** age at opening ceremony (`2024-07-26`), primary discipline, # events, team membership (from `teams.athletes_codes`), bio completeness (share of 14 biography fields filled), medal counts, best medal, continent, and ISO-3 (custom IOC→ISO table + `pycountry_convert`).
- **Venue geocoding:** curated lat/lon for all 35 venues + alias resolver mapping 40 schedule venue strings ("La Concorde 3", "Nautical St - Flat water") to canonical venues.
- **Known source quirk (tested):** `medals.csv` contains one more Indonesian medal than `medals_total.csv`.
- Cached as parquet (`data/processed/`), loaded through an `lru_cache`d `load_warehouse()`.

---

## 3. Machine-Learning Architecture

### Four complementary models

| | Model | Question | Unit | Type |
|---|---|---|---|---|
| **M1** | **PodiumNet** | *Will this athlete win ≥ 1 medal?* | athlete (11,113) | calibrated binary classification |
| **M2** | **MedalCast** | *How many medals will this country win?* | NOC (206) | count regression + conformal intervals |
| **M3** | **SportMatch** | *Which discipline fits this body?* | athlete w/ height (5,076) | 14-class classification + retrieval |
| **M4** | **Archetypes** | *Which sports are alike?* | discipline (45) | unsupervised clustering |

M1 and M2 are **hierarchically linked**: M2 consumes the sum of country-blind M1-style probabilities as its "bottom-up" exposure.

### Feature engineering (pre-Games information only)
```text
athlete row ─┬─ intrinsic ........ gender, age, height (+missing flag), height_z / age_z vs discipline×gender norm
             ├─ participation .... n_events, n_disciplines, team member, alternate
             ├─ profile .......... bio completeness, has coach, # languages, born abroad
             ├─ NLP .............. TF-IDF(1-2 grams, 20k) of 14 bio fields → TruncatedSVD(16)
             ├─ delegation (NOC) . size, log size, # disciplines, female share, team share,
             │                     # coaches, # technical officials, mean bio richness
             ├─ structure ........ athletes in discipline, # medal events, athletes per medal event,
             │                     same-NOC teammates in discipline
             └─ encodings ........ one-hot(discipline, continent) + GroupTargetEncoder(country, discipline)
```
No results, ranks, or medal tallies are used as inputs.

### M1 — PodiumNet (stacked generalisation)
```text
             ┌──────────── tree preprocessor (NaNs kept) ─────────────┐   ┌──── linear preprocessor ────┐
 athlete ───►│  LightGBM (Optuna-tuned)        XGBoost                 │   │ ExtraTrees     LogReg        │
 features    └────────┬───────────────────────────┬────────────────────┘   └──────┬──────────────┬────────┘
                      │ out-of-fold probabilities (StratifiedGroupKFold, groups = NOC × discipline)
                      ▼
          logit(p_lgbm, p_xgb, p_et, p_lr) ──► Logistic-regression meta-learner ──► P(medal)
                                                                           │
                       outputs: calibrated probability · model agreement · TreeSHAP top-10 · base rate & lift
```
- Meta-weights on full training data (`model_card.json`): **`lightgbm` 0.627 · `logreg` 0.136 · `extra_trees` 0.073 · `xgboost` 0.057**.
- Production metrics (`model_card.json`): **ROC-AUC 0.7301 · PR-AUC 0.3547 · Log-loss 0.4219 · Brier 0.1340 · ECE 0.0205**.
- Custom **`GroupTargetEncoder`** cross-fits using `GroupKFold` on NOC×discipline groups (never sees a row's own teammates' shared labels).

### M2 — MedalCast (exposure-offset Poisson GBMs + conformal intervals)
```text
 NOC descriptors (13) ─┐
                       ├─► ExposureGBM[exposure = delegation size]  ─┐
 bottom-up exposure ───┤     log E[y] = log(r·deleg) + f_GBM(x)       ├─► mean ─► ŷ
  Σ P(medal) from a    └─► ExposureGBM[exposure = bottom-up Σp]   ───┘           │
  country-blind M1                                                               ▼
  (GroupKFold by NOC)                    split-conformal band:  ŷ ± q_α · √(ŷ+1)   (α = 80 %, 90 %)
```
- Production metrics (`model_card.json`):
  - **Total medals:** OOF MAE **2.421**, `q80 = 1.133`, `q90 = 2.068`.
  - **Gold medals:** OOF MAE **1.018**, `q80 = 0.776`, `q90 = 1.154`.

### M3 — SportMatch & M4 — Archetypes
- **SportMatch:** standardised `(height, age, gender)` + one-hot `continent` → class-balanced multinomial logistic regression across 14 disciplines (`n_train = 5,076`), plus `NearestNeighbors` returning the 8 closest real athlete twins.
- **Archetypes:** 11 discipline-level descriptors → `StandardScaler` → `K-Means (k = 5, 50 inits)` → `PCA(2)` (explained variance: `21.5 % + 17.7 %`). Auto-named centroids:
  - *Team · Youthful · Dominated*
  - *Veteran · Multi-event*
  - *Team · Mass-field*
  - *Open · Mass-field*
  - *Individual · Dominated · Niche*

### Validation protocol
| Rule | Why |
|---|---|
| 20 % **group hold-out** (StratifiedGroupKFold fold 0) | unbiased final estimate |
| 5-fold **StratifiedGroupKFold**, groups = NOC × discipline | teammates share medals — random CV inflates AUC 0.68 → 0.88 |
| Encoders fitted inside each fold, group-aware | prevents teammate target-encoding leak |
| Country model: RepeatedKFold 5×3, country-blind bottom-up | no self-scoring |
| Conformal coverage checked on a disjoint repeat | honest interval verification |
| Slice analysis (gender / continent / team vs individual) | fairness & failure-mode reporting |

---

## 4. Features

### Analytics Dashboard (4 tabs + global filter bar)
- **Global filter bar:** multiselect Countries (NOC) and Sports, medal-type checkboxes, gender filter, and one-click Reset. Dynamically updates every analytics tab.
- **Tab 1 · Overview:** 6 KPI cards (athletes, countries, sports, medals, medal events, female share), medal donut, Top-10 standings, cumulative medals timeline, **native Gradio animated medal race** (▶ Play / ⏸ Pause / ↺ Restart / Day slider + `gr.Timer` with country flags & live sorting), and filter-aware Top-50 medal table.
- **Tab 2 · Global & Continental:** dark-themed choropleth world map (total / gold / silver / bronze / medals per 100 athletes), switchable sunburst/treemap hierarchy (`Continent → Country → Sport → Medal`), continent & country comparison bars, delegation-size vs medals bubble chart.
- **Tab 3 · Athletes:** searchable athlete dropdown → glowing profile card (name, flag, initials avatar, discipline, medals, physical stats, coach, bio, PodiumNet medal probability bar), semantic TF-IDF bigram bio search over 11k biographies, age violin/box plots (by discipline or continent), gender balance per discipline, height box plots.
- **Tab 4 · Competition Arena:** daily Gantt schedule (gold medal sessions + "medal sessions only" toggle), interactive venue map (Paris zoom or France + Tahiti), sessions-per-discipline-per-day heatmap.

### AI Lab (5 sub-tabs)
- **🥇 PodiumNet:** prefill from any of 11,113 real athletes or customize inputs → calibrated `P(medal)` gauge, `gr.Label` confidence, natural-language verdict, model-agreement & latency pills, live local **TreeSHAP** bar chart, ensemble member breakdown, vectorised **what-if sensitivity curves**, **batch CSV upload/download**, and 👍/👎 feedback bound to request ID.
- **🌐 MedalCast:** total & gold medal forecasts with **80 % / 90 % conformal intervals**, delegation/coach scenario sliders (0.25×–3×), and over/under-performer chart across all NOCs.
- **🧬 SportMatch:** height/age/gender/country → top-5 best-fit disciplines with lift vs prior + 8 nearest-neighbour athlete twins.
- **🗺️ Discipline archetypes:** PCA scatter of 45 disciplines coloured by K-Means archetype + summary table.
- **😲 Upsets & insights:** biggest upsets (low pre-Games probability medallists) and biggest misses (high-probability non-medallists).

### MLOps Monitor & About
- **📡 MLOps Monitor:** live W&B mode/link, request & session KPIs, p50/p95 latency, latency scatter by endpoint, live vs training prediction histogram, **PSI drift chart** (0.1 / 0.25 thresholds, quantile bins, Laplace smoothing, `n ≥ 30`), recent requests table, 👍 rate, 10 s auto-refresh, and in-app JSON model card.
- **ℹ️ About:** team credits, data summary, model headline table, evaluation rules, live W&B link, and REST/MCP docs.

### Platform & Engineering
- **REST API + MCP server:** `medal_probability`, `country_forecast`, and `sport_match` exposed via `gr.api` and `/gradio_api/mcp/`; all internal UI events marked `api_visibility="private"`.
- **Visual design system — Dark Paris 2024 Luxury:** midnight navy canvas (`#070b14`), subtle gold (`#d4af37`/`#f5cb46`) & electric-blue (`#38bdf8`) accents, glassmorphic filter bar & cards, `Space Grotesk` + `Inter` typography, `plotly_dark` transparent charts, dark-themed choropleth & hover labels.
- **Responsible AI:** pre-Games features only, published slice weaknesses (Africa AUC 0.41, team sports 0.63, women slightly under-predicted), calibrated probabilities with uncertainty pills, no personal user data stored.

---

## 5. Experiments Summary

All raw reports live in `artifacts/reports/*.json` and are logged to W&B (`medal-experiments`, `country-experiments`, `sport-experiments`, `pipeline`).

| # | Experiment | Key result |
|---|---|---|
| E1 | Baselines | country prior alone: AUC 0.594; full LogReg: 0.684 |
| E2 | **Split leakage** | random CV AUC **0.876** vs grouped CV **0.681** (+0.195 teammate optimism) |
| E3 | Model zoo (8 models) | XGBoost 0.689 / ExtraTrees 0.696 best single; MLP worst (0.631) |
| E4 | Feature ablation | removing target encoding improved AUC (0.681 → 0.701), exposing the leak |
| E4b | **Leakage-aware TE** | `GroupTargetEncoder`: best PR-AUC/log-loss/Brier; XGBoost AUC 0.691 → **0.712** |
| E5 | Optuna HPO (60 trials) | tuned LightGBM CV AUC **0.715**, log-loss 0.432 (from 0.698 / 0.481) |
| E6 | Class imbalance | re-weighting hurts calibration without lifting ranking → unweighted |
| E7 | Stacking & calibration | stack matches best single AUC, halves ECE (0.027 → 0.015); isotonic hurts log-loss |
| E8 | Hold-out + slices | PodiumNet AUC 0.710, PR-AUC 0.383, precision@100 = **0.57** (3.2× base rate) |
| E9 | SHAP | team member (0.310), squad depth (0.294), field size (0.180), discipline TE (0.170) dominate |
| C1 | Country forecaster | exposure-offset blend: MAE **2.539**, Poisson dev. **2.308** (beats all baselines/GLMs/GBMs) |
| C2 | Conformal intervals | empirical coverage **78.6 % / 88.8 %** (Total) and **80.6 % / 87.9 %** (Gold) |
| S1 | SportMatch | balanced LR + continent: balanced acc. **0.250** (3.5× chance), macro top-3 recall **0.563** |
| K1 | Clustering | k = 5 selected: best bootstrap stability (ARI **0.52**) & DB-index elbow (1.40) |
| M1 | Live drift monitoring | PSI caught API training/serving skew (`bio_completeness` PSI 3.78 → **0.042** after fix) |

### Detailed Tables

#### E1 · Baselines
| Model | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|
| Constant prior | 0.500 | 0.181 | 0.473 | 0.148 |
| Discipline medal rate | 0.546 | 0.189 | 0.485 | — |
| Smoothed country medal rate | 0.594 | 0.241 | 0.476 | — |
| Logistic regression, all features | **0.684** | **0.293** | **0.458** | **0.144** |

#### E2 · Validation leakage: random vs grouped CV (LightGBM)
| CV scheme | ROC-AUC | PR-AUC | Log-loss |
|---|---:|---:|---:|
| StratifiedKFold (random) | 0.876 | 0.693 | 0.308 |
| StratifiedGroupKFold (NOC × discipline) | 0.681 | 0.304 | 0.510 |
| **Optimism** | **+0.195** | | |

#### E3 · Model zoo (grouped 5-fold CV, naive target encoding)
| Model | ROC-AUC | PR-AUC | Log-loss | Brier | Fit (s) |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.684 | 0.293 | 0.458 | 0.144 | 10.7 |
| Random forest | 0.680 | 0.293 | 0.448 | — | 8.4 |
| **Extra trees** | **0.696** | 0.301 | **0.441** | — | 8.8 |
| HistGradientBoosting | 0.671 | 0.291 | 0.546 | — | 17.7 |
| LightGBM (default) | 0.681 | 0.304 | 0.510 | 0.149 | 16.6 |
| **XGBoost** | 0.689 | **0.316** | 0.484 | — | 22.4 |
| CatBoost | 0.667 | 0.295 | 0.519 | — | 15.8 |
| MLP (128-64) | 0.631 | 0.266 | 0.736 | — | 22.5 |
| Soft vote (all 8) | 0.695 | 0.312 | 0.456 | — | — |

#### E4 · Feature-group ablation (LightGBM, Δ vs full)
| Variant | ROC-AUC | Δ AUC | PR-AUC |
|---|---:|---:|---:|
| Full | 0.681 | — | 0.304 |
| − target encoding | **0.701** | **+0.020** | 0.315 |
| − text (bio NLP) | 0.674 | −0.007 | 0.293 |
| − physical (age, height, z-scores, gender) | 0.681 | −0.000 | 0.309 |
| − delegation | 0.682 | +0.002 | 0.301 |
| − discipline structure | 0.673 | −0.008 | 0.290 |
| − profile | 0.680 | −0.001 | 0.305 |
| − participation (events, team, alternate) | **0.664** | **−0.017** | 0.285 |
| text only (+ categorical) | 0.602 | −0.079 | 0.232 |

#### E4b · Leakage-aware target encoding
| Model | Encoding | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---|---:|---:|---:|---:|
| LightGBM | naive | 0.687 | 0.306 | 0.508 | 0.149 |
| LightGBM | none | **0.701** | 0.315 | 0.482 | 0.147 |
| LightGBM | **group-aware** | 0.698 | **0.324** | **0.481** | **0.145** |
| LogReg | naive | **0.684** | 0.293 | 0.458 | 0.144 |
| LogReg | none | 0.673 | 0.279 | 0.458 | 0.145 |
| LogReg | **group-aware** | 0.675 | 0.290 | **0.453** | **0.143** |
| XGBoost | naive | 0.691 | 0.309 | 0.484 | 0.147 |
| XGBoost | none | 0.704 | 0.324 | 0.461 | 0.144 |
| XGBoost | **group-aware** | **0.712** | **0.334** | **0.453** | **0.141** |

#### E5 · Optuna HPO (60 trials, LightGBM)
Best params: `n_estimators=300, learning_rate=0.022, num_leaves=12, min_child_samples=54, subsample=0.65, colsample_bytree=0.35, reg_lambda=0.14, reg_alpha=0.09`.
| LightGBM | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|
| default (group TE) | 0.698 | 0.324 | 0.481 | 0.145 |
| **tuned** (5-fold) | **0.715** | **0.337** | **0.432** | **0.137** |

#### E6 · Class imbalance (18 % positives)
| Strategy | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|
| none | 0.698 | 0.324 | 0.481 | **0.145** |
| `class_weight="balanced"` | 0.698 | 0.328 | 0.486 | 0.156 |
| `scale_pos_weight = √(neg/pos)` | **0.702** | **0.329** | **0.469** | 0.145 |

#### E7 · Ensembles & calibration (nested 5-fold CV)
| Method | ROC-AUC | Log-loss | ECE |
|---|---:|---:|---:|
| tuned LightGBM alone (uncalibrated) | **0.715** | 0.432 | 0.027 |
| soft vote of 6 bases | 0.708 | 0.438 | 0.034 |
| stack: LR on 6 bases | 0.713 | 0.430 | 0.015 |
| stack: LightGBM + ExtraTrees | 0.714 | **0.429** | 0.014 |
| **stack: LightGBM + XGBoost + ExtraTrees + LogReg** (production) | 0.712 | 0.430 | 0.015 |
| stack: LightGBM + LogReg | 0.711 | 0.431 | **0.011** |
| stack: + Platt | 0.709 | 0.433 | 0.016 |
| stack: + Isotonic | 0.700 | 0.471 | 0.017 |

#### E8 · Untouched 20 % hold-out (2,226 athletes, 2,056 unseen groups)
| Model | ROC-AUC | PR-AUC | Log-loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| **PodiumNet** (production stack) | 0.710 | 0.383 | 0.426 | 0.135 | 0.033 |
| PodiumNet + isotonic | 0.707 | 0.338 | 0.426 | 0.135 | **0.020** |
| PodiumNet + Platt | 0.710 | 0.383 | 0.426 | 0.135 | 0.032 |
| tuned LightGBM alone | **0.724** | **0.402** | **0.424** | **0.134** | 0.038 |
| XGBoost | 0.710 | 0.373 | 0.444 | 0.138 | 0.051 |
| ExtraTrees | 0.679 | 0.346 | 0.440 | 0.139 | 0.043 |
| LogReg | 0.699 | 0.336 | 0.437 | 0.139 | 0.036 |

**Slice analysis (hold-out):**
| Slice | n | AUC | base rate | mean prediction |
|---|---:|---:|---:|---:|
| Female | 1,096 | 0.687 | 0.195 | 0.176 |
| Male | 1,130 | 0.734 | 0.167 | 0.168 |
| Asia | 436 | 0.747 | 0.216 | 0.189 |
| North America | 357 | 0.763 | 0.269 | 0.196 |
| Europe | 920 | 0.639 | 0.177 | 0.168 |
| South America | 164 | 0.612 | 0.122 | 0.150 |
| Oceania | 133 | 0.572 | 0.211 | 0.216 |
| **Africa** | 209 | **0.406** | **0.010** | 0.104 |
| Individual athletes | 975 | **0.793** | 0.115 | 0.119 |
| Team-event athletes | 1,251 | 0.630 | 0.233 | 0.213 |

#### E9 · Top 10 Global SHAP (mean |SHAP|, hold-out)
1. `team member` (`0.310`) · 2. `squad depth` (`0.294`) · 3. `field size` (`0.180`) · 4. `discipline TE` (`0.170`) · 5. `log delegation size` (`0.119`) · 6. `athletes per medal event` (`0.110`) · 7. `bio topic #1` (`0.099`) · 8. `delegation size` (`0.092`) · 9. `bio completeness` (`0.083`) · 10. `# disciplines entered` (`0.082`).

#### C1 · Country forecaster (206 NOCs, RepeatedKFold 5×3)
| Model | MAE | RMSE | Spearman ρ | Poisson dev. | MAE top-20 |
|---|---:|---:|---:|---:|---:|
| ∝ delegation size (CV) | 2.704 | 7.636 | 0.816 | 2.672 | 13.92 |
| ∝ bottom-up Σp (CV) | 2.726 | 7.621 | **0.826** | 2.572 | 17.87 |
| Poisson GLM | 3.343 | 10.690 | 0.800 | 3.339 | 23.08 |
| Random forest | 2.862 | 8.379 | 0.807 | 3.023 | 18.38 |
| LightGBM Poisson | 2.726 | 8.083 | 0.809 | 2.818 | 18.08 |
| Hurdle model | 2.804 | 8.091 | 0.794 | 3.046 | 18.49 |
| ExposureGBM [delegation] | 2.601 | 7.344 | 0.815 | 2.431 | 16.16 |
| ExposureGBM [bottom-up] | 2.615 | 7.399 | 0.820 | 2.448 | 15.76 |
| **Blend ExposureGBM[deleg + bottom-up]** (production) | **2.539** | **7.198** | 0.821 | **2.308** | 15.69 |

#### C2 · Conformal intervals
| Target | q80 | q90 | Coverage @ 80 % | Coverage @ 90 % |
|---|---:|---:|---:|---:|
| Total | 1.13 | 2.07 | **78.6 %** | **88.8 %** |
| Gold | 0.78 | 1.15 | **80.6 %** | **87.9 %** |

#### S1 · SportMatch (5,076 athletes, 14 disciplines, 5-fold)
| Model | top-1 | top-3 | macro-F1 | balanced acc. | macro top-3 recall | log-loss |
|---|---:|---:|---:|---:|---:|---:|
| LogReg + continent | 0.415 | **0.722** | 0.111 | 0.126 | 0.456 | **1.772** |
| LightGBM + continent | 0.408 | 0.706 | **0.178** | 0.169 | 0.444 | 1.900 |
| **LogReg balanced + continent** (production) | 0.208 | 0.538 | 0.176 | **0.250** | **0.563** | 2.240 |

#### K1 · Discipline archetypes (45 disciplines × 11 features)
| Archetype | Disciplines |
|---|---|
| **Team · Mass-field** | 3×3 Basketball, Basketball, Cycling Track, Fencing, Football, Handball, Hockey, Rowing, Rugby Sevens, Volleyball, Water Polo |
| **Open · Mass-field** | Athletics, Badminton, Boxing, Canoe Sprint, Judo, Sailing, Swimming, Taekwondo, Weightlifting, Wrestling |
| **Individual · Dominated · Niche** | Archery, Breaking, BMX Freestyle/Racing, Mountain Bike, Cycling Road, Diving, Golf, Marathon Swimming, Modern Pentathlon, Skateboarding, Sport Climbing, Surfing, Trampoline, Triathlon |
| **Veteran · Multi-event** | Artistic Gymnastics, Beach Volleyball, Canoe Slalom, Equestrian, Shooting, Table Tennis, Tennis |
| **Team · Youthful · Dominated** | Artistic Swimming, Rhythmic Gymnastics |

---

## 6. MLOps, Verification & Deployment

### W&B MLOps Status
- **Entity / Project:** `ouazene-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris2024-olympics`
- **Host:** `https://forge.coreweave.com`
- **Logged:** **22 live runs** (dataset artifact `paris2024-warehouse`, experiment summaries, all 4 production models with Model Registry links `PodiumNet`, `MedalCast`, `SportMatch`, SHAP summary image), plus **43 seeded live inference requests** (`35` PodiumNet, `5` MedalCast, `3` SportMatch) and **10 user feedback records** feeding the PSI drift monitor.

### Automated Verification
- **Unit tests (`pytest -q tests`):** **11 passed, 2 skipped** (skipped require raw Kaggle CSVs).
- **End-to-end callback & API check:** **20/20 passed, 0 failed** (`overview`, `overview_filtered`, `race`, `geo_sunburst`, `geo_treemap`, `athletes`, `athlete_choices`, `profile_card`, `bio_search`, `schedule`, `podiumnet`, `sensitivity`, `batch_csv`, `medalcast`, `sportmatch`, `archetypes`, `monitor_view`, `api_medal`, `api_country`, `api_sport`).

### Key Engineering Fixes Applied
1. **Dark Paris 2024 Luxury redesign** across `style.py`, `charts.py`, `app.py`, and `about.md`.
2. **Dark choropleth** (`landcolor="#111a2e"`, subtle slate country borders).
3. **Native Gradio Animated Medal Race** replacing Plotly `frames` (which Gradio's `gr.Plot` doesn't reliably animate) with `race_frame()` + `gr.Slider` + `gr.Timer(0.7)` + Play/Pause/Restart controls.
4. **Windows UTF-8 safety** when reading `about.md`.

### Local Setup (Windows PowerShell)
```powershell
conda create -y -p .venv -c conda-forge --override-channels python=3.11
.\.venv\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env    # set WANDB_API_KEY and WANDB_ENTITY
.\.venv\python.exe app.py      # http://localhost:7860
```

### Production Deployment (Render)
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `python app.py`
- **Environment Variables:** `PYTHON_VERSION=3.11.11`, `HOST=0.0.0.0`, `WANDB_ENTITY`, `WANDB_API_KEY`
- **Live URL:** <https://paris2024-olympic-intelligence.onrender.com/>
