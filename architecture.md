# 🏗️ Architecture — Paris 2024 Olympic Intelligence Platform

> End-to-end design: data → features → four ML models → MLOps → Gradio application → deployment.
> Every number quoted here is produced by code in this repository (see `experiments.md`).

---

## 1. System overview

```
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
                         │     └─ MCP tools (/gradio_api/mcp/sse) for LLM agents                       │
                         │                 │                                                           │
                         │                 ▼                                                           │
                         │  monitoring/logger.py ─► logs/inference.jsonl  +  W&B "inference" run       │
                         │        latency · inputs · outputs · 👍/👎 feedback · PSI drift               │
                         └──────────────────────────────────────────────────────────────────────────────┘
```

**Design principles**

1. **One source of truth per concern.** Raw parsing lives only in `loader.py`; feature logic only in
   `features/build.py`; every prediction (UI, REST, MCP, batch) goes through `services.py`.
2. **Train/serve parity.** The *same* `athlete_features()` function plus a persisted `FeatureStore`
   builds features at training time and for a hypothetical athlete typed into the UI.
3. **Honest evaluation first.** Pre-Games features only, group-aware cross-validation, leakage-aware
   encoders and an untouched hold-out (§4.5).
4. **MLOps must never break ML.** W&B helpers swallow tracking errors; with no API key everything is
   recorded offline and can be synced later.

---

## 2. Repository layout

```
prjSEDS2/
├── app.py                      # HF Spaces / local entry point
├── requirements.txt            # runtime deps (app)          requirements-dev.txt: + training/tests
├── Makefile                    # setup · data · experiments · train · app · test · sync-wandb
├── .env / .env.example         # KAGGLE_API_TOKEN, WANDB_API_KEY, WANDB_PROJECT, WANDB_ENTITY
├── configs/sweep_lightgbm.yaml # native W&B Bayesian sweep definition
├── src/olympics/
│   ├── config.py               # paths, env loading, W&B mode resolution
│   ├── data/   download.py · loader.py (warehouse) · geo.py (NOC→ISO3/continent, venue coords)
│   ├── features/build.py       # FeatureStore, athlete_features, country_frame
│   ├── models/ common.py (prep, zoo, metrics, GroupTargetEncoder) · medal.py (PodiumNet)
│   │           country.py (MedalCast, ExposureGBM, Hurdle) · sport.py (SportMatch, archetypes)
│   ├── analytics/charts.py     # every Plotly figure + global filter logic
│   ├── monitoring/logger.py    # InferenceMonitor, PSI, reference distributions
│   ├── tracking/wandb_utils.py # fault-tolerant W&B wrapper (runs, tables, artifacts, registry)
│   ├── services.py             # inference layer shared by UI / REST / MCP
│   └── ui/ app.py (layout + callbacks + API tools) · style.py (theme, CSS) · about.md
├── scripts/  exp_medal.py · exp_country.py · exp_sport.py · train.py · sweep.py
├── tests/test_core.py          # 13 unit + integration tests
├── artifacts/  models/ (joblib, parquet, json) · reports/ (experiment JSON) · figures/
├── docs/screenshots/           # UI screenshots used in README
└── examples/batch_example.csv  # sample file for the batch-scoring UI
```

---

## 3. Data layer

### 3.1 Source
Kaggle `piterfm/paris-2024-olympic-summer-games`, downloaded with the Kaggle CLI using
`KAGGLE_API_TOKEN` from `.env` (`make data`). 13 CSVs + 45 per-discipline result files.

| Table | Rows | Used for |
|---|---:|---|
| athletes | 11,113 | profiles, features, targets |
| medallists | 2,315 | per-athlete medal counts (target) |
| medals | 1,044 | event-level medals (analytics, NOC targets) |
| medals_total | 92 | official standings |
| schedules | 3,895 | Gantt, heatmap, venue sessions, # medal events per discipline |
| venues | 35 | venue map (coords added by us) |
| teams / coaches / technical_officials | 1,698 / 974 / 1,021 | team membership, delegation features |
| nocs, events, torch_route | 224 / 329 / 73 | lookups |

### 3.2 Cleaning & enrichment (`loader.py`)
* **Sentinel values:** `height == 0` (54 % of rows) and `weight == 0` (97 %) → `NaN`. Weight is
  therefore unusable as a model feature; height is missing *by discipline* (not at random), which
  the models exploit through `height_missing`.
* **Malformed lists:** `"['Judo']"` and the un-quoted `"[Athletics]"` variants both parsed by `parse_list`.
* **Derived columns:** age at the opening ceremony, primary discipline, # events, team membership
  (from `teams.athletes_codes`), bio completeness (share of 14 biography fields filled), medal counts,
  best medal, continent and ISO-3 (custom IOC→ISO table + `pycountry_convert`).
* **Venue geocoding:** the dataset has no coordinates → curated lat/lon for all 35 venues and an alias
  table mapping 40 schedule venue strings ("La Concorde 3", "Nautical St - Flat water") to canonical venues.
* **Known source quirk (tested):** `medals.csv` contains one more Indonesian medal than `medals_total.csv`.
* Output cached as parquet (`data/processed/`), loaded through an `lru_cache`d `load_warehouse()`.

---

## 4. Machine-learning architecture

### 4.1 Problem framing — four complementary models

| | Model | Question | Unit | Type |
|---|---|---|---|---|
| **M1** | **PodiumNet** | *Will this athlete win ≥ 1 medal?* | athlete (11,113) | calibrated binary classification |
| **M2** | **MedalCast** | *How many medals will this country win?* | NOC (206) | count regression + conformal intervals |
| **M3** | **SportMatch** | *Which discipline fits this body?* | athlete w/ height (5,076) | 14-class classification + retrieval |
| **M4** | **Archetypes** | *Which sports are alike?* | discipline (45) | unsupervised clustering |

M1 and M2 are **hierarchically linked**: M2 consumes the sum of country-blind M1-style probabilities
as its "bottom-up" exposure.

### 4.2 Feature engineering (pre-competition information only)

```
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
No results, ranks or medal tallies are used as inputs → the models answer *"given what was known at the
opening ceremony, who medals?"*.

### 4.3 M1 — PodiumNet (stacked generalisation)

```
             ┌──────────── tree preprocessor (NaNs kept) ─────────────┐   ┌──── linear preprocessor ────┐
             │                                                         │   │ median-impute + indicator +  │
             │                                                         │   │ standard-scale               │
 athlete ───►│  LightGBM (Optuna-tuned)        XGBoost                 │   │ ExtraTrees     LogReg        │
 features    └────────┬───────────────────────────┬────────────────────┘   └──────┬──────────────┬────────┘
                      │ out-of-fold probabilities (StratifiedGroupKFold, groups = NOC × discipline)
                      ▼
          logit(p_lgbm, p_xgb, p_et, p_lr) ──► Logistic-regression meta-learner ──► P(medal)
                                                                           │
                       outputs:  calibrated probability · model agreement (1 − σ(base probs)/0.5)
                                 · TreeSHAP top-10 contributions (LightGBM booster, pred_contrib)
                                 · discipline base rate & lift
```
* **Why stacking:** heterogeneous learners (boosting, bagging, linear) make partly uncorrelated
  errors; the LR meta-learner learns their weights (`lightgbm 0.63 · logreg 0.14 · extra_trees 0.07 · xgboost 0.06`)
  and acts as a Platt-style calibrator (out-of-fold ECE 0.021).
* **Leakage-aware target encoding (`GroupTargetEncoder`):** sklearn's `TargetEncoder` cross-fits with
  plain KFold, so a row's encoding is computed from its teammates' shared labels. Ours cross-fits with
  `GroupKFold` on NOC×discipline groups built from the encoded columns themselves (E4b).
* **Calibration is a hyper-parameter** (`none | platt | isotonic`); experiments E7/E8 chose `none`.

### 4.4 M2 — MedalCast (hybrid exposure model + conformal prediction)

```
 NOC descriptors (13) ─┐
                       ├─► ExposureGBM[exposure = delegation size]  ─┐
 bottom-up exposure ───┤     log E[y] = log(r·deleg) + f_GBM(x)       ├─► mean ─► ŷ
  Σ P(medal) from a    └─► ExposureGBM[exposure = bottom-up Σp]   ───┘           │
  country-blind M1                                                               ▼
  (GroupKFold by NOC)                    split-conformal band:  ŷ ± q_α · √(ŷ+1)   (α = 80 %, 90 %)
```
* A Poisson GBM with a **log-exposure offset** (`init_score`) learns a *rate correction* instead of
  re-learning that big delegations win more — the textbook fix for count data with a known scale.
* The bottom-up feature comes from an athlete model trained with **GroupKFold by country**, so a NOC never
  scores itself (no target leakage into M2).
* **Normalised split-conformal intervals**: non-conformity `|y−ŷ|/√(ŷ+1)` computed out-of-fold, giving
  wider bands for big countries; empirical coverage 79–81 % (80 % target) and 88–89 % (90 % target).
* What-if UI: scaling delegation/coaches rescales both exposures consistently.

### 4.5 M3 — SportMatch and M4 — Archetypes
* **SportMatch:** standardised (height, age, gender) + one-hot continent → multinomial logistic
  regression with `class_weight="balanced"` (beats GBMs on balanced accuracy, E-S1), plus a
  `NearestNeighbors` index returning the 8 most similar real athletes ("athlete twins").
* **Archetypes:** 11 discipline-level descriptors (age, age spread, female share, team share,
  events/athlete, field size, medal rate, medallist-age gap, medal concentration HHI, participant
  delegation size, bio richness) → StandardScaler → K-Means (k = 5, 50 inits) → PCA(2) for display.
  Clusters are **auto-named** from their standardised centroid (e.g. *"Team · Youthful · Dominated"*).

### 4.6 Validation protocol

| Rule | Why |
|---|---|
| 20 % **group hold-out** (StratifiedGroupKFold fold 0), never used for any decision | unbiased final estimate |
| 5-fold **StratifiedGroupKFold**, groups = NOC × discipline | teammates share medals — random CV inflates AUC from 0.68 to 0.88 (E2) |
| encoders fitted inside each fold, group-aware | E4b |
| country model: RepeatedKFold 5×3, country-blind bottom-up feature | no self-scoring |
| conformal coverage measured on a disjoint repeat | honest interval check |
| slice analysis by gender / continent / team-membership | fairness & failure modes |

---

## 5. MLOps architecture (Weights & Biases)

| Capability | Implementation |
|---|---|
| Experiment tracking | every experiment = W&B run (`group` = suite, `job_type` = experiment/sweep/train/evaluation/inference); metrics, tables (zoo results, ablations, slices, OOF correlation), SHAP image |
| Hyper-parameter sweeps | (a) Optuna TPE, 60 trials, each trial streamed to W&B (`E5-lightgbm-hpo`); (b) native **W&B Bayesian sweep** with Hyperband early-termination: `configs/sweep_lightgbm.yaml` + `scripts/sweep.py` |
| Dataset versioning | `paris2024-raw` (raw CSVs + SHA-256 data hash) and `paris2024-warehouse` (parquet) dataset artifacts |
| Model registry | `podiumnet`, `medalcast`, `sportmatch`, `archetypes` model artifacts with metrics metadata, aliases `latest`/`production`, linked to registry collections `PodiumNet`, `MedalCast`, `SportMatch` |
| Model card | `artifacts/models/model_card.json`: data hash, metrics, stack weights, conformal quantiles, train time |
| Inference logging | `InferenceMonitor`: per request id, timestamp, session, endpoint, latency, inputs, outputs → JSONL + W&B `inference` run |
| Drift monitoring | PSI of `age, height, n_events, deleg_size, bio_completeness, p_medal` vs training reference (quantile bins, Laplace smoothing, n ≥ 30), logged every 10 requests |
| User feedback | 👍/👎 buttons bound to the request id → `logs/feedback.jsonl` + `feedback/score` metric |
| Offline-first | no `WANDB_API_KEY` → `mode=offline`; `make sync-wandb` uploads everything later |

---

## 6. Application architecture (Gradio 6)

* **Layout:** hero banner → global filter bar (countries, sports, medal types, gender, reset) → 7 tabs:
  Overview · Global & Continental · Athletes · Competition Arena · AI Lab (5 sub-tabs) · MLOps Monitor · About.
* **Reactive wiring:** every filter `.change` re-renders the dependent tabs; the page load is one chained
  sequence of events (default AI predictions on page load are *not* logged as traffic).
* **Service layer:** `Services` loads joblib artifacts lazily (`cached_property`), so the UI starts fast and
  REST/MCP share the exact same code path.
* **Public API surface:** 3 documented tools (`medal_probability`, `country_forecast`, `sport_match`) via
  `gr.api`; all ~30 internal UI events are `api_visibility="private"`.
* **MCP server:** `launch(mcp_server=True)` exposes those tools to LLM agents at `/gradio_api/mcp/sse`.
* **Performance:** p50 latency ≈ 120 ms for a PodiumNet prediction with SHAP; the what-if curve is one
  vectorised batch (30 points) instead of 30 calls; batch CSV scoring is vectorised.

---

## 7. Deployment

| Target | How |
|---|---|
| Local | `make setup && make data && make train && make app` → http://localhost:7860 |
| Public link | `GRADIO_SHARE=1 python app.py` (72 h gradio.live tunnel) |
| **Hugging Face Spaces** | Gradio SDK Space; push `app.py`, `src/`, `requirements.txt`, `artifacts/models/`, `data/processed/` (or run `make data train` in the Space); add `WANDB_API_KEY` / `WANDB_ENTITY` as Space **secrets**. README front-matter in `README.md` |
| Config | 12-factor: everything via env vars (`HOST`, `PORT`, `GRADIO_SHARE`, `GRADIO_MCP`, `DISABLE_WANDB`, `WANDB_*`) |

Secrets never live in code: `.env` is git-ignored, `.env.example` documents the variables.

---

## 8. Quality gates

* `make test` — 13 tests: list parsing, geo mappings, **group target encoder never sees own group**,
  PSI properties, metric sanity, warehouse integrity (incl. the INA quirk), no target columns among
  features, end-to-end services (monotonic sanity checks: stronger NOC ⇒ higher P(medal), bigger
  delegation ⇒ more forecast medals, interval contains point forecast).
* `make lint` — ruff (pyflakes + pycodestyle + isort rules).
* Headless UI smoke test (Playwright) used to generate `docs/screenshots/`.
