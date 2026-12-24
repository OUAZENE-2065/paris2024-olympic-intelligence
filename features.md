# ✨ Features

Everything the platform does, grouped by area. ⭐ marks features **beyond the brief**.

---

## 1. Analytics dashboard (brief requirements, all implemented)

### Global filter bar (drives every analytics tab)
* Multiselect **Countries (NOC)** and **Sports**, **medal type** checkboxes, ⭐ **gender** filter, ⭐ one-click **Reset**.
* Filters cascade into the KPIs, all charts, the medal table, the athlete search list and the schedule.

### Tab 1 · Overview
* KPI cards: athletes, countries, sports, medals, medal events, ⭐ female share.
* Medal-distribution **donut** (centre total, semantic gold/silver/bronze).
* Interactive **Top-10 standings** (stacked by medal, ranked by golds, flag emojis).
* ⭐ **Cumulative medals per day** timeline (unified hover).
* ⭐ **Animated "medal race"** (bar-chart race, ▶ play over the 17 days).
* ⭐ Full medal table (top 50, filter-aware).

### Tab 2 · Global & Continental
* **Choropleth** world map, metric switch: total / gold / silver / bronze / ⭐ *medals per 100 athletes* (efficiency).
* **Medal hierarchy** continent → country → sport → medal, ⭐ switchable **sunburst / treemap**, click to drill down.
* **Side-by-side grouped bars**: continents, and ⭐ the countries picked in the global filter.
* ⭐ **Delegation size vs medals** bubble chart (log-x, bubble = golds, coloured by continent).

### Tab 3 · Athletes
* **Athlete search dropdown** → **profile card**: name, country flag, discipline, medals as emoji,
  age, height, weight, coach, disciplines, events, birthplace, languages, occupation, hobbies, hero, philosophy.
* Profile image: the dataset has no photos, so the card shows ⭐ a generated initials avatar plus a flag image (flagcdn).
* ⭐ **PodiumNet pre-Games medal probability** bar inside every card.
* Age **violin + box plots** by discipline or ⭐ continent, split by gender.
* Interactive **gender balance** per discipline (50 % reference line).
* ⭐ **Height box plots** per discipline (only sports that report height).
* ⭐ **Semantic bio search**: free-text TF-IDF bigram retrieval over 11k biographies ("hero Usain Bolt",
  "medical student", "plays guitar") with matched snippets and scores.

### Tab 4 · Competition Arena
* **Gantt timeline** of sessions for a chosen day, ⭐ medal sessions highlighted in gold, ⭐ "medal sessions only" toggle.
* **Venue map** (scatter map, MapLibre/Carto: no Mapbox token needed), bubble ∝ √sessions, hover shows the sports.
  ⭐ Toggle between Paris zoom and all of France + Tahiti (Teahupo'o surfing).
* ⭐ **Sessions-per-discipline-per-day heatmap**.
* ⭐ Curated geocoding for all 35 venues and a 40-alias venue-name resolver (the dataset has no coordinates).

---

## 2. AI Lab: four models, each with an interactive UI

### 🥇 PodiumNet: athlete medal predictor
* Inputs: gender, country, discipline, age, height (or "not reported"), events entered, team athlete,
  coach, profile completeness, ⭐ **free-text bio** (feeds the NLP features).
* ⭐ **Prefill from any of 11,113 real athletes**, then edit to explore "what if".
* Outputs:
  * probability **gauge** with the 18 % base-rate marker, plus a `gr.Label` confidence;
  * ⭐ **natural-language verdict** ("realistic medal hope… 2.3× the Swimming base rate"),
    with the top positive and negative drivers;
  * ⭐ **model-agreement** pill (uncertainty from disagreement among the 4 base learners) and latency pill;
  * ⭐ **local SHAP waterfall** (top-10 contributions in log-odds, human-readable feature names);
  * ⭐ **ensemble breakdown**: each base learner's probability next to the stacked output.
* ⭐ **What-if sensitivity curve** for age, height, events or profile completeness (one vectorised batch).
* ⭐ **Batch scoring**: upload a CSV, download predictions (example file included).
* ⭐ **👍 / 👎 feedback** bound to the request id and logged to W&B.

### 🌐 MedalCast: country forecaster
* Forecast of total and gold medals with ⭐ **80 % and 90 % conformal prediction intervals**, shown as
  whiskers next to the actual Paris 2024 result.
* ⭐ **Scenario sliders**: scale delegation size / coaching staff (0.25×–3×).
* ⭐ **Over/under-performer chart**: actual − expected for every NOC (diverging palette), the
  "efficiency" story (China, Great Britain vs host France).

### 🧬 SportMatch: "which sport fits you?"
* Height, age, gender and country → top-5 disciplines with probability and ⭐ **lift vs prior**.
* ⭐ **Athlete twins**: the 8 most similar real Olympians, with their medals.

### 🗺️ Discipline archetypes
* ⭐ PCA map of the 45 disciplines coloured by K-Means archetype (bubble = field size).
* ⭐ **Auto-generated archetype names** from cluster centroids ("Team · Youthful · Dominated").

### 😲 Upsets & insights
* ⭐ **Biggest upsets**: medallists with the lowest pre-Games probability.
* ⭐ **Favourites that missed**: highest-probability athletes who went home without a medal.

---

## 3. Model-architecture features

| Feature | Detail |
|---|---|
| ⭐ 4-model portfolio | classification · count regression · multiclass recommendation · clustering, hierarchically linked |
| ⭐ Stacked generalisation | 4 heterogeneous base learners → LR meta-learner on OOF logits |
| ⭐ **Leakage-aware target encoder** | custom `GroupTargetEncoder` cross-fits by NOC × discipline (+0.02 AUC for XGBoost vs sklearn's) |
| ⭐ Group-aware validation | StratifiedGroupKFold everywhere; untouched group hold-out |
| ⭐ NLP features | TF-IDF (1–2 grams) → SVD topics over 14 biography fields |
| ⭐ Feature store | persisted NOC and discipline tables → identical features in training and serving |
| ⭐ Exposure-offset Poisson GBM | `init_score = log(exposure)`: learns rate corrections on top of a proportional prior |
| ⭐ Bottom-up ↔ top-down hybrid | country model uses aggregated athlete probabilities from a country-blind model |
| ⭐ Conformal prediction | normalised split-conformal intervals with verified coverage |
| ⭐ Calibration study | none / Platt / isotonic compared under nested CV |
| ⭐ Explainability | global SHAP (summary plot) plus live local TreeSHAP for each request |
| ⭐ Uncertainty | base-model disagreement → "model agreement" score |
| ⭐ Bayesian HPO | Optuna TPE with cached preprocessing, plus a native W&B Bayesian sweep with Hyperband |
| ⭐ Fairness slices | AUC and calibration by gender, continent, team vs individual |

---

## 4. MLOps & monitoring (Weights & Biases)

* **Experiment tracking**: 15+ runs across experiment, sweep, train, evaluation, analysis, dataset
  and inference job types, with tables and images.
* **Sweeps**: Optuna trials streamed to W&B, plus `configs/sweep_lightgbm.yaml` for `wandb sweep`.
* **Artifacts**: raw dataset with a SHA-256 version hash, processed warehouse, 4 model artifacts
  with metric metadata and `production` alias.
* **Model Registry**: PodiumNet, MedalCast and SportMatch linked to registry collections (online mode).
* ⭐ **Model card JSON** (data hash, metrics, stack weights, conformal quantiles), viewable in the app.
* **Live inference logging**: latency, inputs, outputs, session and request id → JSONL + W&B.
* ⭐ **In-app MLOps Monitor tab**: request and session counts, p50/p95 latency, latency scatter per
  endpoint, **live vs training prediction histogram**, **PSI drift bars** with stable/moderate/major
  thresholds, recent-request table, 👍 rate, ⭐ 10-second auto-refresh.
* ⭐ **Robust PSI**: quantile bins, Laplace smoothing and a minimum sample size, so a handful of
  requests doesn't raise false alarms.
* ⭐ **Offline-first tracking**: works without a key and syncs later (`make sync-wandb`).

---

## 5. Engineering & platform

* ⭐ **REST API + MCP server**: `medal_probability`, `country_forecast` and `sport_match` are typed,
  documented tools, so Claude Desktop or any MCP client can call the models directly.
* ⭐ Internal UI events hidden from the public API (`api_visibility="private"`).
* ⭐ Lazy model loading and a single service layer shared by UI, REST, MCP and batch.
* ⭐ 12-factor config (`.env`, env vars), secrets never committed (`.gitignore`, `.env.example`).
* ⭐ `Makefile` one-liners: `setup · data · experiments · train · sweep · app · test · lint · sync-wandb`.
* ⭐ **13 automated tests** including leakage guards, plus ruff linting.
* ⭐ Headless Playwright smoke test and screenshots (`docs/screenshots/`).
* ⭐ Pinned dependencies split into runtime and dev for a lean Hugging Face Space.

## 6. Visual design system
* Custom Gradio Soft theme (Inter font), gradient hero, KPI cards, profile cards, verdict pills.
* Colour roles: **semantic** gold/silver/bronze for medals; a **fixed-order validated categorical
  palette** where colour follows the entity, not its rank; a **single-hue blue ramp** for magnitudes
  (choropleth, heatmap); a **diverging blue↔grey↔red** scale for over/under-performance.
* Thin marks, white gaps between adjacent fills, recessive grids, a hover tooltip on every mark.

## 7. Responsible AI
* Pre-Games features only, so there is no leakage from results.
* Known weaknesses are measured and published (Africa slice AUC 0.41, team sports 0.63, women
  slightly under-predicted). See `experiments.md` E8.
* Probabilities are calibrated and shown with an uncertainty signal, never as certainties.
* Athlete data is the public Olympic dataset; no personal data is collected from app users
  (inference logs hold only the model inputs).
