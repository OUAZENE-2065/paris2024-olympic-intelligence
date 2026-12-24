# 🧭 Exploring the project: a guided tour

A 30-minute path through everything worth seeing: app → models → MLOps → code.
Suggested order for the video demo too.

---

## 0. Start it (5 min)

```bash
make setup                 # conda env (.venv, Python 3.11) + all dependencies
cp .env.example .env       # then fill KAGGLE_API_TOKEN (and WANDB_API_KEY for online tracking)
make data                  # download from Kaggle + build the parquet warehouse
make train                 # train + register the 4 production models (~70 s)
make app                   # → http://localhost:7860
```
Models are already trained in `artifacts/models/`, so you can jump straight to `make app`.
`make test` runs the 13 tests.

---

## 1. Analytics tour (10 min)

| Step | Do this | What to notice |
|---|---|---|
| 1 | **📊 Overview**, no filters | 6 KPI cards, donut (329 gold / 330 silver / 385 bronze), top-10 standings |
| 2 | Open **🏁 Animated medal race** → *Build race* → ▶ | USA and China trade the lead over 17 days |
| 3 | Filter **Countries = USA, CHN, FRA**, **Medal type = Gold** | every tab updates; KPIs, standings and timeline shrink to 3 NOCs |
| 4 | **🌍 Global** → map metric **medals_per_100_athletes** | efficiency view: small NOCs light up |
| 5 | Switch hierarchy to **treemap**, click *Asia → China* | drill continent → country → sport → medal |
| 6 | Keep USA/CHN/FRA selected → bottom-right chart | grouped country comparison |
| 7 | **🏃 Athletes** → search *MARCHAND Leon · FRA* | profile card with flag, medals 🥇🥇🥇🥇🥉 and pre-Games P(medal) |
| 8 | Bio search: *hero Usain Bolt*, then *medical student* | semantic retrieval over 11k biographies |
| 9 | Age distribution → **continent** | violin + box by gender |
| 10 | **📅 Competition Arena** → day **2024-08-04**, tick **Medal sessions only** | Gantt with gold medal sessions |
| 11 | Untick **Zoom on Paris** | venues across France and Teahupo'o (Tahiti) |
| 12 | Reset filters (↺) | |

---

## 2. AI Lab tour (10 min)

### PodiumNet
1. **Prefill from a real athlete** → pick a big name (e.g. *LEDECKY Katie · USA*). The form fills in and
   the prediction runs.
2. Read the **verdict**: probability, lift vs the discipline base rate, model-agreement pill and latency.
3. Look at the **SHAP chart**: why the model thinks so (squad depth, events entered, delegation…).
4. Change **Country** to a small NOC (e.g. *Tonga (TGA)*) → *Predict*: the probability collapses. Context matters.
5. **What-if curve** on *n_events*: P(medal) rises with every extra event.
6. Paste a bio (*"hero Michael Phelps, trains twice a day, studies engineering"*) to see the NLP features move.
7. Click **👍 / 👎**: the feedback is logged (check the Monitor tab later).
8. **Batch scoring**: click the example CSV → download `podiumnet_predictions.csv` with per-model probabilities.

### MedalCast
1. Pick **France** → actual 64 sits *below* the 90 % band: the **host-nation effect** (big, automatically
   qualified delegation).
2. Pick **China** → actual 91 *far above*: extreme efficiency.
3. Drag **Delegation size × 1.5** → forecast and interval scale up.
4. Scroll to the **over/under-performers** chart.

### SportMatch
* 205 cm / 25 / Male → Basketball, Volleyball, 3×3 (lift up to 12×).
* 158 cm / 19 / Female / CHN → Sport Climbing tops the list.
* Look at your **athlete twins** table.

### Archetypes and upsets
* **Discipline archetypes** → *Show clustering*: 5 auto-named clusters on a PCA map.
* **Upsets & insights**: the least expected medallists, and the favourites who missed.

---

## 3. MLOps tour (5 min)

1. **📡 MLOps Monitor** tab → *Refresh now* (or tick *Auto-refresh*): request count, p50/p95 latency,
   live vs training prediction histogram, **PSI drift** bars, recent requests.
2. Generate traffic quickly through the API (next section). Drift bars appear after 30 PodiumNet requests.
3. Open **📇 Model card** (data hash, metrics, stack weights, conformal quantiles).
4. **W&B**
   * Without a key, runs are stored offline in `./wandb/`. Push them with:
     ```bash
     echo "WANDB_API_KEY=..." >> .env   # and WANDB_ENTITY=<your user or team>
     make sync-wandb
     ```
   * In the W&B project look for:
     * group **medal-experiments**: E1–E9 runs; *E3-model-zoo* table; *E5-lightgbm-hpo* (60 trials:
       plot `cv_auc` vs `trial`, parallel-coordinates over the hyper-parameters); *E9-shap-global* image;
     * group **country-experiments** / **sport-experiments**;
     * group **pipeline**: the `dataset-v1` artifacts (`paris2024-raw` and `paris2024-warehouse`) and
       the training runs with their model artifacts (`podiumnet:production`, …) → **Registry** tab;
     * group **live-monitoring**: the `gradio-inference-*` run with latency, outputs, `drift/*` and `feedback/score`.
   * Native sweep: `make sweep` → copy the SWEEP_ID → `python scripts/sweep.py --sweep-id <ID> --count 40`.

---

## 4. Programmatic access: REST and MCP (3 min)

```python
from gradio_client import Client
c = Client("http://127.0.0.1:7860/")
c.predict("Female", 21, "Swimming", "USA", 175, 4, True, 0.6, api_name="/medal_probability")
c.predict("USA", 1.0, api_name="/country_forecast")
c.predict(205, 25, "Male", "USA", api_name="/sport_match")
```
The footer link **"Use via API"** documents the endpoints. As an **MCP server** (Claude Desktop, Cursor…):
```json
{ "mcpServers": { "paris2024": { "url": "http://127.0.0.1:7860/gradio_api/mcp/sse" } } }
```
Then ask your assistant: *"What's the medal probability of a 24-year-old Kenyan female in Athletics?"*

---

## 5. Code tour (for reviewers)

| Read | Why |
|---|---|
| `architecture.md` | the full design in one page |
| `src/olympics/models/common.py` → `GroupTargetEncoder` | the leakage fix behind E4b |
| `src/olympics/models/medal.py` | PodiumNet stacking, agreement and SHAP |
| `src/olympics/models/country.py` → `ExposureGBM` | Poisson with log-exposure offset, conformal band |
| `src/olympics/features/build.py` | feature store: train/serve parity |
| `src/olympics/monitoring/logger.py` | PSI, inference logging |
| `scripts/exp_medal.py` | the experiment suite |
| `experiments.md` | all results, including the negative ones |
| `tests/test_core.py` | what is guaranteed |

## 6. Ideas for the video demo (≈ 8 min)
1. 0:00 problem and architecture diagram (`architecture.md` §1)
2. 0:45 analytics tabs with filters (§1 steps 1–11)
3. 3:00 PodiumNet live: prefill, SHAP, what-if, feedback
4. 4:30 MedalCast host-nation story, SportMatch, archetypes
5. 6:00 MLOps Monitor tab and W&B project (runs, sweep, registry, inference run)
6. 7:15 key experiment findings (leakage 0.88 → 0.68, group target encoding, exposure models, conformal coverage)
