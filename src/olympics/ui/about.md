## About this platform

**Data:** Kaggle *Paris 2024 Olympic Summer Games* (11,113 athletes · 206 NOCs · 45 disciplines · 1,044 medals · 3,895 sessions).

| Model | Task | Architecture | Headline metric |
|---|---|---|---|
| **PodiumNet** (M1) | P(athlete wins ≥1 medal) | 4 heterogeneous learners → logistic meta-learner → isotonic calibration, TreeSHAP explanations | see `experiments.md` |
| **MedalCast** (M2) | medals per country | exposure-offset Poisson GBMs (delegation / bottom-up) + split-conformal intervals | see `experiments.md` |
| **SportMatch** (M3) | best-fit discipline | class-balanced multinomial LR + kNN athlete twins | see `experiments.md` |
| **Archetypes** (M4) | discipline clustering | K-Means (k=5) on 11 profile features + PCA | see `experiments.md` |

**Honest-evaluation rules:** pre-Games features only; GroupKFold by *NOC × discipline* (teammates share medals);
leakage-aware target encoding; untouched 20 % group hold-out.

**MLOps:** W&B experiment runs, Optuna sweep streamed to W&B, dataset + model artifacts linked to the
Model Registry, live inference logging (latency, inputs, outputs, feedback) and PSI drift monitoring.

**Programmatic access:** every model is exposed as a REST endpoint and as an **MCP tool**
(`/gradio_api/mcp/sse`) so LLM agents can query the models directly.

Docs: `README.md` · `architecture.md` · `experiments.md` · `features.md` · `explore.md`
