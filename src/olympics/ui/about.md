## About this platform

**Team:**
- **Ouazene Abdelmohsen**
- **Daho Bachir Abderrahmen Rayan**

**Data:** Kaggle *Paris 2024 Olympic Summer Games* (11,113 athletes · 206 NOCs · 45 disciplines · 1,044 medals · 3,895 sessions).

| Model | Task | Architecture | Headline metric |
|---|---|---|---|
| **PodiumNet** (M1) | P(athlete wins ≥1 medal) | 4 heterogeneous learners → logistic meta-learner → isotonic calibration, TreeSHAP explanations | AUC **0.73** · ECE **0.02** |
| **MedalCast** (M2) | medals per country | exposure-offset Poisson GBMs (delegation / bottom-up) + split-conformal intervals | MAE **2.42** · 80/90% conformal bands |
| **SportMatch** (M3) | best-fit discipline | class-balanced multinomial LR + kNN athlete twins | 3.5× balanced accuracy |
| **Archetypes** (M4) | discipline clustering | K-Means (k=5) on 11 profile features + PCA | 5 auto-named archetypes |

**Honest-evaluation rules:** pre-Games features only; GroupKFold by *NOC × discipline* (teammates share medals);
leakage-aware target encoding; untouched 20 % group hold-out.

**MLOps (Weights & Biases):**
- Live project dashboard: <https://forge.coreweave.com/wandb/ouazene-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris2024-olympics>
- Logs dataset artifacts, experiment summaries, all 4 production models in the **Model Registry**, live inference requests, user feedback, and **PSI drift** monitoring.

**Programmatic access:** every model is exposed as a REST endpoint and as an **MCP tool**
(`/gradio_api/mcp/`) so LLM agents can query the models directly.

Docs: `README.md` · `architecture.md` · `experiments.md` · `features.md` · `explore.md`
