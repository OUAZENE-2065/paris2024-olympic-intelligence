"""W&B Sweep agent for the LightGBM base learner (grouped 3-fold CV AUC).

    wandb sweep configs/sweep_lightgbm.yaml
    python scripts/sweep.py --sweep-id <entity/project/id> --count 40
Without --sweep-id the script runs a single trial with W&B-provided (or default) config.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import wandb  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from olympics.config import SEED, WANDB_ENTITY, WANDB_PROJECT, wandb_mode  # noqa: E402
from olympics.models.common import make_pipeline  # noqa: E402

DATA = None


def trial():
    global DATA
    from exp_medal import setup
    DATA = DATA or setup()
    run = wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY, job_type="sweep", group="lightgbm-sweep",
                     mode=wandb_mode())
    cfg = dict(run.config)
    te = cfg.pop("target_encoding", "group")
    te = False if te == "none" else te
    cfg.setdefault("n_estimators", 300)
    D = DATA
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(D["Xtr"], D["ytr"], D["gtr"])
    aucs = []
    for k, (tr, va) in enumerate(cv):
        pipe = make_pipeline("lightgbm", target_enc=te).set_params(
            **{f"model__{a}": b for a, b in cfg.items()}, model__subsample_freq=1)
        pipe.fit(D["Xtr"].iloc[tr], D["ytr"][tr])
        aucs.append(roc_auc_score(D["ytr"][va], pipe.predict_proba(D["Xtr"].iloc[va])[:, 1]))
        run.log({"fold": k, "fold_auc": aucs[-1], "cv_auc": float(np.mean(aucs))})
    run.summary["cv_auc"] = float(np.mean(aucs))
    run.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-id")
    ap.add_argument("--count", type=int, default=20)
    args = ap.parse_args()
    if args.sweep_id:
        wandb.agent(args.sweep_id, function=trial, count=args.count)
    else:
        trial()
