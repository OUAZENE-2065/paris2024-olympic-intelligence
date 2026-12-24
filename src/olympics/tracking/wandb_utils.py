"""Thin, failure-tolerant wrapper around Weights & Biases.

* No API key -> runs are recorded in offline mode under ./wandb and can be pushed
  later with `wandb sync wandb/offline-run-*` (see README).
* Every helper swallows tracking errors: ML code must never crash because of MLOps.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

from olympics.config import ROOT, WANDB_ENTITY, WANDB_PROJECT, wandb_mode

os.environ.setdefault("WANDB_SILENT", "true")
os.environ.setdefault("WANDB_DIR", str(ROOT))


def init_run(name: str, job_type: str, group: str | None = None, config: dict | None = None,
             tags: list[str] | None = None):
    try:
        import wandb
        return wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY, name=name, job_type=job_type,
                          group=group, config=config or {}, tags=tags or [], mode=wandb_mode(),
                          reinit="finish_previous")
    except Exception as exc:  # pragma: no cover
        print(f"[wandb] disabled: {exc}")
        return None


def log(run, data: dict, step: int | None = None):
    if run is not None:
        with contextlib.suppress(Exception):
            run.log(data, step=step)


def summary(run, data: dict):
    if run is not None:
        with contextlib.suppress(Exception):
            run.summary.update(data)


def log_df(run, key: str, df):
    if run is not None:
        with contextlib.suppress(Exception):
            import wandb
            run.log({key: wandb.Table(dataframe=df.reset_index(drop=True))})


def log_artifact(run, path: str | Path, name: str, type_: str, aliases=("latest",), metadata=None,
                 registry: str | None = None):
    """Log a file/dir artifact and (optionally) link it into the W&B Model Registry."""
    if run is None:
        return None
    try:
        import wandb
        art = wandb.Artifact(name, type=type_, metadata=metadata or {})
        p = Path(path)
        art.add_dir(str(p)) if p.is_dir() else art.add_file(str(p))
        run.log_artifact(art, aliases=list(aliases))
        if registry and wandb_mode() == "online":
            run.link_artifact(art, f"wandb-registry-model/{registry}", aliases=list(aliases))
        return art
    except Exception as exc:  # pragma: no cover
        print(f"[wandb] artifact {name} not logged: {exc}")
        return None


def finish(run):
    if run is not None:
        with contextlib.suppress(Exception):
            run.finish()
