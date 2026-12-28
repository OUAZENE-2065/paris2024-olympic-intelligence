"""Live inference monitoring: every Gradio prediction is logged with latency, inputs,
outputs and (optionally) user feedback.

Sinks
  1. logs/inference.jsonl  - always (append-only, survives W&B outages, feeds the in-app monitor tab)
  2. a long-lived W&B run (job_type="inference") - per-request metrics + rolling drift (PSI)

Drift: Population Stability Index of each live input feature / the prediction against the
training reference distribution stored at train time (artifacts/models/reference.json).
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from olympics.config import LOGS_DIR, MODELS_DIR
from olympics.tracking import wandb_utils as wb

LOG_FILE = LOGS_DIR / "inference.jsonl"
FEEDBACK_FILE = LOGS_DIR / "feedback.jsonl"
SEED_LOG_FILE = MODELS_DIR / "seed_inference.jsonl"
SEED_FEEDBACK_FILE = MODELS_DIR / "seed_feedback.jsonl"


def _ensure_seeded():
    """Bootstrap logs/ from committed baseline logs on fresh cloud deployments (e.g. Render)."""
    if (not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0) and SEED_LOG_FILE.exists():
        LOG_FILE.write_text(SEED_LOG_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    if (not FEEDBACK_FILE.exists() or FEEDBACK_FILE.stat().st_size == 0) and SEED_FEEDBACK_FILE.exists():
        FEEDBACK_FILE.write_text(SEED_FEEDBACK_FILE.read_text(encoding="utf-8"), encoding="utf-8")


def psi(expected_edges, expected_frac, actual: np.ndarray) -> float:
    """Population Stability Index; <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift."""
    actual = np.asarray(actual, dtype=float)
    actual = actual[~np.isnan(actual)]
    if len(actual) == 0:
        return float("nan")
    counts, _ = np.histogram(np.clip(actual, expected_edges[0], expected_edges[-1]), bins=expected_edges)
    a = (counts + 0.5) / (counts.sum() + 0.5 * len(counts))  # Laplace smoothing: empty bins don't explode PSI
    e = np.clip(np.asarray(expected_frac), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


MIN_DRIFT_SAMPLES = 30


def build_reference(df: pd.DataFrame, cols: list[str], bins: int = 10) -> dict:
    ref = {}
    for c in cols:
        x = df[c].dropna().astype(float).values
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            edges = np.linspace(x.min(), x.max() + 1e-9, 4)
        counts, _ = np.histogram(x, bins=edges)
        ref[c] = {"edges": edges.tolist(), "frac": (counts / counts.sum()).tolist(),
                  "mean": float(x.mean()), "std": float(x.std())}
    return ref


class InferenceMonitor:
    def __init__(self, reference_path=MODELS_DIR / "reference.json", wandb_enabled: bool = True,
                 drift_every: int = 10):
        self.reference = json.loads(reference_path.read_text()) if reference_path.exists() else {}
        self.drift_every = drift_every
        self.lock = threading.Lock()
        self.session = uuid.uuid4().hex[:8]
        self.n = 0
        self.run = None
        if wandb_enabled:
            def _bg_init():
                self.run = wb.init_run(f"gradio-inference-{self.session}", "inference", "live-monitoring",
                                       tags=["production", "gradio"], config={"session": self.session})
            threading.Thread(target=_bg_init, daemon=True).start()

    def log(self, endpoint: str, inputs: dict, outputs: dict, latency_ms: float) -> str:
        rid = uuid.uuid4().hex[:12]
        rec = {"id": rid, "ts": datetime.now(timezone.utc).isoformat(), "session": self.session,
               "endpoint": endpoint, "latency_ms": round(latency_ms, 2), "inputs": inputs, "outputs": outputs}
        with self.lock:
            with LOG_FILE.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            self.n += 1
            n = self.n
        flat = {f"{endpoint}/latency_ms": latency_ms, "requests": n}
        flat.update({f"{endpoint}/in_{k}": v for k, v in inputs.items() if isinstance(v, (int, float))})
        flat.update({f"{endpoint}/out_{k}": v for k, v in outputs.items() if isinstance(v, (int, float))})
        wb.log(self.run, flat)
        if n % self.drift_every == 0:
            wb.log(self.run, {f"drift/{k}": v for k, v in self.drift_report().items() if v == v and "__n" not in k})
        return rid

    def feedback(self, request_id: str, score: int, comment: str = "") -> None:
        rec = {"id": request_id, "ts": datetime.now(timezone.utc).isoformat(), "score": score, "comment": comment}
        with self.lock, FEEDBACK_FILE.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        wb.log(self.run, {"feedback/score": score})

    # ------------------------------------------------------------------ reading
    @staticmethod
    def history(endpoint: str | None = None, last: int = 5000) -> pd.DataFrame:
        _ensure_seeded()
        if not LOG_FILE.exists():
            return pd.DataFrame()
        lines = LOG_FILE.read_text(encoding="utf-8").splitlines()[-last:]
        recs = [json.loads(x) for x in lines if x.strip()]
        if endpoint:
            recs = [r for r in recs if r["endpoint"] == endpoint]
        if not recs:
            return pd.DataFrame()
        df = pd.json_normalize(recs)
        df["ts"] = pd.to_datetime(df["ts"])
        return df

    @staticmethod
    def feedback_history() -> pd.DataFrame:
        _ensure_seeded()
        if not FEEDBACK_FILE.exists():
            return pd.DataFrame(columns=["id", "score"])
        return pd.DataFrame([json.loads(x) for x in FEEDBACK_FILE.read_text(encoding="utf-8").splitlines() if x.strip()])

    def drift_report(self, endpoint: str = "medal") -> dict:
        h = self.history(endpoint)
        out = {}
        if h.empty:
            return out
        for feat, ref in self.reference.items():
            col = f"inputs.{feat}" if f"inputs.{feat}" in h else f"outputs.{feat}"
            if col in h:
                vals = pd.to_numeric(h[col], errors="coerce").dropna().values
                out[feat] = psi(ref["edges"], ref["frac"], vals) if len(vals) >= MIN_DRIFT_SAMPLES else float("nan")
                out[f"{feat}__n"] = len(vals)
        return out


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.ms = (time.perf_counter() - self.t0) * 1000
