"""Pooled predictor training/saving — extracted into a real testable
module from what used to be scripts/train_and_save_all_predictors.py's
inline main(), per the 2026-11-08 orchestration-split decision ("every
part of this machine should always be working" — discovery/training
stages were sitting idle behind the annotation backlog because
everything lived in one giant sequential cycle/lock).

train_and_save_pooled_predictor() is the single entry point both the
CLI script AND the new scheduled training cycle (orchestrate.py's
run_training_cycle) call — no logic duplicated between the two.
"""
import time

from qualume.learn.ensemble_models import train_ensemble
from qualume.learn.model_persistence import save_pooled_predictor
from qualume.learn.prediction import feature_importance
from qualume.learn.training_data import fetch_training_rows_pooled

MIN_SAMPLE_SIZE = 50


def train_and_save_pooled_predictor(min_sample_size: int = MIN_SAMPLE_SIZE) -> dict:
    """Fetch pooled training rows across every real niche, train the
    RandomForest+GradientBoosting+MLP ensemble, save it as the ONE
    pooled predictor (learn.model_persistence.save_pooled_predictor).

    Returns {"status": "ok"|"insufficient_data", "n_training_rows": int,
    "n_niches_represented": int, "elapsed_seconds": float,
    "top_features": [...]} on success, or {"status":
    "insufficient_data", "n_training_rows": int} below min_sample_size —
    same honest-gap discipline as every other learn.* module (never
    silently trains+saves a model on too little real data).

    Raises nothing on a genuine DB/training failure — that's the
    caller's job to catch, same shape as every other orchestrate.py
    stage (run_mining_pass, detect_anomalies, etc. all let real
    exceptions propagate to the caller's try/except, not swallowed
    here)."""
    rows = fetch_training_rows_pooled(niches=None)

    if len(rows) < min_sample_size:
        return {
            "status": "insufficient_data",
            "n_training_rows": len(rows),
        }

    niches_represented = sorted({ann.get("niche") for ann, _ in rows if ann.get("niche")})

    t0 = time.time()
    trained = train_ensemble(rows, min_sample_size=min_sample_size)
    elapsed = time.time() - t0

    save_pooled_predictor(trained, n_training_rows=len(rows), niches_represented=niches_represented)

    fi = feature_importance(trained, top_n=10)

    return {
        "status": "ok",
        "n_training_rows": len(rows),
        "n_niches_represented": len(niches_represented),
        "elapsed_seconds": round(elapsed, 1),
        "has_gb_model": trained.get("gb_model") is not None,
        "has_mlp_model": trained.get("mlp_model") is not None,
        "top_features": [{"feature": f["feature"], "pct": f["pct"]} for f in fi],
    }
