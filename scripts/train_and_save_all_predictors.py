#!/usr/bin/env python3
"""Train + save the ONE pooled ensemble predictor across every real
niche clearing the overall sample-size floor - real fix (2026-11-08) for
the per-niche gap this script used to have: of 56 real niches with any
data, only a handful ever cleared a 50-row floor ALONE, leaving the
other 48+ niches permanently un-modeled. Pooling the training data
(niche folded in as a categorical feature - see
learn.training_data.fetch_training_rows_pooled / learn.prediction's
"niche" categorical field / learn.ensemble_models) lets every real row
contribute to ONE shared model instead of each niche needing its own
50-row floor in isolation.

Thin CLI wrapper (2026-11-08 orchestration split) around
learn.train_pooled_predictor.train_and_save_pooled_predictor - the real
logic lives there now so the SAME function can be called both from this
manual script AND from orchestrate.py's scheduled run_training_cycle,
without duplicating the training/saving logic in two places.

Run this manually any time you want a fresh pooled model right now -
run_training_cycle (via server.py's /run-training-cycle, on its own
n8n schedule) now also calls the same function periodically, so this
script is for ad-hoc/manual runs, not the only way the model gets
retrained.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from qualume.learn.train_pooled_predictor import train_and_save_pooled_predictor


def main():
    print("Fetching pooled training rows across every real niche...")
    result = train_and_save_pooled_predictor()

    if result["status"] == "insufficient_data":
        print(f"FAILED: only {result['n_training_rows']} real rows, below the "
              f"50-row floor. Not saving a model trained on too little data.")
        return

    print(f"Pooled rows: {result['n_training_rows']}")
    print(f"Niches represented: {result['n_niches_represented']}")
    print(f"[{result['elapsed_seconds']}s] Trained + saved pooled predictor -> data/models/pooled_predictor.joblib")
    print(f"  RandomForest: real model, {'GB' if result['has_gb_model'] else 'no GB'}, "
          f"{'MLP' if result['has_mlp_model'] else 'no MLP (below MIN_ROWS_FOR_MLP)'}")

    print("\nTop 10 features (RandomForest importance):")
    for f in result["top_features"]:
        print(f"  {f['feature']}: {f['pct']}%")


if __name__ == "__main__":
    main()
