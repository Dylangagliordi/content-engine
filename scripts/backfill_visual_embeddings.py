#!/usr/bin/env python3
"""Opt-in, manually-triggered visual embedding backfill — the user's
explicit 2026-11-09 decision (see
.hermes/plans/2026-11-09_split-visual-embedding-from-discovery.md):
transcript embedding stays in the live, always-on discovery loop (it's
essentially free, Voyage's 200M-token/month free tier), but VISUAL
embedding is real signal (13.0% of the pooled model's feature
importance) with a real one-time cost to clear the backlog ($200-380
at ~21K-video volume, Voyage multimodal-3.5 pricing) and is the
smallest/least-productive of the three embedding channels (4 insights
ever from visual_clustering vs. 25 from transcript_clustering, 12 from
mining) — so it's now dormant by default. Run this script by hand
whenever the user decides to spend the money.

NOT wired into orchestrate.py or server.py at all — same
"thin CLI wrapper around the real logic" pattern as
scripts/train_and_save_all_predictors.py, just calling
embed_pending_visual() (split out of run_visual_cluster_pass in the
same 2026-11-09 change) instead of a training function.

Usage: uv run python scripts/backfill_visual_embeddings.py
Accepts no arguments — runs once over whatever's currently pending,
then exits. Run it again later to pick up anything newly downloaded
since the last run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from qualume.learn.run_visual_cluster_pass import embed_pending_visual


def main():
    print("Embedding pending visual items (Voyage multimodal-3.5)...")
    print("This costs real money ($0.60/billion pixels after the 150B free/month tier) — "
          "make sure that's intended before leaving this running.")

    result = embed_pending_visual()

    print(f"Succeeded: {result['succeeded']}")
    print(f"Failed: {result['failed']}")
    print(f"Skipped (no video/annotation yet): {result['skipped_no_video']}")
    print("\nDone. Visual clustering (run_discovery_cycle / run_visual_cluster_pass) "
          "will pick up these newly-embedded videos on its next normal run — "
          "no separate step needed.")


if __name__ == "__main__":
    main()
