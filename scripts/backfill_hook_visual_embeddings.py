#!/usr/bin/env python3
"""Opt-in backfill for hook-window visual embeddings — see
.hermes/plans/2026-11-14_hook-window-embeddings-and-isolated-validation.md.

UNLIKE scripts/backfill_visual_embeddings.py (whole-video, $200-380 real
one-time cost), this is expected to be ~free: hook windows are ~3s, so
total real pixel volume for the full ~6,400-candidate backlog is ~53B
pixels (confirmed estimate in the plan) — comfortably inside Voyage's
150B free-pixels/month tier. Still run it once and report the REAL
succeeded/failed/skipped counts rather than assuming.

Usage: uv run python scripts/backfill_hook_visual_embeddings.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from concurrent.futures import ThreadPoolExecutor, as_completed

from qualume.learn.hook_visual_embedding import embed_and_store_hook

EMBEDDING_CONCURRENCY = 2  # lowered 4->2 on 2026-11-14 after this script's
# own run crashed OrbStack mid-backfill (docker.sock vanished, Postgres
# connection refused) and the user asked for lighter load on their
# machine. Was previously matched to orchestrate.py's own constant
# (lowered 8->4 after the 2026-10-31 OOM/OrbStack-hang incident) — this
# value has now diverged from that one deliberately, for this script
# only, since ffmpeg+Voyage calls here run natively (not inside the
# OrbStack VM) and still compete for the same real CPU/RAM.


def _find_pending() -> list[str]:
    from qualume.db.connection import get_connection

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT eci.id FROM external_content_items eci
                JOIN external_creative_dna ecd ON ecd.external_content_item_id = eci.id
                LEFT JOIN hook_visual_embeddings hve ON hve.external_content_item_id = eci.id
                WHERE eci.local_video_path IS NOT NULL
                  AND hve.id IS NULL
                  AND ecd.id = (
                      SELECT id FROM external_creative_dna ecd2
                      WHERE ecd2.external_content_item_id = eci.id
                      ORDER BY analyzed_at DESC LIMIT 1
                  )
            """)
            return [str(r[0]) for r in cur.fetchall()]
    finally:
        conn.close()


def main():
    pending = _find_pending()
    print(f"Hook-visual embedding backfill: {len(pending)} pending items.")
    succeeded, failed = 0, 0
    with ThreadPoolExecutor(max_workers=EMBEDDING_CONCURRENCY) as executor:
        futures = {executor.submit(embed_and_store_hook, item_id): item_id for item_id in pending}
        for future in as_completed(futures):
            try:
                future.result()
                succeeded += 1
            except Exception as e:
                failed += 1
                print(f"FAILED {futures[future]}: {type(e).__name__}: {e}")
    print(f"Succeeded: {succeeded}  Failed: {failed}")


if __name__ == "__main__":
    main()
