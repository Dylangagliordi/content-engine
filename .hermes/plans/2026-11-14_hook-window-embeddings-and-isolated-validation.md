# Hook-window embeddings (visual + text) + isolated held-out validation

## Why

User's framing: hook is the main driver of performance, but today's embedding
signal is diluted two ways:

1. **Visual embedding samples the WHOLE video.** `learn/visual_embedding.py`'s
   `pick_frame_count`/`extract_frames` spread frames evenly across the entire
   video duration (`timestamps = duration * (i+0.5)/n_frames` for the full
   `duration`). A video's hook (first ~3s) gets 1-2 frames out of many; most
   frames come from the middle/outro. There is no hook-only visual embedding
   anywhere in this codebase today — confirmed by reading `visual_embedding.py`
   end to end.
2. **Nobody has checked whether hook_text embedding generalizes, in isolation.**
   `emb_hook_*` (via `text_embedding_features.py`) is 45.9% of the pooled
   predictor's `feature_importances_` (Nov 8-9 measurement) — but that's an
   in-sample, Gini-based reliance score computed jointly with ~30+ other
   features in the same RF/GB/MLP ensemble whose WHOLE-bundle held-out R² is
   ~0/negative (Nov 13 finding, `ensemble_models.train_ensemble`). Nobody has
   stripped hook_text embedding down to just itself and run it through that
   same honest 80/20 split to see if IT ALONE predicts above-zero R² on
   unseen videos. That specific test has never been run — confirmed by
   reading `ensemble_models.py`/`prediction.py` (always run as the full merged
   vector, never a single isolated embedding source).

This plan builds a hook-window visual embedding (keyed to the SAME time
window hook_text is already derived from, so the two are genuinely aligned —
not two independently-defined "hook" concepts), then runs hook_text alone,
hook_visual alone, and the two combined through the honest leak-safe
train/test split methodology Nov 13 already proved correct on synthetic data,
reporting real held-out R²/MAE for each — the direct answer to "does the hook
specifically predict performance, isolated from everything else."

## Real numbers confirmed before writing this plan (not guessed)

- `script_structure_timeline IS NOT NULL`: 6,412 rows (the "hook" beat lookup
  this plan's window logic depends on).
- Non-empty `hook_text`: 5,398 rows.
- Latest-annotation-version rows with both a real niche AND a real
  `local_video_path` (i.e. embeddable candidates): **6,409 rows**.
- A real sampled video: 1080x1920, ~31.8s duration. At ~4 hook frames/video
  (this plan's chosen default, see Part 1) and 1080x1920 px/frame:
  ~8.3M px/video x 6,409 videos ≈ **~53B pixels total** — comfortably inside
  Voyage's 150B free-pixels/month tier (confirmed free-tier number already
  used by the existing `backfill_visual_embeddings.py`'s own cost callout).
  **Expected real-dollar cost of the one-time hook-visual backfill: $0**,
  unlike the existing full-video visual backfill which was real paid spend
  ($200-380) — this is cheap specifically BECAUSE it's windowed to ~3s
  instead of the whole video. State this plainly when reporting results;
  don't let the existing backfill script's cost-warning habit cause a false
  alarm here.
- ffmpeg/ffprobe already on PATH (`/opt/homebrew/bin/ffmpeg`,
  `/opt/homebrew/bin/ffprobe`) — no new dependency.
- `visual_embeddings` currently has 779 rows, `transcript_embeddings` 712 —
  this plan's new `hook_visual_embeddings` table starts at 0 and the backfill
  script (Part 4) is what populates it; running the backfill is itself part
  of this plan's "Done when" criteria (Part 5 needs real rows to validate
  against), not deferred to a future session like the full-video visual
  backfill was.

## Scope (this plan only — do not expand)

1. A shared, testable **hook-window function** — the SAME window hook_text is
   already derived from (`annotate/gemini_watcher.py`'s `_hook_window`: the
   beat literally named `"hook"` in `script_structure_timeline`, else a
   `(0.0, 3.0)` fallback) — re-implemented against raw DB-shaped dicts (JSONB
   rows, not the Pydantic `ScriptBeat` objects `_hook_window` expects) so hook
   text and hook visual are guaranteed to describe the exact same time range
   per video, never two independently-drifting definitions of "hook."
2. A new, SEPARATE embedding pipeline (`hook_visual_embedding.py`, parallel to
   `visual_embedding.py`, not a modification of it) that extracts frames ONLY
   from that hook window and embeds them via the same Voyage
   `voyage-multimodal-3.5` model, into a new table (`hook_visual_embeddings`).
3. An opt-in backfill script over the real ~6,400 candidate videos (same
   "manually triggered, cost called out" pattern as
   `scripts/backfill_visual_embeddings.py`), run as part of this plan (see
   real numbers above — real $ cost is ~$0 here, unlike the full-video one).
4. A standalone, one-off diagnostic script that isolates and held-out-validates
   THREE feature configurations — hook_text embedding alone, hook_visual
   embedding alone, hook_text+hook_visual combined — using the SAME leak-safe
   80/20 split methodology `ensemble_models.train_ensemble` already proved
   correct (same `train_test_split`, same fit-train-only-then-.transform-test
   discipline, real `r2_score`/`mean_absolute_error`). Reports real held-out
   R²/MAE for each configuration, honestly (including if all three come back
   near zero — that would itself be a real, reportable finding, same honesty
   standard as the Nov 13 predictor validation).

## Explicitly out of scope (future sessions)

- Modifying `visual_embedding.py`, `text_embedding_features.py`,
  `training_data.py`, or `prediction.py`'s LIVE feature-vector pipeline to
  wire hook-visual embedding into the production pooled predictor — this
  plan's job is to answer "does hook content predict performance, isolated",
  not to immediately rebuild the live model around the answer. If the
  isolated validation shows real signal, wiring it into the production
  predictor is a follow-up plan, not this one.
- Running the hook-window embeddings or validation through
  `run_discovery_cycle()` / n8n scheduling — one-off script runs only, same
  "prove it standalone first" discipline as the pooled-mining plan just
  shipped.
- Cluster-then-Mann-Whitney mining on hook embeddings (the
  `transcript_clustering.py`/`visual_clustering.py` style of validation,
  which IS a real complementary technique to the held-out-R² approach this
  plan uses) — flagged as a good follow-up but not built here, to keep this
  plan's scope to the one specific question asked.
- Re-deriving `hook_text` itself or touching `derive_hook_fields` /
  `annotate/gemini_watcher.py` in any way — hook_text's derivation is already
  correct and this plan only needs to READ the existing window logic's
  shape, never call or modify the live annotation path.
- Adaptive (cuts_per_min-scaled) frame budgeting for the hook window, unlike
  full-video `pick_frame_count` — a ~3s window is short enough that a fixed
  small frame count (Part 1) is simpler and sufficient; revisit only if a
  real cluster-quality problem shows up later.

## Part 1: Hook-window helper + fixed small frame budget

**File: `src/qualume/learn/hook_visual_embedding.py`** (new module)

```python
HOOK_FALLBACK_WINDOW_SEC = (0.0, 3.0)  # identical fallback to
# annotate/gemini_watcher.py's own HOOK_FALLBACK_WINDOW_SEC — duplicated
# (not imported) deliberately: this module must never import from
# annotate/gemini_watcher (the live annotation path) just to get two
# float constants, per this plan's own explicit "never touch the live
# annotation path" scope note above.

HOOK_FRAMES = 4  # fixed, not adaptive (see plan's "Explicitly out of
# scope" — a ~3s window doesn't need cuts_per_min scaling the way a
# 30-90s full video does).


def hook_window_from_timeline(timeline: list[dict] | None) -> tuple[float, float]:
    """Dict-shaped equivalent of annotate/gemini_watcher._hook_window,
    operating on raw script_structure_timeline JSONB (list of
    {"beat": str, "start_sec": float, "end_sec": float} dicts, as stored
    — NOT Pydantic ScriptBeat objects) so this module never needs to
    import the annotation pipeline. Returns the beat literally named
    "hook" (case/whitespace-insensitive, same as the original), else
    HOOK_FALLBACK_WINDOW_SEC. None/empty timeline -> fallback."""
    for beat in (timeline or []):
        if str(beat.get("beat", "")).strip().lower() == "hook":
            return float(beat["start_sec"]), float(beat["end_sec"])
    return HOOK_FALLBACK_WINDOW_SEC
```

**Step 1: write the failing test first.**

File: `tests/test_hook_visual_embedding.py` (new)

```python
from qualume.learn.hook_visual_embedding import (
    HOOK_FALLBACK_WINDOW_SEC,
    hook_window_from_timeline,
)


def test_hook_window_from_timeline_finds_the_hook_beat():
    timeline = [
        {"beat": "hook", "start_sec": 0.0, "end_sec": 2.4},
        {"beat": "problem", "start_sec": 2.4, "end_sec": 8.0},
    ]
    assert hook_window_from_timeline(timeline) == (0.0, 2.4)


def test_hook_window_from_timeline_is_case_and_whitespace_insensitive():
    timeline = [{"beat": " Hook ", "start_sec": 0.0, "end_sec": 3.1}]
    assert hook_window_from_timeline(timeline) == (0.0, 3.1)


def test_hook_window_from_timeline_falls_back_without_a_hook_beat():
    timeline = [{"beat": "cold_open", "start_sec": 0.0, "end_sec": 5.0}]
    assert hook_window_from_timeline(timeline) == HOOK_FALLBACK_WINDOW_SEC


def test_hook_window_from_timeline_falls_back_on_empty_or_none_timeline():
    assert hook_window_from_timeline([]) == HOOK_FALLBACK_WINDOW_SEC
    assert hook_window_from_timeline(None) == HOOK_FALLBACK_WINDOW_SEC
```

Run: `cd ~/qualume && uv run pytest tests/test_hook_visual_embedding.py -v`
Expected: FAIL (`hook_visual_embedding` module doesn't exist yet).

**Step 2: implement `hook_visual_embedding.py`'s window function (above),
re-run, expect 4 passed.** No DB, no ffmpeg, no network — pure logic, fast.

## Part 2: Hook-window frame extraction + embedding

Still in `src/qualume/learn/hook_visual_embedding.py`, add:

```python
EMBEDDING_MODEL = "voyage-multimodal-3.5"  # same model as visual_embedding.py
# — same provider/model-selection reasoning already documented there,
# not re-litigated here.

_voyage_client = None  # same lazy-singleton pattern as visual_embedding.py
# / transcript_embedding.py — duplicated deliberately (3rd copy of the
# same 6 lines), same "never import the annotation/embedding path just
# to share a client constructor" discipline as Part 1's constant.


def _get_voyage_client():
    global _voyage_client
    if _voyage_client is None:
        import os
        import voyageai
        from dotenv import load_dotenv
        load_dotenv()
        _voyage_client = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
    return _voyage_client


def extract_hook_frames(video_path: str, start_sec: float, end_sec: float,
                         n_frames: int = HOOK_FRAMES) -> list:
    """Evenly-spaced frame extraction from [start_sec, end_sec) ONLY —
    the real fix this plan exists for (visual_embedding.extract_frames
    samples the WHOLE video; this samples ONLY the hook window). Same
    ffmpeg -ss/-frames:v 1 subprocess pattern as extract_frames, just
    windowed instead of spanning the full duration.

    Clips end_sec to the video's real duration (ffprobe) first — a real
    edge case: a video shorter than the nominal hook window (e.g. a
    1.5s video with the 0-3s fallback) must not ask ffmpeg to seek past
    EOF. Raises FileNotFoundError on a missing path, same discipline as
    extract_frames."""
    import os
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"extract_hook_frames: no such file: {video_path}")

    import io
    import subprocess
    from PIL import Image

    real_duration = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", video_path],
        capture_output=True, text=True, check=True,
    ).stdout.strip())
    end_sec = min(end_sec, real_duration)
    start_sec = min(start_sec, end_sec)

    window = max(end_sec - start_sec, 0.1)  # never a zero/negative span
    timestamps = [start_sec + window * (i + 0.5) / n_frames for i in range(n_frames)]

    frames = []
    for ts in timestamps:
        result = subprocess.run(
            ["ffmpeg", "-ss", str(ts), "-i", video_path, "-frames:v", "1",
             "-f", "image2pipe", "-vcodec", "png", "-"],
            capture_output=True, check=True,
        )
        frames.append(Image.open(io.BytesIO(result.stdout)))
    return frames


def embed_hook_frames(frames: list) -> list:
    """Identical call shape to visual_embedding.embed_frames (one frame
    LIST -> one 1024-dim vector), same model, same input_type='document'
    reasoning."""
    client = _get_voyage_client()
    result = client.multimodal_embed(inputs=[frames], model=EMBEDDING_MODEL, input_type="document")
    return list(result.embeddings[0])
```

**Step 1: write the failing tests first.**

Append to `tests/test_hook_visual_embedding.py`:

```python
def test_extract_hook_frames_returns_requested_count_as_pil_images():
    """Real ffmpeg call against a real local video — same 'not mocked,
    this IS the real extraction path' discipline as
    test_visual_embedding.py's own test_extract_frames_... test."""
    import glob
    from PIL import Image
    from qualume.learn.hook_visual_embedding import extract_hook_frames

    real_videos = glob.glob("data/raw_videos/*.mp4")
    assert real_videos, "need at least one real downloaded video to test against"

    frames = extract_hook_frames(real_videos[0], start_sec=0.0, end_sec=3.0, n_frames=4)
    assert len(frames) == 4
    for frame in frames:
        assert isinstance(frame, Image.Image)


def test_extract_hook_frames_clips_to_real_video_duration():
    """A hook window that nominally extends past a SHORT real video's
    actual duration must not crash ffmpeg by seeking past EOF."""
    import glob
    from qualume.learn.hook_visual_embedding import extract_hook_frames

    real_videos = glob.glob("data/raw_videos/*.mp4")
    assert real_videos
    # deliberately absurd end_sec — exercises the real-duration clip path
    frames = extract_hook_frames(real_videos[0], start_sec=0.0, end_sec=99999.0, n_frames=3)
    assert len(frames) == 3


def test_extract_hook_frames_raises_on_missing_file():
    import pytest
    from qualume.learn.hook_visual_embedding import extract_hook_frames

    with pytest.raises(FileNotFoundError):
        extract_hook_frames("data/raw_videos/does_not_exist_12345.mp4", 0.0, 3.0)


def test_embed_hook_frames_returns_one_1024_dim_vector():
    """REAL Voyage API call — costs real (tiny) money, same as
    test_visual_embedding.py's own test_embed_frames_... test already
    does for the full-video path. Do not mock this; it is the actual
    integration point."""
    import glob
    from qualume.learn.hook_visual_embedding import extract_hook_frames, embed_hook_frames

    real_videos = glob.glob("data/raw_videos/*.mp4")
    assert real_videos
    frames = extract_hook_frames(real_videos[0], 0.0, 3.0, n_frames=3)

    vector = embed_hook_frames(frames)
    assert isinstance(vector, list)
    assert len(vector) == 1024
    assert all(isinstance(v, float) for v in vector)
```

Run: `uv run pytest tests/test_hook_visual_embedding.py -v`
Expected: the 4 new tests FAIL (functions don't exist), the 4 Part-1 tests
still PASS.

**Step 2: implement `extract_hook_frames`/`embed_hook_frames` (above),
re-run — expect 8 passed.** This step makes ~2 real (cheap) Voyage API
calls, matching the existing `test_visual_embedding.py`'s own real-API-call
test pattern — not a new precedent for this codebase.

## Part 3: DB table + DB-aware `embed_and_store_hook`

**New migration file: `src/qualume/db/migrations/0NN_hook_visual_embeddings.sql`**
(use the next real sequential number — check
`ls src/qualume/db/migrations/ | tail -3` at implementation time; do not
guess the number here).

```sql
-- hook_visual_embeddings: the hook-WINDOW-ONLY complement to
-- visual_embeddings (which samples the whole video). Separate table
-- (not an added column on visual_embeddings) for the same reason
-- visual_embeddings itself is separate from transcript_embeddings —
-- two genuinely different signals, fused only after each is proven
-- independently (see .hermes/plans/2026-11-14_hook-window-embeddings-
-- and-isolated-validation.md).
--
-- hook_start_sec/hook_end_sec are provenance (same discipline as
-- visual_embeddings.n_frames_used/cuts_per_min_at_embed_time): the
-- window is DERIVED per-video from script_structure_timeline's "hook"
-- beat (or a 0-3s fallback), not a fixed constant, so recording what
-- was actually used makes later investigation possible without
-- re-deriving it from a possibly-since-changed annotation row.
CREATE TABLE hook_visual_embeddings (
    id                        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    external_content_item_id  UUID NOT NULL UNIQUE
                              REFERENCES external_content_items(id),
    embedding                 JSONB NOT NULL,
    n_frames_used             INTEGER NOT NULL,
    hook_start_sec            FLOAT NOT NULL,
    hook_end_sec              FLOAT NOT NULL,
    embedding_model           TEXT NOT NULL,
    embedded_at               TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_hook_visual_embeddings_content_item
    ON hook_visual_embeddings(external_content_item_id);
```

Apply it the same way this project always applies migrations (check
`src/qualume/db/` for the real migration-runner command/script before
assuming `psql -f`; do not invent a mechanism — read how the most recent
existing migration was actually applied, e.g. via git log / session-context,
or ask the user if genuinely undocumented).

**Add to `hook_visual_embedding.py`:**

```python
def embed_and_store_hook(external_content_item_id: str) -> str:
    """DB-aware wrapper, same shape/dedup discipline as
    visual_embedding.embed_and_store: pulls local_video_path (external_
    content_items) + script_structure_timeline (latest external_
    creative_dna row), derives the hook window via
    hook_window_from_timeline, extracts HOOK_FRAMES frames from ONLY
    that window, embeds, upserts a hook_visual_embeddings row.

    Skips the real API call (returns the EXISTING row id) when a row
    already exists with the SAME hook window (hook_start_sec/
    hook_end_sec unchanged) AND the same n_frames_used — same
    "don't redo real work" discipline as visual_embedding.embed_and_store,
    keyed on window+frame-count since there's no single text hash here.

    Raises ValueError if no local_video_path or no external_creative_dna
    row exists yet — same fail-loud precondition discipline as
    visual_embedding.embed_and_store."""
    from qualume.db.connection import get_connection

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT local_video_path FROM external_content_items WHERE id = %s",
                (external_content_item_id,),
            )
            row = cur.fetchone()
            if row is None or row[0] is None:
                raise ValueError(
                    f"external_content_items row {external_content_item_id} has no "
                    "local_video_path — nothing downloaded to embed from yet"
                )
            video_path = row[0]

            cur.execute(
                """SELECT script_structure_timeline FROM external_creative_dna
                   WHERE external_content_item_id = %s
                   ORDER BY analyzed_at DESC LIMIT 1""",
                (external_content_item_id,),
            )
            dna_row = cur.fetchone()
            if dna_row is None:
                raise ValueError(
                    f"external_content_items row {external_content_item_id} has no "
                    "external_creative_dna row yet"
                )
            timeline = dna_row[0]
    finally:
        conn.close()

    start_sec, end_sec = hook_window_from_timeline(timeline)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, n_frames_used, hook_start_sec, hook_end_sec
                   FROM hook_visual_embeddings WHERE external_content_item_id = %s""",
                (external_content_item_id,),
            )
            existing = cur.fetchone()

            if existing is not None and existing[1] == HOOK_FRAMES \
               and existing[2] == start_sec and existing[3] == end_sec:
                return str(existing[0])

            frames = extract_hook_frames(video_path, start_sec, end_sec, HOOK_FRAMES)
            vector = embed_hook_frames(frames)

            import json
            if existing is not None:
                cur.execute(
                    """UPDATE hook_visual_embeddings
                       SET embedding = %s, n_frames_used = %s,
                           hook_start_sec = %s, hook_end_sec = %s,
                           embedding_model = %s, embedded_at = now()
                       WHERE id = %s""",
                    (json.dumps(vector), HOOK_FRAMES, start_sec, end_sec,
                     EMBEDDING_MODEL, existing[0]),
                )
                row_id = existing[0]
            else:
                cur.execute(
                    """INSERT INTO hook_visual_embeddings
                       (external_content_item_id, embedding, n_frames_used,
                        hook_start_sec, hook_end_sec, embedding_model)
                       VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
                    (external_content_item_id, json.dumps(vector), HOOK_FRAMES,
                     start_sec, end_sec, EMBEDDING_MODEL),
                )
                row_id = cur.fetchone()[0]
        conn.commit()
        return str(row_id)
    finally:
        conn.close()
```

**Step 1: write the failing DB-integration test first** (mirrors
`test_visual_embedding.py`'s `TestEmbedAndStore` class exactly — real
Postgres, real cleanup in `finally`):

```python
class TestEmbedAndStoreHook:
    def _make_real_content_item_with_dna(self, video_path, timeline):
        import json
        import uuid
        from qualume.db.connection import get_connection

        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO external_content_items
                       (watched_account_id, platform, platform_video_id, url, local_video_path)
                       SELECT id, 'tiktok', %s, %s, %s FROM watched_accounts LIMIT 1
                       RETURNING id""",
                    (f"test_hookvis_{uuid.uuid4().hex}",
                     f"https://tiktok.com/test/{video_path}", video_path),
                )
                content_item_id = cur.fetchone()[0]
                cur.execute(
                    """INSERT INTO external_creative_dna
                       (external_content_item_id, script_structure_timeline,
                        analysis_model, analysis_prompt_version)
                       VALUES (%s, %s, 'test', 'test')""",
                    (content_item_id, json.dumps(timeline)),
                )
            conn.commit()
            return str(content_item_id)
        finally:
            conn.close()

    def _cleanup(self, content_item_id):
        from qualume.db.connection import get_connection
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM hook_visual_embeddings WHERE external_content_item_id = %s", (content_item_id,))
                cur.execute("DELETE FROM external_creative_dna WHERE external_content_item_id = %s", (content_item_id,))
                cur.execute("DELETE FROM external_content_items WHERE id = %s", (content_item_id,))
            conn.commit()
        finally:
            conn.close()

    def test_embed_and_store_hook_persists_a_real_row_with_the_derived_window(self):
        import glob
        from qualume.learn.hook_visual_embedding import embed_and_store_hook

        real_videos = glob.glob("data/raw_videos/*.mp4")
        assert real_videos
        timeline = [{"beat": "hook", "start_sec": 0.0, "end_sec": 2.5},
                    {"beat": "problem", "start_sec": 2.5, "end_sec": 8.0}]
        content_item_id = self._make_real_content_item_with_dna(real_videos[0], timeline)
        try:
            row_id = embed_and_store_hook(content_item_id)
            assert row_id

            from qualume.db.connection import get_connection
            conn = get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT hook_start_sec, hook_end_sec, embedding_model FROM hook_visual_embeddings WHERE external_content_item_id = %s",
                        (content_item_id,),
                    )
                    start, end, model = cur.fetchone()
                    assert start == 0.0
                    assert end == 2.5  # the REAL "hook" beat, not the 0-3s fallback
                    assert model == "voyage-multimodal-3.5"
            finally:
                conn.close()
        finally:
            self._cleanup(content_item_id)
```

Run: `uv run pytest tests/test_hook_visual_embedding.py -v`
Expected: this one test FAILS first (table/function don't exist), then
PASSES after the migration is applied and `embed_and_store_hook` is
implemented. Full file should be 9 passed after this step.

## Part 4: Backfill script over the real ~6,400 candidates

**File: `scripts/backfill_hook_visual_embeddings.py`** (new, same shape as
`scripts/backfill_visual_embeddings.py`):

```python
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

EMBEDDING_CONCURRENCY = 4  # same real concurrency ceiling as orchestrate.py's
# own constant (lowered 8->4 after the real 2026-10-31 OOM/OrbStack-hang
# incident) — duplicated as a literal rather than imported, same "never
# import the live orchestration module just for one constant" discipline
# as Parts 1-2's duplicated fallback-window/model constants.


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
```

Run it (background, since ~6,400 items at concurrency 4 will take real
wall-clock time — use the same backgrounded-with-notify pattern the pooled-
mining session used, not a blind foreground wait):

```
uv run python scripts/backfill_hook_visual_embeddings.py
```

**Verify afterward with a DB count, not by trusting the script's own
stdout**:

```sql
SELECT count(*) FROM hook_visual_embeddings;
```

Expect a number close to (but possibly below, due to real per-item
failures — a video file that's corrupt/too-short/etc.) 6,409.

## Part 5: Isolated held-out validation — the real answer to the question

**File: `scripts/validate_hook_embeddings_isolated.py`** (new, standalone —
does NOT touch `training_data.py`/`prediction.py`/`ensemble_models.py`,
per this plan's explicit scope boundary; reuses only their already-proven
PRIMITIVES: `fit_hook_text_embeddings`/`transform_hook_text` from
`text_embedding_features.py`, `fit_stored_embeddings`/
`transform_stored_embedding` from `stored_embedding_features.py`, and
`train_test_split`/`r2_score`/`mean_absolute_error` from sklearn — same
imports `ensemble_models.py` already uses).

```python
#!/usr/bin/env python3
"""One-off diagnostic: does hook_text embedding, hook_visual embedding,
or the two combined predict performance ABOVE the training mean on
UNSEEN videos — in ISOLATION, not buried inside the full ~30-feature
ensemble whose combined held-out R² was already shown near-zero/negative
(Nov 13 finding). See
.hermes/plans/2026-11-14_hook-window-embeddings-and-isolated-validation.md.

Does NOT write anywhere, does NOT touch training_data.py/prediction.py's
live feature pipeline — pure read + report.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from qualume.learn.baseline import performance_vs_baseline
from qualume.learn.stored_embedding_features import fit_stored_embeddings, transform_stored_embedding
from qualume.learn.text_embedding_features import fit_hook_text_embeddings, transform_hook_text

MIN_ROWS = 50  # same floor as train_predictor's own min_sample_size default


def fetch_rows() -> list[dict]:
    """Every real item with BOTH a real performance baseline AND at
    least one of (hook_text, hook_visual_embedding_vector) — self-
    contained query, deliberately NOT reusing training_data.py's
    _fetch_candidate_items (that function has no hook_visual_embeddings
    JOIN and this plan's own scope explicitly excludes modifying it)."""
    from qualume.db.connection import get_connection

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT eci.id, ecd.hook_text, hve.embedding
                FROM external_content_items eci
                JOIN external_creative_dna ecd ON ecd.external_content_item_id = eci.id
                LEFT JOIN hook_visual_embeddings hve ON hve.external_content_item_id = eci.id
                WHERE ecd.id = (
                    SELECT id FROM external_creative_dna ecd2
                    WHERE ecd2.external_content_item_id = eci.id
                    ORDER BY analyzed_at DESC LIMIT 1
                )
            """)
            rows = cur.fetchall()
    finally:
        conn.close()

    out = []
    for item_id, hook_text, hook_visual_vector in rows:
        try:
            ratio = performance_vs_baseline(str(item_id))["ratio_to_median"]
        except ValueError:
            continue
        out.append({
            "item_id": str(item_id),
            "hook_text": hook_text or "",
            "hook_visual_vector": list(hook_visual_vector) if hook_visual_vector is not None else None,
            "ratio": float(ratio),
        })
    return out


def _held_out_r2_for(rows: list[dict], use_text: bool, use_visual: bool) -> dict | None:
    """Leak-safe 80/20 split (train_test_split FIRST, embedders fit on
    train only, test rows only ever .transform()-ed) — IDENTICAL
    discipline to ensemble_models.train_ensemble's own leak-safety, just
    for ONE isolated feature source (or two) instead of the full ~30-
    feature vector. A plain RandomForestRegressor (not the 3-model
    ensemble) is enough here — this is a diagnostic about the FEATURE,
    not a production model comparison."""
    usable = [r for r in rows if (not use_visual or r["hook_visual_vector"] is not None)]
    if len(usable) < MIN_ROWS:
        return None

    train, test = train_test_split(usable, test_size=0.2, random_state=42)

    text_embedder = fit_hook_text_embeddings([r["hook_text"] for r in train]) if use_text else None
    visual_embedder = None
    if use_visual:
        visual_embedder = fit_stored_embeddings(
            [r["hook_visual_vector"] for r in train], [None] * len(train)
        )
    if use_text and text_embedder is None:
        return None
    if use_visual and visual_embedder is None:
        return None

    def _vectorize(r):
        vec = []
        if use_text:
            vec += transform_hook_text(text_embedder, r["hook_text"])
        if use_visual:
            vec += transform_stored_embedding(visual_embedder, r["hook_visual_vector"])
        return vec

    X_train = [_vectorize(r) for r in train]
    y_train = [r["ratio"] for r in train]
    X_test = [_vectorize(r) for r in test]
    y_test = [r["ratio"] for r in test]

    model = RandomForestRegressor(n_estimators=100, random_state=42, min_samples_leaf=2)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return {
        "n_train": len(train), "n_test": len(test),
        "held_out_r2": float(r2_score(y_test, preds)),
        "held_out_mae": float(mean_absolute_error(y_test, preds)),
    }


def main():
    rows = fetch_rows()
    print(f"Total candidate rows (real baseline + hook_text and/or hook_visual): {len(rows)}")
    n_with_visual = sum(1 for r in rows if r["hook_visual_vector"] is not None)
    print(f"Rows with a real hook_visual_embeddings vector: {n_with_visual}")
    print()

    for label, use_text, use_visual in [
        ("hook_text ALONE", True, False),
        ("hook_visual ALONE", False, True),
        ("hook_text + hook_visual COMBINED", True, True),
    ]:
        result = _held_out_r2_for(rows, use_text, use_visual)
        print(f"=== {label} ===")
        if result is None:
            print("  SKIPPED — fewer than", MIN_ROWS, "usable real rows for this configuration.")
        else:
            print(f"  n_train={result['n_train']} n_test={result['n_test']}")
            print(f"  held_out_r2={result['held_out_r2']:.4f}  held_out_mae={result['held_out_mae']:.4f}")
        print()


if __name__ == "__main__":
    main()
```

**Run it** (after Part 4's backfill has real rows — this script is the
whole point of the plan, run it for real, report the real numbers, do not
guess or round favorably):

```
uv run python scripts/validate_hook_embeddings_isolated.py
```

## Tests to run before declaring this plan done

```
uv run pytest tests/test_hook_visual_embedding.py -v
```
Expected: all passing (Part 1: 4, Part 2: +4 = 8, Part 3: +1 = 9).

Narrow regression check (per `qualume-pipeline-orchestration` skill's cost
discipline — never a full 500+-test suite run just to check this plan):
```
uv run pytest tests/test_visual_embedding.py tests/test_text_embedding_features.py tests/test_stored_embedding_features.py -q
```
Expected: no regressions (this plan adds a new module/table, touches
nothing existing).

## Done when

- [ ] `hook_window_from_timeline` exists, tested (4 tests, Part 1), matches
      `annotate/gemini_watcher._hook_window`'s real behavior on dict input.
- [ ] `extract_hook_frames`/`embed_hook_frames` exist, tested (4 tests,
      Part 2, including 2 real-API-call tests matching the existing
      `test_visual_embedding.py` precedent).
- [ ] `hook_visual_embeddings` table exists (migration applied for real,
      not just written), `embed_and_store_hook` exists and tested (1 test,
      Part 3, real DB row with the real derived window asserted).
- [ ] Backfill run for real against the real ~6,400-candidate backlog;
      real succeeded/failed counts reported, real `SELECT count(*)` from
      `hook_visual_embeddings` confirmed (not assumed from script stdout).
- [ ] `validate_hook_embeddings_isolated.py` run for real; REAL held-out
      R²/MAE reported for all three configurations (hook_text alone,
      hook_visual alone, combined) — honestly, including if all three are
      near zero (that is itself the real, reportable answer to the user's
      original question, same honesty standard as every other validation
      in this project).
- [ ] `docs/session-context.md` updated with the real result at the top.
