"""Hook-window visual embedding — the hook-only complement to
visual_embedding.py (which samples the whole video). See
.hermes/plans/2026-11-14_hook-window-embeddings-and-isolated-validation.md.
"""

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
