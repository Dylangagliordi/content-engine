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
