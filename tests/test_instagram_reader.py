"""Tests for Instagram static-post ingestion. See
src/qualume/ingest/instagram_reader.py for scope notes (statics only —
single-image and photo-carousel posts, NOT reels/video).

Instaloader's own Profile/Post objects are never constructed directly in
these tests (same "mock the network boundary function" discipline as
test_tiktok_reader.py mocking fetch_account_videos) — fetch_account_posts
is mocked to return already-normalized dicts shaped like what
parse_post_entry expects to receive from the real instaloader-backed
implementation.
"""
import os
import uuid
from unittest.mock import patch, MagicMock

from qualume.ingest.instagram_reader import (
    parse_post_entry,
    ingest_posts_for_account,
    download_pending_post_images,
)
from qualume.db.watchlist import add_watched_account
from qualume.db.connection import get_connection


def _cleanup_account(handle: str):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """DELETE FROM external_content_images
                   WHERE external_content_item_id IN (
                       SELECT eci.id FROM external_content_items eci
                       JOIN watched_accounts wa ON wa.id = eci.watched_account_id
                       WHERE wa.handle = %s)""",
                (handle,),
            )
            cur.execute(
                """DELETE FROM external_performance_snapshots
                   WHERE external_content_item_id IN (
                       SELECT eci.id FROM external_content_items eci
                       JOIN watched_accounts wa ON wa.id = eci.watched_account_id
                       WHERE wa.handle = %s)""",
                (handle,),
            )
            cur.execute(
                """DELETE FROM external_content_items
                   WHERE watched_account_id IN (
                       SELECT id FROM watched_accounts WHERE handle = %s)""",
                (handle,),
            )
            cur.execute("DELETE FROM watched_accounts WHERE handle = %s", (handle,))
        conn.commit()
    finally:
        conn.close()


def _fake_single_image_post(shortcode="ABC123", likes=500, comments=20):
    return {
        "shortcode": shortcode,
        "url": f"https://www.instagram.com/p/{shortcode}/",
        "caption": "test caption",
        "timestamp": "2026-01-01T12:00:00",
        "likes": likes,
        "comments": comments,
        "is_video": False,
        "images": [{"url": "https://cdn.instagram.com/single.jpg", "is_video": False}],
    }


def _fake_carousel_post(shortcode="DEF456", n_images=3):
    return {
        "shortcode": shortcode,
        "url": f"https://www.instagram.com/p/{shortcode}/",
        "caption": "carousel caption",
        "timestamp": "2026-01-02T12:00:00",
        "likes": 1000,
        "comments": 40,
        "is_video": False,
        "images": [
            {"url": f"https://cdn.instagram.com/img{i}.jpg", "is_video": False}
            for i in range(n_images)
        ],
    }


def _fake_reel_post(shortcode="GHI789"):
    """A video reel — explicitly out of scope (statics only). Scraped and
    stored (so the account's full history is in the DB for later use) but
    tagged media_kind='video' and never routed through image download."""
    return {
        "shortcode": shortcode,
        "url": f"https://www.instagram.com/reel/{shortcode}/",
        "caption": "reel caption",
        "timestamp": "2026-01-03T12:00:00",
        "likes": 2000,
        "comments": 80,
        "is_video": True,
        "images": [],
    }


# --- parse_post_entry ---------------------------------------------------


def test_parse_post_entry_single_image_tagged_as_image():
    parsed = parse_post_entry(_fake_single_image_post())
    assert parsed["media_kind"] == "image"
    assert parsed["platform_video_id"] == "ABC123"
    assert len(parsed["image_urls"]) == 1
    assert parsed["image_urls"][0] == "https://cdn.instagram.com/single.jpg"
    assert parsed["likes"] == 500
    assert parsed["comments"] == 20


def test_parse_post_entry_carousel_tagged_as_carousel():
    parsed = parse_post_entry(_fake_carousel_post(n_images=4))
    assert parsed["media_kind"] == "carousel"
    assert len(parsed["image_urls"]) == 4
    assert parsed["image_urls"] == [
        "https://cdn.instagram.com/img0.jpg",
        "https://cdn.instagram.com/img1.jpg",
        "https://cdn.instagram.com/img2.jpg",
        "https://cdn.instagram.com/img3.jpg",
    ]


def test_parse_post_entry_video_reel_tagged_as_video_with_no_images():
    parsed = parse_post_entry(_fake_reel_post())
    assert parsed["media_kind"] == "video"
    assert parsed["image_urls"] == []


def test_parse_post_entry_handles_missing_fields_gracefully():
    minimal = {"shortcode": "XYZ", "is_video": False, "images": []}
    parsed = parse_post_entry(minimal)
    assert parsed["platform_video_id"] == "XYZ"
    assert parsed["likes"] is None
    assert parsed["comments"] is None
    # No images at all and not a video -> treated as image with zero
    # URLs found (e.g. a private/deleted post) rather than crashing.
    assert parsed["media_kind"] == "image"
    assert parsed["image_urls"] == []


# --- ingest_posts_for_account --------------------------------------------


@patch("qualume.ingest.instagram_reader.fetch_account_posts")
def test_ingest_posts_for_account_inserts_new_posts_and_images(mock_fetch):
    handle = f"test_ig_{uuid.uuid4().hex[:8]}"
    _cleanup_account(handle)
    try:
        account_id = add_watched_account("instagram", handle)
        mock_fetch.return_value = [_fake_single_image_post("P1"), _fake_carousel_post("P2", 2)]

        result = ingest_posts_for_account(account_id, handle)

        assert result["new_posts"] == 2
        assert result["refreshed_snapshots"] == 0

        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT platform_video_id, media_kind FROM external_content_items
                       WHERE watched_account_id = %s ORDER BY platform_video_id""",
                    (account_id,),
                )
                rows = dict(cur.fetchall())
        finally:
            conn.close()
        assert rows == {"P1": "image", "P2": "carousel"}
    finally:
        _cleanup_account(handle)


@patch("qualume.ingest.instagram_reader.fetch_account_posts")
def test_ingest_posts_for_account_dedupes_on_second_run(mock_fetch):
    handle = f"test_ig_dedup_{uuid.uuid4().hex[:8]}"
    _cleanup_account(handle)
    try:
        account_id = add_watched_account("instagram", handle)
        mock_fetch.return_value = [_fake_single_image_post("P1")]

        first = ingest_posts_for_account(account_id, handle)
        assert first["new_posts"] == 1

        second = ingest_posts_for_account(account_id, handle)
        assert second["new_posts"] == 0
        assert second["refreshed_snapshots"] == 1

        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM external_content_items WHERE watched_account_id = %s",
                    (account_id,),
                )
                count = cur.fetchone()[0]
        finally:
            conn.close()
        assert count == 1, "Duplicate post was inserted on re-poll"
    finally:
        _cleanup_account(handle)


@patch("qualume.ingest.instagram_reader.fetch_account_posts")
def test_ingest_posts_for_account_stores_ordered_image_urls(mock_fetch):
    handle = f"test_ig_imgs_{uuid.uuid4().hex[:8]}"
    _cleanup_account(handle)
    try:
        account_id = add_watched_account("instagram", handle)
        mock_fetch.return_value = [_fake_carousel_post("P1", 3)]
        ingest_posts_for_account(account_id, handle)

        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT ecimg.position, ecimg.source_url
                       FROM external_content_images ecimg
                       JOIN external_content_items eci ON eci.id = ecimg.external_content_item_id
                       WHERE eci.watched_account_id = %s ORDER BY ecimg.position""",
                    (account_id,),
                )
                rows = cur.fetchall()
        finally:
            conn.close()
        assert rows == [
            (0, "https://cdn.instagram.com/img0.jpg"),
            (1, "https://cdn.instagram.com/img1.jpg"),
            (2, "https://cdn.instagram.com/img2.jpg"),
        ]
    finally:
        _cleanup_account(handle)


# --- download_pending_post_images ----------------------------------------


def _image_rows(account_id: str) -> list[tuple]:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT eci.platform_video_id, ecimg.position, ecimg.local_image_path
                   FROM external_content_images ecimg
                   JOIN external_content_items eci ON eci.id = ecimg.external_content_item_id
                   WHERE eci.watched_account_id = %s
                   ORDER BY eci.platform_video_id, ecimg.position""",
                (account_id,),
            )
            return cur.fetchall()
    finally:
        conn.close()


@patch("qualume.ingest.instagram_reader.urllib.request.urlretrieve")
@patch("qualume.ingest.instagram_reader.fetch_account_posts")
def test_download_pending_post_images_downloads_and_records_paths(
    mock_fetch, mock_urlretrieve, tmp_path
):
    handle = f"test_ig_dl_{uuid.uuid4().hex[:8]}"
    _cleanup_account(handle)
    try:
        account_id = add_watched_account("instagram", handle)
        mock_fetch.return_value = [_fake_carousel_post("P1", 2)]
        ingest_posts_for_account(account_id, handle)

        dest = str(tmp_path)

        def fake_retrieve(url, filename):
            with open(filename, "wb") as f:
                f.write(b"fake image bytes")

        mock_urlretrieve.side_effect = fake_retrieve

        result = download_pending_post_images(dest_dir=dest, watched_account_id=account_id)

        assert result == {"downloaded": 2, "failed": 0}
        rows = _image_rows(account_id)
        assert rows[0][2] == os.path.join(dest, "P1_0.jpg")
        assert rows[1][2] == os.path.join(dest, "P1_1.jpg")
        for _, _, path in rows:
            assert os.path.isfile(path)
    finally:
        _cleanup_account(handle)


@patch("qualume.ingest.instagram_reader.urllib.request.urlretrieve")
@patch("qualume.ingest.instagram_reader.fetch_account_posts")
def test_download_pending_post_images_skips_video_reels(mock_fetch, mock_urlretrieve, tmp_path):
    """A reel's image_urls is always [] (video, not static) — nothing to
    download, no row created, and urlretrieve is never called for it."""
    handle = f"test_ig_reel_{uuid.uuid4().hex[:8]}"
    _cleanup_account(handle)
    try:
        account_id = add_watched_account("instagram", handle)
        mock_fetch.return_value = [_fake_reel_post("R1"), _fake_single_image_post("P1")]
        ingest_posts_for_account(account_id, handle)

        dest = str(tmp_path)

        def fake_retrieve(url, filename):
            with open(filename, "wb") as f:
                f.write(b"fake image bytes")

        mock_urlretrieve.side_effect = fake_retrieve

        result = download_pending_post_images(dest_dir=dest, watched_account_id=account_id)

        assert result == {"downloaded": 1, "failed": 0}
        rows = _image_rows(account_id)
        assert [r[0] for r in rows] == ["P1"]
    finally:
        _cleanup_account(handle)


@patch("qualume.ingest.instagram_reader.urllib.request.urlretrieve")
@patch("qualume.ingest.instagram_reader.fetch_account_posts")
def test_download_pending_post_images_survives_one_failure(mock_fetch, mock_urlretrieve, tmp_path):
    handle = f"test_ig_fail_{uuid.uuid4().hex[:8]}"
    _cleanup_account(handle)
    try:
        account_id = add_watched_account("instagram", handle)
        mock_fetch.return_value = [_fake_single_image_post("P1"), _fake_single_image_post("P2")]
        ingest_posts_for_account(account_id, handle)

        dest = str(tmp_path)

        def fake_retrieve(url, filename):
            if "single.jpg" in url and "P1" in filename:
                raise RuntimeError("simulated download failure")
            with open(filename, "wb") as f:
                f.write(b"fake image bytes")

        mock_urlretrieve.side_effect = fake_retrieve

        result = download_pending_post_images(dest_dir=dest, watched_account_id=account_id)

        assert result == {"downloaded": 1, "failed": 1}
        rows = _image_rows(account_id)
        paths = {platform_video_id: path for platform_video_id, _, path in rows}
        assert paths["P1"] is None  # failure leaves it pending for a retry
        assert paths["P2"] is not None
    finally:
        _cleanup_account(handle)
