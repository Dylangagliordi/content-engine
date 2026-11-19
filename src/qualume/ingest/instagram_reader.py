"""Instagram reading engine — fetch, parse, and dedup-ingest STATIC posts
(single images and photo carousels) from watched accounts into the
external_content_items lane. Same structural-separation discipline as
tiktok_reader.py (v2 plan §2.1: external lane is lower-trust, pattern
discovery only, never merged into the owned-performance signal).

SCOPE: statics only, per the Nov 18 session's explicit go-ahead. Reels
(video posts) are still scraped and stored (so the account's full post
history exists for future niche/format analysis) but tagged
media_kind='video' and never routed through image download — building a
reels pipeline is a separate, not-yet-scoped piece of work.

AUTH: unlike TikTok (yt-dlp, anonymous), Instagram requires a logged-in
session to read ANY content, confirmed live — public posts return "not
available" without one (roadmap-master.md Part 3, decision #1). Per the
user's explicit 2026-11-18 decision, this uses a SEPARATE/SECONDARY
Instagram account dedicated only to scraping — never greenbabe, the real
business account, to avoid any flagging/restriction risk to it. Session
credentials come from env vars (IG_SCRAPE_USERNAME / IG_SCRAPE_PASSWORD),
same keys-in-.env-not-code pattern as every other credential in this
project (config.py / .env, gitignored).

Uses instaloader (github.com/instaloader/instaloader) — the most-
maintained open-source option for this, chosen 2026-11-18 (13k+ GitHub
stars, MIT license, download-focused — exactly the read-only archival use
case here, not full write-API automation like instagrapi would be).
"""

import json
import logging
import os
import urllib.request
from datetime import datetime, timezone

from qualume.db.connection import get_connection

DEFAULT_MAX_POSTS_PER_ACCOUNT = 50
DEFAULT_RAW_IMAGE_DIR = "data/raw_images"
SESSION_FILE_DIR = "data/ig_session"  # gitignored — holds instaloader's saved login session

logger = logging.getLogger(__name__)

_cached_loader = None  # lazy singleton, same pattern as hook_visual_embedding's _voyage_client


def _get_loader():
    """Return a logged-in instaloader.Instaloader instance, reusing a saved
    session file across calls/runs so we don't hit Instagram's login
    endpoint (higher ban-detection risk) on every poll — instaloader's own
    documented best practice. Raises loudly if credentials are missing;
    never silently falls back to an anonymous session (which cannot read
    anything per the confirmed-live account-risk decision this module
    exists to honor)."""
    global _cached_loader
    if _cached_loader is not None:
        return _cached_loader

    import instaloader
    from dotenv import load_dotenv
    load_dotenv()

    username = os.environ.get("IG_SCRAPE_USERNAME")
    password = os.environ.get("IG_SCRAPE_PASSWORD")
    if not username:
        raise RuntimeError(
            "IG_SCRAPE_USERNAME not set — Instagram requires a logged-in session "
            "to read ANY content (confirmed live, even public posts). Set "
            "IG_SCRAPE_USERNAME/IG_SCRAPE_PASSWORD in .env to the dedicated "
            "scraping-only account (never greenbabe)."
        )

    loader = instaloader.Instaloader(
        download_pictures=False, download_videos=False, download_video_thumbnails=False,
        save_metadata=False, compress_json=False,
    )
    os.makedirs(SESSION_FILE_DIR, exist_ok=True)
    session_path = os.path.join(SESSION_FILE_DIR, f"session-{username}")
    try:
        loader.load_session_from_file(username, filename=session_path)
    except FileNotFoundError:
        if not password:
            raise RuntimeError(
                f"No saved session at {session_path} and IG_SCRAPE_PASSWORD not set — "
                "cannot log in for the first time without a password."
            )
        loader.login(username, password)
        loader.save_session_to_file(filename=session_path)

    _cached_loader = loader
    return loader


def fetch_account_posts(handle: str, max_posts: int = DEFAULT_MAX_POSTS_PER_ACCOUNT) -> list[dict]:
    """Pull recent posts from a public Instagram account, normalized into
    plain dicts (never instaloader's own Post objects past this boundary —
    keeps parse_post_entry/everything downstream testable without a real
    session). Network call — not used directly in unit tests, which mock
    this function instead (same pattern as tiktok_reader.fetch_account_videos)."""
    import instaloader

    loader = _get_loader()
    profile = instaloader.Profile.from_username(loader.context, handle)

    entries = []
    for i, post in enumerate(profile.get_posts()):
        if i >= max_posts:
            break
        if post.typename == "GraphSidecar":
            images = [
                {"url": node.display_url, "is_video": node.is_video}
                for node in post.get_sidecar_nodes()
            ]
        elif post.is_video:
            images = []
        else:
            images = [{"url": post.url, "is_video": False}]

        entries.append({
            "shortcode": post.shortcode,
            "url": f"https://www.instagram.com/p/{post.shortcode}/",
            "caption": post.caption,
            "timestamp": post.date_utc.isoformat() if post.date_utc else None,
            "likes": post.likes,
            "comments": post.comments,
            "is_video": post.is_video,
            "images": images,
        })
    return entries


def parse_post_entry(entry: dict) -> dict:
    """Normalize a fetch_account_posts entry into our external_content_items
    (+ images) schema. Missing fields map to None rather than raising —
    same graceful-degradation discipline as tiktok_reader.parse_video_entry.

    media_kind: 'video' for a reel/video post (image_urls always []),
    'carousel' for 2+ images, 'image' for exactly 0 or 1 (0 covers a
    private/deleted/unparseable post — recorded honestly as zero images
    rather than crashing the whole ingest batch over one bad entry)."""
    images = entry.get("images") or []
    image_urls = [img["url"] for img in images if not img.get("is_video")]

    if entry.get("is_video"):
        media_kind = "video"
        image_urls = []
    elif len(image_urls) >= 2:
        media_kind = "carousel"
    else:
        media_kind = "image"

    posted_at = None
    ts = entry.get("timestamp")
    if ts:
        try:
            posted_at = datetime.fromisoformat(ts)
            if posted_at.tzinfo is None:
                posted_at = posted_at.replace(tzinfo=timezone.utc)
        except ValueError:
            posted_at = None

    return {
        "platform_video_id": str(entry.get("shortcode")),
        "url": entry.get("url"),
        "caption": entry.get("caption"),
        "posted_at": posted_at,
        "likes": entry.get("likes"),
        "comments": entry.get("comments"),
        "media_kind": media_kind,
        "image_urls": image_urls,
        "raw_metadata": entry,
    }


def ingest_posts_for_account(watched_account_id: str, handle: str,
                              max_posts: int = DEFAULT_MAX_POSTS_PER_ACCOUNT) -> dict:
    """Poll one watched Instagram account, dedup against existing CONTENT
    ITEMS, log a fresh performance snapshot on every poll (including for
    already-known posts) — identical dedup/snapshot discipline to
    tiktok_reader.ingest_videos_for_account, just platform='instagram'.
    Image URLs are stored (ordered) in external_content_images at insert
    time; actual file download is the separate download_pending_post_images
    step below (same two-phase discover-then-download split as TikTok)."""
    entries = fetch_account_posts(handle, max_posts=max_posts)
    new_posts = 0
    refreshed_snapshots = 0

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            for entry in entries:
                parsed = parse_post_entry(entry)
                shortcode = parsed["platform_video_id"]

                cur.execute(
                    """SELECT id FROM external_content_items
                       WHERE platform = 'instagram' AND platform_video_id = %s""",
                    (shortcode,),
                )
                existing = cur.fetchone()
                if existing:
                    external_content_item_id = existing[0]
                    cur.execute(
                        """INSERT INTO external_performance_snapshots
                           (external_content_item_id, likes, comments)
                           VALUES (%s, %s, %s)""",
                        (external_content_item_id, parsed["likes"], parsed["comments"]),
                    )
                    refreshed_snapshots += 1
                    continue

                cur.execute(
                    """INSERT INTO external_content_items
                       (watched_account_id, platform, platform_video_id, url, caption,
                        posted_at, raw_metadata, media_kind)
                       VALUES (%s, 'instagram', %s, %s, %s, %s, %s, %s)
                       RETURNING id""",
                    (
                        watched_account_id,
                        shortcode,
                        parsed["url"],
                        parsed["caption"],
                        parsed["posted_at"],
                        json.dumps(parsed["raw_metadata"], default=str),
                        parsed["media_kind"],
                    ),
                )
                external_content_item_id = cur.fetchone()[0]

                cur.execute(
                    """INSERT INTO external_performance_snapshots
                       (external_content_item_id, likes, comments)
                       VALUES (%s, %s, %s)""",
                    (external_content_item_id, parsed["likes"], parsed["comments"]),
                )

                for position, image_url in enumerate(parsed["image_urls"]):
                    cur.execute(
                        """INSERT INTO external_content_images
                           (external_content_item_id, position, source_url)
                           VALUES (%s, %s, %s)""",
                        (external_content_item_id, position, image_url),
                    )

                new_posts += 1
        conn.commit()
    finally:
        conn.close()

    return {"new_posts": new_posts, "refreshed_snapshots": refreshed_snapshots}


def download_pending_post_images(
    limit: int | None = None,
    dest_dir: str = DEFAULT_RAW_IMAGE_DIR,
    watched_account_id: str | None = None,
) -> dict:
    """Download every image recorded (source_url set, local_image_path
    still NULL) for Instagram static items and record the local path.
    Scoped to platform='instagram' via the join — this never touches
    TikTok slideshow image rows, same structural separation as everywhere
    else in this module. Per-image failures are logged and counted, never
    fatal; the row's local_image_path stays NULL for a retry next run,
    same discipline as tiktok_reader.download_pending_videos."""
    counts = {"downloaded": 0, "failed": 0}

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            query = """
                SELECT ecimg.id, ecimg.source_url, eci.platform_video_id, ecimg.position
                FROM external_content_images ecimg
                JOIN external_content_items eci ON eci.id = ecimg.external_content_item_id
                WHERE eci.platform = 'instagram'
                  AND ecimg.local_image_path IS NULL
                  AND ecimg.source_url IS NOT NULL
            """
            params: list = []
            if watched_account_id is not None:
                query += " AND eci.watched_account_id = %s"
                params.append(watched_account_id)
            query += " ORDER BY eci.discovered_at, eci.id, ecimg.position"
            if limit is not None:
                query += " LIMIT %s"
                params.append(limit)
            cur.execute(query, params)
            pending = cur.fetchall()

            for image_id, source_url, platform_video_id, position in pending:
                ext = os.path.splitext(source_url.split("?")[0])[1] or ".jpg"
                path = os.path.join(dest_dir, f"{platform_video_id}_{position}{ext}")
                try:
                    os.makedirs(dest_dir, exist_ok=True)
                    urllib.request.urlretrieve(source_url, path)
                    if not os.path.isfile(path):
                        raise FileNotFoundError(f"Expected image file not written: {path}")
                    cur.execute(
                        "UPDATE external_content_images SET local_image_path = %s WHERE id = %s",
                        (path, image_id),
                    )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    logger.exception(
                        "Failed to download IG image %s position %s (%s)",
                        platform_video_id, position, source_url,
                    )
                    counts["failed"] += 1
                    continue
                counts["downloaded"] += 1
    finally:
        conn.close()

    return counts
