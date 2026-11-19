"""TikTok slideshow ("swipe tiktok" / photo-mode post) support.

TikTok slideshows have N images swiped through, no single video stream.
yt-dlp's TikTok extractor only resolves the backing AUDIO track for these
(confirmed live 2026-11-18: a slideshow's top-level info dict has
vcodec == 'none', and the lone entry in formats[] is audio-only too) — it
does not expose the per-image URLs at all. Those only exist in the raw
page's __UNIVERSAL_DATA_FOR_REHYDRATION__ JSON blob, so this module
fetches the page HTML directly (same approach documented by multiple
TikTok-scraping projects — see dinoosauro/tiktok-to-ytdlp and
kevin-mead/Collections-Scraper, which independently confirm yt-dlp cannot
reach slideshow image URLs) and parses that blob for
itemInfo.itemStruct.imagePost.images[].imageURL.urlList.

Kept deliberately separate from tiktok_reader.py rather than folded in:
tiktok_reader's download_video() assumes exactly one media file per video
and is used by thousands of already-ingested rows — this module is additive,
called only when is_slideshow_entry() is True.
"""

import glob
import json
import os
import re
import urllib.request

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

_REHYDRATION_RE = re.compile(
    r'<script id="__UNIVERSAL_DATA_FOR_REHYDRATION__"[^>]*>(.*?)</script>', re.S
)


def is_slideshow_entry(entry: dict) -> bool:
    """True iff a yt-dlp info/entry dict describes a slideshow, not a real
    video. vcodec == 'none' is the confirmed-live signal (real videos report
    a real codec like 'h265'); a missing vcodec is NOT treated as a
    slideshow — that would be guessing, not detecting."""
    return entry.get("vcodec") == "none"


def _find_image_urls(obj) -> list[str] | None:
    """Depth-first search for an imagePost.images[].imageURL.urlList
    structure anywhere in the parsed rehydration JSON. Returns None if no
    imagePost key is found at all (not a slideshow / unrecognized shape),
    or a list (possibly empty) of first-mirror URLs, one per image, in
    their original order, if imagePost was found."""
    if isinstance(obj, dict):
        if "imagePost" in obj and isinstance(obj["imagePost"], dict):
            images = obj["imagePost"].get("images") or []
            urls = []
            for img in images:
                url_list = (img.get("imageURL") or {}).get("urlList") or []
                if url_list:
                    urls.append(url_list[0])  # first CDN mirror only
            return urls
        for v in obj.values():
            found = _find_image_urls(v)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_image_urls(v)
            if found is not None:
                return found
    return None


def extract_image_urls_from_html(html: str) -> list[str]:
    """Parse a TikTok video/photo page's HTML for its slideshow image URLs.
    Returns [] if the rehydration script is missing, malformed, or doesn't
    describe a slideshow — never raises on a non-slideshow page."""
    m = _REHYDRATION_RE.search(html)
    if not m:
        return []
    try:
        data = json.loads(m.group(1))
    except json.JSONDecodeError:
        return []
    return _find_image_urls(data) or []


def fetch_slideshow_image_urls(url: str) -> list[str]:
    """Fetch a TikTok post's page HTML live and extract its image URLs.
    Network call — not exercised directly in unit tests, which mock this
    function (same pattern as tiktok_reader.fetch_account_videos)."""
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=15) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    return extract_image_urls_from_html(html)


def _existing_images(dest_dir: str, platform_video_id: str) -> list[str]:
    """Return already-downloaded image paths for this video ID, sorted by
    their 0-indexed position suffix, or [] if none exist."""
    pattern = os.path.join(glob.escape(dest_dir), f"{glob.escape(platform_video_id)}_*.*")
    paths = [p for p in glob.glob(pattern) if os.path.isfile(p)]

    def _position(path: str) -> int:
        stem = os.path.splitext(os.path.basename(path))[0]
        return int(stem.rsplit("_", 1)[-1])

    return sorted(paths, key=_position)


def download_slideshow_images(
    url: str, platform_video_id: str, dest_dir: str = "data/raw_images"
) -> list[str]:
    """Download every image in a TikTok slideshow to
    {dest_dir}/{platform_video_id}_{position}.<ext> and return the ordered
    list of local paths. Idempotent: if all expected images are already on
    disk, returns them without a network call for the URL-fetch step (still
    must fetch URLs first to know the expected count — a partial prior run
    is detected by position-count mismatch and re-downloaded in full,
    matching the simple fail-loud-and-retry pattern used elsewhere in this
    codebase rather than silently resuming a half-complete set).

    Raises ValueError if no image URLs are found — fail loud rather than
    silently recording zero images for what should be a real slideshow."""
    urls = fetch_slideshow_image_urls(url)
    if not urls:
        raise ValueError(f"No slideshow image URLs found for {url}")

    existing = _existing_images(dest_dir, platform_video_id)
    if len(existing) == len(urls):
        return existing

    os.makedirs(dest_dir, exist_ok=True)
    paths = []
    for position, image_url in enumerate(urls):
        ext = os.path.splitext(image_url.split("?")[0])[1] or ".jpeg"
        path = os.path.join(dest_dir, f"{platform_video_id}_{position}{ext}")
        urllib.request.urlretrieve(image_url, path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Expected image file not written: {path}")
        paths.append(path)
    return paths
