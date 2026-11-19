"""Tests for TikTok slideshow ("swipe tiktok" / photo-mode) detection and
image extraction — see src/qualume/ingest/tiktok_slideshow.py.

Real-world confirmed live (2026-11-18): a TikTok slideshow's yt-dlp info
dict has vcodec == 'none' at the top level (yt-dlp only resolves the
backing audio track, never the images) — that's the detection signal.
The actual per-image URLs are NOT exposed by yt-dlp at all; they only
exist in the page's __UNIVERSAL_DATA_FOR_REHYDRATION__ JSON blob under
itemInfo.itemStruct.imagePost.images[].imageURL.urlList — confirmed via a
real live fetch against @careysface/video/7702260737103744269.
"""
import os
from unittest.mock import patch, MagicMock

from qualume.ingest.tiktok_slideshow import (
    is_slideshow_entry,
    extract_image_urls_from_html,
    fetch_slideshow_image_urls,
    download_slideshow_images,
)


def test_is_slideshow_entry_true_when_vcodec_none():
    entry = {"vcodec": "none", "acodec": "mp3"}
    assert is_slideshow_entry(entry) is True


def test_is_slideshow_entry_false_for_real_video():
    entry = {"vcodec": "h265", "acodec": "aac"}
    assert is_slideshow_entry(entry) is False


def test_is_slideshow_entry_false_when_vcodec_missing():
    # Missing vcodec is not evidence of a slideshow — don't guess.
    assert is_slideshow_entry({}) is False


_FAKE_REHYDRATION_HTML = """
<html><script id="__UNIVERSAL_DATA_FOR_REHYDRATION__" type="application/json">
{"__DEFAULT_SCOPE__": {"webapp.video-detail": {"itemInfo": {"itemStruct": {
"imagePost": {"images": [
  {"imageURL": {"urlList": ["https://cdn1.example.com/img0.jpeg", "https://cdn2.example.com/img0.jpeg"]}},
  {"imageURL": {"urlList": ["https://cdn1.example.com/img1.jpeg"]}},
  {"imageURL": {"urlList": ["https://cdn1.example.com/img2.jpeg"]}}
]}
}}}}}
</script></html>
"""


def test_extract_image_urls_from_html_takes_first_mirror_per_image_in_order():
    urls = extract_image_urls_from_html(_FAKE_REHYDRATION_HTML)
    assert urls == [
        "https://cdn1.example.com/img0.jpeg",
        "https://cdn1.example.com/img1.jpeg",
        "https://cdn1.example.com/img2.jpeg",
    ]


def test_extract_image_urls_from_html_returns_empty_list_when_no_script():
    assert extract_image_urls_from_html("<html><body>nothing here</body></html>") == []


def test_extract_image_urls_from_html_returns_empty_list_when_not_a_slideshow():
    html = """
    <script id="__UNIVERSAL_DATA_FOR_REHYDRATION__" type="application/json">
    {"__DEFAULT_SCOPE__": {"webapp.video-detail": {"itemInfo": {"itemStruct": {}}}}}
    </script>
    """
    assert extract_image_urls_from_html(html) == []


@patch("qualume.ingest.tiktok_slideshow.urllib.request.urlopen")
def test_fetch_slideshow_image_urls_fetches_and_parses(mock_urlopen):
    mock_resp = MagicMock()
    mock_resp.read.return_value = _FAKE_REHYDRATION_HTML.encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_urlopen.return_value = mock_resp

    urls = fetch_slideshow_image_urls("https://www.tiktok.com/@x/video/1")
    assert len(urls) == 3
    assert urls[0] == "https://cdn1.example.com/img0.jpeg"


@patch("qualume.ingest.tiktok_slideshow.fetch_slideshow_image_urls")
@patch("qualume.ingest.tiktok_slideshow.urllib.request.urlretrieve")
def test_download_slideshow_images_writes_ordered_files_and_returns_paths(
    mock_urlretrieve, mock_fetch, tmp_path
):
    mock_fetch.return_value = [
        "https://cdn.example.com/a.jpeg",
        "https://cdn.example.com/b.jpeg",
    ]

    def fake_retrieve(url, filename):
        with open(filename, "wb") as f:
            f.write(b"fake image bytes")

    mock_urlretrieve.side_effect = fake_retrieve

    paths = download_slideshow_images(
        "https://www.tiktok.com/@x/video/999", "999", dest_dir=str(tmp_path)
    )

    assert paths == [
        os.path.join(str(tmp_path), "999_0.jpeg"),
        os.path.join(str(tmp_path), "999_1.jpeg"),
    ]
    for p in paths:
        assert os.path.isfile(p)


@patch("qualume.ingest.tiktok_slideshow.fetch_slideshow_image_urls")
def test_download_slideshow_images_raises_loud_when_no_images_found(mock_fetch, tmp_path):
    mock_fetch.return_value = []
    try:
        download_slideshow_images(
            "https://www.tiktok.com/@x/video/1", "1", dest_dir=str(tmp_path)
        )
        assert False, "expected an exception when no images are found"
    except ValueError:
        pass


@patch("qualume.ingest.tiktok_slideshow.urllib.request.urlretrieve")
@patch("qualume.ingest.tiktok_slideshow.fetch_slideshow_image_urls")
def test_download_slideshow_images_is_idempotent_when_files_already_exist(
    mock_fetch, mock_urlretrieve, tmp_path
):
    mock_fetch.return_value = ["https://cdn.example.com/a.jpeg", "https://cdn.example.com/b.jpeg"]
    (tmp_path / "555_0.jpeg").write_bytes(b"already here")
    (tmp_path / "555_1.jpeg").write_bytes(b"already here too")

    paths = download_slideshow_images(
        "https://www.tiktok.com/@x/video/555", "555", dest_dir=str(tmp_path)
    )

    mock_urlretrieve.assert_not_called()  # no network hit — both already on disk
    assert paths == [
        os.path.join(str(tmp_path), "555_0.jpeg"),
        os.path.join(str(tmp_path), "555_1.jpeg"),
    ]
