-- Support for multi-image content: TikTok slideshows ("swipe tiktoks" —
-- photo-mode posts, no single video stream, yt-dlp only resolves their
-- backing audio track as an .mp3/.m4a) and Instagram static/carousel posts
-- (IG statics are 1-N images per post, never a video). Both are genuinely
-- different media shapes from a single-video TikTok, not an edge case to
-- shoehorn into local_video_path.
--
-- media_kind distinguishes the three real shapes external_content_items
-- now covers. NOT NULL with a default so every pre-existing row (all
-- TikTok videos ingested before this migration) is correctly backfilled
-- as 'video' rather than left NULL/ambiguous.
ALTER TABLE external_content_items
    ADD COLUMN media_kind TEXT NOT NULL DEFAULT 'video'
    CHECK (media_kind IN ('video', 'slideshow', 'carousel'));

-- Ordered local image paths for slideshow/carousel items, one row per
-- image. A separate table (not a JSON array column) because the
-- hook-visual-embedding pipeline and any future per-image annotation pass
-- need to join/filter/index on individual images, same reasoning as
-- external_performance_snapshots being its own append-only table rather
-- than a column on external_content_items.
CREATE TABLE external_content_images (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    external_content_item_id UUID NOT NULL REFERENCES external_content_items(id),
    position INT NOT NULL,            -- 0-indexed order within the post
    local_image_path TEXT,            -- NULL until downloaded
    source_url TEXT,                  -- original CDN URL, for re-download if local file is lost
    UNIQUE(external_content_item_id, position)
);

-- Instagram's own watched_accounts.platform value needs session-based
-- auth, unlike TikTok's anonymous yt-dlp path — tracked per-account so a
-- future mixed-platform watchlist can tell at a glance which rows need
-- which credential path. Nullable: only meaningful for platform='instagram'.
ALTER TABLE watched_accounts ADD COLUMN scrape_account_handle TEXT;
