-- external_content_items.media_kind (migration 022) only allowed
-- 'video' | 'slideshow' | 'carousel' — but an Instagram static post is
-- very often a SINGLE image, not a multi-image carousel. Conflating a
-- 1-image IG static with a multi-image carousel would be wrong (every
-- downstream consumer of media_kind — image-count checks, hook-visual-
-- embedding eligibility — needs to tell them apart), so add 'image' as
-- its own value rather than overloading 'carousel' for count==1.
ALTER TABLE external_content_items DROP CONSTRAINT external_content_items_media_kind_check;
ALTER TABLE external_content_items
    ADD CONSTRAINT external_content_items_media_kind_check
    CHECK (media_kind IN ('video', 'slideshow', 'carousel', 'image'));
