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
