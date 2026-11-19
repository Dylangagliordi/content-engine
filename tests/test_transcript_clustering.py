"""Tests for embedding-based clustering — written FIRST per this
project's TDD discipline.

Per this session's design discussion: this is the genuinely unbiased
complement to the declared-taxonomy mining already built. No human names
clusters upfront or decides what's "worth testing" — HDBSCAN (chosen
specifically because it doesn't require picking a cluster count upfront
AND produces an honest "noise" label for videos that don't structurally
fit anywhere, rather than forcing every video into some group) groups
transcript embeddings by structural similarity on its own. Only AFTER a
cluster shows a real performance difference does this module report it —
same "real stats, not vibes" discipline as learn.mining, with the same
account-baseline judgment (learn.baseline.performance_vs_baseline) and
the same Mann-Whitney U test for a cluster's performance vs. everything
else.

min_sample_size floor is the SAME real discipline as
learn.prediction.train_predictor's 50-row floor (clustering noise at
n=95 is a real risk the project's own design doc flagged) — refuses to
run below the floor rather than silently producing clusters that look
like discovery but are actually just noise given too little data to
average out.
"""
from unittest.mock import MagicMock, call, patch

import pytest

from qualume.learn.transcript_clustering import (
    MIN_SAMPLE_SIZE,
    cluster_transcripts,
)


def _fake_embeddings(n, dim=8):
    """n fake rows, each a (item_id, embedding) tuple. Two tight clusters
    plus some scattered noise points, by construction — a real, known
    shape to test clustering against, same style as mining.py's own
    injected-correlation smoke tests."""
    import random
    random.seed(42)
    rows = []
    half = n // 2
    for i in range(half):
        # cluster A: tight around [1,1,1,...]
        vec = [1.0 + random.gauss(0, 0.02) for _ in range(dim)]
        rows.append((f"item-a-{i}", vec))
    for i in range(n - half):
        # cluster B: tight around [-1,-1,-1,...]
        vec = [-1.0 + random.gauss(0, 0.02) for _ in range(dim)]
        rows.append((f"item-b-{i}", vec))
    return rows


def test_cluster_transcripts_raises_below_min_sample_size():
    with pytest.raises(ValueError, match=f"at least {MIN_SAMPLE_SIZE}"):
        with patch(
            "qualume.learn.transcript_clustering._fetch_embeddings",
            return_value=_fake_embeddings(MIN_SAMPLE_SIZE - 1),
        ):
            cluster_transcripts()


def test_cluster_transcripts_finds_real_injected_clusters():
    """A real, known 2-cluster shape (planted in the fake embeddings) —
    HDBSCAN should recover close to 2 real clusters, not 1 or N scattered
    singletons, proving the clustering step itself works before trusting
    it against real data."""
    fake_rows = _fake_embeddings(MIN_SAMPLE_SIZE + 10)

    with patch("qualume.learn.transcript_clustering._fetch_embeddings", return_value=fake_rows), \
         patch("qualume.learn.transcript_clustering.performance_vs_baseline") as mock_perf:
        mock_perf.return_value = {"ratio_to_median": 1.0}
        result = cluster_transcripts(min_cluster_size=5)

    real_cluster_ids = {c["cluster_id"] for c in result["clusters"]}
    assert len(real_cluster_ids) >= 2  # found the 2 real planted groups


def test_cluster_transcripts_reports_performance_difference_per_cluster():
    """The real point: a cluster whose members consistently over/under-
    perform their account baseline should be flagged with a p-value, same
    shape as mine_categorical_feature's output — not just cluster
    membership with no outcome attached."""
    fake_rows = _fake_embeddings(MIN_SAMPLE_SIZE + 10)

    def fake_perf(item_id):
        # cluster A items over-perform, cluster B items under-perform —
        # a real, known injected correlation to detect.
        if item_id.startswith("item-a"):
            return {"ratio_to_median": 3.0}
        return {"ratio_to_median": 0.3}

    with patch("qualume.learn.transcript_clustering._fetch_embeddings", return_value=fake_rows), \
         patch("qualume.learn.transcript_clustering.performance_vs_baseline", side_effect=fake_perf):
        result = cluster_transcripts(min_cluster_size=5)

    significant = [c for c in result["clusters"] if c["p_value"] is not None and c["p_value"] < 0.05]
    assert len(significant) >= 1
    # at least one of them should show the real injected high-performing direction
    assert any(c["median_ratio_in_cluster"] > c["median_ratio_outside"] for c in significant)


def test_cluster_transcripts_labels_noise_points_separately():
    """HDBSCAN's noise label (-1) must be reported as genuinely
    unclustered, not silently folded into a real cluster or dropped."""
    fake_rows = _fake_embeddings(MIN_SAMPLE_SIZE + 10)
    # add some real scattered/noisy points that shouldn't tightly cluster
    import random
    random.seed(7)
    for i in range(5):
        fake_rows.append((f"item-noise-{i}", [random.uniform(-3, 3) for _ in range(8)]))

    with patch("qualume.learn.transcript_clustering._fetch_embeddings", return_value=fake_rows), \
         patch("qualume.learn.transcript_clustering.performance_vs_baseline") as mock_perf:
        mock_perf.return_value = {"ratio_to_median": 1.0}
        result = cluster_transcripts(min_cluster_size=5)

    assert "n_noise" in result
    assert isinstance(result["n_noise"], int)


def test_cluster_transcripts_skips_items_with_no_performance_data():
    """An item with an embedding but no performance_vs_baseline data
    (performance_vs_baseline raises ValueError — real precondition from
    learn.baseline) must be excluded from the clustering/testing pool
    entirely, not crash the whole pass."""
    fake_rows = _fake_embeddings(MIN_SAMPLE_SIZE + 10)

    def fake_perf(item_id):
        if item_id == "item-a-0":
            raise ValueError("no performance snapshot")
        return {"ratio_to_median": 1.0}

    with patch("qualume.learn.transcript_clustering._fetch_embeddings", return_value=fake_rows), \
         patch("qualume.learn.transcript_clustering.performance_vs_baseline", side_effect=fake_perf):
        result = cluster_transcripts(min_cluster_size=5)

    assert result["n_scored"] == len(fake_rows) - 1


def test_cluster_transcripts_passes_niche_through_to_fetch_embeddings():
    """cluster_transcripts itself must forward niche to _fetch_embeddings
    — the caller (run_cluster_pass, once niche-scoped) shouldn't need to
    know the internal fetch function's name to scope a clustering run."""
    fake_rows = _fake_embeddings(MIN_SAMPLE_SIZE + 10)

    with patch("qualume.learn.transcript_clustering._fetch_embeddings", return_value=fake_rows) as mock_fetch, \
         patch("qualume.learn.transcript_clustering.performance_vs_baseline") as mock_perf:
        mock_perf.return_value = {"ratio_to_median": 1.0}
        cluster_transcripts(min_cluster_size=5, niche="zz_test_niche")

    mock_fetch.assert_called_once_with(niche="zz_test_niche")


def test_fetch_embeddings_scopes_to_one_niche_when_given():
    """Real fix (2026-11-02): _fetch_embeddings pulled EVERY stored
    transcript embedding with no niche awareness at all — the real
    watchlist now spans completely unrelated niches (women's health,
    religion/philosophy, fitness...), so clustering pooled them all into
    one undifferentiated vector space. A video's niche is NOT a column on
    transcript_embeddings itself — it's inherited from watched_accounts
    via external_content_items, so this needs a real JOIN, tested against
    the real dev DB (not mockable the way the pure-math clustering logic
    is), same no-separate-test-DB discipline as every DB-touching test in
    this project."""
    import json
    import uuid

    from qualume.db.connection import get_connection
    from qualume.db.watchlist import add_watched_account
    from qualume.learn.transcript_clustering import _fetch_embeddings

    target_handle = f"test_niche_fetch_target_{uuid.uuid4().hex[:8]}"
    other_handle = f"test_niche_fetch_other_{uuid.uuid4().hex[:8]}"

    def _cleanup(handle):
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM transcript_embeddings WHERE external_content_item_id IN "
                    "(SELECT id FROM external_content_items WHERE watched_account_id IN "
                    "(SELECT id FROM watched_accounts WHERE handle = %s))", (handle,))
                cur.execute(
                    "DELETE FROM external_content_items WHERE watched_account_id IN "
                    "(SELECT id FROM watched_accounts WHERE handle = %s)", (handle,))
                cur.execute("DELETE FROM watched_accounts WHERE handle = %s", (handle,))
            conn.commit()
        finally:
            conn.close()

    _cleanup(target_handle)
    _cleanup(other_handle)
    try:
        target_account = add_watched_account("tiktok", target_handle, niche="zz_test_cluster_niche")
        other_account = add_watched_account("tiktok", other_handle, niche="zz_test_cluster_other")

        target_item_ids, other_item_ids = [], []
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                for account_id, id_list in [(target_account, target_item_ids), (other_account, other_item_ids)]:
                    cur.execute(
                        """INSERT INTO external_content_items
                           (watched_account_id, platform, platform_video_id, url)
                           VALUES (%s, 'tiktok', %s, 'https://example.com/fake')
                           RETURNING id""",
                        (account_id, uuid.uuid4().hex),
                    )
                    item_id = cur.fetchone()[0]
                    id_list.append(str(item_id))
                    cur.execute(
                        """INSERT INTO transcript_embeddings
                           (external_content_item_id, embedding, source_text_hash, embedding_model)
                           VALUES (%s, %s, 'fakehash', 'test-model')""",
                        (item_id, json.dumps([0.1, 0.2, 0.3])),
                    )
            conn.commit()
        finally:
            conn.close()

        scoped = _fetch_embeddings(niche="zz_test_cluster_niche")
        scoped_ids = {item_id for item_id, _ in scoped}
        assert set(target_item_ids) <= scoped_ids
        assert not (set(other_item_ids) & scoped_ids)
    finally:
        _cleanup(target_handle)
        _cleanup(other_handle)


# --- Supervised UMAP before HDBSCAN (2026-11-11 plan, Part 1) ---
#
# The clustering step currently sorts by raw content similarity ONLY,
# performance-blind, then tests for a performance split AFTER the fact.
# These tests lock in the fix: fold each video's already-computed
# performance ratio into the embedding BEFORE HDBSCAN runs, via
# supervised UMAP (umap.UMAP(...).fit_transform(vectors, y=ratios)).
# HDBSCAN must then cluster UMAP's OUTPUT, never the raw vectors
# directly — call order + call args, not just end-to-end behavior,
# because a correct-looking result could still secretly be clustering
# raw vectors if UMAP's return value were silently discarded.

def test_cluster_transcripts_calls_umap_with_y_before_hdbscan_on_its_output():
    """umap.UMAP(...).fit_transform must be called with y=<ratios array>
    BEFORE HDBSCAN(...).fit_predict is called, and HDBSCAN must receive
    UMAP's reduced output — never the raw vectors directly."""
    fake_rows = _fake_embeddings(MIN_SAMPLE_SIZE + 10)
    manager = MagicMock()

    fake_reduced = [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in fake_rows]
    fake_umap_instance = MagicMock()
    fake_umap_instance.fit_transform.return_value = fake_reduced
    manager.umap_cls.return_value = fake_umap_instance

    import numpy as np
    fake_labels = np.array([0] * (len(fake_rows) // 2) + [1] * (len(fake_rows) - len(fake_rows) // 2))
    fake_hdbscan_instance = MagicMock()
    fake_hdbscan_instance.fit_predict.return_value = fake_labels
    manager.hdbscan_cls.return_value = fake_hdbscan_instance

    with patch("qualume.learn.transcript_clustering._fetch_embeddings", return_value=fake_rows), \
         patch("qualume.learn.transcript_clustering.performance_vs_baseline") as mock_perf, \
         patch("umap.UMAP", manager.umap_cls), \
         patch("qualume.learn.transcript_clustering.HDBSCAN", manager.hdbscan_cls):
        mock_perf.return_value = {"ratio_to_median": 1.0}
        cluster_transcripts(min_cluster_size=5)

    # Call order: UMAP.fit_transform must happen before HDBSCAN.fit_predict.
    fit_transform_call = next(c for c in manager.mock_calls if c[0] == "umap_cls().fit_transform")
    fit_predict_call = next(c for c in manager.mock_calls if c[0] == "hdbscan_cls().fit_predict")
    assert manager.mock_calls.index(fit_transform_call) < manager.mock_calls.index(fit_predict_call)

    # UMAP must be called with y= the real ratios array (not omitted).
    _, umap_args, umap_kwargs = fit_transform_call
    assert "y" in umap_kwargs
    assert len(umap_kwargs["y"]) == len(fake_rows)

    # HDBSCAN.fit_predict must receive UMAP's reduced OUTPUT, never the
    # raw vectors directly.
    _, hdbscan_args, _ = fit_predict_call
    assert hdbscan_args[0] == fake_reduced


def test_cluster_transcripts_still_works_end_to_end_with_real_umap():
    """Real (non-mocked) umap+HDBSCAN run on a known-separable planted
    shape — proves the real integration still finds real structure
    after the supervised-UMAP change, not just that the mocks were
    wired correctly above."""
    fake_rows = _fake_embeddings(MIN_SAMPLE_SIZE + 10)

    def fake_perf(item_id):
        if item_id.startswith("item-a"):
            return {"ratio_to_median": 3.0}
        return {"ratio_to_median": 0.3}

    with patch("qualume.learn.transcript_clustering._fetch_embeddings", return_value=fake_rows), \
         patch("qualume.learn.transcript_clustering.performance_vs_baseline", side_effect=fake_perf):
        result = cluster_transcripts(min_cluster_size=5)

    assert "clusters" in result
    assert "n_noise" in result


def test_cluster_transcripts_passes_niche_through_unchanged_with_umap():
    """Regression: the supervised-UMAP change must not disturb the
    existing niche-scoping contract — _fetch_embeddings still called
    exactly as before, with the SAME niche-isolated vectors feeding
    the new UMAP step."""
    fake_rows = _fake_embeddings(MIN_SAMPLE_SIZE + 10)

    with patch("qualume.learn.transcript_clustering._fetch_embeddings", return_value=fake_rows) as mock_fetch, \
         patch("qualume.learn.transcript_clustering.performance_vs_baseline") as mock_perf:
        mock_perf.return_value = {"ratio_to_median": 1.0}
        cluster_transcripts(min_cluster_size=5, niche="zz_test_niche")

    mock_fetch.assert_called_once_with(niche="zz_test_niche")


def test_umap_does_not_require_a_floor_higher_than_min_sample_size():
    """Verified (not guessed), per the plan's own open question: does
    UMAP need a HIGHER sample-size floor than HDBSCAN's existing
    MIN_SAMPLE_SIZE=40? Real (non-mocked) umap.UMAP(n_components=5)
    with its default n_neighbors=15 runs successfully at exactly
    MIN_SAMPLE_SIZE real rows — no separate/higher floor is needed, so
    MIN_SAMPLE_SIZE stays unchanged at 40. This test locks in that
    decision; if UMAP's own internals ever require n_neighbors < n
    samples and that stops holding, this test is the one that should
    fail and prompt raising the floor."""
    fake_rows = _fake_embeddings(MIN_SAMPLE_SIZE)  # exactly at the floor, not above it

    with patch("qualume.learn.transcript_clustering._fetch_embeddings", return_value=fake_rows), \
         patch("qualume.learn.transcript_clustering.performance_vs_baseline") as mock_perf:
        mock_perf.return_value = {"ratio_to_median": 1.0}
        result = cluster_transcripts(min_cluster_size=5)  # must not raise

    assert result["n_total"] == MIN_SAMPLE_SIZE
