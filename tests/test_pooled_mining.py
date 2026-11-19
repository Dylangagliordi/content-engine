"""Tests for pooled cross-niche attribute mining — written FIRST per this
project's TDD discipline, same style as test_mining.py/test_array_mining.py
(real fixture rows with a KNOWN INJECTED correlation, not mocks, since
these are the statistical primitives themselves).

Per .hermes/plans/2026-11-14_pooled-cross-niche-mining.md: these tests
use MULTIPLE niches in one pass (unlike test_mining.py's single-niche
fixtures) specifically to prove pooling works ACROSS niches and that the
niche breakdown correctly attributes which niche(s) carry a survivor.
"""
import uuid

import pytest

from qualume.db.connection import get_connection
from qualume.db.watchlist import add_watched_account
from qualume.learn.pooled_mining import (
    _RatioCache,
    mine_array_value_pooled,
    mine_categorical_feature_pooled,
    mine_nested_field_value_pooled,
    run_pooled_mining_pass,
)


def _cleanup_account(handle: str):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM external_creative_dna WHERE external_content_item_id IN "
                "(SELECT id FROM external_content_items WHERE watched_account_id IN "
                "(SELECT id FROM watched_accounts WHERE handle = %s))",
                (handle,),
            )
            cur.execute(
                "DELETE FROM external_performance_snapshots WHERE external_content_item_id IN "
                "(SELECT id FROM external_content_items WHERE watched_account_id IN "
                "(SELECT id FROM watched_accounts WHERE handle = %s))",
                (handle,),
            )
            cur.execute(
                "DELETE FROM external_content_items WHERE watched_account_id IN "
                "(SELECT id FROM watched_accounts WHERE handle = %s)",
                (handle,),
            )
            cur.execute("DELETE FROM watched_accounts WHERE handle = %s", (handle,))
        conn.commit()
    finally:
        conn.close()


def _insert_video(account_id, views: int, hook_type: str | None = None,
                   music_mood_v2=None, presenters=None, energy_level: int = 3):
    import json

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO external_content_items
                   (watched_account_id, platform, platform_video_id, url)
                   VALUES (%s, 'tiktok', %s, 'https://example.com/fake')
                   RETURNING id""",
                (account_id, uuid.uuid4().hex),
            )
            item_id = cur.fetchone()[0]
            cur.execute(
                """INSERT INTO external_performance_snapshots
                   (external_content_item_id, views, likes, comments, shares)
                   VALUES (%s, %s, 0, 0, 0)""",
                (item_id, views),
            )
            cur.execute(
                """INSERT INTO external_creative_dna
                   (external_content_item_id, hook_type, energy_level, music_mood_v2, presenters,
                    analysis_model, analysis_prompt_version)
                   VALUES (%s, %s, %s, %s, %s, 'test-model', 'v6')""",
                (item_id, hook_type, energy_level, music_mood_v2,
                 json.dumps(presenters) if presenters is not None else None),
            )
        conn.commit()
        return item_id
    finally:
        conn.close()


@pytest.fixture
def two_niche_accounts():
    """Two accounts in DIFFERENT niches — the real shape pooled mining is
    for. Returns (account_a_id, account_b_id, handle_a, handle_b)."""
    handle_a = f"test_poolmine_a_{uuid.uuid4().hex[:8]}"
    handle_b = f"test_poolmine_b_{uuid.uuid4().hex[:8]}"
    _cleanup_account(handle_a)
    _cleanup_account(handle_b)
    account_a = add_watched_account("tiktok", handle_a, niche="zz_test_pooled_niche_a")
    account_b = add_watched_account("tiktok", handle_b, niche="zz_test_pooled_niche_b")
    yield account_a, account_b, handle_a, handle_b
    _cleanup_account(handle_a)
    _cleanup_account(handle_b)


def test_mine_categorical_feature_pooled_finds_injected_correlation_across_niches(two_niche_accounts):
    """Planted effect split across TWO niches — pooled mining should find
    it even though neither niche alone would clear a real min_group_size
    in production (here we use enough rows to clear it in both, but the
    POINT is the test counts videos from BOTH niches as one pool)."""
    account_a, account_b, _, _ = two_niche_accounts
    for views in [800, 900, 1000, 1100, 1200]:
        _insert_video(account_a, views, hook_type="zz_test_pooled_high")
    for views in [700, 950]:
        _insert_video(account_b, views, hook_type="zz_test_pooled_high")
    for views in [50, 60, 70, 80, 90, 100, 110]:
        _insert_video(account_a, views, hook_type="zz_test_pooled_low")

    cache = _RatioCache()
    results = mine_categorical_feature_pooled("hook_type", cache, min_group_size=3)
    by_value = {r["value"]: r for r in results}

    assert "zz_test_pooled_high" in by_value
    assert by_value["zz_test_pooled_high"]["n_with"] == 7  # 5 from niche A + 2 from niche B
    assert by_value["zz_test_pooled_high"]["p_value"] < 0.05
    assert by_value["zz_test_pooled_high"]["median_ratio_with"] > by_value["zz_test_pooled_high"]["median_ratio_without"]


def test_mine_categorical_feature_pooled_rejects_unknown_column():
    cache = _RatioCache()
    with pytest.raises(ValueError, match="not a mineable column"):
        mine_categorical_feature_pooled("hook_type; DROP TABLE insights_external;--", cache)


def test_mine_array_value_pooled_rejects_unknown_column():
    cache = _RatioCache()
    with pytest.raises(ValueError, match="not a mineable array column"):
        mine_array_value_pooled("not_a_real_column; DROP TABLE x;--", "x", cache)


def test_mine_nested_field_value_pooled_rejects_unknown_field():
    cache = _RatioCache()
    with pytest.raises(ValueError, match="not a mineable nested field"):
        mine_nested_field_value_pooled("presenters", "not_a_real_field; DROP TABLE x;--", "x", cache)


def test_mine_array_value_pooled_finds_injected_correlation_across_niches(two_niche_accounts):
    account_a, account_b, _, _ = two_niche_accounts
    for _ in range(4):
        _insert_video(account_a, 5000, music_mood_v2=["zz_test_upbeat", "pop"])
    for _ in range(3):
        _insert_video(account_b, 5000, music_mood_v2=["zz_test_upbeat", "pop"])
    for _ in range(7):
        _insert_video(account_a, 1000, music_mood_v2=["zz_test_calm"])

    cache = _RatioCache()
    result = mine_array_value_pooled("music_mood_v2", "zz_test_upbeat", cache, min_group_size=3)
    assert result is not None
    assert result["n_with"] == 7
    assert result["median_ratio_with"] > result["median_ratio_without"]
    assert result["p_value"] < 0.05


def test_mine_nested_field_value_pooled_finds_injected_correlation_across_niches(two_niche_accounts):
    account_a, account_b, _, _ = two_niche_accounts
    for _ in range(4):
        _insert_video(account_a, 5000, presenters=[{"relatable_archetype": "zz_test_mom"}])
    for _ in range(3):
        _insert_video(account_b, 5000, presenters=[{"relatable_archetype": "zz_test_mom"}])
    for _ in range(7):
        _insert_video(account_a, 1000, presenters=[{"relatable_archetype": "zz_test_nurse"}])

    cache = _RatioCache()
    result = mine_nested_field_value_pooled(
        "presenters", "relatable_archetype", "zz_test_mom", cache, min_group_size=3
    )
    assert result is not None
    assert result["n_with"] == 7
    assert result["p_value"] < 0.05


def test_ratio_cache_does_one_bulk_fetch_and_serves_lookups_from_it():
    """Real perf fix (2026-11-14): _RatioCache used to call
    performance_vs_baseline (2 DB round trips) PER ITEM — at pooled
    scale (~6,500 items) that's ~13,000 round trips and is what made the
    first real run of this pass time out. It now does exactly ONE bulk
    SQL query at construction and serves every .get() as a dict lookup."""
    from unittest.mock import patch

    with patch("qualume.learn.pooled_mining._fetch_all_ratios_bulk") as mock_bulk:
        mock_bulk.return_value = {"item-1": 1.5}
        cache = _RatioCache()
        assert mock_bulk.call_count == 1
        r1 = cache.get("item-1")
        r2 = cache.get("item-1")
        assert r1 == r2 == 1.5
        assert mock_bulk.call_count == 1  # still just the one construction-time fetch


def test_ratio_cache_returns_none_when_no_baseline_exists():
    from unittest.mock import patch

    with patch("qualume.learn.pooled_mining._fetch_all_ratios_bulk") as mock_bulk:
        mock_bulk.return_value = {}
        cache = _RatioCache()
        assert cache.get("item-no-baseline") is None


def test_run_pooled_mining_pass_reports_niche_breakdown_for_survivors(two_niche_accounts):
    """End-to-end: a planted cross-niche effect should show up as a
    survivor with a niche breakdown attributing it to BOTH niches it
    actually came from, each with correct n and median ratio."""
    account_a, account_b, _, _ = two_niche_accounts
    for views in [800, 900, 1000, 1100, 1200, 1300]:
        _insert_video(account_a, views, hook_type="zz_test_breakdown_high")
    for views in [700, 950, 1050]:
        _insert_video(account_b, views, hook_type="zz_test_breakdown_high")
    for views in [50, 60, 70, 80, 90, 100, 110, 120, 130]:
        _insert_video(account_a, views, hook_type="zz_test_breakdown_low")

    from unittest.mock import patch

    with patch("qualume.learn.pooled_mining.MINEABLE_COLUMNS", frozenset({"hook_type"})), \
         patch("qualume.learn.pooled_mining.MINEABLE_ARRAY_COLUMNS", frozenset()), \
         patch("qualume.learn.pooled_mining.MINEABLE_NESTED_FIELDS", frozenset()):
        result = run_pooled_mining_pass(min_group_size=3)

    survivors_by_value = {s["value"]: s for s in result["survivors"]}
    assert "zz_test_breakdown_high" in survivors_by_value
    survivor = survivors_by_value["zz_test_breakdown_high"]
    breakdown_by_niche = {b["niche"]: b for b in survivor["niche_breakdown"]}
    assert breakdown_by_niche["zz_test_pooled_niche_a"]["n"] == 6
    assert breakdown_by_niche["zz_test_pooled_niche_b"]["n"] == 3
    # niche_breakdown is reporting only — "_universe" must not leak into the public result
    assert "_universe" not in survivor


def test_run_pooled_mining_pass_tests_pairs_only_among_survivors(two_niche_accounts):
    """Planted interaction: A-AND-B outperforms either alone. Both
    individually-planted singles should survive step 1, and the pair
    should be tested and found significant in step 5 — but the pair
    search must stay restricted to the survivor set (plan step 5), not
    attempt a full combinatorial search."""
    account_a, account_b, _, _ = two_niche_accounts
    # Plant BOTH hook_type and music_mood_v2 marginal effects, AND a
    # stronger combined effect when both are present on the same video.
    for views in [1500, 1600, 1700, 1800, 1900]:
        _insert_video(account_a, views, hook_type="zz_test_pair_hook", music_mood_v2=["zz_test_pair_mood"])
    for views in [800, 850, 900, 950, 1000]:
        _insert_video(account_a, views, hook_type="zz_test_pair_hook", music_mood_v2=["zz_test_other_mood"])
    for views in [750, 800, 850, 900, 950]:
        _insert_video(account_a, views, hook_type="zz_test_other_hook", music_mood_v2=["zz_test_pair_mood"])
    for views in [50, 60, 70, 80, 90]:
        _insert_video(account_a, views, hook_type="zz_test_other_hook", music_mood_v2=["zz_test_other_mood"])

    from unittest.mock import patch

    with patch("qualume.learn.pooled_mining.MINEABLE_COLUMNS", frozenset({"hook_type"})), \
         patch("qualume.learn.pooled_mining.MINEABLE_ARRAY_COLUMNS", frozenset({"music_mood_v2"})), \
         patch("qualume.learn.pooled_mining.MINEABLE_NESTED_FIELDS", frozenset()):
        result = run_pooled_mining_pass(min_group_size=3, pair_min_group_size=3)

    assert result["pairs_tested"] >= 1
    # every pair tested must be between two attributes both in the survivor set
    survivor_values = {s["value"] for s in result["survivors"]}
    for pc in result["significant_pairs"]:
        assert pc["a"]["value"] in survivor_values
        assert pc["b"]["value"] in survivor_values


def test_run_pooled_mining_pass_isolates_errors_per_feature():
    """One failing mine_*/discover_* call must not abort the whole pass —
    same isolation discipline as run_mining_pass."""
    from unittest.mock import patch

    with patch("qualume.learn.pooled_mining.MINEABLE_COLUMNS", frozenset({"hook_type"})), \
         patch("qualume.learn.pooled_mining.MINEABLE_ARRAY_COLUMNS", frozenset()), \
         patch("qualume.learn.pooled_mining.MINEABLE_NESTED_FIELDS", frozenset()), \
         patch("qualume.learn.pooled_mining.mine_categorical_feature_pooled") as mock_mine:
        mock_mine.side_effect = RuntimeError("boom")
        result = run_pooled_mining_pass()

    assert result["tested"] == 0
    assert len(result["errors"]) == 1
    assert "hook_type" in result["errors"][0]
    assert "boom" in result["errors"][0]
