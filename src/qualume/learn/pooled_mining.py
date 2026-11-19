"""Pooled cross-niche attribute mining — complement to the niche-scoped
learn.mining / learn.array_mining (learn.copy_mining deliberately NOT
included here, see scope note below), per
.hermes/plans/2026-11-14_pooled-cross-niche-mining.md.

WHY THIS IS SAFE (see qualume-pipeline-orchestration skill's "Niche
Scoping Rule + Pooled Mining Exception", 2026-11-14): the target
(ratio_to_median, learn.baseline.performance_vs_baseline) is ALREADY
account-relativized BEFORE niche enters the picture. Pooling the
statistical TEST across every niche doesn't reintroduce the cross-niche-
comparison problem the niche-scoping rule exists to prevent (comparing a
prenatal-vitamin video's performance against a Quran-recitation video's
raw views would be meaningless; comparing their account-relative RATIOS
is not). The real motivation: most of the 66 real niches have well under
40-100 annotated videos — too few for per-niche mining to have real
statistical power (confirmed 2026-11-13: 30/66 clear a 40-row floor,
24/66 sit under 20). Pooling to the full ~6,500-row annotated set gives
every attribute test real power; the niche BREAKDOWN computed for each
survivor (see run_pooled_mining_pass) answers the follow-up question
"is this a real broad effect, or concentrated in one or two niches" so a
pooled finding never gets reported without that context.

SCOPE (do not expand without a new plan): flat categorical columns
(learn.mining.MINEABLE_COLUMNS) + array/nested-field columns
(learn.array_mining.MINEABLE_ARRAY_COLUMNS/MINEABLE_NESTED_FIELDS) only,
same as the plan's step 2. Copy-technique boolean flags
(learn.copy_mining.MINEABLE_COPY_FLAGS) are explicitly NOT covered here —
the plan only lists the categorical + array/nested allow-lists, mirrors
run_mining_pass's superset deliberately narrowed by the plan's own scope
section, not an oversight.

IMPLEMENTATION DEVIATION FROM THE PLAN'S OWN NOTE (read before changing
this): the plan suggested reusing
`qualume.learn.training_data.fetch_training_rows_pooled` as the row
source "so this doesn't duplicate the DB-fetch logic already proven
there." Checked at build time and NOT done, for a real reason specific
to this codebase: fetch_training_rows_pooled's annotation dict (built by
training_data._build_annotation) only carries hook_type/format_tag from
the full MINEABLE_COLUMNS set (it was built for the pooled PREDICTOR's
feature set, not learn.mining's mining allow-list) and has ZERO coverage
of MINEABLE_ARRAY_COLUMNS/MINEABLE_NESTED_FIELDS (music_mood_v2,
script_structure_tags, presenters.*) — using it as specified would
silently mine only 2 of the 8+ categorical columns and none of the
array/nested ones. Extending training_data.py to carry every mining
column would touch the live predictor's training-data path (real risk)
for zero predictor benefit. Instead, this module runs its OWN pooled
queries — SAME SQL shape (latest-annotation-version / latest-snapshot
dedup) as learn.mining/learn.array_mining, just without a
`WHERE wa.niche = %s` filter, PLUS `wa.niche` added to the SELECT so
per-item niche is available for the breakdown step without a second
round of queries. This is the "reuse the SAME test logic, don't
duplicate the DB-fetch logic" intent, honestly reconciled with what the
real schema/allow-lists actually are.

Ratio caching: learn.baseline.performance_vs_baseline is one DB round
trip per item (same established pattern as every other mining module in
this project — not changed here). Naively called once per (column,
item) pair across 8 categorical + 2 array + 4 nested columns would repeat
the same item's lookup many times over. `_RatioCache` memoizes it ONCE
per item for the whole pooled pass (a pure efficiency change, not a
change to what's computed or how).
"""
from collections import defaultdict

from scipy import stats

from qualume.learn.array_mining import (
    MINEABLE_ARRAY_COLUMNS,
    MINEABLE_NESTED_FIELDS,
    discover_array_values,
    discover_nested_field_values,
)
from qualume.learn.mining import MINEABLE_COLUMNS
from qualume.learn.multiple_comparison import benjamini_hochberg

SIGNIFICANCE_THRESHOLD = 0.05  # same conventional FDR as run_mining_pass
PAIR_SIGNIFICANCE_THRESHOLD = 0.05  # separate BH batch for pairs (step 5)


def _fetch_all_ratios_bulk() -> dict[str, float]:
    """One SQL round trip, ratio_to_median for EVERY item that has both
    a performance snapshot and an account with a real median — the same
    formula as learn.baseline.performance_vs_baseline (latest snapshot
    per item, account median across the account's own latest-per-item
    snapshots), just computed set-at-a-time instead of once per item.

    Real perf problem this fixes (found running pooled mining against
    production data, 2026-11-14): performance_vs_baseline is 2 round
    trips PER ITEM, and account_median_views recomputes an account's
    median FROM SCRATCH on every call — fine for per-niche mining
    (tens of items, one account), but pooled mining touches ~6,500 items
    across ~65 accounts averaging ~100 items each, so the naive
    per-item-call pattern became ~13,000 sequential round trips (each
    account's median recomputed ~100 times for the same answer). This
    function computes every account's median ONCE (a GROUP BY) and
    joins it back to every item's latest snapshot in the same query —
    identical math, one query instead of thousands.

    Items with no snapshot, or whose account has no median (median IS
    NULL — same "can't baseline against nothing" case
    performance_vs_baseline raises ValueError for) are excluded, never
    fabricated, matching performance_vs_baseline's own behavior."""
    from qualume.db.connection import get_connection

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                WITH latest_snapshot AS (
                    SELECT DISTINCT ON (eps.external_content_item_id)
                           eps.external_content_item_id, eps.views, eci.watched_account_id
                    FROM external_performance_snapshots eps
                    JOIN external_content_items eci ON eci.id = eps.external_content_item_id
                    WHERE eps.views IS NOT NULL
                    ORDER BY eps.external_content_item_id, eps.ts DESC
                ),
                account_medians AS (
                    SELECT watched_account_id,
                           percentile_cont(0.5) WITHIN GROUP (ORDER BY views) AS median_views
                    FROM latest_snapshot
                    GROUP BY watched_account_id
                )
                SELECT ls.external_content_item_id, ls.views, am.median_views
                FROM latest_snapshot ls
                JOIN account_medians am ON am.watched_account_id = ls.watched_account_id
                WHERE am.median_views IS NOT NULL
            """)
            rows = cur.fetchall()
    finally:
        conn.close()

    ratios: dict[str, float] = {}
    for item_id, views, median in rows:
        views = views or 0
        ratios[str(item_id)] = (views / median) if median > 0 else float("inf")
    return ratios


class _RatioCache:
    """Bulk-prefetches ratio_to_median for every item in ONE query (see
    _fetch_all_ratios_bulk), then serves .get() as a pure dict lookup —
    same real ratio_to_median value performance_vs_baseline would return
    per item, computed set-at-a-time for pooled-mining's scale instead
    of one DB round trip per item."""

    def __init__(self):
        self._ratios = _fetch_all_ratios_bulk()

    def get(self, item_id: str) -> float | None:
        return self._ratios.get(str(item_id))  # None (not fabricated) if no baseline exists


def _latest_dedup_clause(item_table_alias: str, snapshot_table_alias: str) -> str:
    """Shared SQL fragment: one row per video, latest annotation version
    AND latest performance snapshot — same real-bug-fix discipline as
    learn.mining/learn.array_mining (see their module docstrings for the
    production incidents this prevents)."""
    return f"""
          AND {item_table_alias}.id = (
              SELECT id FROM external_creative_dna ecd2
              WHERE ecd2.external_content_item_id = {item_table_alias}.external_content_item_id
              ORDER BY analyzed_at DESC LIMIT 1
          )
          AND {snapshot_table_alias}.id = (
              SELECT id FROM external_performance_snapshots eps2
              WHERE eps2.external_content_item_id = {item_table_alias}.external_content_item_id
              ORDER BY eps2.ts DESC LIMIT 1
          )"""


def _fetch_pooled_categorical_rows(column: str) -> list[tuple[str, str, str | None]]:
    """(item_id, value, niche) for every real latest-version row of a
    MINEABLE_COLUMNS column, pooled across ALL niches (no WHERE
    wa.niche = %s) — same latest-annotation/latest-snapshot dedup as
    learn.mining.mine_categorical_feature. niche is whatever the owning
    watched_accounts row has (including NULL — not every account is
    niche-tagged; NULL is reported as "unknown" in the breakdown step,
    never dropped from the pool)."""
    if column not in MINEABLE_COLUMNS:
        raise ValueError(f"{column!r} is not a mineable column. Allowed: {sorted(MINEABLE_COLUMNS)}")

    from qualume.db.connection import get_connection

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            query = f"""SELECT ecd.external_content_item_id, ecd.{column}, wa.niche
                    FROM external_creative_dna ecd
                    JOIN external_performance_snapshots eps
                      ON eps.external_content_item_id = ecd.external_content_item_id
                    JOIN external_content_items eci
                      ON eci.id = ecd.external_content_item_id
                    JOIN watched_accounts wa
                      ON wa.id = eci.watched_account_id
                    WHERE ecd.{column} IS NOT NULL
                    {_latest_dedup_clause('ecd', 'eps')}"""
            cur.execute(query)
            return cur.fetchall()
    finally:
        conn.close()


def _fetch_pooled_array_or_nested_rows(column: str) -> list[tuple[str, object, str | None]]:
    """(item_id, raw_column_value, niche) for ALL latest-version rows of
    an array/nested JSONB column, pooled across ALL niches — the raw
    array/jsonb value is returned (NOT filtered on IS NOT NULL, unlike
    the categorical fetch above): NULL/empty is a real, meaningful
    "without" state for array/nested mining, same discipline as
    learn.array_mining.mine_array_value/mine_nested_field_value."""
    from qualume.db.connection import get_connection

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            query = f"""SELECT ecd.external_content_item_id, ecd.{column}, wa.niche
                    FROM external_creative_dna ecd
                    JOIN external_performance_snapshots eps
                      ON eps.external_content_item_id = ecd.external_content_item_id
                    JOIN external_content_items eci
                      ON eci.id = ecd.external_content_item_id
                    JOIN watched_accounts wa
                      ON wa.id = eci.watched_account_id
                    WHERE 1=1
                    {_latest_dedup_clause('ecd', 'eps')}"""
            cur.execute(query)
            return cur.fetchall()
    finally:
        conn.close()


def _build_universe(
    rows: list[tuple[str, object, str | None]],
    present_fn,
    ratio_cache: "_RatioCache",
) -> dict[str, tuple[bool, str | None, float]]:
    """Shared reduction: rows -> {item_id: (present, niche, ratio)},
    dropping any item with no real performance baseline. present_fn(raw_value)
    decides True/False for that item given the column's raw stored value."""
    universe: dict[str, tuple[bool, str | None, float]] = {}
    for item_id, raw_value, niche in rows:
        ratio = ratio_cache.get(item_id)
        if ratio is None:
            continue
        universe[item_id] = (present_fn(raw_value), niche, ratio)
    return universe


def _mann_whitney_split(universe: dict[str, tuple[bool, str | None, float]], min_group_size: int) -> dict | None:
    with_ratios = [r for present, _, r in universe.values() if present]
    without_ratios = [r for present, _, r in universe.values() if not present]
    if len(with_ratios) < min_group_size or len(without_ratios) < min_group_size:
        return None
    _, p_value = stats.mannwhitneyu(with_ratios, without_ratios, alternative="two-sided")
    return {
        "n_with": len(with_ratios),
        "n_without": len(without_ratios),
        "median_ratio_with": sorted(with_ratios)[len(with_ratios) // 2],
        "median_ratio_without": sorted(without_ratios)[len(without_ratios) // 2],
        "p_value": float(p_value),
        "_universe": universe,
    }


def mine_categorical_feature_pooled(
    column: str, ratio_cache: "_RatioCache", min_group_size: int = 5
) -> list[dict]:
    """Pooled (all-niches) version of learn.mining.mine_categorical_feature.
    One test per distinct real value of `column` seen anywhere in the
    pool: value present vs absent, Mann-Whitney U on ratio_to_median.

    Returns one dict per tested value (below-min_group_size values
    skipped, not padded): {value, n_with, n_without, median_ratio_with,
    median_ratio_without, p_value, _universe}. _universe is an internal
    field (item_id -> (present, niche, ratio)) consumed by
    run_pooled_mining_pass for the niche-breakdown/pairs steps — not
    part of the public per-value result shape returned by the per-niche
    sibling function, and stripped before any external reporting.

    Raises ValueError for any column not in MINEABLE_COLUMNS."""
    rows = _fetch_pooled_categorical_rows(column)
    if not rows:
        return []

    distinct_values = sorted({value for _, value, _ in rows})
    results = []
    for value in distinct_values:
        universe = _build_universe(rows, lambda v, value=value: v == value, ratio_cache)
        split = _mann_whitney_split(universe, min_group_size)
        if split is None:
            continue
        results.append({"value": value, **split})
    return results


def mine_array_value_pooled(
    column: str, value: str, ratio_cache: "_RatioCache", min_group_size: int = 5,
    rows: list[tuple[str, object, str | None]] | None = None,
) -> dict | None:
    """Pooled (all-niches) version of learn.array_mining.mine_array_value.
    Returns None below min_group_size, else the same shape as
    mine_categorical_feature_pooled (plus "value").

    rows (added 2026-11-14, real perf fix): optionally pass in the
    column's already-fetched rows (from _fetch_pooled_array_or_nested_rows)
    so a caller testing MANY values for the same column (run_pooled_
    mining_pass tests every discover_array_values() value, e.g. 87 for
    music_mood_v2) fetches the full ~6,500-row table ONCE instead of once
    PER VALUE — the real bottleneck that made the first production run
    of this pass time out (87 values x a ~12s full-table fetch each).
    None (default) preserves the original single-call behavior for any
    other/direct caller."""
    if column not in MINEABLE_ARRAY_COLUMNS:
        raise ValueError(f"{column!r} is not a mineable array column. Allowed: {sorted(MINEABLE_ARRAY_COLUMNS)}")

    if rows is None:
        rows = _fetch_pooled_array_or_nested_rows(column)
    if not rows:
        return None

    universe = _build_universe(
        rows, lambda arr: arr is not None and value in arr, ratio_cache
    )
    split = _mann_whitney_split(universe, min_group_size)
    if split is None:
        return None
    return {"value": value, **split}


def mine_nested_field_value_pooled(
    column: str, field: str, value: str, ratio_cache: "_RatioCache", min_group_size: int = 5,
    rows: list[tuple[str, object, str | None]] | None = None,
) -> dict | None:
    """Pooled (all-niches) version of learn.array_mining.mine_nested_field_value.
    Returns None below min_group_size, else the same shape as
    mine_categorical_feature_pooled (plus "value").

    rows: same optional pre-fetched-rows perf optimization as
    mine_array_value_pooled, same reason (one column, many real field
    values to test — e.g. every real relatable_archetype seen)."""
    if (column, field) not in MINEABLE_NESTED_FIELDS:
        raise ValueError(
            f"({column!r}, {field!r}) is not a mineable nested field. Allowed: {sorted(MINEABLE_NESTED_FIELDS)}"
        )

    if rows is None:
        rows = _fetch_pooled_array_or_nested_rows(column)
    if not rows:
        return None

    def present(entries, field=field, value=value):
        entries = entries or []
        return any(isinstance(e, dict) and e.get(field) == value for e in entries)

    universe = _build_universe(rows, present, ratio_cache)
    split = _mann_whitney_split(universe, min_group_size)
    if split is None:
        return None
    return {"value": value, **split}


def _niche_breakdown(universe: dict[str, tuple[bool, str | None, float]]) -> list[dict]:
    """Count + median ratio_to_median per niche, among videos CARRYING
    the attribute (present=True only) — a reporting cut on an already-
    BH-significant finding, NOT a second significance gate (per the
    plan's step 4: don't re-run BH per niche-breakdown row). Sorted by
    descending n so the most-concentrated niches lead the report.
    NULL/unset niche is reported as "unknown", never dropped."""
    by_niche: dict[str, list[float]] = defaultdict(list)
    for present, niche, ratio in universe.values():
        if present:
            by_niche[niche or "unknown"].append(ratio)
    return [
        {"niche": niche, "n": len(ratios), "median_ratio": sorted(ratios)[len(ratios) // 2]}
        for niche, ratios in sorted(by_niche.items(), key=lambda kv: -len(kv[1]))
    ]


def _survivor_identity(survivor: dict) -> dict:
    if survivor["kind"] == "nested":
        return {"mined_from": f"external_creative_dna.{survivor['column']}.{survivor['field']}", "value": survivor["value"]}
    return {"mined_from": f"external_creative_dna.{survivor['column']}", "value": survivor["value"]}


def run_pooled_mining_pass(min_group_size: int = 5, pair_min_group_size: int = 5) -> dict:
    """Run the pooled (all-niches) statistical pass: every MINEABLE_COLUMNS
    categorical value + every real array/nested-field value, pooled
    across the WHOLE annotated set, Benjamini-Hochberg corrected as ONE
    batch (per plan step 3). For every BH-survivor, compute a niche
    breakdown (step 4) — a reporting cut, not a second gate. Then (step
    5) test pairs ONLY among survivors ("has A AND B" vs rest), their own
    SEPARATE BH batch (pairs compete against each other for significance
    budget, not against the singles' batch they were drawn from).

    Does NOT write to insights_external — this plan's "Done when"
    criteria call for a one-off script run + honest reporting, not
    wiring into the live discovery cycle (explicitly out of scope, see
    plan's "Explicitly out of scope" section).

    Returns: {tested, survivors, pairs_tested, significant_pairs, errors}.
    errors mirrors run_mining_pass's per-feature isolation (one failing
    mine_*/discover_* call doesn't abort the whole pass)."""
    errors: list[str] = []
    ratio_cache = _RatioCache()
    candidates: list[dict] = []

    for column in sorted(MINEABLE_COLUMNS):
        try:
            results = mine_categorical_feature_pooled(column, ratio_cache, min_group_size=min_group_size)
        except Exception as e:
            errors.append(f"{column}: {type(e).__name__}: {e}")
            continue
        for result in results:
            candidates.append({"kind": "categorical", "column": column, "field": None, "value": result["value"], "result": result})

    for column in sorted(MINEABLE_ARRAY_COLUMNS):
        try:
            values = discover_array_values(column)
            # fetch once per column, reused across every value tested —
            # real perf fix (2026-11-14): fetching the full ~6,500-row
            # pool PER VALUE (87 real values for music_mood_v2 alone) is
            # what made the first production run of this pass hang.
            column_rows = _fetch_pooled_array_or_nested_rows(column)
        except Exception as e:
            errors.append(f"{column}: {type(e).__name__}: {e}")
            continue
        for value in sorted(values):
            try:
                result = mine_array_value_pooled(
                    column, value, ratio_cache, min_group_size=min_group_size, rows=column_rows
                )
            except Exception as e:
                errors.append(f"{column}={value}: {type(e).__name__}: {e}")
                continue
            if result is None:
                continue
            candidates.append({"kind": "array", "column": column, "field": None, "value": value, "result": result})

    for column, field in sorted(MINEABLE_NESTED_FIELDS):
        try:
            values = discover_nested_field_values(column, field)
            column_rows = _fetch_pooled_array_or_nested_rows(column)  # same per-column reuse as above
        except Exception as e:
            errors.append(f"{column}.{field}: {type(e).__name__}: {e}")
            continue
        for value in sorted(values):
            try:
                result = mine_nested_field_value_pooled(
                    column, field, value, ratio_cache, min_group_size=min_group_size, rows=column_rows
                )
            except Exception as e:
                errors.append(f"{column}.{field}={value}: {type(e).__name__}: {e}")
                continue
            if result is None:
                continue
            candidates.append({"kind": "nested", "column": column, "field": field, "value": value, "result": result})

    tested = len(candidates)
    p_values = [c["result"]["p_value"] for c in candidates]
    bh_sig = benjamini_hochberg(p_values, fdr=SIGNIFICANCE_THRESHOLD)

    survivors = []
    for c, sig in zip(candidates, bh_sig):
        if not sig:
            continue
        r = c["result"]
        survivors.append({
            "kind": c["kind"], "column": c["column"], "field": c["field"], "value": c["value"],
            "p_value": r["p_value"], "n_with": r["n_with"], "n_without": r["n_without"],
            "median_ratio_with": r["median_ratio_with"], "median_ratio_without": r["median_ratio_without"],
            "niche_breakdown": _niche_breakdown(r["_universe"]),
            "_universe": r["_universe"],  # kept for pairs mining below, stripped at the end
        })

    # Step 5: pairs ONLY among survivors, capped quadratically in len(survivors)
    # (plan's explicit cap — only pairs among attributes that already
    # individually survived, never full combinatorial search).
    pair_candidates = []
    for i in range(len(survivors)):
        for j in range(i + 1, len(survivors)):
            a, b = survivors[i], survivors[j]
            common_ids = set(a["_universe"]) & set(b["_universe"])
            with_ratios, without_ratios = [], []
            for item_id in common_ids:
                pa, _, ratio = a["_universe"][item_id]
                pb, _, _ = b["_universe"][item_id]
                (with_ratios if (pa and pb) else without_ratios).append(ratio)
            if len(with_ratios) < pair_min_group_size or len(without_ratios) < pair_min_group_size:
                continue
            _, p_value = stats.mannwhitneyu(with_ratios, without_ratios, alternative="two-sided")
            pair_candidates.append({
                "a": _survivor_identity(a), "b": _survivor_identity(b),
                "n_with": len(with_ratios), "n_without": len(without_ratios),
                "median_ratio_with": sorted(with_ratios)[len(with_ratios) // 2],
                "median_ratio_without": sorted(without_ratios)[len(without_ratios) // 2],
                "p_value": float(p_value),
            })

    pair_p_values = [pc["p_value"] for pc in pair_candidates]
    pair_bh_sig = benjamini_hochberg(pair_p_values, fdr=PAIR_SIGNIFICANCE_THRESHOLD)
    significant_pairs = [pc for pc, sig in zip(pair_candidates, pair_bh_sig) if sig]

    for s in survivors:
        del s["_universe"]

    return {
        "tested": tested,
        "survivors": survivors,
        "pairs_tested": len(pair_candidates),
        "significant_pairs": significant_pairs,
        "errors": errors,
    }
