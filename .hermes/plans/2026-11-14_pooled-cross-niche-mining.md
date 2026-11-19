# Pooled cross-niche mining: what attributes correlate with high performance, pooled across ALL videos

## Why

Current mining (`mining.py`, `array_mining.py`, `copy_mining.py`) tests each attribute
ONE AT A TIME, scoped to a single niche, against that niche's own account-baseline
(Mann-Whitney U + BH correction). Most of the 66 real niches have well under 40-100
annotated videos — too few for either per-niche mining or per-niche training to have
real statistical power (confirmed Nov 13: 30/66 niches clear the 40-row clustering
floor, 24/66 sit under 20).

The pooled predictor (RF/GB/MLP) already pools across niches for PREDICTION and gets
~zero held-out R² (Nov 13 finding) — that failure is a separate, harder problem (model
capacity / feature noise / per-niche sample size), not something this plan tries to fix.

This plan targets the user's actual ask: "what attributes have the most high-performing
videos, and which niches is that concentrated in" — i.e. MATCHING/CORRELATION at full
pool size (3,800+ annotated rows instead of <100 per niche), same statistical rigor
(Mann-Whitney + BH) the existing mining already uses, just not sliced down to one niche
first. This is architecturally sound because the target (`ratio_to_median`) is ALREADY
account-relativized before niche enters the picture (see `training_data.py` lines 29-33,
`baseline.performance_vs_baseline`) — pooling the test doesn't reintroduce the
cross-niche-comparison problem the niche-scoping rule exists to prevent.

## Scope (this plan only — do not expand)

1. New function: pooled single-attribute mining (reuse the SAME test logic as
   `mine_categorical_feature` / `mine_array_value` / `mine_nested_field_value`, but
   query across ALL niches instead of `WHERE niche = %s`). Use
   `fetch_training_rows_pooled()` from `training_data.py` as the row source so this
   doesn't duplicate the DB-fetch logic already proven there — it already returns
   `(annotation_dict, ratio_to_median)` pooled across every niche with niche as a field.
2. Run the existing `MINEABLE_COLUMNS` allow-list (flat categorical) + the existing
   array/nested value-discovery loops, but test group membership against the FULL
   pooled ratio_to_median distribution, not a per-niche slice.
3. BH-correct across the WHOLE pooled batch of tests (reuse `benjamini_hochberg()` from
   `multiple_comparison.py` unchanged).
4. For every attribute that survives BH correction: compute a niche breakdown — count
   and median ratio_to_median per niche among the videos carrying that attribute — so
   the output reads "attribute X: pooled p=0.01, 2.3x median; concentrated in niches
   [A: n=40, 2.8x], [B: n=12, 1.9x], broadly present elsewhere at ~1.1x." This is a
   reporting cut on an already-significant finding, NOT a second significance gate —
   don't re-run BH per niche-breakdown row.
5. Pairs only for feature combinations (explicitly OUT: triples+ or full combinatorial
   search). Test "has A AND B" vs. rest, same Mann-Whitney + pooled-batch BH. Cap at a
   sane number of candidate pairs (e.g. only pairs among attributes that already
   individually survived step 3's correction, to keep the test count bounded and avoid
   a combinatorial blowup that would also blow up the BH family size).

## Explicitly out of scope (future sessions)

- Per-video attribution (which specific attributes of ONE video drove ITS own
  performance) — a different technique (e.g. SHAP on the trained model, or leave-one-
  feature-out ablation), not a mining-pass extension. Flagged by user as a real ask but
  not in this plan's scope.
- Fixing the pooled PREDICTOR's near-zero held-out R² — unrelated failure mode.
- Wiring this into `run_discovery_cycle()` / n8n scheduling — build and verify
  standalone first (per pipeline-orchestration skill's cost discipline: don't trigger
  scheduled live cycles until the new code path is proven on real data via a one-off
  script run).
- Visual/transcript embedding features (continuous vectors) — this plan covers
  categorical/array/nested attributes only, matching what today's mining already
  covers.

## Implementation notes

- New module: `src/qualume/learn/pooled_mining.py` (parallel to existing `mining.py`),
  OR add pooled variants as new functions in the existing mining modules — decide at
  build time based on which keeps the diff smaller; don't restructure existing
  per-niche mining to "share" code if it risks breaking the live per-niche path.
- TDD per the project's standard: write failing tests first (same style as
  `test_mining.py`'s injected-correlation smoke tests), using synthetic rows with a
  known planted signal, before wiring real DB queries.
- Verify real result with a one-off script run (not a live scheduled cycle) against
  the actual `external_creative_dna` pool once tests pass — report actual survivors
  and their niche breakdowns, including the honest case of "0 survive" if that's what
  the real 3,800-row pool shows (same honesty standard as the Nov 13 predictor
  validation finding — report zero findings as the real result, don't tune thresholds
  to manufacture a positive).
- Keep this to ONE session/plan item per the orchestration skill's session-cost rule —
  if pairs (step 5) don't fit in budget after steps 1-4 are done and verified, stop and
  write a resume note rather than pushing through.

## Done when

- [x] Pooled single-attribute mining function exists, tested (synthetic injected
      signal test passes), reuses `fetch_training_rows_pooled` + `benjamini_hochberg`.
      NOTE: does NOT reuse `fetch_training_rows_pooled` as originally suggested — see
      `src/qualume/learn/pooled_mining.py` module docstring "IMPLEMENTATION DEVIATION"
      section for the real reason (that function's annotation dict lacks coverage of
      6 of the 8 MINEABLE_COLUMNS and all MINEABLE_ARRAY_COLUMNS/MINEABLE_NESTED_FIELDS
      — using it as specified would have silently mined far fewer attributes than the
      real allow-lists cover). DOES reuse `benjamini_hochberg` unchanged, and runs the
      SAME Mann-Whitney test logic as the per-niche mining functions.
- [x] Run against real data once; real survivor list + niche breakdown reported
      honestly (including if the answer is zero survivors). Real result: 1 survivor
      out of 413 tests (`cta_type='link_in_bio'` underperforms, 0.83x vs 1.01x,
      p=2.6e-06, broadly present across 47 niches not concentrated in one). See
      `docs/session-context.md` top entry (2026-11-14) for full detail.
- [x] Pairs-based combination mining exists and tested, scoped to pairs among
      step-1's survivors only. Real run had only 1 survivor so 0 pairs were tested
      (`pairs_tested: 0`) — correct behavior, not a bug, confirmed via a dedicated
      synthetic-data test (`test_run_pooled_mining_pass_tests_pairs_only_among_survivors`)
      that plants a real pair interaction and confirms it's found when >1 survivor exists.
- [x] `docs/session-context.md` updated with the real result at the top.
