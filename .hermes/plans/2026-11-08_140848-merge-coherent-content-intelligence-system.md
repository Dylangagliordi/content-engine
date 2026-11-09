# Qualume: Merge Into One Coherent Content-Intelligence System — Implementation Plan

> **For Hermes (next session):** Read this whole file first, then `docs/session-context.md`,
> before touching any code. Continue from "Immediate Next Step" below. Do NOT re-derive the
> design decisions here from scratch — they were explicitly discussed and settled with the
> user across several turns this session; re-litigating them wastes the user's patience.

**Goal:** Merge qualume's own statistical/clustering/prediction pipeline with the genuinely
non-redundant parts of the `okn_mirror` reference port into ONE coherent, sequential
content-intelligence pipeline — no duplicated methodology, no unnecessary bulk, using every
real signal the system has.

**Architecture:** Two different partitioning strategies for two different kinds of model,
decided explicitly this session (do not change without asking):
- **Niche-scoped (mandatory, unchanged):** mining (`learn/mining.py` + `copy_mining.py` +
  `array_mining.py`), HDBSCAN clustering (`transcript_clustering.py`/`visual_clustering.py`),
  and the two NEW pieces being added — IsolationForest anomaly detection and KMeans
  performance-tiering. These produce *peer-relative claims* ("this hook type outperforms",
  "this video is an outlier") that are only meaningful within a comparable population.
  Pooling across niches would make the output semantically meaningless, not just noisier.
- **Pooled, with niche as a feature (the fix):** the predictive models — RandomForest
  (already exists), + NEW GradientBoosting (second-opinion importance) and MLPRegressor
  (second-opinion prediction). `learn.baseline.performance_vs_baseline` already
  account-relativizes the target (`ratio_to_median`) before niche enters the picture, so
  hard-partitioning the *predictive* model by niche on top of that doesn't carry the same
  justification as it does for mining. Confirmed live: of 27 niches with any real
  annotated+baselined data, only 8 clear a 50-row floor; 19 sit at n=2–20, unusable by a
  per-niche model but real data a pooled model can still learn from by treating niche as a
  categorical feature (RandomForest's own splits discover niche-interaction effects natively).

**Tech Stack:** Python, scikit-learn (RandomForestRegressor, GradientBoostingRegressor,
MLPRegressor, IsolationForest, KMeans — all already real dependencies), psycopg2/Postgres,
joblib (model persistence), pytest + real DB fixtures (this project's TDD discipline — no
mocking the DB, every test uses a real isolated fixture account/niche with `zz_test_*`
prefixes, cleaned up in a `finally` block).

---

## Context: what's already been decided and built (DO NOT re-derive)

### Full inventory of existing pieces (verified against the actual code this session)

**Ingest/annotate (live, scheduled via `orchestrate.run_ingestion_cycle`):**
- `poll_tiktok_watchlist.py` + `ingest/tiktok_reader.py` — poll, download, append-only
  performance snapshots.
- `annotate/gemini_watcher.py` — Gemini watches video → `external_creative_dna` (hook_type,
  hook_text, shot_breakdown, full_transcript, energy_level, tone...).
- `annotate/copy_classifier.py` — Claude classifies 22 boolean copy-technique flags.
- `annotate/content_type_classifier.py` — organic vs. selling.

**Deterministic features (no ML):**
- `learn/features.py` — `engineered_features()`: cuts_per_min, setting_change_count,
  speech_coverage_ratio, words_per_second, etc. VIDEO-ONLY (needs shot_breakdown/transcript).
- `learn/baseline.py` — `performance_vs_baseline()` → `ratio_to_median` (views ÷ that
  account's own median). **This is the target variable for every predictive model.**

**Embeddings (3 separate sources — do not consolidate, each serves a different scope):**
- `learn/transcript_embedding.py` — Voyage voyage-3.5 on hook_text+transcript, PERSISTED to
  `transcript_embeddings` table (712 rows as of last check). Used by HDBSCAN clustering AND
  (via `stored_embedding_features.py`) the prediction model.
- `learn/visual_embedding.py` — Voyage voyage-multimodal-3.5 on sampled frames, PERSISTED to
  `visual_embeddings` table (779 rows). Same dual use.
- `learn/text_embedding_features.py` — sentence-transformers on hook_text, LIVE-ENCODED (never
  persisted), used only inside `learn/prediction.py`. Works for owned (static) AND external
  (video) CreativeDNA since hook_text exists on both — this is the cross-workflow-type merge
  point (statics have no shot_breakdown/transcript/duration at all).
- `learn/stored_embedding_features.py` + `learn/embedding_interpretability.py` — PCA-reduce the
  two persisted Voyage vectors into N components, make every axis human-readable: TF-IDF
  keyword contrast for transcript (real embedded text), metadata-mode contrast for visual (no
  associated text — contrasts dominant setting/shot_type/color_temperature instead).

**Statistical mining (Phase A — declared taxonomy, niche-scoped, interpretable p-values):**
- `learn/mining.py` — Mann-Whitney U per categorical DNA field vs. `ratio_to_median`.
- `learn/copy_mining.py` — same test, the 22 boolean copy-technique flags.
- `learn/array_mining.py` — same test, JSONB arrays/nested objects (no fixed taxonomy needed).
- `learn/multiple_comparison.py` — Benjamini-Hochberg FDR correction across the whole batch.
- `learn/replication.py` — checks a finding holds independently per-account/segment (catches
  "one account's lucky videos" false patterns).
- `learn/run_mining_pass.py` — orchestrates all of the above, upserts `insights_external`,
  niche-scoped (fixed earlier this session — see git log `d9a195a`).

**Clustering (Phase B — emergent, niche-scoped, no declared taxonomy):**
- `learn/transcript_clustering.py` + `learn/visual_clustering.py` — HDBSCAN on the two stored
  embedding spaces, deliberately kept SEPARATE (not fused) per an earlier explicit user
  decision — comparing real cluster quality from each side independently before any fusion.
- `learn/run_cluster_pass.py` + `learn/run_visual_cluster_pass.py` — orchestrate embed→cluster→
  label→propose→retire, niche-scoped.

**Validation loop (owned-content feedback):**
- `learn/validation.py` — links an external insight to an owned-content hypothesis, tracks
  whether real published performance confirms/contradicts/diverges from the external finding.

**Prediction model (the convergence point — built across several commits this session):**
- `learn/prediction.py` (464 lines) — `build_feature_vector()` merges engineered features
  (video-only) + hook_text embedding + transcript embedding + visual embedding into ONE
  feature vector. `train_predictor()` trains a `RandomForestRegressor`. `feature_importance()`
  gives Gini importance + real Spearman correlation + plain-English direction + category
  breakdown (for categorical fields) + embedding interpretation, for **every** feature (not
  just top-N — `top_n=None` default, changed this session per explicit user request: "do it
  for every feature, also list every feature").
- `learn/training_data.py` — `fetch_training_rows(niche)` (niche-REQUIRED, unchanged,
  mining/clustering-style single-niche fetch) and the **brand new**
  `fetch_training_rows_pooled(niches=None)` (just built THIS session, see "Immediate Next Step"
  below — fetches across multiple/all niches, tags every annotation dict with a real `"niche"`
  key so the model can use it as a categorical feature).
- `learn/model_persistence.py` — joblib save/load per niche (`save_predictor`,
  `load_predictor`, `load_metadata`, `has_saved_predictor`). Real bug fixed in this module's own
  test suite: naive filename sanitizing collapsed two different niche strings to the same file
  — fixed with a SHA-256 hash suffix on top of the readable slug.

**okn_mirror — standalone comparison mirror (1,690 lines, explicitly NOT integrated, by
design — a faithful line-for-line port of CyberSystema/okn-analytics, kept separate so the two
pipelines' outputs could be compared on identical data):**
- `okn_mirror/loader.py` + `config_okn.py` — maps qualume's schema into okn's DataFrame shape.
- `okn_mirror/analyze_okn.py` — 8 rule-based modules (pure pandas/arithmetic, zero ML):
  niche overview, content performance, engagement, temporal, growth, anomalies, cross-niche,
  recommendations.
- `okn_mirror/ml_engine_okn.py` — 14 sklearn models (see exact method list below — this is
  the source for the 4 pieces being ported into the real pipeline).

**Orchestration (live, scheduled):**
- `orchestrate.py`: poll→download→annotate→classify→content_type→mining(per-niche, FIXED this
  session)→clustering(per-niche, FIXED)→visual_clustering(per-niche, FIXED). Loop structure
  uses `db.watchlist.list_distinct_niches()` (built this session).
- `run_batch.py`: Write→eval gate→Design→score(via `model_persistence.load_predictor` +
  `prediction.predict_performance_for_annotation`, wired this session)→persist. Migration 020
  added `content_items.predicted_score` + `content_items.niche` columns, applied live.

### Pushback the user raised and corrected this session (both valid, both already resolved —
do not re-argue these)

1. **"Are [okn_mirror's unique pieces] really strictly inferior?"** — No, an earlier claim of
   mine was overstated. Corrected conclusion: **4 pieces of okn_mirror's 14 ML models are
   genuinely non-redundant** with anything qualume already has, and should be ported into the
   real pipeline:
   - `_anomaly_detection` (IsolationForest) — qualume has NO unsupervised multi-dimensional
     outlier detector. `learn/replication.py` checks a *known finding* holds across segments;
     it does not flag anomalous items with no prior hypothesis. Genuinely new capability.
   - `_content_clustering` (KMeans, forced k=2-3) — NOT a duplicate of HDBSCAN. HDBSCAN finds
     natural semantic/structural groups (variable count, handles noise). KMeans here is being
     used to force exactly 3 ORDINAL performance TIERS (top/avg/low) for a dashboard-style
     summary — a genuinely different job (bucketing into fixed ranked bands vs. open-ended
     structural discovery).
   - `_feature_importance` (GradientBoostingRegressor) — a real algorithmic tradeoff vs.
     RandomForest, not a quality gap. RF is more robust to overfitting on small/noisy data
     (most niches sit at n=50-350); GB usually has better raw accuracy but is more
     hyperparameter-sensitive/overfitting-prone at this scale. Running both and treating
     agreement between them as a consistency check is real, currently-unused signal.
   - `_engagement_predictor` (MLPRegressor) — the one place "inferior" is closest to true
     (tabular-ML literature consistently favors tree ensembles over neural nets at n=50-350),
     but even this is a scale argument, not absolute — still worth having as a second opinion.
   - Everything else in okn_mirror's 14 models (momentum score, content fatigue, posting
     cadence, TF-IDF caption-lift, topic discovery, similar-post KNN, hashtag clusters, the 8
     rule-based `analyze_okn.py` modules) is either already duplicated by something stricter in
     qualume's own pipeline, or lower-priority/deferred — NOT part of this plan's scope unless
     the user asks for it explicitly later.

2. **"Does it make sense to split things per niche how we are doing? Did okn do that?"** —
   No, okn_mirror does NOT split by niche; it splits by PLATFORM (Instagram/YouTube/Facebook/
   TikTok — 4 fixed values, okn's real axis of variation). The port adapted that loop
   structure onto qualume's niche axis, but niche has **65 values**, a 15x bigger partition
   than okn's real design ever had to handle. Confirmed via a live query (see numbers above):
   only 8/27 niches with any data clear a 50-row floor. This directly motivated the pooled
   training-data decision above — **the user's question surfaced a real design flaw in the
   per-niche RandomForest, which is why this plan exists.**

3. **User's own synthesis, confirmed correct and now the mandate for this plan:** "we will get
   rid of the per niche split in the ml models. and we'll add in the okn pieces, isolation
   forest and k means and gradient boost and mlp regressor, all wired into one system." — This
   is the literal scope of this plan. Do not add scope beyond this without asking.

---

## Proposed Approach — the merged pipeline, stage by stage

```
STAGE 1 — INGEST (live, scheduled, UNCHANGED)
  poll → download → Gemini annotate → copy-classify → content_type classify

STAGE 2 — DETERMINISTIC FEATURES (UNCHANGED)
  learn/features.py: engineered_features() — video-only
  learn/baseline.py: ratio_to_median — the target for everything below

STAGE 3 — EMBEDDINGS (UNCHANGED, 3 independent schedules)
  transcript_embedding (Voyage) → visual_embedding (Voyage) →
  text_embedding_features (hook_text, live-encoded, inside prediction only)

STAGE 4 — DISCOVERY, per niche (UNCHANGED structure, mandatory partitioning)
  4a. STATISTICAL: mining.py + copy_mining.py + array_mining.py → BH correction →
      replication check → insights_external
  4b. CLUSTERING: transcript_clustering + visual_clustering (HDBSCAN) → insights_external
  4c. [NEW] ANOMALY DETECTION: IsolationForest per niche on
      [reach, engagement_total, likes, comments, shares] (same feature set okn_mirror's
      own _anomaly_detection uses) — flags real statistical outliers (viral hits AND
      unexplained flops) with NO prior hypothesis needed. Niche-scoped (outlier-ness is
      peer-relative, same reasoning as mining/clustering).
  4d. [NEW] PERFORMANCE TIERING: KMeans (forced k=3) per niche on
      [ratio_to_median, likes, comments, shares] → top/avg/low performance tiers, a
      dashboard-style summary distinct from HDBSCAN's open-ended structural clusters.
      Niche-scoped (same reasoning).

STAGE 5 — PREDICTION (the convergence point — THIS IS WHERE THE REBUILD HAPPENS)
  fetch_training_rows_pooled(niches=None) [DONE this session] → ONE shared feature matrix
  across ALL niches, with niche as a categorical feature (same encoding mechanism
  OrdinalEncoder already uses for hook_type/format_tag)
  → train THREE models on the SAME pooled feature matrix:
     - RandomForestRegressor (existing, keep as primary)
     - [NEW] GradientBoostingRegressor (second-opinion feature importance)
     - [NEW] MLPRegressor (second-opinion prediction, needs StandardScaler first —
       see okn_mirror/ml_engine_okn.py's _engagement_predictor for the exact pattern:
       hidden_layer_sizes=(32,16,8), early_stopping=True, alpha=0.01)
  → feature_importance() extended to report all three models' importances/predictions
    side by side where they agree/disagree (agreement = stronger signal, disagreement =
    worth a human looking closer) — this is the "consistency check" value called out above.
  → model_persistence.py: one saved artifact per TRAINING RUN, not per niche anymore
    (training script changes from "loop over niches, save N models" to "one pooled model,
    one save") — see Task 6 below for the exact persistence-layer change needed.

STAGE 6 — VALIDATION LOOP (UNCHANGED)
  validation.py: owned-content feedback into insights_external

STAGE 7 — WRITE/GENERATE (minor update needed)
  run_batch.py: Write → eval gate → Design → score (loads the ONE pooled model now,
  passes niche as part of the annotation dict instead of looking up a per-niche model
  file) → persist
```

**What is explicitly OUT of scope for this plan** (confirmed with the user — do not build
these as part of this merge): okn_mirror's momentum score, content fatigue, posting cadence,
TF-IDF caption-lift, topic discovery, similar-post KNN, hashtag clusters, and all 8
`analyze_okn.py` rule-based modules. These were discussed as "genuinely new, not yet built"
in an EARLIER part of the conversation, but the user's final, explicit instruction narrowed
scope to: "get rid of the per niche split in the ml models, add in isolation forest, k means,
gradient boost, mlp regressor." Stick to that unless asked to expand.

---

## Step-by-Step Plan

### Task 1 (DONE this session — verify, do not redo)

`learn/training_data.py` has `fetch_training_rows_pooled(niches: list[str] | None = None)`.
Verify it's still green before continuing:

```bash
cd ~/qualume && uv run pytest tests/test_training_data.py -v
```
Expected: 11 passed. If OrbStack/Postgres is down (`psycopg2.OperationalError: connection
refused`), run `open -a OrbStack`, `sleep 8`, then `cd ~/qualume && docker compose ps` to
confirm `qualume-postgres`/`qualume-n8n` are `Up`, then `sleep 5` before retrying pytest.

### Task 2: Wire niche into `build_feature_vector`/`train_predictor` as a categorical feature

**Objective:** Make `learn/prediction.py` actually USE the `"niche"` key that
`fetch_training_rows_pooled` now puts on every annotation dict.

**Files:**
- Modify: `src/qualume/learn/prediction.py`
- Test: `tests/test_prediction.py`

**Step 1: Write failing tests** (append to `tests/test_prediction.py`):

```python
def test_build_feature_vector_includes_niche_when_present_in_annotation():
    ann = _annotation()
    ann["niche"] = "fitness/workout content"
    vec = build_feature_vector(ann)
    assert vec.get("niche") == "fitness/workout content"


def test_build_feature_vector_niche_is_none_when_absent():
    vec = build_feature_vector(_annotation())  # no "niche" key at all
    assert vec.get("niche") is None


def test_train_predictor_treats_niche_as_a_categorical_feature():
    rows = []
    for i in range(60):
        niche = "fitness/workout content" if i % 2 == 0 else "food/cooking/recipe content"
        ann = _annotation(energy_level=i % 5 + 1)
        ann["niche"] = niche
        # real injected signal: fitness rows score higher than food rows
        ratio = 2.0 if niche == "fitness/workout content" else 0.5
        rows.append((ann, ratio))
    trained = train_predictor(rows, min_sample_size=50, use_text_embeddings=False)
    assert "niche" in trained["categorical_keys"]


def test_predict_performance_for_annotation_works_without_niche_backward_compat():
    """Existing single-niche callers (fetch_training_rows, no "niche" key)
    must keep working unchanged - niche is OPTIONAL, not required."""
    rows = [(_annotation(energy_level=i % 5 + 1), float(i % 5 + 1)) for i in range(25)]
    trained = train_predictor(rows, min_sample_size=20, use_text_embeddings=False)
    assert "niche" in trained["categorical_keys"]  # always tracked now, just None-valued
    vec = build_feature_vector(_annotation())
    result = predict_performance(trained, vec)
    assert isinstance(result, float)
```

**Step 2: Run to verify failure**
```bash
cd ~/qualume && uv run pytest tests/test_prediction.py -k "niche" -v
```
Expected: FAIL (`niche` not in `CATEGORICAL_FIELDS`, `build_feature_vector` doesn't read it).

**Step 3: Implement.** In `src/qualume/learn/prediction.py`:

- Change line 74: `CATEGORICAL_FIELDS = ("hook_type", "format_tag")` →
  `CATEGORICAL_FIELDS = ("hook_type", "format_tag", "niche")`. This is the ENTIRE mechanism —
  `build_feature_vector`'s existing loop at line 128 (`for field in CATEGORICAL_FIELDS +
  ORDINAL_FIELDS: vec[field] = annotation.get(field)`) already handles ANY field added to this
  tuple generically, including a missing/None niche (same `.get()` None-safety every other
  categorical field already has). `train_predictor`'s `OrdinalEncoder` with
  `handle_unknown="use_encoded_value", unknown_value=-1` already handles a brand-new niche
  value at predict time it never saw during training, same as it already does for an unseen
  `hook_type`.
- Add `"niche": "Niche"` to `READABLE_FEATURE_NAMES` (line 77-83) for `feature_importance()`'s
  human-readable label.
- Update the module docstring (lines 1-55) to document the pooled/niche-as-feature decision —
  mirror the language already written into `training_data.py`'s module docstring (see that
  file's "POOLED TRAINING" section, committed this session, for the exact framing/reasoning to
  reuse — keep the two docstrings consistent).

**Step 4: Run to verify pass**
```bash
cd ~/qualume && uv run pytest tests/test_prediction.py -v
```
Expected: all pass (existing + 4 new).

**Step 5: Commit**
```bash
git add src/qualume/learn/prediction.py tests/test_prediction.py
git commit -m "Treat niche as a categorical feature in the prediction model (pooled training)"
```

### Task 3: Verify the pooled model against REAL production data

**Objective:** Prove the pooled-with-niche-feature design actually works on real data before
building more on top of it — this project's explicit discipline is "verify against production
data before calling anything done," not just green tests.

**Step 1:** Run this directly (no new file needed, this is a one-off verification):
```bash
cd ~/qualume && uv run python3 -c "
from qualume.learn.training_data import fetch_training_rows_pooled
from qualume.learn.prediction import train_predictor, feature_importance

rows = fetch_training_rows_pooled(niches=None)  # every real niche
print(f'Pooled rows: {len(rows)}')
niches_seen = {ann[\"niche\"] for ann, _ in rows}
print(f'Niches represented: {len(niches_seen)}')

trained = train_predictor(rows, min_sample_size=50)
fi = feature_importance(trained, top_n=15)
for f in fi:
    print(f)
" 2>&1 | grep -v "Warning\|warn\|torch/distributed\|Loading weights"
```

**Step 2: Verify these specific things, report real numbers (not guesses):**
- Total pooled row count (expect roughly 1,500+, since this is no longer gated by any single
  niche's 50-row floor — should be close to the full annotated+baselined dataset).
- How many DISTINCT niches are represented (expect most/all of the 27 with any data at all,
  not just the 8 that previously cleared the floor alone).
- Does `"niche"` show up anywhere in the top-15 `feature_importance()` output, and if so, what
  correlation/category_breakdown does it report? (A real, honest finding either way — niche
  mattering a lot would validate the pooling; niche barely mattering would be worth reporting
  too, not spun.)

**Step 3: If this reveals a bug** (e.g. a niche string collision, a memory/performance issue at
~1,500+ rows with embeddings, a crash), fix it with a test FIRST per this project's TDD
discipline before moving to Task 4 — do not skip ahead with a known bug unresolved.

### Task 4: Build `learn/ensemble_models.py` — GradientBoosting + MLPRegressor second opinions

**Objective:** Port the two genuinely-useful okn_mirror ML techniques (GB feature importance,
MLP prediction) as additional models trained on the SAME pooled feature matrix
`train_predictor` already builds — not a separate feature-engineering pipeline.

**Files:**
- Create: `src/qualume/learn/ensemble_models.py`
- Test: `tests/test_ensemble_models.py`

**Design (read before writing code):** Do NOT duplicate `build_feature_vector`/the
categorical-encoding logic. The cleanest design: refactor `train_predictor` to expose its
assembled `X` (encoded feature matrix) and `targets` as an internal reusable step, OR (simpler,
less invasive) have `ensemble_models.py` call `train_predictor()` once to get the `trained`
dict (which already has `_training_vectors`/`_training_targets`), then re-derive `X`/`targets`
from those exactly the way `feature_importance()` already does internally (see
`_vectorize_for_predict` and the `X`-building loop in `train_predictor` itself, lines 247-253,
as the reference for exactly how a feature vector becomes a model-ready row). Do not invent a
third encoding path.

```python
"""Second-opinion models trained on the SAME pooled feature matrix as
learn.prediction's primary RandomForestRegressor — ported from
okn_mirror/ml_engine_okn.py's _feature_importance (GradientBoosting) and
_engagement_predictor (MLPRegressor), per explicit user decision: "add in
isolation forest and k means and gradient boost and mlp regressor, all
wired into one system."

WHY second opinions, not replacements: RandomForest is more robust to
overfitting on small/noisy per-niche-interaction data (most of this
corpus sits at n=50-350 per niche even pooled); GradientBoosting usually
achieves better raw accuracy but is more hyperparameter-sensitive and
overfitting-prone at this scale; MLPRegressor is the weakest choice in
the tabular-ML literature at this n, but still a genuinely independent
model family. Agreement between RF/GB/MLP on which features matter is
real, currently-unused corroborating signal; disagreement is worth a
human looking closer at, not silently averaged away.

Trained on the IDENTICAL pooled-with-niche-feature matrix as
learn.prediction.train_predictor (see that module + learn.training_data's
fetch_training_rows_pooled) - not a separate feature pipeline.
"""
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from qualume.learn.prediction import _vectorize_for_predict, train_predictor


def train_ensemble(rows: list[tuple[dict, float]], min_sample_size: int = 50, **kwargs) -> dict:
    """Trains learn.prediction's primary RandomForest (via train_predictor,
    same kwargs/embedder logic, unchanged) PLUS a GradientBoostingRegressor
    and an MLPRegressor on the identical encoded feature matrix. Returns
    the RandomForest's `trained` dict (same shape as train_predictor's own
    return value, so model_persistence.py keeps working unchanged) with
    two added keys: "gb_model" (fitted GradientBoostingRegressor) and
    "mlp_model" (fitted MLPRegressor, or None if fewer than
    MIN_ROWS_FOR_MLP real rows - same honest "can't build this, don't fake
    it" discipline as every embedder in this codebase)."""
    MIN_ROWS_FOR_MLP = 50  # okn_mirror's own MIN_POSTS_FOR_NN=15 floor was
    # too low for THIS codebase's much higher-dimensional feature vector
    # (up to ~30 embedding dims x 3 sources) - use the same floor as
    # min_sample_size's own default rather than inventing a second number.

    trained = train_predictor(rows, min_sample_size=min_sample_size, **kwargs)

    X = [_vectorize_for_predict(trained, v) for v in trained["_training_vectors"]]
    y = trained["_training_targets"]

    gb = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    gb.fit(X, y)
    trained["gb_model"] = gb
    trained["gb_feature_importances"] = dict(zip(
        trained["categorical_keys"] + trained["continuous_keys"] + trained["ordinal_keys"] + trained["emb_keys"],
        gb.feature_importances_,
    ))

    if len(rows) >= MIN_ROWS_FOR_MLP:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        mlp = MLPRegressor(hidden_layer_sizes=(32, 16, 8), activation="relu", solver="adam",
                            max_iter=2000, random_state=42, early_stopping=True,
                            validation_fraction=0.15, alpha=0.01)
        mlp.fit(X_scaled, y)
        trained["mlp_model"] = mlp
        trained["mlp_scaler"] = scaler
    else:
        trained["mlp_model"] = None
        trained["mlp_scaler"] = None

    return trained


def predict_with_all_models(trained: dict, feature_vector: dict) -> dict:
    """Returns {"random_forest": float, "gradient_boosting": float,
    "mlp": float | None} - all three models' point estimates for the
    same feature vector, so a caller can see agreement/disagreement
    directly rather than only getting RandomForest's single number."""
    row = _vectorize_for_predict(trained, feature_vector)
    result = {
        "random_forest": float(trained["model"].predict([row])[0]),
        "gradient_boosting": float(trained["gb_model"].predict([row])[0]),
    }
    if trained.get("mlp_model") is not None:
        scaled_row = trained["mlp_scaler"].transform([row])
        result["mlp"] = float(trained["mlp_model"].predict(scaled_row)[0])
    else:
        result["mlp"] = None
    return result
```

**Step 1: Write failing tests FIRST** (`tests/test_ensemble_models.py`) — follow the exact
fixture pattern already used in `tests/test_prediction.py` (`_shot`, `_annotation` helpers,
synthetic rows with a known injected correlation). Required tests:
- `test_train_ensemble_returns_all_three_fitted_models` — asserts `gb_model`/`mlp_model` keys
  exist and are not None when `len(rows) >= 50`.
- `test_train_ensemble_mlp_is_none_below_the_row_floor` — fewer than 50 rows → `mlp_model is
  None`, not a crash.
- `test_predict_with_all_models_returns_three_point_estimates` — all three keys present,
  `random_forest`/`gradient_boosting` are floats, `mlp` is a float or None.
- `test_gb_and_rf_agree_on_direction_for_a_strong_injected_signal` — same synthetic fast/slow
  cuts_per_min signal as `test_train_predictor_and_predict_round_trip_on_synthetic_data` in
  `test_prediction.py`; both RF and GB predictions should move the same direction (fast > slow),
  proving the shared feature matrix is correct for both models, not just RF.

**Step 2: Run, verify RED, implement, verify GREEN, commit.** Standard TDD cycle, same as every
other module in this codebase.

```bash
cd ~/qualume && uv run pytest tests/test_ensemble_models.py -v
git add src/qualume/learn/ensemble_models.py tests/test_ensemble_models.py
git commit -m "Add GradientBoosting + MLPRegressor as second-opinion models (ported from okn_mirror)"
```

### Task 5: Build `learn/anomaly_detection.py` — IsolationForest, niche-scoped

**Objective:** Port okn_mirror's `_anomaly_detection` (ml_engine_okn.py lines 369-397) as a
real, niche-scoped module following this project's `learn.run_mining_pass`/`run_cluster_pass`
shape (a `run_*_pass(niche)` function callable from the orchestrator loop).

**Files:**
- Create: `src/qualume/learn/anomaly_detection.py`
- Test: `tests/test_anomaly_detection.py`

**Reference the exact okn_mirror implementation before writing** —
`src/qualume/okn_mirror/ml_engine_okn.py:369-397` is the `_anomaly_detection` method to port
(features: `[reach, engagement_total, likes, comments, shares]`, `IsolationForest(contamination=0.15,
random_state=42, n_estimators=100)`, classifies each outlier as `viral_outlier` (engagement_rate
above the niche's median) vs `underperformer_outlier` (below)). Port the ALGORITHM, not the
DataFrame-shaped I/O — this needs to read from `external_content_items`/
`external_performance_snapshots` directly (same data source `learn.baseline` reads from), not
from okn_mirror's `okn_mirror/loader.py` DataFrame (that loader is intentionally
okn_mirror-only, per that module's own docstring — do not import from `okn_mirror/` into the
real pipeline).

**Design:**
```python
def detect_anomalies(niche: str, min_sample_size: int = 10) -> dict:
    """IsolationForest anomaly detection for one niche's real external
    content items with a performance snapshot. Flags viral_outlier
    (statistically unusual AND above-median engagement) and
    underperformer_outlier (statistically unusual AND below-median) -
    real, unsupervised, no prior hypothesis needed (unlike
    learn.mining/learn.replication, which test a KNOWN claim).

    Niche-scoped (mandatory, not optional) - outlier-ness is inherently
    peer-relative; an item is only "anomalous" relative to a comparable
    population, same reasoning as mining/clustering's own niche
    requirement.

    Returns {"status": "ok"|"insufficient_data", "n_items": int,
    "viral_outliers": [...], "underperformer_outliers": [...]} - each
    outlier entry: {item_id, platform_video_id or url, reach,
    engagement_total, anomaly_score}. Raises nothing; returns
    insufficient_data status below min_sample_size, same honest-gap
    discipline as learn.prediction.train_predictor's ValueError-on-too-
    few-rows (different signal - this DEGRADES rather than raises,
    matching run_mining_pass/run_cluster_pass's own per-niche degrade-
    not-crash shape, since this runs inside the same orchestrator loop)."""
```

Query shape to use (model this on `training_data._fetch_candidate_items`'s JOIN pattern, but
simpler — this doesn't need DNA/annotation at all, just items + their LATEST snapshot):
```sql
SELECT eci.id, eci.url,
       latest.views, latest.likes, latest.comments, latest.shares
FROM external_content_items eci
JOIN watched_accounts wa ON wa.id = eci.watched_account_id
JOIN LATERAL (
    SELECT views, likes, comments, shares
    FROM external_performance_snapshots eps
    WHERE eps.external_content_item_id = eci.id
    ORDER BY eps.ts DESC LIMIT 1
) latest ON true
WHERE wa.niche = %s
```
(This is the EXACT same `JOIN LATERAL` pattern already used in
`src/qualume/okn_mirror/loader.py` — reuse that proven pattern, don't reinvent it.)

**Step 1: Write failing tests FIRST** — follow the real-DB-fixture pattern from
`tests/test_training_data.py` (`_cleanup_account`, `fake_niche` fixture with `zz_test_*`
prefix). Required tests:
- `test_detect_anomalies_returns_insufficient_data_below_floor`
- `test_detect_anomalies_flags_a_real_injected_viral_outlier` — insert ~10 normal-performing
  items + 1 item with 50x+ views, assert it shows up in `viral_outliers`.
- `test_detect_anomalies_flags_a_real_injected_underperformer` — same shape, inverted.
- `test_detect_anomalies_scopes_strictly_to_the_given_niche` — same cross-niche-leak test
  pattern as `test_fetch_training_rows_scopes_strictly_to_the_given_niche`.

**Step 2-5:** Standard TDD cycle (RED → implement → GREEN → commit).

### Task 6: Build `learn/performance_tiers.py` — KMeans forced-k=3 tiering, niche-scoped

**Objective:** Port okn_mirror's `_content_clustering` (ml_engine_okn.py lines 335-367) as a
real, niche-scoped module.

**Files:**
- Create: `src/qualume/learn/performance_tiers.py`
- Test: `tests/test_performance_tiers.py`

**Reference:** `src/qualume/okn_mirror/ml_engine_okn.py:335-367` — `KMeans(n_clusters=k,
random_state=42, n_init=10)` where `k = min(3, max(2, n // 5))`, features
`[engagement_rate, likes, comments, shares]` scaled via `MinMaxScaler`, labeled
`"[TOP] Top Performers"` / `"[AVG] Average"` / `"[LOW] Needs Improvement"` by sorting clusters
on `avg_engagement_rate` descending. Port the algorithm; data source is the same
`JOIN LATERAL` pattern as Task 5 (needs `ratio_to_median` too — call
`learn.baseline.performance_vs_baseline` per item, or batch it if that's too slow against real
volume — profile first against real data before optimizing).

**Design:**
```python
def compute_performance_tiers(niche: str, min_sample_size: int = 10) -> dict:
    """KMeans (forced k=2-3) performance tiering for one niche's real
    external content items with a performance snapshot - a distinct job
    from HDBSCAN clustering (learn.transcript_clustering/visual_clustering):
    HDBSCAN finds open-ended structural/semantic groups; this forces a
    fixed, ORDINAL ranking (top/avg/low) for a dashboard-style summary.
    Niche-scoped (mandatory) - same peer-relative reasoning as anomaly
    detection/mining/HDBSCAN clustering.

    Returns {"status": "ok"|"insufficient_data", "n_clusters": int,
    "tiers": [{"label": "[TOP] Top Performers", "size": int,
    "avg_ratio_to_median": float, "item_ids": [...]}, ...]} sorted
    descending by avg_ratio_to_median."""
```

**Step 1-5:** Standard TDD cycle. Required tests: insufficient-data floor, real tier
separation with an injected signal (half the fixture rows high-performing, half low, assert 2+
distinct tiers with the expected ordering), niche scoping.

### Task 7: Wire anomaly detection + performance tiers into `orchestrate.py`

**Objective:** Add these as new per-niche stages in the live cycle, same shape as the
mining/clustering/visual_clustering loops already fixed this session (commit `d9a195a`).

**Files:**
- Modify: `src/qualume/orchestrate.py`
- Modify: `tests/test_orchestrate.py`

**Implementation pattern (copy the EXACT shape already in `orchestrate.py` for mining — do not
invent a new shape):** Look at the existing `try: ... niches = list_distinct_niches() ...
mining_by_niche: dict = {} ... for niche in niches: try: mining_by_niche[niche] =
run_mining_pass(...) except Exception as e: mining_by_niche[niche] = {"error": ...} ...
result["mining"] = {"niches_processed": len(niches), "by_niche": mining_by_niche}` block (lines
~310-342 of the current file) and replicate it verbatim for `anomaly_detection` and
`performance_tiers`, calling `detect_anomalies(niche=niche)` /
`compute_performance_tiers(niche=niche)` respectively.

**Step 1: Write failing tests** — same mock-based pattern as the existing
`test_run_ingestion_cycle_calls_cluster_pass_as_its_6th_stage` /
`test_run_ingestion_cycle_isolates_a_whole_clustering_stage_failure` tests in
`tests/test_orchestrate.py`. Add two new stages (9th/10th), same isolation-per-niche shape.

**Step 2-5:** Standard TDD cycle. Run the FULL orchestrate test file after, not just the new
tests, to catch any collateral shape change:
```bash
cd ~/qualume && uv run pytest tests/test_orchestrate.py tests/test_orchestrate_concurrency.py tests/test_orchestrate_pause_ingestion.py -v
```

### Task 8: Update the training/persistence script for the pooled model

**Objective:** `scripts/train_and_save_all_predictors.py` currently loops per-niche and saves N
separate models. Change it to train ONE pooled ensemble (via `ensemble_models.train_ensemble`)
and save it once.

**Files:**
- Modify: `scripts/train_and_save_all_predictors.py`
- Modify: `src/qualume/learn/model_persistence.py` (minor — the niche-keyed
  `model_path`/`metadata_path` functions need a path for "the one pooled model", e.g. a
  constant key like `"__pooled__"` or a new `save_pooled_predictor`/`load_pooled_predictor`
  pair that doesn't take a niche arg at all — your call which is cleaner, but keep
  `save_predictor`/`load_predictor` (niche-keyed) working unchanged for anything that still
  wants a single-niche model for comparison purposes).
- Modify: `tests/test_model_persistence.py` (add pooled-path tests, keep existing niche-keyed
  tests green).

**Step 1-5:** Standard TDD cycle. Then run the real training script against production data and
report real numbers (row count, which niches represented, real feature_importance output,
RF/GB/MLP agreement/disagreement on the top features) — same "verify against real production
data" discipline as every other piece of work this session.

```bash
cd ~/qualume && uv run python scripts/train_and_save_all_predictors.py
```

### Task 9: Update `run_batch.py` to use the pooled model

**Objective:** `run_batch.score_variant_if_model_available` currently does
`load_predictor(niche)` (niche-keyed). Change it to load the ONE pooled model and pass niche as
part of the annotation dict instead.

**Files:**
- Modify: `src/qualume/run_batch.py`
- Modify: `tests/test_run_batch_scoring.py`

**Step 1-5:** Standard TDD cycle — adapt the existing tests in `test_run_batch_scoring.py` (they
currently assert `has_saved_predictor(niche)`/`load_predictor(niche)` per-niche; change to the
pooled load + niche-in-annotation-dict shape). Then verify live against the real saved pooled
model the same way the original wiring was verified (`score_variant_if_model_available` called
directly against a real `ScriptVariant`, real score returned).

### Task 10: Full test suite + session-context.md update

**Step 1:**
```bash
cd ~/qualume && uv run pytest tests/ -q
```
Expected: all pass (count will be higher than the 455 recorded at the end of the previous
session — report the real new total, don't guess).

**Step 2:** Check for test fixture leftovers (every test in this project cleans up its own
`zz_test_*`/`test_*` fixtures in a `finally` block — verify none leaked):
```bash
cd ~/qualume && set -a && source .env && set +a
PGPASSWORD=$POSTGRES_PASSWORD psql -h localhost -p $POSTGRES_PORT -U $POSTGRES_USER -d $POSTGRES_DB -c \
  "select count(*) from watched_accounts where handle like 'test_%' or handle like 'zz_test%';"
```
Expected: 0. If not 0, clean up before considering this plan done (see earlier sessions' commit
history for the exact DELETE pattern — cascade through
`external_creative_dna`/`external_performance_snapshots`/`transcript_embeddings`/
`visual_embeddings`/`external_content_items`/`watched_accounts` in that order).

**Step 3:** Update `docs/session-context.md` with a new dated section — follow the EXACT
structure of the existing sections in that file (there are already 2-3 dated sections from
this same overall multi-session arc; match their tone: real verified numbers, explicit "what's
NOT done yet" honesty, "immediate next action" list). Do not delete prior sections — append.

**Step 4:** Final commit of the session-context.md update.

---

## Files Likely to Change (summary)

| File | Change |
|---|---|
| `src/qualume/learn/training_data.py` | DONE — `fetch_training_rows_pooled` added |
| `src/qualume/learn/prediction.py` | Add `"niche"` to `CATEGORICAL_FIELDS` + `READABLE_FEATURE_NAMES` |
| `src/qualume/learn/ensemble_models.py` | NEW — GB + MLP second opinions |
| `src/qualume/learn/anomaly_detection.py` | NEW — IsolationForest, niche-scoped |
| `src/qualume/learn/performance_tiers.py` | NEW — KMeans forced-k, niche-scoped |
| `src/qualume/orchestrate.py` | Add 2 new per-niche stages (anomaly detection, tiering) |
| `src/qualume/learn/model_persistence.py` | Add pooled-model save/load path |
| `scripts/train_and_save_all_predictors.py` | Change from per-niche loop to one pooled train+save |
| `src/qualume/run_batch.py` | Load pooled model instead of per-niche |
| `docs/session-context.md` | New dated section at the end |
| `tests/test_prediction.py` | +4 tests (niche as feature) |
| `tests/test_ensemble_models.py` | NEW |
| `tests/test_anomaly_detection.py` | NEW |
| `tests/test_performance_tiers.py` | NEW |
| `tests/test_orchestrate.py` | +2 stages' worth of tests |
| `tests/test_model_persistence.py` | +pooled-path tests |
| `tests/test_run_batch_scoring.py` | Adapt to pooled-model shape |

## Tests / Validation

Every task above already specifies its own TDD cycle (write failing test → verify RED →
implement → verify GREEN → commit). Project-wide validation at the end: full `pytest tests/`
run, zero leftover `zz_test_*`/`test_*` DB fixtures, and at least one real-production-data
verification run per new model (anomaly detection, tiering, pooled ensemble) with ACTUAL
numbers reported to the user — this project's established discipline (see git log for every
commit this session) is "verify against live data before calling it done," not "tests are
green, therefore done."

## Risks, Tradeoffs, Open Questions

- **Pooled model may genuinely NOT improve on a per-niche model for the 8 niches that already
  clear 50 rows alone.** This is a real, open empirical question — Task 3's verification step
  should report real numbers (does `"niche"` show meaningful importance/correlation?) honestly,
  not assume the pooling was obviously correct just because the user agreed to try it.
- **MLPRegressor's `MIN_ROWS_FOR_MLP` floor (50, proposed in Task 4) is a guess**, not verified
  against this codebase's actual higher-dimensional feature vector (up to ~30 embedding dims x
  3 sources, much wider than okn_mirror's own tabular-only feature set). May need raising if
  MLP produces garbage/doesn't converge even at 50 rows — watch for sklearn's
  `ConvergenceWarning` in Task 3/8's real-data runs and raise the floor if it fires consistently.
- **`model_persistence.py`'s niche-keyed API vs. a new pooled API** — Task 8 leaves the exact
  shape of this choice open (constant key vs. new function pair) for whoever implements it to
  decide based on what's cleanest once they're actually looking at the code — not fully
  pre-decided in this plan, flagged explicitly rather than guessed.
- **Visual-frame-embedding fusion into clustering** (raised, then explicitly deferred, back on
  2026-10-31 and reconfirmed deferred this session) remains OUT of scope — do not fold that in
  even though it touches similar code.
- **Cross-validation** (flagged repeatedly across multiple earlier sessions as the single most
  load-bearing open item — every R²/importance number produced so far, including the ones this
  plan will produce, is in-sample only) is explicitly OUT of scope for this plan too. Do not
  conflate "add ensemble models" with "cross-validate the ensemble" — they're different tasks,
  and the user has not yet asked for the latter in this specific context.

---

**Hand this file to the next session's Hermes verbatim as the starting context, then begin
with the verification in Task 1.**
