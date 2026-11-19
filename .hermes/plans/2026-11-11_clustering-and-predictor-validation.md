# Qualume: Performance-weighted clustering + predictor validation (2-part)

> **For the next session:** Two-part plan, each part independently scoped
> and shippable — do NOT treat this as one monolithic task. Read
> `qualume-pipeline-orchestration` and `qualume-architecture-tradeoffs`
> skills' niche-scoping sections first (settled: manual niche tagging
> stays, clustering does NOT replace it — see Part 1's "Decision already
> made"). Follow the project's Session-Cost Discipline: never run the full
> pytest suite more than once per part, never trigger a live
> annotation/discovery cycle manually (measure from existing DB history
> instead), self-check token burn periodically. Target: well under 100K
> tokens for the whole plan; if that's tight, ship Part 1 in full, stop,
> hand off Part 2 fresh rather than rushing both.

## Why this plan exists

Real numbers pulled 2026-11-11, diagnosing "will the system give useful
intelligence":
- Visual clustering has produced only 4 insights total vs. 25 from
  transcript clustering and 12 from mining — clustering currently sorts by
  raw content similarity (performance-blind), then tests for a performance
  split AFTER the fact. The sort step itself doesn't know what predicts
  performance yet.
- 21,885 videos downloaded, only 3,792 annotated (17% coverage) — most of
  the pipeline is gated on annotation throughput, not model/clustering
  quality.
- Annotated-video counts per niche range from 456 (women's health) down to
  2 (street epistemology) — roughly 20+ of 58 niches sit below the
  40-video floor clustering/mining need; no algorithm change fixes that,
  only more annotation volume does.
- The pooled predictor was trained on 2,926 rows across 58 niches
  (`data/models/pooled_predictor.meta.json`, trained 2026-11-09), but
  `train_ensemble()` (`src/qualume/learn/ensemble_models.py`) has **zero
  train/test split, zero cross-validation, zero `.score()`/R²/MAE call**
  anywhere — confirmed via direct grep. It is trained, not validated.
  "The model predicts performance" is currently assumed, not checked.

Part 1 fixes the clustering INPUT (make it performance-aware) where there's
already enough data to benefit. Part 2 makes the predictor's accuracy claim
real and quantifies the annotation bottleneck everything else depends on.
Neither part touches niche architecture, mining, anomaly detection, or
performance tiering — all out of scope, see each part's own "out of scope."

---

# PART 1: Supervised UMAP before HDBSCAN (performance-weighted clustering)

## The problem (plain language)

Within one niche's already-isolated video set, clustering groups videos by
raw content similarity ONLY — it has no idea which videos performed well.
A cluster can be "248 videos filmed in a kitchen" even if kitchen setting
is irrelevant to performance, simply because that's the loudest pattern in
the embedding. AFTER clustering, as a separate step, each cluster's
performance is tested against everything else (Mann-Whitney U) to see if
it happens to differ. This is sort-then-check: the sort is performance-
blind, so a structurally-dominant-but-irrelevant group can surface before
(or instead of) a performance-driving one.

## The fix (plain language)

Fold each video's already-computed performance ratio
(`baseline.performance_vs_baseline()['ratio_to_median']` — already fetched
by both clustering functions before HDBSCAN runs) into the embedding
BEFORE clustering, using supervised UMAP:

```python
import umap
embedding_5d = umap.UMAP(n_components=5).fit_transform(X, y=performance_ratios)
labels = HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(embedding_5d)
```

Passing `y` warps the projected space so videos sharing a trait that
*consistently* correlates with high performance get pulled close together,
and videos whose shared trait has erratic performance get pushed apart —
mathematically, before clustering sees the data, not tested for afterward.
Clusters that emerge are pre-weighted toward "traits that predict
performance," not just "traits that are common."

## Decision already made (don't re-litigate)

- **Niche assignment stays manual** (account-level tag in
  `watched_accounts.niche`), NOT clustering-derived. Tested Nov 2, 2026:
  pooling 6+ niches into one HDBSCAN pass did not cleanly separate into
  niche-aligned groups — it collapsed into one noisy blob (81% noise,
  p=0.54 ≈ random). Clustering is not a good niche-discovery mechanism
  even when niches ARE genuinely different topics; manual tagging remains
  ground truth. Out of scope here.
- **Niche isolation is unchanged.** Both clustering functions already call
  `_fetch_embeddings(niche=...)` before anything else — supervised UMAP
  runs on that same already-niche-scoped vector set, per-niche, inside the
  existing `run_discovery_cycle` per-niche loop. No change to scoping.
- This part touches ONLY the clustering step's internals (the line that
  currently does `HDBSCAN(...).fit_predict(vectors)` directly on raw
  vectors), in both `transcript_clustering.py` and `visual_clustering.py`.

## Current state (verify with minimal commands, don't re-derive)

- `src/qualume/learn/transcript_clustering.py::cluster_transcripts()` —
  fetches `(item_id, embedding)` via `_fetch_embeddings(niche=niche)`,
  computes `ratios[item_id]` via `performance_vs_baseline`, BEFORE calling
  `HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(vectors)` directly
  on raw embeddings. The ratio dict already exists in scope at the exact
  point HDBSCAN is called — this is why the change is small.
- `src/qualume/learn/visual_clustering.py::cluster_visual()` — check
  (likely mirrors the same shape; confirm with one read, don't assume
  identical).
- `umap-learn` is NOT currently a dependency — confirmed via
  `.venv/bin/python -c "import umap"` → `ModuleNotFoundError`. Must be
  added.
- Both functions already raise `ValueError` below `MIN_SAMPLE_SIZE` real
  embeddings. Confirm whether UMAP needs a HIGHER floor than HDBSCAN's
  existing `MIN_SAMPLE_SIZE` before committing (UMAP has practical minimums
  around `n_neighbors`).

## The actual work

### Task 1.1: Add `umap-learn` dependency
`uv add umap-learn` — verify it doesn't drag in an incompatible
numpy/sklearn pin (this project has had dependency-conflict surprises
before). Run `uv run pytest tests/ -q` baseline AFTER just the dependency
add, BEFORE writing any new code, to isolate dependency-only breakage from
your own code changes.

### Task 1.2: TDD — write failing tests first
- Test asserting the clustering function calls
  `umap.UMAP(...).fit_transform` with `y=<ratios array>` BEFORE
  `HDBSCAN(...).fit_predict` on the UMAP output, not on raw `vectors`
  directly (mock both, assert call order + that HDBSCAN receives UMAP's
  output).
- Test for the sample-size floor: verify (don't guess) whether UMAP's own
  minimum requires raising `MIN_SAMPLE_SIZE`; lock in whatever floor is
  chosen with a test.
- Regression test confirming per-niche scoping is unchanged:
  `_fetch_embeddings(niche=...)` still called exactly as before, feeding
  the SAME niche-isolated vectors into the new UMAP step.

### Task 1.3: Implement
In both `cluster_transcripts()` and `cluster_visual()`, after building
`vectors` + `ratios` (unchanged):
```python
y = [ratios[item_id] for item_id in item_ids]
reduced = umap.UMAP(n_components=5).fit_transform(vectors, y=y)
labels = HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(reduced)
```
Keep every downstream line (Mann-Whitney U test, cluster dict shape,
return shape) UNCHANGED — drop-in replacement for the clustering INPUT
only. Zero changes needed to callers (`run_cluster_pass`,
`run_visual_cluster_pass`, orchestrate.py, n8n). `n_components=5` is a
starting value, not empirically tuned — flag as open (see below), don't
treat as final.

### Task 1.4: Narrow tests, then ONE full-suite run
`uv run pytest tests/test_transcript_clustering.py
tests/test_visual_clustering.py -v`, then `uv run pytest tests/ -q` ONCE
at the end (expect the pre-existing unrelated `test_mining.py` failure
from the Nov 11 session to still be there — not a regression from this
change).

### Task 1.5: Real-data sanity check — DB query, not a live triggered cycle
Don't manually trigger a live discovery cycle to "see what happens." Let
the next scheduled cycle run naturally, or run the clustering function
directly in a one-off script against one real niche with 40+ annotated
videos. Compare:
```sql
SELECT cluster_id, count(*), avg(median_ratio_in_cluster)
FROM insights_external
WHERE source = 'visual_clustering' AND created_at > now() - interval '1 day';
```
Does cluster separation now correlate more tightly with performance ratio
than before? Record real before/after numbers, don't assert improvement
without comparing actual values.

## Open questions (flag, don't silently decide)
- `n_components=5` is untuned — may need a sweep (3/5/10) against real
  data once live.
- **Keep the existing Mann-Whitney U post-hoc test** even after supervised
  UMAP — it now validates "did performance-informed clustering produce a
  real separation" rather than being the only signal, same defense-in-
  depth pattern as the project's existing LLM-label-vs-feature-importance
  cross-check.
- **Visual clustering first** (recommended) — it's the weaker channel
  (4 insights vs. 25), more room to improve, and tuning mistakes are
  cheaper to catch there before touching the stronger transcript channel.

## Explicitly out of scope
- Niche assignment mechanism (manual tagging stays).
- Mining, anomaly detection, performance tiering.
- The per-niche vs. pooled prediction-model architecture (separate,
  already-settled question — see Part 2 for the validation side of that
  same model).
- Any new paid API spend — UMAP/HDBSCAN are both local/free compute; this
  part adds zero ongoing cost beyond the one-time `umap-learn` install.

---

# PART 2: Validate the pooled predictor + size the annotation backlog

## Task 2.1: Add held-out validation to the training cycle

File: `src/qualume/learn/ensemble_models.py` (`train_ensemble`) and
`src/qualume/learn/train_pooled_predictor.py`
(`train_and_save_pooled_predictor`).

**TDD — write the failing test first**: assert
`train_and_save_pooled_predictor()`'s return dict includes real held-out
metrics (shape below), computed from a split the function does NOT train
the SAVED model on.

**Implementation:**
- In `train_ensemble`, before fitting: `sklearn.model_selection.
  train_test_split(X, y, test_size=0.2, random_state=42)`. Fit RF+GB+MLP
  on the 80% train split ONLY. Evaluate on the 20% test split: `r2_score`
  and `mean_absolute_error` (from `sklearn.metrics`), for each of RF/GB/MLP
  individually AND the ensemble's combined prediction (check
  `prediction.py` for how it actually combines them at inference — don't
  assume simple averaging).
- **Leak check (important)**: any PCA/embedding fitting done as part of
  feature prep MUST be fit on the train split only, then `.transform()`-
  applied to the test split — never fit on the full dataset first, per
  the fold-safety discipline already documented in
  `text_embedding_features.py`. Audit `training_data.
  fetch_training_rows_pooled` / whatever feature-prep path feeds
  `train_ensemble` for this leak BEFORE implementing — this is a
  correctness bug if missed (it inflates the reported score), not a style
  nit.
- After computing held-out metrics, retrain each model on the FULL dataset
  for the actually-saved production model (split measures honesty, full
  data produces the deployed model — document clearly so a future session
  doesn't "fix" this into evaluating on the same data it trained on).
- Return dict gains: `"held_out_r2": {"rf": float, "gb": float|None,
  "mlp": float|None, "ensemble": float}`, `"held_out_mae": {same shape}`,
  `"n_test_rows": int`.
- `model_persistence.save_pooled_predictor` / its `.meta.json` sidecar
  should persist these held-out numbers too — today's meta.json has only
  `trained_at`/`n_training_rows`/`niches_represented`/`embedders_used`, no
  accuracy at all. Add held-out metrics so `cat
  data/models/pooled_predictor.meta.json` answers "is this any good"
  without re-running training.

**Tests:** `uv run pytest tests/test_ensemble_models.py
tests/test_model_persistence.py -v`, then the full suite ONCE at the end
(same pre-existing `test_mining.py` caveat as Part 1).

**Real-data sanity check**: after merging, run training once for real
(wait for the next scheduled 4h fire, or run
`uv run python scripts/train_and_save_all_predictors.py` once by hand) and
record the ACTUAL held-out R²/MAE in `docs/session-context.md`. Report it
honestly, including if it's bad — a low R² is itself a useful real finding
(means more data, better features, or a different target is needed), not
a reason to hide the number or re-run until a better one appears.

## Task 2.2: Size the annotation backlog with real numbers (no code change)

Pure measurement — SQL against the existing DB, zero live cycle
triggering.

1. **Current throughput rate**: `SELECT date_trunc('hour', analyzed_at),
   count(*) FROM external_creative_dna GROUP BY 1 ORDER BY 1 DESC LIMIT
   48;` — real annotations-per-hour over the last ~2 days. Note any
   stopped/idle periods rather than treating the whole window as
   continuous.
2. **Backlog remaining**: re-verify live (don't trust this plan's cached
   numbers — they'll be stale by execution time) total downloaded vs.
   total annotated. At `ANNOTATION_CONCURRENCY = 4`, estimate real
   days-to-clear from the MEASURED per-hour rate in step 1, not a
   theoretical throughput calculation.
3. **Per-niche gap table**: which of the 58 niches are closest to crossing
   the 40-video clustering floor with realistic near-term annotation
   volume vs. which are so far below it (single/low-double digits) that
   they're effectively dead weight at current volume without a lot more
   annotation — tells you where to prioritize watchlist/polling effort.
4. Write the real numbers into `docs/session-context.md` — one dated entry
   covering both Part 2 tasks, actual held-out R²/MAE from 2.1 alongside
   actual throughput/backlog numbers from 2.2, since together they answer
   "is this system going to produce useful intelligence, and when."

## Explicitly out of scope (Part 2)
- Changing `ANNOTATION_CONCURRENCY`/`CLASSIFICATION_CONCURRENCY` — lowered
  from 8→4 after a real OOM incident (Oct 31); don't raise them as a side
  effect of backlog findings without a separate explicit decision + real
  memory monitoring.
- Un-pausing `QUALUME_PAUSE_INGESTION` (poll/download) — separate decision
  from 2026-11-01; Task 2.2's backlog math may inform whether it's still
  right, but surface the finding and let the user decide, don't flip it
  here.
- Fixing the pre-existing `test_mining.py` failure — tracked separately.

---

## Why Part 3 exists — the full-pipeline audit (2026-11-11)

A full end-to-end audit of every module in `src/qualume/` (not inference —
every function read directly) is saved at
`docs/system-flowchart-audit-2026-11-11.md`. Read it before starting Part 3.
The single biggest structural finding: **Loops A (annotation), B
(discovery), C (training) all run unattended on an n8n schedule — but the
ONE place the trained model actually gets USED to inform new content
(`run_batch.py`: Write → eval gate → Design → score → persist) is 100%
manual CLI, not wired to server.py, orchestrate.py, or any n8n workflow.**
All the upstream learning work is continuously feeding a payoff step
nobody scheduled.

**Deliberate constraint, not a bug to "fix away":** `run_batch(brief_text,
goal, ...)` requires a human-provided product/topic + offer. This project
already has a stated discipline against letting automation make judgment
calls a human should make (see `run_batch.py`'s own docstring on
`predicted_score`: "a low predicted_score is a signal for a human to
weigh... don't silently overreach into decisions a human should make").
**Do NOT scope Part 3 as "auto-generate content on a blind schedule"** —
that would contradict this project's own existing philosophy. The real,
narrower gap: `run_batch` isn't even REACHABLE except via direct terminal
access on the one Mac running it, unlike the other three cycles which
anyone (or n8n, or a future lightweight UI) can trigger over HTTP. Part 3
closes THAT gap only — brief authorship stays human-decided.

Other findings from the audit, NOT in scope for this plan (noted for a
future cleanup pass, don't action here):
- `learn/replication.py` (`check_segment_replication`) is fully written,
  never called by anything live — the hold-out replication check this
  project's own plans describe doesn't actually run.
- `okn_mirror/*` is a full line-for-line port of a third-party analytics
  tool, referenced in code comments as "ported from" but confirmed zero
  live import anywhere — sits as a reference/benchmark, not a pipeline
  stage. Two manual comparison scripts are its only callers.
- 8 stale per-niche `.joblib` files in `data/models/` — leftover from an
  earlier per-niche prediction architecture, superseded by the pooled
  model, never cleaned up.

---

# PART 3: Expose content generation (`run_batch`) as a server route

## The problem (plain language)

Right now, after the system learns something (clusters update, insights
accumulate, the model retrains every 4 hours), the only way that learning
ever turns into an actual new piece of content is: a human opens a
terminal on the specific Mac running Qualume and manually runs a Python
script with a hand-typed brief. There's no button, no API call from
anywhere else, no way for n8n (or any future dashboard/Telegram command/
scheduled "weekly content batch" workflow) to trigger it — the other three
stages of the pipeline (annotate, discover, train) are all one HTTP POST
away; this one requires SSH-level access.

## The fix (plain language)

Add a 4th route to `server.py`, same shape as the existing three
(own lock, same `globals()`-by-name resolution pattern, same
`ThreadingHTTPServer`/409-if-already-running behavior) — but instead of
taking no input like the other three, `/run-batch` reads a JSON POST body
for the brief:
```json
{"brief_text": "...", "goal": "...", "count": 5, "niche": "fitness/workout content"}
```
This makes a batch triggerable from n8n (manual-trigger node, a future
Telegram/webhook integration, or a simple curl) WITHOUT taking brief
authorship away from a human — the human still decides WHAT to generate
about and WHEN to pull the trigger; they just no longer need terminal
access to this one specific machine to do it.

## Current state (verify, don't re-derive)

- `src/qualume/run_batch.py::run_batch(brief_text, goal, count, output_dir,
  niche)` — confirmed signature; requires `brief_text` + `goal` as real
  human input, no default/auto-derivation exists or should be added here.
- `server.py`'s `_ROUTES` dict pattern: `{path: (fn_name_as_STRING, lock)}`,
  resolved via `globals()[name]` at call time — NOT a captured function
  reference (see the server.py module's own real-bug comment on why this
  matters for `mock.patch` in tests). Follow this exact pattern for the
  new route, don't capture `run_batch` directly.
- `run_batch` currently has no lock/concurrency guard of its own (it's
  only ever been invoked as a single foreground CLI call) — needs its own
  new lock (`_batch_lock`), same non-blocking-acquire-then-409 pattern as
  the other three routes, so two concurrent batch requests can't race on
  the same `output_dir`/Postgres writes.
- `run_batch` currently takes positional args with defaults
  (`output_dir="data/assets"`); the new route handler needs to parse a
  JSON POST body and validate `brief_text`/`goal` are present (400, not
  500, on a missing required field — a malformed request is a client
  error, not a server bug, same "surface real errors honestly" discipline
  server.py already follows for genuine exceptions).

## The actual work

### Task 3.1: TDD — write failing tests first
- Test: `POST /run-batch` with a valid JSON body calls `run_batch(...)`
  with the right kwargs (mock `run_batch`, assert call args) and returns
  200 with the result.
- Test: missing `brief_text` or `goal` in the POST body returns 400, does
  NOT call `run_batch` at all.
- Test: a second concurrent `/run-batch` request while one is in flight
  returns 409 (reuse the existing lock-contention test pattern from the
  other three routes' tests, e.g. `test_server.py`).
- Test: `GET /run-batch` returns 405 (same as the existing three routes —
  only POST may trigger side-effecting work).

### Task 3.2: Implement
- Add `_batch_lock = threading.Lock()` alongside the existing three locks.
- Add `"/run-batch": ("run_batch", _batch_lock)` to `_ROUTES` — but note
  `run_batch` needs ARGS unlike the other three (which take none), so the
  generic `do_POST` handler's `cycle_fn()` no-args call needs a small
  branch: either (a) give `/run-batch` its own handler method that parses
  the JSON body and calls `run_batch(**body)`, or (b) generalize `_ROUTES`
  to optionally carry an arg-parsing function. Prefer (a) — simpler,
  smaller diff, doesn't risk destabilizing the three already-working
  routes' shared code path.
- Import `run_batch` from `qualume.run_batch` at module level (for the
  `globals()`-by-name pattern to work under test mocking, same as the
  existing three imports' `# noqa: F401 - imported for test patch targets`
  comment).
- Validate JSON body: `brief_text` and `goal` required (400 if missing);
  `count` optional (default matches `run_batch`'s own default); `niche`
  optional (default `None`, matches `run_batch`'s own default).

### Task 3.3: Tests, then ONE full-suite run
`uv run pytest tests/test_server.py -v`, then the full suite ONCE at the
end (same pre-existing unrelated `test_mining.py` failure caveat as
Parts 1 and 2).

### Task 3.4: Update `docs/session-context.md`
One dated entry: the new `/run-batch` route, confirmation it requires a
human-provided brief (not auto-triggered), and a note that it's reachable
but NOT added to any n8n schedule by this plan — activating it on a
recurring schedule (vs. leaving it manual-trigger-only) is a separate
decision for the user to make explicitly, not bundled into this plan.

## Explicitly out of scope (Part 3)
- Auto-deriving a brief from insights/trending niches — this would be
  real automation of a judgment call; flag as a possible FUTURE decision
  point, don't implement here.
- Adding `/run-batch` to a recurring n8n Schedule Trigger — expose the
  route only; whether/how often to actually fire it is the user's call,
  made separately, after this ships.
- Any change to `run_batch`'s own internals (Write/eval-gate/Design/
  score/persist) — this plan only changes how it's REACHED, not what it
  does.
- Cleaning up `replication.py`, `okn_mirror/*`, or the 8 stale per-niche
  model files — noted in the audit, not actioned here.

---

## Execution order

Ship Part 1 in full (code + tests + one full-suite run + docs entry)
before starting Part 2, then Part 3 — each part touches different files
and has no hard dependency on the others, but running them as three
clean, separately-committed units keeps each diff reviewable and keeps
any one of them revertible independently. If token/time budget is tight,
stop after whichever part just finished and hand off the rest fresh
rather than rushing through all three in one sitting.
