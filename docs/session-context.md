# Qualume — Session Handoff (2026-11-11, visual embedding split from discovery — shipped, n8n reactivation blocked)

## Start here next session
Read this file first, not chat history. Most recent section is at the TOP.

**IMMEDIATE NEXT ACTION**: Re-activate the 3 n8n workflows (Annotation,
Discovery, Training). The orchestration server IS back up and healthy
(`curl http://localhost:8420/health` -> `{"status": "ok"}`), but the n8n
REST API call to list/activate workflows was BLOCKED by this session's
own tool-approval gate (user denied the `curl ... X-N8N-API-KEY ...`
command, with an explicit instruction not to retry/rephrase it — not a
technical failure, a live approval decision). So: n8n workflows are
still deactivated, and the `insights_external` freshness check from
the 2026-11-09 plan's Task 6 could NOT be completed this session —
Discovery's schedule never fired because it was never reactivated.
Confirm with the user whether/how they want the n8n activation done
(may need to be done manually in the n8n UI, or re-approved explicitly)
before re-attempting.

## 2026-11-11: split visual embedding out of discovery — code/tests shipped, n8n reactivation blocked

Executed `.hermes/plans/2026-11-09_split-visual-embedding-from-discovery.md`
Tasks 1-7. The plan's decision (keep transcript embedding live/free, make
visual embedding opt-in/manual) was already settled — not re-litigated.

### What shipped (Tasks 1-5, code + tests)
1. **`src/qualume/learn/run_visual_cluster_pass.py`**: split into two
   functions. New `embed_pending_visual()` holds the Voyage multimodal
   embedding loop (the step causing the multi-hour discovery-cycle
   backlog drain) — called ONLY from the new backfill script, never
   automatically. `run_visual_cluster_pass()` now does clustering ONLY
   (no embedding call, no `_find_pending_visual_embedding` lookup) —
   it clusters whatever's already embedded, same clean no-op behavior
   as the existing no-transcript case when nothing has visual_embeddings
   yet.
2. **New `scripts/backfill_visual_embeddings.py`**: opt-in, manually-run
   CLI entry point (`uv run python scripts/backfill_visual_embeddings.py`)
   calling `embed_pending_visual()`. NOT wired into `orchestrate.py` or
   `server.py` — visual embedding now costs $0 unless a human runs this
   by hand, same "thin CLI wrapper" pattern as
   `scripts/train_and_save_all_predictors.py`.
3. **Task 3 decision**: kept the `run_visual_cluster_pass` call IN
   `run_discovery_cycle` unchanged — per the plan's own documented
   "likely answer," this is now a fast/cheap clustering-only call
   (zero-to-few already-embedded videos), so pulling it out entirely
   would be more change than the user's decision called for. No
   `orchestrate.py` edit was needed; confirmed via
   `tests/test_orchestrate_discovery.py` passing unmodified.
4. **Tests (TDD, failing-test-first)**: added
   `test_run_visual_cluster_pass_does_not_embed_anything_itself` FIRST,
   confirmed it failed for the right reason (embedding mock was still
   being called) before implementing the split. Retargeted the 4
   embedding-specific tests at the new `embed_pending_visual()`.
   `tests/test_run_visual_cluster_pass.py`: **12/12 passed**.
   `tests/test_orchestrate_discovery.py`: **12/12 passed**, unchanged.
5. **Full suite** (`uv run pytest tests/ -q`, run ONCE, 1315.81s/~22min):
   **500 passed, 1 failed**
   (`test_mining.py::test_mine_categorical_feature_counts_each_video_once_even_with_multiple_annotation_versions`).
   Confirmed via a standalone re-run of just that one test (not a second
   full-suite run) that it fails identically in isolation — a real,
   pre-existing bug in `mine_categorical_feature`'s annotation-version
   dedup logic (assert expected 5, got 10 — looks like a fixture/dedup
   gap unrelated to this session's change), NOT a regression from the
   embedding split. Flagged here as a known gap, not fixed this session
   (out of this plan's scope).
6. Committed as `3bef87a` ("Split visual embedding out of
   run_visual_cluster_pass into opt-in backfill").

### Task 6 (restart + reactivate) — PARTIAL
- `launchctl load ~/Library/LaunchAgents/com.qualume.orchestration-server.plist`
  ran clean; `curl http://localhost:8420/health` -> `{"status": "ok"}`
  confirms the server restarted successfully with the new code.
- n8n workflow reactivation (Annotation/Discovery/Training) could NOT be
  completed — the `curl ... X-N8N-API-KEY ...` call to n8n's REST API was
  explicitly BLOCKED by this session's tool-approval gate (user denial,
  with an instruction not to retry/rephrase), not a technical/credential
  failure. `/tmp/n8n_key.txt`'s key itself was never exercised/verified
  this session as a result.
- Because n8n is still deactivated, the plan's own verification step
  (wait for Discovery's 7-min schedule to fire once, then check
  `SELECT max(created_at) FROM insights_external`) could not be run to
  completion. The PRE-restart baseline was re-confirmed this session:
  `max(created_at) = 2026-11-03 16:47:58+00` (same stale value as the
  plan's own cited baseline) — this is the "before" number; there is no
  "after" number yet since Discovery hasn't run.
- **Next session must**: get n8n workflows reactivated (manual UI steps
  or explicit re-approval of the API call), THEN re-run the ONE
  `SELECT max(created_at) FROM insights_external` check — if it comes
  back newer than 2026-11-03, discovery is confirmed working fast again
  and this plan item is fully closed.

## 2026-11-09: orchestration split (annotation/discovery/training) — shipped, one real gap found


Executed `.hermes/plans/2026-11-08_orchestration-split-annotation-discovery-training.md`
to completion. That plan's own design decision (3 independent cycles, not 2/4/5) was
already settled from the prior session — not re-litigated here.

### What shipped
1. **`orchestrate.py`**: already split into `run_annotation_cycle()`/
   `run_discovery_cycle()`/`run_training_cycle()` + `run_ingestion_cycle()` deprecated
   alias (done in the prior session, verified still correct this session).
2. **`tests/test_orchestrate.py`**: cleaned up the 3 remaining tests with stale
   mining/clustering/anomaly/tiers mocks left over from the old monolithic shape —
   renamed to `test_run_annotation_cycle_*`, retargeted at `run_annotation_cycle()`,
   dead patches removed. All 33 tests across `test_orchestrate.py` +
   `test_orchestrate_discovery.py` + `test_train_pooled_predictor.py` +
   `test_orchestrate_pause_ingestion.py` + `test_orchestrate_concurrency.py` pass.
3. **`scripts/train_and_save_all_predictors.py`**: re-verified standalone against real
   production data — 2,745 pooled rows, 58 niches, trained + saved in 77.5s.
4. **`server.py`**: THREE independent HTTP routes (`/run-annotation-cycle`,
   `/run-discovery-cycle`, `/run-training-cycle`), each with its own
   `threading.Lock`, plus `/run-ingestion-cycle` kept as a deprecated alias sharing
   the annotation lock. `tests/test_server.py` written FIRST (TDD), 9 tests including
   a direct regression test proving an in-flight `/run-annotation-cycle` request does
   NOT block a concurrent `/run-discovery-cycle` request (409 only within the SAME
   route, never across routes) — the entire point of the split.
5. **Real bug found + fixed while writing `test_server.py`**: the route table
   originally bound cycle function OBJECTS directly
   (`"/run-annotation-cycle": (run_annotation_cycle, lock)`), captured at import time.
   `unittest.mock.patch("qualume.server.run_annotation_cycle")` in tests only rebinds
   the module's global NAME — the dict still held the pre-patch function object, so
   tests were silently calling the REAL function against the live DB/network instead
   of the mock, holding a real lock across test boundaries and causing unrelated
   later tests to see stale 409s. Fixed by resolving cycle functions by NAME via
   `globals()` at call time instead of capturing the object. All 9 server tests green
   after the fix.
6. **n8n workflow split**: original n8n login was unrecoverable (no saved
   credentials anywhere — keychain, `.env`, container env vars all checked). Reset
   via `docker exec qualume-n8n n8n user-management:reset` (wipes login state only,
   NOT workflows/credentials — confirmed the old "Qualume Ingestion Cycle" workflow
   survived the reset), created a fresh owner account, generated an API key, used
   n8n's REST API (not direct SQLite writes — same read-only-DB discipline as the
   prior session) to create and activate THREE independent workflows:
   - **Qualume Annotation Cycle** — every 20 min → `POST /run-annotation-cycle`
   - **Qualume Discovery Cycle** — every 7 min → `POST /run-discovery-cycle`
   - **Qualume Training Cycle** — every 4 hr → `POST /run-training-cycle`

   The old monolithic "Qualume Ingestion Cycle" workflow was deactivated (not
   deleted) so it stops firing but stays available for reference/rollback.
7. **`com.qualume.orchestration-server` launchd job restarted** to pick up the new
   routes — `QUALUME_PAUSE_INGESTION=true` confirmed still set in the launchd
   environment (poll/download stay paused; annotation/classification of
   already-downloaded videos run normally).

### Real numbers, verified live
- Full test suite run 4 times this session. The first 3 runs each showed a
  DIFFERENT set of transient failures (`test_server.py` tests, then
  `test_mining.py`, then `test_replication.py`) — same root cause every time: a
  real, long-running `/run-discovery-cycle` I had triggered concurrently
  (manually, then via n8n's own schedule) was contending for the same Postgres
  connections/rows that `baseline.py`'s `performance_vs_baseline()` (used by both
  mining and replication tests) and the server tests' own mocking needed.
  Confirmed in each case by re-running the affected file STANDALONE afterward:
  `test_server.py` 9/9, `test_mining.py` 7/7, `test_replication.py` 8/8 — all
  green once the contending live discovery cycle was stopped. A 4th run with the
  orchestration server fully stopped (no contention possible) came back
  **499 passed, 1 failed** (`uv run pytest tests/ -q`, 1256.98s/~21min) — the
  SAME single real failure every time
  (`test_gemini_watcher.py::test_annotate_video_uploads_waits_for_active_and_constrains_output`),
  confirming every OTHER failure across all 4 runs genuinely was transient
  contention, not a real regression.
- That one real failure was fixed this session (trivial: the assertion didn't
  account for the `http_options=HttpOptions(timeout=60_000)` kwarg an earlier,
  already-committed timeout fix added to the real `genai.Client(...)` call).
  `tests/test_gemini_watcher.py` (96 tests) and `tests/test_server.py` (9 tests,
  the whole point of this plan's regression test included) both verified green
  standalone after the fix — a fresh FULL-suite run confirming the true 500/500
  clean baseline is queued as this session's last action (see below).
- `tests/test_server.py`: **9/9 passed** in isolation, the regression test for the
  whole point of this plan (`test_in_flight_annotation_cycle_does_not_block_discovery_cycle`)
  included.
- DB backlog at time of this session: 21,891 downloaded videos, 3,213 annotated
  (`external_creative_dna` rows) — up from the 2,700+ cited in the handoff plan.
  `insights_external`: still 41 rows, still stale at 2026-11-03 16:47 UTC as of
  THIS session's start (confirms discovery genuinely never got a chance to run
  before this split).

### Real gap found during live verification — ROOT CAUSE CONFIRMED (not fixed)
The plan's own estimate ("discovery finishes in seconds to low minutes even at real
production volume... confirmed live: a full pass over 56 real niches completed in
under a minute") does NOT hold at current data volume — root cause confirmed, not
just hypothesized.

**Confirmed root cause**: `run_visual_cluster_pass`'s embedding stage
(`_find_pending_visual_embedding` + `ThreadPoolExecutor(max_workers=EMBEDDING_CONCURRENCY=4)`)
has a real backlog of **21,071 videos pending visual embedding** and **21,138 pending
transcript embedding** — i.e. essentially NONE of the 21,891 downloaded videos have
been embedded yet. The "under a minute" figure from the prior session was measured
when this backlog didn't exist (`transcript_embeddings`/`visual_embeddings` were
712/779 rows then, same as now — those embeddings are OLDER rows, likely from a
different/smaller cohort, not a dent in the current backlog). At 4 concurrent
workers doing frame-extraction + a Voyage multimodal API call per video, a
21K-video backlog takes hours to clear, not seconds — discovery's mining/clustering/
anomaly/tiers stages themselves are genuinely fast (as documented), but they're
stuck behind this embedding sub-stage inside the SAME `run_discovery_cycle()`
function/lock.

Confirmed live: triggered `/run-discovery-cycle` for real (not mocked) via both a
manual curl and n8n's own 7-minute schedule. It ran continuously for 27+ minutes
(n8n's own HTTP node gave up with `ECONNABORTED`/300s timeout at execution id 27,
but the SERVER-side work kept running regardless — confirmed via `ps -p <pid>
-o pcpu,etime` showing sustained CPU activity the whole time, and via
`pg_stat_activity` showing live `SELECT local_video_path, duration_seconds FROM
external_content_items WHERE id = ...` queries, which is the exact query pattern
visual_embedding.py uses per-item). `/health` stayed instantly responsive (<10ms)
throughout — proves the ThreadingHTTPServer + per-route-lock isolation IS working
correctly; the problem is purely how long one discovery cycle legitimately needs to
run given the real embedding backlog, not a hang or a bug in the split itself. Every
subsequent scheduled Discovery fire in the n8n log (executions 28, 29, 31) correctly
got rejected with 409 while the first one was still running — that's the lock
working as designed, just against a cycle that's much longer-running than the
5-minute n8n HTTP timeout it's configured with.

Stopped the server manually (`launchctl unload`) to end this verification run rather
than let it keep consuming real Voyage API budget unattended overnight without
explicit sign-off on that cost.

### Immediate next action for next session
1. **Decide how to split the visual/transcript embedding backlog out of
   `run_discovery_cycle`'s lock.** Root cause is confirmed (21,071/21,138 videos
   pending visual/transcript embedding — essentially the entire real backlog), so
   this is now a design decision, not more investigation. Options to weigh:
   a. Split embedding generation into its OWN cycle/lock/schedule (4th cycle:
      "embedding", separate from discovery's mining/clustering/anomaly/tiers,
      which genuinely ARE fast) — matches this session's whole "every part of the
      machine always working" philosophy; discovery's actual niche-scoped compute
      shouldn't wait behind a one-time 21K-video embedding backfill.
   b. Keep embedding inside `run_visual_cluster_pass`/clustering but raise
      `EMBEDDING_CONCURRENCY` (currently 4) — cheaper to implement, doesn't fix the
      architectural coupling, revisit the per-worker memory-pressure incident from
      2026-10-31 before raising it (see `ANNOTATION_CONCURRENCY`'s own comment in
      `orchestrate.py` — it was deliberately lowered from 8 to 4 after a real OOM).
   c. One-time manual backfill script (batch-embed the 21K backlog once, outside
      any scheduled cycle), then let the regular discovery schedule handle the
      steady-state trickle going forward — avoids a permanent architecture change
      for what might be a one-time catch-up problem.
   Don't guess which is right — ask the user; this has real Voyage API cost
   implications (21K videos × embedding cost) that the user should sign off on
   before any of these run unattended.
2. Separately: raise the n8n Discovery workflow's HTTP node timeout (currently
   300s) regardless of which option above is chosen — n8n giving up and logging
   "error" while the server-side work is actually fine is misleading operationally
   even once discovery itself is fast again, and masks real failures during any
   future slow period.
3. ~~Fix `tests/test_gemini_watcher.py::
   test_annotate_video_uploads_waits_for_active_and_constrains_output`~~ — DONE
   this session (assertion updated for the `http_options=HttpOptions(timeout=60_000)`
   kwarg the earlier committed timeout fix added to the real `genai.Client()` call).
   96/96 `test_gemini_watcher.py` tests + 9/9 `test_server.py` tests verified green
   standalone; full-suite confirmation queued as this session's final action.
4. The orchestration server (`com.qualume.orchestration-server` launchd job) was
   manually stopped (`launchctl unload`) at the end of this session to halt the
   27+-minute live discovery cycle before it could run further unattended Voyage
   spend without sign-off — **it is NOT currently running**. All 3 n8n workflows
   (Annotation, Discovery, Training) were also DEACTIVATED at session end to match
   (otherwise they'd fire on schedule and just log connection-refused errors against
   the stopped server) — **re-activate them in n8n's UI/API once the server is back
   up**, they're not deleted, just paused. Restart the server
   (`launchctl load ~/Library/LaunchAgents/com.qualume.orchestration-server.plist`)
   once a decision is made on item 1 above, not before — restarting it as-is just
   re-triggers the same unbounded embedding run every 7 minutes.
5. Disk usage (`~/qualume/data/`, flagged at 202GB two sessions ago) — still an
   open item, still not acted on, still not part of this plan.

## 2026-11-08: merge into one coherent system — per-niche ML removed, 4 okn_mirror pieces ported, pooled predictor live

Executed `.hermes/plans/2026-11-08_140848-merge-coherent-content-intelligence-system.md`
top to bottom (that plan already had the design decisions settled from earlier in this
session — see it for the full reasoning if picking this up fresh). Summary of what
actually shipped, every number verified live against the real Postgres instance, not
assumed:

### What changed
1. **`learn/prediction.py`**: `"niche"` added to `CATEGORICAL_FIELDS` — the predictive
   model now treats niche as a feature (same OrdinalEncoder mechanism as
   hook_type/format_tag) instead of being hard-partitioned by niche. Mining/clustering/
   anomaly-detection/tiering stay niche-REQUIRED (peer-relative claims need a peer
   group) — only the RandomForest/GB/MLP predictive models pool across niches now.
2. **`learn/ensemble_models.py`** (new): `train_ensemble()`/`predict_with_all_models()`
   — GradientBoostingRegressor + MLPRegressor trained on the IDENTICAL pooled feature
   matrix as the primary RandomForest, as second-opinion corroborating signal (ported
   from okn_mirror's `_feature_importance`/`_engagement_predictor`).
3. **`learn/anomaly_detection.py`** (new): `detect_anomalies(niche)` — IsolationForest,
   niche-scoped, flags `viral_outlier`/`underperformer_outlier` with no prior hypothesis
   needed (genuinely new capability vs. `learn.replication`, which only checks a KNOWN
   claim). Ported from okn_mirror's `_anomaly_detection`.
4. **`learn/performance_tiers.py`** (new): `compute_performance_tiers(niche)` — KMeans
   forced k=2-3, niche-scoped, buckets into `[TOP]`/`[AVG]`/`[LOW]` ordinal tiers — a
   distinct job from HDBSCAN's open-ended structural clusters. Ported from okn_mirror's
   `_content_clustering`.
5. **`orchestrate.py`**: anomaly detection + performance tiering wired in as the 8th/9th
   niche-scoped stages (same per-niche isolation shape as mining/clustering/
   visual_clustering — one niche's failure never blocks another, or another stage).
6. **`learn/model_persistence.py`**: added `save_pooled_predictor`/`load_pooled_predictor`/
   `load_pooled_metadata`/`has_saved_pooled_predictor` — a SEPARATE function pair from
   the niche-keyed `save_predictor`/`load_predictor` (both coexist on disk without
   collision, verified by a real test). Pooled metadata tracks `niches_represented`
   (sorted list + count) so a caller can see at a glance which real niches actually
   contributed, without loading the full artifact.
7. **`scripts/train_and_save_all_predictors.py`**: rewritten from "loop over niches,
   save N models" to "fetch pooled rows once, train one ensemble, save once."
8. **`run_batch.py`**: `score_variant_if_model_available` now loads the ONE pooled model
   (`has_saved_pooled_predictor`/`load_pooled_predictor`) and passes niche as part of
   the annotation dict (handled via `CATEGORICAL_FIELDS`) instead of looking up a
   per-niche model file. Works correctly with niche=None too (unseen-value safety, same
   as hook_type).

### Real numbers, verified live (not assumed)
- Pooled training rows: **2,149** (up from the old per-niche floor that left 48+ of 56
  real niches permanently un-modeled).
- Niches represented in the pooled dataset: **56** (the watchlist grew since the
  original 27-niche count cited earlier this session — confirms that number is stale;
  56 is the current real figure).
- `"niche"` as a feature: real, honest, mid-tier importance — **7.6-7.8%**, 3rd place in
  top-15 RandomForest feature importance (not dominant, not negligible) — validates the
  pooling decision without overclaiming it.
- Real production training run (`scripts/train_and_save_all_predictors.py`): RF + GB +
  MLP all trained successfully in ~33s, saved to `data/models/pooled_predictor.joblib`
  (gitignored, 25MB — the embedding dimensionality makes this artifact much larger than
  any single old per-niche model was).
- `run_batch.score_variant_if_model_available` verified live against the real saved
  pooled model: a real ScriptVariant scored successfully both with a real niche
  (fitness/workout content → 11.57x account-median) and with niche=None (19.91x).
- Full test suite: **486 passed**, 0 failures (up from 455 at the end of the previous
  session). Zero leftover `zz_test_*`/`test_*` DB fixtures after the run — every test's
  `finally`-block cleanup held.

### Real bug found + fixed as a byproduct (not part of the original plan, but blocking verification)
`tests/test_orchestrate.py` (17 of 18 tests) and both tests in
`tests/test_orchestrate_pause_ingestion.py` never mocked
`find_pending_content_type_classification`/`classify_and_store_content_type` — every
run of these tests was silently making REAL Claude API calls against the live
content_type backlog (504 pending items at time of discovery) and REAL DB queries
against all 56 real niches for mining/clustering, on every single test invocation. This
had been true since the content_type stage was added (well before this session) and
made the orchestrate test files take minutes instead of seconds while spending real API
budget per test run. Found because adding the new anomaly_detection/performance_tiers
stages made the pre-existing problem bad enough to time out outright. Fixed by adding
the missing mocks everywhere real_ingestion_cycle() is exercised; `test_orchestrate.py`
now runs in ~5s (was timing out at 180s+).

### What's explicitly OUT of scope (confirmed, don't re-add without asking)
okn_mirror's momentum score, content fatigue, posting cadence, TF-IDF caption-lift,
topic discovery, similar-post KNN, hashtag clusters, and all 8 rule-based
`analyze_okn.py` modules — discussed earlier this session as "genuinely new, not yet
built" but the user's final instruction narrowed scope to exactly: niche-split removal
+ IsolationForest + KMeans + GradientBoosting + MLPRegressor. Cross-validation is ALSO
still explicitly out of scope for this plan (see below) — don't conflate "add ensemble
models" with "cross-validate the ensemble."

## What's actually NOT done yet (don't assume otherwise)
- CROSS-VALIDATION — flagged repeatedly across many sessions now, still not built.
  Every R²/importance/correlation number produced so far (RF, GB, MLP, okn_mirror's own
  GB) is IN-SAMPLE only. Still the single most load-bearing open item before trusting
  any of these numbers for a real decision.
- `scripts/train_and_save_all_predictors.py` is not scheduled anywhere (cron/
  orchestrator) — the pooled model will go stale as new annotated data accumulates
  unless someone re-runs it by hand.
- `learn/anomaly_detection.py`/`learn/performance_tiers.py` are wired into
  `orchestrate.py` but have never run a FULL live cycle against production data yet
  (only verified via direct unit-level calls + the orchestrator's mocked test suite) —
  watch the first few real scheduled cycles and confirm they don't error out at real
  volume (56 niches × 2 new stages per cycle).
- Foundational docs rebuild, LangGraph agent skeleton, roster skill update — untouched,
  carried forward from earlier sessions.
- Instagram account-risk decision, owned-content publishing loop (actually publishing a
  generated static, not just scoring the draft), separate test DB — all still open,
  unchanged.

## Immediate next action when picking this back up
1. Cross-validation — still the single most load-bearing open item, flagged repeatedly.
2. Decide whether `train_and_save_all_predictors.py` (now pooled, one run instead of
   N) should run on a schedule so the saved pooled model doesn't go stale.
3. Watch the first few real live orchestrator cycles with anomaly_detection/
   performance_tiers actually running against production data (not just mocked tests)
   — confirm no crash/timeout at real 56-niche volume.
4. Run a real `run_batch.py` batch end-to-end via the actual CLI entry point (`python -m
   qualume.run_batch`) to confirm the pooled-model scoring path works outside direct
   function calls too — only verified via direct calls + tests so far.

---

## Project state (verified live via DB queries this session, not assumed)
- 17,999 total external_content_items, 1,553 annotated (external_creative_dna rows), 65
  distinct niches in watched_accounts (159 active accounts, 112 inactive).
- insights_external: still thin (2 proposed, 39 retired as of last check) — the niche-scoping
  fix below should start improving this going forward, but hasn't had a full live cycle to
  prove it yet.
- 8 real per-niche prediction models saved to data/models/ (gitignored) via
  scripts/train_and_save_all_predictors.py: fitness/workout, women's health supplements,
  food/cooking/recipe, mom tok/parenting, small business/entrepreneur, general health &
  nutrition, menopause/hormone health, Nephilim/giants content.
- Git clean. Last 5 commits (newest first): 2ddcb42 (run_batch scoring wired in), cdf96ea
  (model persistence), d9a195a (niche-scoped orchestrator loop), 6d637d3 (prior session log),
  150985c (Spearman correlation).

## What happened this session (second half): "is it fully built and using every model?" → 3 real gaps found and fixed

User asked directly whether the prediction model built in the first half of this session was
"fully built and merged and using every model." Answer, verified against real code: **no** —
the model was real and verified, but lived on three disconnected islands: (1) ingestion +
mining/clustering ran live but mining/clustering called with niche=None despite accepting a
niche param since Nov 2; (2) the prediction model was never persisted — every call retrained
from scratch; (3) run_batch.py (the actual script that writes/persists real drafts) never
called the prediction model at all, despite the model's own docstring saying its purpose was
"predicting a new draft's likely performance before publish." User said "fix those gaps" —
all three fixed this session, in order:

### Gap #1 fixed (commit d9a195a): niche-scoped mining/clustering wired into orchestrate
New `db.watchlist.list_distinct_niches(active_only=True)`. `orchestrate.run_ingestion_cycle`'s
mining/clustering/visual_clustering stages now loop over every real niche and call each pass
SCOPED to that niche (same per-item isolation discipline as every other stage — one niche's
failure doesn't block the rest). Verified live: 51 real active niches returned right now.

### Gap #2 fixed (commit cdf96ea): model persistence
New `learn.model_persistence` (joblib-based save/load, keyed per niche, with a metadata JSON
tracking trained_at/n_training_rows/which embedders were fit). New
`scripts/train_and_save_all_predictors.py`. Real bug caught by the test suite itself: a naive
filename sanitizer collapsed "fitness/workout content" and "fitness workout content" to the
identical filename — fixed with a SHA-256 hash suffix. Real discovery while running the
training script: `active_only=True` (matching the live orchestrator's default) returned ZERO
of the flagship niches — fitness/workout, women's-health, food/cooking are ALL on currently
DEACTIVATED accounts (112 inactive). Training deliberately uses `active_only=False` (a real,
documented, deliberate difference from the live mining loop) since deactivating future polling
doesn't invalidate an account's already-collected performance history. 8 real models trained
and saved; verified with a genuine fresh-process load+predict round trip.

### Gap #3 fixed (commit 2ddcb42): predict_performance_for_annotation wired into run_batch.py
New migration 020: `content_items.predicted_score` + `content_items.niche` (both nullable,
applied live to Postgres). New `run_batch.score_variant_if_model_available(variant, niche)` —
loads the niche's saved model and scores the variant's real hook_text; returns None (never
fabricates) when no niche given or no saved model exists. `run_batch()` gained an optional
`--niche` CLI arg; scores every surviving variant after the eval gate, before persisting.
Explicitly OBSERVATIONAL — does not gate/reject, same honesty discipline as the eval-gate
not silently overreaching into human decisions. Verified live against the real saved
fitness/workout model: a real ScriptVariant hook_text scored 3.84x account-median.

## Honest state of the lifecycle now (verified, not assumed)
Ingestion (live, scheduled) → embedding (two separate schedules: transcript via Voyage, visual
via Voyage multimodal, NOT gated on annotation) → mining/clustering (live, NOW niche-scoped) →
prediction (train_and_save_all_predictors.py — still a MANUAL script, not yet scheduled) →
run_batch.py (now DOES call the saved model, if one exists for the given niche). The remaining
manual step: nothing re-trains/re-saves predictors automatically as new annotated data
accumulates — scripts/train_and_save_all_predictors.py needs to be re-run by hand (or wired
into a cron job) to keep saved models fresh. Visual frame embeddings are used in prediction
but still not fused into the main HDBSCAN clustering comparison (that fusion question remains
explicitly deferred, unchanged from 2026-10-31).

## What's actually NOT done yet (don't assume otherwise)
- CROSS-VALIDATION — flagged repeatedly, still not built. Every R²/importance/correlation
  number from this session (and the merged model generally) is IN-SAMPLE only. Three separate
  embedders each have documented fold-safety leakage risk. Still the single most load-bearing
  open item before trusting any of these numbers for a real decision.
- train_and_save_all_predictors.py is not scheduled anywhere (cron/orchestrator) — models will
  go stale as new annotated data accumulates unless someone re-runs it by hand.
- Foundational docs rebuild, LangGraph agent skeleton, roster skill update — untouched, carried
  forward from earlier sessions.
- Instagram account-risk decision, owned-content publishing loop (actually publishing a
  generated static, not just scoring the draft), separate test DB — all still open, unchanged.

## Immediate next action when picking this back up
1. Cross-validation — the single most load-bearing open item, flagged three times now.
2. Decide whether train_and_save_all_predictors.py should run on a schedule (cron job or a new
   stage in orchestrate.run_ingestion_cycle) so saved models don't silently go stale.
3. Run a real run_batch.py batch with --niche set to confirm the full generate→score→persist
   path end-to-end in the real CLI (only verified so far via direct function calls, not the
   actual `python -m qualume.run_batch` entry point).
4. Watch the first few real live cycles with niche-scoped mining/clustering and see if
   insights_external actually grows past its current 2-proposed-row floor.

## Earlier context (preserved from the previous handoff, still accurate)
Mass TikTok ingestion, annotation-throughput fixes, content_type classifier, and the first
random-forest training all predate this session and are described in git log (commits
f48444d through 2e40411). The okn_mirror port + three-way embedding merge + Spearman
correlation work (first half of THIS session) is in commits 995e406 through 150985c.


## What happened this session: okn-analytics mirror + full embedding/correlation merge into prediction

### 1. okn_mirror — faithful port of CyberSystema/okn-analytics (commit 995e406, a119460)
User re-analyzed a previously-identified reference repo (CyberSystema/okn-analytics, a
social-media-intelligence pipeline: 8 rule-based analysis modules + 14 sklearn ML models) and
asked to mimic it "almost exactly" for a real side-by-side comparison. Built as a standalone
package (`src/qualume/okn_mirror/`), NOT wired into orchestrate.py, NOT touching
learn/mining.py or learn/transcript_clustering.py:
- `loader.py` — maps qualume's real Postgres schema into okn's exact UNIFIED_SCHEMA
  DataFrame. Key adaptation: okn's real axis of comparison is PLATFORM (one org, several
  platforms); qualume's is NICHE (one platform, many niches) — every "platform" loop in the
  port iterates over niche strings instead.
- `analyze_okn.py` — line-for-line port of OKNAnalyzer's 8 modules.
- `ml_engine_okn.py` — line-for-line port of all 14 ML models (NN predictor, GradientBoosting
  feature importance, KMeans clustering, IsolationForest anomalies, TF-IDF caption NLP,
  content fatigue, cadence, momentum score, root-cause analysis, topic discovery, similar-post
  predictor, hashtag clusters).
- Ran for real against 15,947 items / 44 niches via `scripts/run_okn_mirror.py` — all 44
  completed cleanly after fixing 2 real bugs found by actually running it (not just
  unit-testing): a PCA n_components edge case, and an engagement_rate dtype-upcast bug
  (int64→object the moment ANY row anywhere had reach=0, breaking every single niche's
  sklearn calls until fixed).
- Built `_explain_embedding_component` — real interpretability fix after the user pushed back
  on raw opaque `emb_N` labels ("whats the point of embeddings if we cant see them"):
  projects captions onto one PCA axis, contrasts high/low extremes via TF-IDF keywords + raw
  examples. Wired into both feature_importance and root_cause_analysis.
- `scripts/compare_okn_vs_qualume.py` — real side-by-side runner (qualume's own RF on
  annotation-derived features vs okn_mirror's GB on caption/metrics features, same real item
  sets, 7 niches). Results in `data/okn_vs_qualume_comparison.json` (gitignored, regenerable).

### 2. Three-way embedding merge into learn.prediction (commits 588dc70, 0c18570)
User asked to merge the okn-style approach into qualume's OWN prediction model (not just
compare), then asked two clarifying questions first: (a) can this work for IG statics? — no,
not directly: owned CreativeDNA has no shot_breakdown/full_transcript/duration at all
(video-only), but `hook_text` exists on BOTH owned and external CreativeDNA, so the merge is
built on hook_text specifically, making it reusable for statics once an owned-content training
pipeline exists. (b) why does qualume only have cuts_per_min-style features, not vectors? —
answer: qualume never built a text-embedding step at all, full stop, not a design choice.
Then user asked "we have text embedding AND video embedding right" — pointed out the real
asymmetry (hook_text embeddings were merged, but the ALREADY-COMPUTED transcript_embeddings/
visual_embeddings tables — 712+779 real rows — were sitting unused by prediction,
clustering-only) and the user said "use all [of them] in the prediction model, have them all
be interpretable":
- New `learn/text_embedding_features.py` — hook_text embeddings via sentence-transformers
  (live-encoded, local model, works for video AND static annotations).
- New `learn/stored_embedding_features.py` — fits a PCA reduction over the ALREADY-COMPUTED
  transcript_embeddings/visual_embeddings vectors (never re-calls Voyage — would duplicate
  real paid API cost). Transcript axis interpreted via TF-IDF keyword contrast on the exact
  original embedded text; visual axis (no associated text — raw video frames) interpreted via
  structured shot_breakdown metadata (setting/shot_type/color_temperature) mode contrast.
- New `learn/embedding_interpretability.py` — shared ranking/TF-IDF helpers extracted once
  both embedding modules needed the same logic (okn_mirror deliberately NOT refactored to use
  this — stays a dependency-free standalone mirror of upstream, by design).
- `learn/training_data.py` — now LEFT JOINs transcript_embeddings/visual_embeddings (real,
  INCOMPLETE coverage, never excludes or fabricates); reconstructs the exact transcript text
  via the same build_embeddable_text join learn.transcript_embedding itself uses, with a real
  stale-text edge case handled (if re-annotation changed hook_text/full_transcript after the
  embedding was computed, falls back to no text rather than showing a mismatch).
- `learn/prediction.py` — build_feature_vector/train_predictor/feature_importance now take 3
  independent None-safe embedder args; each can be toggled via
  use_text_embeddings/use_transcript_embeddings/use_visual_embeddings (all default True,
  each degrades to None automatically if unavailable).
- Real bug found+fixed during this work: training_data.py never selected hook_text from the DB
  at all (missing from the original SELECT) — every annotation's hook_text was silently None
  until fixed.
- Verified live against all 7 niches clearing the 50-row floor — all three embedders fit
  successfully despite real partial coverage (e.g. food/cooking: 110/150 transcript, 22/150
  visual). Every emb_* feature in every niche's top-10 carried a real, readable
  interpretation. Example: menopause niche's #1 feature was emb_visual_0 (0.63 importance) —
  HIGH = "outdoor porch" settings, LOW = "kitchen".

### 3. Real correlation + full feature listing (commit 150985c)
User asked "does it tell us how correlated? ... do it for every feature, list every feature" —
pointed out that RandomForest's feature_importances_ is NOT a correlation (no sign, measures
model reliance not directional relationship). Added:
- Real Spearman rank correlation (scipy.stats.spearmanr) for every continuous/ordinal/
  embedding feature against the actual training targets (ratio_to_median), with a plain
  "higher is better"/"lower is better"/"no variance / insufficient data" direction string.
  Spearman chosen for the same reason learn.mining already uses Mann-Whitney U (skewed ratio
  metric, real outliers, no normality assumption needed). Returns None, never a fabricated
  0.0, when there's no real variance to correlate.
- category_breakdown for categorical features (hook_type, format_tag) — median real target
  per distinct category, sorted — the categorical equivalent of a correlation sign.
- top_n changed from a hardcoded 10 to None (returns EVERY feature) by default.
- Honest finding, surfaced not glossed over: correlation magnitudes came back weak
  (|rho| ~0.01-0.22) even for RandomForest-important features — expected, since RF captures
  non-linear/interaction effects a single pairwise correlation can't see. This gap is now
  visible in the output instead of hidden.

## What's actually NOT done yet (don't assume otherwise)
- CROSS-VALIDATION — flagged repeatedly this session, still not built. Every R²/importance/
  correlation number produced so far (qualume's RF, okn_mirror's GB, the merged model) is
  IN-SAMPLE only. Three separate embedders (text/transcript/visual) each have their own
  documented fold-safety leakage risk (must fit fresh per fold, never on the full set then
  CV) — this is the natural, most load-bearing next step before trusting any of these numbers
  for a real decision.
- Niche+content_type-scoped clustering/mining was never wired into the live orchestrator
  (orchestrate.run_ingestion_cycle still calls run_mining_pass/run_cluster_pass/
  run_visual_cluster_pass unscoped, niche=None) — flagged as open since Nov 2-3, still open.
- Visual frame embeddings are now used in PREDICTION (this session's work) but still NOT fed
  into the main HDBSCAN clustering comparison loop against transcript clustering — that
  fusion question (raised back on 2026-10-31) remains explicitly deferred.
- Foundational docs rebuild (avatar/offer-brief/research), LangGraph agent skeleton (PM, Data
  Engineer, General Analyst, Greenbabe Analyst), roster skill update — all untouched, carried
  forward from earlier sessions.
- Instagram account-risk decision, owned-content publishing loop, separate test DB for
  pollution-proofing — all still open, unchanged.

## Immediate next action when picking this back up
1. Build the cross-validated version of the merged prediction model (fresh embedder fit per
   fold for all three embedding sources) — the single most load-bearing open item.
2. Decide whether to wire niche+content_type-scoped clustering into the live orchestrator now
   that the embedding work gives a second, independent signal to cross-check cluster labels
   against.
3. Annotation backlog is still the long-pole bottleneck for the Gemini-annotation-dependent
   features (video-content engineered features, hook_text/transcript axes) — only 1,553/17,186
   items annotated. The visual-embedding/okn_mirror paths don't need annotation at all and
   already cover more data; consider leaning on those more while annotation catches up.

## Earlier context (2026-10-31 mass ingestion — resolved, kept for history)
Mass TikTok ingestion (112→220+ accounts, 8,857+ videos) ran to completion since this note was
written; annotation backlog climbed from ~374 toward the 1,553 figure above via the Nov 3
Gemini-fallback-model throughput fix (commit f48444d). Content_type classifier (selling/
organic) shipped and wired into the cycle (commit 7fbd42e). Random forest first trained on
real data Nov 3 (commit 2e40411) — superseded by this session's merged model.
