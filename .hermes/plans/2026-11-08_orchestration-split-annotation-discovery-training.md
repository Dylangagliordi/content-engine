# Qualume: Split Orchestration (Annotation / Discovery / Training) — Resume Plan

> **For the next session:** Read this whole file first. Do NOT re-derive the
> design decision here — it was explicitly discussed and settled with the
> user this session. Resume at "Immediate Next Step" below.

## Context / why this work exists

User's explicit instruction this session: **"we need to orchestrate this
differently to be more efficient so that every part of this machine is
always working."**

Real problem found and confirmed live: `orchestrate.run_ingestion_cycle()`
ran EVERYTHING — poll→download→annotate→classify→content-type→mining→
clustering→visual-clustering→anomaly-detection→performance-tiering —
sequentially, behind ONE lock (`server.py`'s `_cycle_lock`), in ONE
function. Annotation is I/O-bound on Gemini and, with the real ~19K-video
backlog that existed this session, takes 1-2 DAYS to drain. Discovery
(mining/clustering/anomaly/tiers) is pure local CPU work (scikit-learn, no
network except Voyage) on whatever's ALREADY annotated, and finishes in
under a minute even at real 56-niche volume — but because both lived
behind the same lock/function, discovery sat **completely idle** behind
the annotation backlog instead of mining the 2,700+ already-annotated rows
that existed right now. Confirmed live via DB query: `insights_external`
last updated 2026-11-03, stale for days, while annotation kept grinding.

**The fix:** split into three independent, separately-scheduled,
separately-locked cycles so a slow annotation backlog never blocks
discovery (or vice versa):
1. **Annotation cycle** — poll→download→annotate→classify→content-type.
   I/O-bound on Gemini/Claude.
2. **Discovery cycle** — mining→clustering→visual-clustering→anomaly→
   tiers. Pure local CPU, fast, should run frequently (every few minutes
   is reasonable) independent of annotation's drain time.
3. **Training cycle** — pooled-model retrain
   (`learn.train_pooled_predictor.train_and_save_pooled_predictor`,
   wraps what used to be a dead manual script). Lower frequency than
   discovery (a full ensemble retrain is more expensive than one mining
   pass), but still unattended/automatic instead of requiring a human
   to remember to run `scripts/train_and_save_all_predictors.py` by hand.

Also earlier this same session (ALREADY COMMITTED, do not redo): two real
production incidents were found and fixed — (1) yt-dlp had no
`socket_timeout`, letting one stalled download hang the whole
`_cycle_lock` forever (fixed in `ingest/tiktok_reader.py`); (2) neither
the raw `google-genai` SDK client nor LangChain's
`ChatGoogleGenerativeAI`/`ChatAnthropic` set a default request timeout,
so a stalled Gemini/Claude call could hang a worker thread forever with
no exception ever raised — this silently stopped annotation for ~3 hours
mid-session (fixed in `annotate/gemini_watcher.py`'s `_gemini_client()`
and `llm/pick_llm.py`'s `pick_llm()`, both now default to a 60s timeout).
Billing was also enabled on the Gemini API key this session (real cost:
~$28 one-time to clear the backlog, pennies/day after — confirmed via
Google's documented 263 tokens/sec video tokenization rate), which is why
annotation throughput jumped to ~630/hour by the end of the session.

## Current state — UNCOMMITTED, mid-split (git status as of hand-off)

```
M scripts/train_and_save_all_predictors.py
M src/qualume/ingest/tiktok_reader.py          <- NOT new work, already-committed timeout fix, shows modified only because... verify this is a clean diff of the committed version, not a stray edit. Run `git diff src/qualume/ingest/tiktok_reader.py` first thing to check — expect this to show NOTHING (already committed) or just the committed timeout fix.
M src/qualume/orchestrate.py
M tests/test_orchestrate.py
?? src/qualume/learn/train_pooled_predictor.py
?? tests/test_orchestrate_discovery.py
?? tests/test_train_pooled_predictor.py
```

**Already done, verified working:**
1. `src/qualume/learn/train_pooled_predictor.py` — NEW module, extracts
   `train_and_save_pooled_predictor()` out of the old inline
   `scripts/train_and_save_all_predictors.py` script, so the SAME function
   can be called by both the manual CLI script and the new scheduled
   training cycle. Real, tested, 5/5 tests passing
   (`tests/test_train_pooled_predictor.py`, mocked at the
   fetch/train/save/feature_importance boundary — those pieces are each
   independently tested elsewhere already).
2. `scripts/train_and_save_all_predictors.py` — rewritten as a thin CLI
   wrapper around `train_and_save_pooled_predictor()`. Verify it still
   runs standalone: `cd ~/qualume && uv run python scripts/train_and_save_all_predictors.py`
   (not yet re-verified against real production data after the rewrite —
   do this before considering Task 1 fully done).
3. `src/qualume/orchestrate.py` — split into THREE real functions:
   - `run_annotation_cycle()` — poll/download/annotate/classify/content-type
     only. No mining/clustering/anomaly/tiers keys in its result dict at all.
   - `run_discovery_cycle()` — mining/clustering/visual_clustering/
     anomaly_detection/performance_tiers only, same niche-scoped-loop
     shape as before, just no longer sharing a function/lock with
     annotation.
   - `run_training_cycle()` — NEW, wraps `train_and_save_pooled_predictor()`
     with the same `{"training": {...}}` / `{"error": ...}` isolation
     shape as every other stage.
   - `run_ingestion_cycle()` — kept as a **deprecated thin alias** for
     `run_annotation_cycle()` (`return run_annotation_cycle()`), so any
     caller that hasn't been repointed yet (tests, a stale n8n node)
     keeps working unchanged. Has a real docstring explaining the
     deprecation and pointing at the three new functions.
4. `tests/test_orchestrate_discovery.py` — NEW file, 13 tests, all
   passing, covering `run_discovery_cycle()` directly (mining/clustering/
   visual-clustering/anomaly/tiers niche-scoped calls + failure isolation
   + multi-niche independence — these are the exact same assertions that
   used to live inside `test_orchestrate.py`'s old
   `run_ingestion_cycle`-based tests, just retargeted).
5. `tests/test_orchestrate.py` — the 10 old discovery-stage tests (lines
   that used to test mining/clustering/visual-clustering/anomaly/tiers
   THROUGH `run_ingestion_cycle`) were DELETED from this file (they now
   live in `test_orchestrate_discovery.py` instead, not duplicated). The
   "chains all stages" test was renamed/simplified to
   `test_run_annotation_cycle_chains_all_stages_and_reports_each` and
   asserts the NEW shape (no mining/clustering/etc. keys present). A new
   `test_run_ingestion_cycle_is_a_thin_alias_for_run_annotation_cycle`
   test was added for the backward-compat alias.

**NOT yet done — this is the actual resume point:**

## Immediate Next Step

1. **Clean up the 3 remaining tests in `tests/test_orchestrate.py`** that
   still have STALE, now-pointless mocks left over from the old
   monolithic shape. These three tests currently still patch
   `list_distinct_niches`/`run_mining_pass`/`run_cluster_pass`/
   `run_visual_cluster_pass`/`detect_anomalies`/`compute_performance_tiers`
   even though `run_annotation_cycle` (which they now call, or should be
   updated to call) never touches any of those functions anymore. Find
   them via:
   ```bash
   cd ~/qualume && grep -n "^def test_" tests/test_orchestrate.py
   ```
   They are (as of hand-off):
   - `test_run_ingestion_cycle_isolates_one_annotation_failure_from_others`
   - `test_run_ingestion_cycle_isolates_one_classification_failure_from_others`
   - `test_run_ingestion_cycle_continues_past_a_failed_poll_or_download_stage`

   For each: (a) remove the now-irrelevant
   `list_distinct_niches`/`run_mining_pass`/`run_cluster_pass`/
   `run_visual_cluster_pass`/`detect_anomalies`/`compute_performance_tiers`
   patches from the `with patch(...)` block (they're harmless to leave
   but are dead weight/misleading — clean them up), (b) switch the call
   from `run_ingestion_cycle()` to `run_annotation_cycle()` (these are
   NEW tests going forward, not backward-compat tests, so they should
   target the real new function name), (c) rename the test function
   itself from `test_run_ingestion_cycle_...` to `test_run_annotation_cycle_...`
   for consistency with the renamed function they're testing.

2. **Run the full `test_orchestrate.py` + `test_orchestrate_discovery.py`
   + `test_train_pooled_predictor.py` suite** and fix anything still red:
   ```bash
   cd ~/qualume && uv run pytest tests/test_orchestrate.py tests/test_orchestrate_discovery.py tests/test_train_pooled_predictor.py -v
   ```
   Also run `tests/test_orchestrate_pause_ingestion.py` and
   `tests/test_orchestrate_concurrency.py` — these import from
   `qualume.orchestrate` too and may need the same stale-mock cleanup if
   they reference `run_ingestion_cycle` in a way that assumed the old
   monolithic shape (check before assuming — they may already be fine
   since they test `QUALUME_PAUSE_INGESTION`/`_run_stage_over_items`
   specifically, not the discovery stages).

3. **Run the FULL project test suite** (`uv run pytest tests/ -q`,
   backgrounded — it took ~13.5 minutes last full run this session,
   486 tests) to catch any other collateral damage from the orchestrate.py
   split (e.g. anything in `scripts/` or elsewhere that imports
   `run_ingestion_cycle` expecting the old dict shape).

### Task 3: Update `server.py` — separate endpoints + separate locks

**This is the part that actually delivers the "always working" goal** —
without it, the three cycle functions exist but there's still only ONE
HTTP endpoint/lock, so n8n can still only trigger one at a time.

Current `server.py` shape (read it fresh, it may have the single
`_cycle_lock` + `/run-ingestion-cycle` POST route): needs to become THREE
independent locks + THREE routes:
- `POST /run-annotation-cycle` → `run_annotation_cycle()`, own
  `_annotation_cycle_lock`
- `POST /run-discovery-cycle` → `run_discovery_cycle()`, own
  `_discovery_cycle_lock`
- `POST /run-training-cycle` → `run_training_cycle()`, own
  `_training_cycle_lock`
- Keep `GET /health` as-is.
- Each lock independently rejects a second concurrent call to the SAME
  endpoint with 409 (same `lock.acquire(blocking=False)` pattern already
  proven in the current single-lock version) — but a discovery-cycle
  request must NEVER be blocked by an in-flight annotation-cycle request,
  and vice versa. That's the whole point of this split.
- Consider keeping `POST /run-ingestion-cycle` as a deprecated alias
  route too (→ `run_annotation_cycle()`, using the SAME
  `_annotation_cycle_lock`) so a not-yet-updated n8n node doesn't 404.

Write/update `tests/test_server.py` (check if it exists first) for the
new routes BEFORRE implementing, per this project's TDD discipline —
same RED→implement→GREEN cycle as every other module.

### Task 4: Update the n8n workflow — split into 3 independent triggers

Currently n8n has ONE workflow ("Qualume Ingestion Cycle") with ONE
Schedule Trigger (every 6 hours) → ONE HTTP Request node → `POST
http://host.docker.internal:8420/run-ingestion-cycle`.

Needs to become (either 3 separate workflows, or 1 workflow with 3
independent Schedule Trigger → HTTP Request pairs — prefer 3 separate
simple workflows for independent failure isolation, matching the
"independent" design goal):
- Annotation: every 15-30 min is reasonable (short enough that a stalled
  cycle gets retried soon; the lock guards against pile-up) →
  `POST /run-annotation-cycle`
- Discovery: every 5-10 min is reasonable (it's fast, cheap, and the
  whole point is to keep insights current with whatever's newly
  annotated) → `POST /run-discovery-cycle`
- Training: every few hours (ensemble retrain is more expensive) →
  `POST /run-training-cycle`

This needs doing via n8n's UI/API (the raw SQLite DB was inspected
read-only this session via `docker cp` + `sqlite3` — do NOT write to it
directly; use n8n's REST API or the web UI instead, the SQLite approach
was only for read-only diagnosis). n8n is reachable at
`http://localhost:5678` (browser session was already authenticated this
session, should still be logged in — check `~/.config/browser-harness`
browser-use session).

### Task 5: Restart + verify live, end-to-end

1. Restart `com.qualume.orchestration-server` launchd job (picks up the
   new `server.py` routes):
   ```bash
   launchctl unload ~/Library/LaunchAgents/com.qualume.orchestration-server.plist
   sleep 2
   launchctl load ~/Library/LaunchAgents/com.qualume.orchestration-server.plist
   sleep 5
   curl -s http://localhost:8420/health
   ```
2. **Real proof the split actually works**: trigger annotation and
   discovery CONCURRENTLY (both in flight at the same time) and confirm
   neither blocks the other:
   ```bash
   curl -s -X POST http://localhost:8420/run-annotation-cycle &
   sleep 2
   curl -s -X POST http://localhost:8420/run-discovery-cycle
   ```
   The discovery call should NOT get a 409 just because annotation is
   mid-flight — that's the whole point, verify it live, don't assume the
   code is correct just because tests pass.
3. Check real DB progress after: `insights_external` should get a FRESH
   `created_at`/update (not stuck at 2026-11-03 like it was found this
   session) within minutes of the discovery cycle completing, while
   annotation keeps running independently in parallel.

### Task 6: `docs/session-context.md` update

Follow the EXACT pattern of every prior dated section in that file (see
the 2026-11-08 section already there, from the earlier merge-plan work
this same session) — new dated section, real verified numbers (not
guesses), explicit "what's NOT done yet" list, "immediate next action"
list. Do NOT delete prior sections — append.

## Real numbers confirmed this session (for the new session-context.md entry)

- Annotation backlog at START of this session: 19,702 downloaded-but-
  unannotated videos. By end of session (after billing enabled + both
  timeout bugs fixed): ~19,285, with throughput measured live at ~630/hr
  once billing was active and the Gemini client hang was fixed — real
  ETA to clear backlog: roughly 1-1.5 days of continuous unattended
  running, not the 2-3 weeks the free tier would have taken.
- `insights_external`: 41 rows, last `created_at` 2026-11-03 16:47 UTC —
  STALE, confirms the discovery-stuck-behind-annotation problem was real,
  not hypothetical.
- `transcript_embeddings`/`visual_embeddings`: 712/779 rows — also stale,
  same reason.
- Pooled predictor (`data/models/pooled_predictor.joblib`): last trained
  2026-11-08 14:48, via a ONE-OFF manual script run, not yet re-run on
  this session's fresh annotations — this is exactly the gap
  `run_training_cycle` (Task 3/4 above) closes once it's actually wired
  into a schedule.
- Full project test suite: 486 passed as of the last full run this
  session (before this orchestration-split work started) — expect a
  higher number once the new test files are all green and counted.

## Don't re-litigate / don't redo

- The decision to split into exactly 3 cycles (annotation/discovery/
  training), not 2 or 4 or 5, is settled — discovery's 5 sub-stages
  (mining/clustering/visual-clustering/anomaly/tiers) stay bundled
  together in ONE discovery cycle (they're all fast, all niche-scoped,
  all already mutually-isolated via their own try/except — no reason to
  split them further).
- Keeping `run_ingestion_cycle` as a backward-compat alias (not deleting
  it outright) is settled — don't remove it without an explicit new
  instruction to do so.
- The billing/timeout fixes from earlier this session are DONE and
  COMMITTED (commit `67430fa` and earlier) — do not re-investigate or
  re-fix those, just verify they're still working if useful context.
- Disk usage (`~/qualume/data/` was 202GB mid-session, mostly raw
  downloaded TikTok videos) was FLAGGED but never acted on this session —
  still an open item, not part of this orchestration-split plan, don't
  conflate the two.
