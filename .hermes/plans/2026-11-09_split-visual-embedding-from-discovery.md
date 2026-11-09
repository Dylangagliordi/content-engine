# Qualume: Split embedding out of discovery, visual = opt-in backfill

> **For the next session:** This is a SCOPED, single-item plan. Do NOT re-verify
> everything live. Do NOT run the full test suite more than once (at the end).
> Do NOT trigger a real discovery/annotation cycle "to see what happens" — check
> DB state with SELECT queries instead. Read `qualume-pipeline-orchestration`
> skill's "MANDATORY: Session-Cost Discipline" section before starting. Target:
> finish this in well under 100K tokens.

## Decision already made (don't re-litigate)

User confirmed, 2026-11-09:
- Keep **transcript embedding** in the live, always-on discovery loop — it's
  essentially free (Voyage's 200M-token/month free tier, nowhere near exhausted)
  and contributes 6.4% of the pooled model's real feature importance.
- Pull **visual embedding** OUT of the live loop entirely. It's real signal
  (13.0% of model importance, the 3rd-largest category) but the smallest/least
  productive of the three embedding channels (only 4 insights ever produced by
  visual_clustering vs. 25 from transcript_clustering, 12 from mining) and has a
  real one-time cost to clear the backlog ($200-380 at current ~21K-video volume,
  Voyage multimodal-3.5 pricing). Visual embedding becomes an opt-in, manually
  triggered backfill script — NOT part of any schedule — until the user decides
  to spend the money and turn it back on.
- End state: annotation + discovery (mining/clustering/anomaly/tiers +
  TRANSCRIPT embedding only) + training run continuously, unattended, for
  essentially $0 beyond the already-accepted Gemini annotation cost
  (~$0.0046/video). Visual embedding/clustering becomes dormant until
  explicitly re-enabled.

## Current state (verified Nov 9, 2026 — re-verify with ONE query, don't re-derive)

- `run_discovery_cycle()` in `src/qualume/orchestrate.py` calls
  `run_mining_pass`, `run_cluster_pass` (transcript), `run_visual_cluster_pass`
  (visual — THIS is what's being pulled out), `detect_anomalies`,
  `compute_performance_tiers`, all niche-scoped, in that order.
- `run_cluster_pass` (transcript) internally calls `_find_pending_embedding()` +
  `embed_and_store()` from `learn/transcript_embedding.py` BEFORE clustering —
  this stays as-is, it's cheap and should stay live.
- `run_visual_cluster_pass` (visual) internally calls
  `_find_pending_visual_embedding()` + `embed_and_store()` from
  `learn/visual_embedding.py` BEFORE clustering — THIS embedding step is what's
  causing the multi-hour backlog drain. The clustering half of this function is
  fine/fast; only the embedding half is the problem.
- The orchestration server was stopped at the end of the last session
  (`launchctl unload ~/Library/LaunchAgents/com.qualume.orchestration-server.plist`)
  and all 3 n8n workflows (Annotation/Discovery/Training) were deactivated —
  nothing is running unattended right now. Confirm with:
  `ps aux | grep qualume.server` (should be empty) before making changes, so you
  know you're not racing a live process.
- Server/orchestrate code (committed, `git log --oneline -5` to confirm):
  `a52bc57` (orchestration split), `033d1eb` (test fix), `bcd6ec6` (doc note).

## The actual work

### Task 1: Remove visual embedding from `run_visual_cluster_pass`'s automatic path

File: `src/qualume/learn/run_visual_cluster_pass.py`

Currently `run_visual_cluster_pass()` does embed-then-cluster in one function.
Split it:
- New function `embed_pending_visual()` — just the embedding loop (lines ~177-200
  in the current file: `_find_pending_visual_embedding()` +
  `ThreadPoolExecutor(max_workers=EMBEDDING_CONCURRENCY)` + `embed_and_store`).
  Returns the same `{"embedding": {succeeded, failed, skipped_no_video}}` shape.
- `run_visual_cluster_pass()` keeps ONLY the clustering half (cluster_visual +
  labeling + propose/retire) and stops calling the embedding step itself —
  it now just clusters whatever's ALREADY been embedded (skips/no-ops cleanly
  if nothing has visual_embeddings yet, same as it already does for the
  no-transcript case).

Write the test FIRST (TDD, per this project's discipline): a test asserting
`run_visual_cluster_pass()` does NOT call `embed_and_store`/the embedding
ThreadPoolExecutor at all, only `cluster_visual`. Then implement.

### Task 2: New standalone embedding backfill script

New file: `scripts/backfill_visual_embeddings.py` — a simple, directly-runnable
CLI (same pattern as `scripts/train_and_save_all_predictors.py`): calls the new
`embed_pending_visual()` from Task 1, prints progress, NOT wired into
orchestrate.py or server.py at all. This is the "opt-in, manually triggered"
mechanism the user asked for. Should accept no args (just runs once) — the user
will run it by hand (`uv run python scripts/backfill_visual_embeddings.py`) when
they decide to spend the money.

### Task 3: Remove visual clustering from `run_discovery_cycle`'s default path — DECIDE, then implement

Two sub-options, pick based on re-reading the user's own words in this plan's
"Decision already made" section — they said visual embedding goes dormant, but
didn't explicitly say whether visual CLUSTERING (on whatever's already embedded,
if anything) should also pause. Likely answer: keep `run_visual_cluster_pass`
call IN `run_discovery_cycle` (it's now fast — no embedding — and clustering
zero-to-few already-embedded videos is cheap/harmless), just drop the embedding
sub-step per Task 1. Confirm this reading makes sense, don't silently assume;
ask the user ONLY if genuinely ambiguous after re-reading, otherwise proceed
with "keep the now-fast clustering call in discovery, pull only the embedding
step out" since that's the literal, minimal-change reading of the decision.

### Task 4: Tests

- `tests/test_run_visual_cluster_pass.py` (check if exists, likely does) — update
  for the split: one test file/section for `embed_pending_visual()`, one for
  `run_visual_cluster_pass()` now NOT touching embedding.
- `tests/test_orchestrate_discovery.py` — verify `run_discovery_cycle` still
  calls `run_visual_cluster_pass` (clustering-only now) per-niche, same as
  before — should need minimal/no changes if Task 3 keeps the call in place.
- Run ONLY the affected test files, not the full suite:
  `uv run pytest tests/test_run_visual_cluster_pass.py tests/test_orchestrate_discovery.py -v`

### Task 5: Full suite — ONCE, at the end

`uv run pytest tests/ -q` — run this exactly once, after Tasks 1-4 are done and
narrow tests pass. Expect 500+ passed (the baseline from the last session was
500/500 clean with the server stopped). Do NOT re-run it "to be sure" unless it
actually fails.

### Task 6: Restart server + re-activate n8n workflows

Only after Tasks 1-5 are green and committed:
```bash
launchctl load ~/Library/LaunchAgents/com.qualume.orchestration-server.plist
sleep 5
curl -s http://localhost:8420/health
```
Then re-activate the 3 n8n workflows (Annotation, Discovery, Training) via the
n8n REST API — the API key from the last session may have expired/been
regenerated; check `/tmp/n8n_key.txt` first, generate a fresh one via n8n's
Settings > API if needed (same flow as before: Create API key, copy via
clipboard with `cdp('Browser.grantPermissions', ...)` granted first to avoid
the "Document is not focused" clipboard error hit last time).

**Do NOT verify by triggering a live discovery cycle manually.** Instead: wait
for n8n's own schedule to fire once (Discovery is every 7 min), then check via
ONE query:
```sql
SELECT max(created_at) FROM insights_external;
```
If it's newer than 2026-11-03 (the stale baseline), discovery is working and
fast again. That's the whole verification — no need to `ps`/`pg_stat_activity`/
poll-loop watch it run.

### Task 7: Update `docs/session-context.md`

One short dated entry (follow the file's existing convention, newest at top):
what changed, the new `scripts/backfill_visual_embeddings.py` entry point, and
confirm the `insights_external` freshness check from Task 6 in the entry as the
"real number verified live."

## Explicitly out of scope (don't touch)

- The pre-existing `test_gemini_watcher.py` test — already fixed last session.
- Re-auditing the whole orchestration split — already done and committed.
- Re-running the n8n login/API-key dance from scratch unless the saved key is
  genuinely dead (check first, don't assume).
- Any new Voyage spend — this plan's whole point is $0 ongoing cost. If Task 1-3
  are implemented correctly, nothing should call Voyage's multimodal endpoint
  automatically ever again until the user manually runs the backfill script.
