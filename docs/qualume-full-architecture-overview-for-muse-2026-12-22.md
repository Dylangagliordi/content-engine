
# QUALUME — FULL ARCHITECTURE OVERVIEW (for Muse, written 2026-12-22)

**Purpose of this document.** Dylan is handing this to Muse (a separate AI/agent) alongside
a companion doc describing a local-hosting setup he's planned on the Hermes/Muse side, so
the two systems can jointly plan and walk Dylan through moving Qualume onto always-on local
hardware and expanding its capability. This doc is meant to be a complete, honest,
zero-assumed-context picture of Qualume: the vision, everything built, everything planned,
every real number, every known gap, and every open decision — compiled from the project's
own plans, session logs, skills, source code, and live-verified facts. Written by Hermes
(Claude, running as Dylan's agent) by reading every primary source directly — not from
memory, not inferred.

**Sources this was compiled from** (so Muse can go deeper on anything if needed):
- `~/qualume/plans/v2-engineering-plan.md` — the founding engineering plan (principles, 4
  pillars, data model, testing/debugging philosophy, phased roadmap)
- `~/qualume/plans/roadmap-master.md` — the living granular task tracker (what's done,
  blocked, not started)
- `~/qualume/plans/learn-engine-idea-sourcing-architecture.md` — the detailed design for
  how generation is supposed to be grounded in mined evidence (mostly not built yet)
- `~/qualume/docs/architecture-explainer-2026-11-20.md` and
  `~/qualume/docs/qualume-phases-accurate-2026-11-20.md` — code-verified, corrected
  explainers of what's actually running vs. an earlier oversimplified "pitch"
- `~/qualume/docs/system-flowchart-audit-2026-11-11.md` — a full module-by-module audit of
  what's live/manual/dead
- `~/qualume/docs/tool-division-of-labor.md` — who/what does which job (Hermes/Claude
  Code/n8n/LangGraph/Postgres)
- `~/qualume/docs/session-context.md` — the dated, newest-first running session log (the
  project's real memory — 823 lines, read in full for this doc)
- `~/qualume/CLAUDE.md` — the project's own onboarding doc for Claude Code
- `~/qualume/docker-compose.yml`, `~/qualume/n8n/README.md`, `~/qualume/pyproject.toml`,
  `~/qualume/.env.example`, the full `src/qualume/` file tree, the migrations directory
- Hermes skills: `qualume-architecture-tradeoffs`, `qualume-pipeline-orchestration` (+ its
  ~60 dated reference files, several read in full), `mini-pc-task-tracker`
- A live check this session: OrbStack/Docker is **not currently running** on this Mac (the
  `docker compose ps` call failed — no daemon socket found) — so as of 2026-12-22, nothing
  in Qualume is live. This matches the project's own last-known state (n8n workflows were
  deliberately deactivated and the server stopped back on 2026-11-11/14 and nothing in the
  session log since suggests anyone restarted it).

**IMPORTANT — PRIMARY SOURCES ARE DIRECTLY READABLE BY MUSE, NOT JUST THIS SUMMARY.** This
doc is written so nothing needs to be taken on faith — Muse should pull primary sources
directly whenever more detail than this doc provides is needed, rather than treating this
doc's paraphrase as the ceiling of available knowledge:

- **Qualume's full codebase + all plans/docs are in a public GitHub repo**:
  `github.com/Dylangagliordi/content-engine` (confirmed public this session). Every file
  referenced above — `plans/*.md`, `docs/*.md`, `CLAUDE.md`, the full `src/qualume/` source
  tree, all 23 SQL migrations, `docker-compose.yml`, `pyproject.toml` — is readable at
  `raw.githubusercontent.com/Dylangagliordi/content-engine/main/<path>`. This doc itself
  and its companion (`hermes-knowledge-compilation-for-muse-2026-12-22.md`) are also being
  pushed to this repo's `docs/` folder so Muse can fetch them the same way. **Not public /
  intentionally excluded from the repo**: `.env` (real API keys/DB password, gitignored —
  never ask for this to be shared), and the full `data/raw_videos/` corpus (202GB, far too
  large for git, gitignored by design — exists only on Dylan's local disk).
- **NOT in GitHub, Hermes-exclusive, and genuinely load-bearing for this doc's detail**:
  roughly 60 dated incident/reasoning reference files inside two Hermes skills
  (`qualume-pipeline-orchestration` and `qualume-architecture-tradeoffs`) — real
  postmortems (OrbStack resource-starvation diagnostics, the pseudo-replication bug that
  produced 22/49 false "significant" findings, the fusion-embedding experiment's full
  writeup, etc.) that exist ONLY in Hermes's memory, not in any repo. This doc samples the
  most load-bearing of those directly into its sections (§4, §6, §7, §11) rather than just
  pointing at them, specifically because Muse cannot otherwise access them — treat those
  sections as the authoritative compressed form of that memory, not a lossy summary to be
  replaced by a repo read.
- **Dylan's "Data & AI" course repo is ALSO public and directly fetchable**:
  `github.com/Dylangagliordi/data-ai-course-bundle` — see §18.7 for exactly which files are
  most relevant to this conversation and why; that section deliberately points at the live
  files rather than re-paraphrasing them, after an earlier draft of this doc was found to
  be summarizing a stale planning brief instead of the real repo content.

---

## TABLE OF CONTENTS

1. The mission, in one paragraph
2. The four engine pillars (the mental model)
3. Engineering principles (non-negotiable, cited everywhere in the codebase)
4. The real, current, code-verified architecture (what's actually running vs. the "pitch")
5. Data model — every table, what it's for
6. Full statistical/ML method inventory (every real finding, every honest gap)
7. Infrastructure stack — OrbStack, Docker, n8n, Postgres, launchd, and exactly how they relate
8. Tool division of labor — Hermes, Claude Code, LangGraph, n8n, Claude API, Postgres
9. Real current numbers (as of last verified session, with dates — may be stale, flagged)
10. What's fully built and proven vs. built-but-unvalidated vs. not started
11. Known structural gaps, dead code, and technical debt (ranked)
12. Open decisions blocking specific future work
13. Hosting history and the CURRENT (possibly conflicting) hosting decision — flagged
    explicitly for Muse/Dylan to resolve
14. The full roadmap (every Part, status, in order)
15. Ideas for future builds (beyond the roadmap — appendix-tier hypotheses, explicitly
    unvalidated)
16. What Qualume needs from a local-hosting migration, concretely
17. Quick-reference commands
18. Local AI / local-inference — the bigger picture (Yogurt, the full mini-PC workload
    list, hardware sizing math, serving stacks, current open-weight model landscape,
    Dylan's own course coverage of this topic)
19. Handoff to Muse — what happens next

---

## 1. THE MISSION, IN ONE PARAGRAPH

Qualume ("Quality Volume") is an AI content-creation **and learning** engine for a real
Instagram business account called **"greenbabe."** The idea: continuously watch what
performs well (both competitors'/adjacent creators' content and, eventually, greenbabe's
own published content), turn that into statistically-validated, versioned insights, and
feed those insights into an AI pipeline that writes and designs new content — gated by an
eval check, with a human approving anything before it publishes. The explicit standard set
from day one: "you cannot improve what you cannot measure, and you cannot trust what you
haven't tested" — every stage is supposed to be typed, versioned, tested, and debuggable,
not vibes. **Reality check, stated honestly throughout the project's own docs:** the
learning loops (ingest → annotate → mine/cluster → predict) are real, tested, and have been
run against real data — but the actual content-generation step that's supposed to consume
all that learning is 100% manual, has never been wired into any automated schedule, and as
of this writing **zero pieces of owned content have ever been published** to the real
greenbabe account. Qualume today is a genuinely sophisticated **data-engine prototype**
proving out a learning architecture — not yet an operating content business.

---

## 2. THE FOUR ENGINE PILLARS (the mental model)

The founding plan (`v2-engineering-plan.md`) frames Qualume as four independently-testable
subsystems sharing one data substrate:

- **READ** — acquisition. Two lanes, kept structurally separate by trust level: **owned**
  (our own published content's performance) and **external** (competitor/adjacent-creator
  content, for pattern/hypothesis discovery only, never merged into the owned dataset).
- **LEARN** — turns raw ingested content into structured `CreativeDNA` (hook type, format,
  tone, pacing, etc. — via multimodal annotation), then mines that for statistically-tiered
  insights (`proposed → testing → accepted → retired`), then compiles accepted insights into
  playbook diffs for human approval.
- **WRITE** — generates hooks/scripts/copy from a brief, informed by the current playbook,
  allocated across an explore/exploit ratio, self-critiqued before it ever leaves the stage.
- **DESIGN** — turns a script variant into an actual rendered asset (image today, video
  planned) — branch by workflow_type (static vs. video).
- Plus one cross-cutting concern: **synthetic-audience pre-flight scoring** (not built) that
  would sit between Write/Design and Publish.

Each pillar is meant to have its own typed input/output contract (Pydantic), its own eval
harness, and its own owner-of-truth tables — so you can unit-test Write without a live Read
pipeline running, etc. This separation is real in the code (see §5).

---

## 3. ENGINEERING PRINCIPLES (non-negotiable — cited constantly in commits/sessions)

From `v2-engineering-plan.md` §1 and `CLAUDE.md`, the standards every component is held to:

1. **Build the eval harness before or alongside the generator, never after.**
2. **Explicit typed contracts at every stage boundary** (`src/qualume/models/contracts.py`)
   — a stage that gets malformed input fails loud immediately, never silently coerces.
3. **Everything versioned** — prompts, playbooks, generation-graph code, eval golden sets,
   schema all carry version IDs; every generated item traces back to exactly which versions
   produced it.
4. **Idempotent, append-only.** Ingestion dedupes by platform id + content hash.
   Performance data is an append-only event log — never UPDATE a snapshot, always INSERT a
   new one, so the full time-series is preserved for decay/velocity analysis and debugging.
5. **Owned vs. external content structurally separate, never conflated** (different trust
   levels — `content_items`/`creative_dna` vs. `external_content_items`/
   `external_creative_dna`).
6. **Statistical discipline before trusting a pattern.** An "insight" is a hypothesis until
   it clears a minimum sample size and significance bar. Tiering:
   `proposed → testing → accepted → retired`, every transition logged. Never let `proposed`
   skip straight into a generation prompt.
7. **Human-in-the-loop gates shrink over time, they don't start at zero.** Every automated
   decision that writes to a playbook or spends money starts with human approval; gates
   graduate to auto-approve only after an earned track record — never unilaterally.
8. **Systematic debugging over guessing** — reproduce, trace provenance, form ranked
   hypotheses, test one variable at a time; if 3+ hypotheses fail, question the
   architecture itself rather than keep patching around it.
9. **Fail loud, fail cheap, fail early.**
10. **Tracer bullet first** — one workflow, one platform, full loop closed end-to-end,
    before breadth. (This is why IG statics was picked first over TikTok video — simplest
    Design-engine complexity.)
11. **No unverified model names or API assumptions** — verify live, don't trust that a model
    ID or API behavior from months ago still holds.
12. **Tests must clean up their own fixtures** — there is NO separate test database; tests
    write directly into the real dev Postgres. This has caused real pollution incidents
    (flagged as unresolved technical debt, §11).

---

## 4. THE REAL, CURRENT, CODE-VERIFIED ARCHITECTURE

**The single most important correction in this whole document**, stated explicitly in the
project's own Nov 20 explainer: an earlier informal "pitch" described Qualume as one
continuous pipeline. The real system is **three automated loops feeding a database, plus
one entirely manual loop that turns that database into content** — and critically, **as of
the last several verified sessions (and confirmed again live this session), none of the
three automated loops are actually running.** Everything currently only runs when someone
runs a script by hand.

### 4.1 Loop A — Annotation Cycle (meant to run every 20 min via n8n)
`POST /run-annotation-cycle` → `orchestrate.run_annotation_cycle()`
1. **Poll** (`poll_tiktok_watchlist.py`) — sweep `watched_accounts`, find new video IDs via
   `yt-dlp`. **Paused since 2026-11-01** via `QUALUME_PAUSE_INGESTION=true` baked into the
   launchd plist — downloads were outrunning annotation's ability to process them.
2. **Download** — also paused (same flag gates both).
3. **Annotate ($)** — `gemini_watcher.py`: Gemini (the ONE deliberate non-Claude exception
   in this project, used only here, because it has native audio+video understanding)
   watches the real video and returns structured `CreativeDNA` — hook_text,
   shot_breakdown, presenters, setting, emotion_timeline, script_structure_timeline, etc.
   ~$0.0046/video, concurrency=4. Writes `external_creative_dna`.
4. **Classify copy ($)** — Claude tags 22 boolean sales-technique flags (scarcity, social
   proof, etc.) from a `technique_sequence`.
5. **Classify content type ($)** — Claude: is this SELLING or ORGANIC content?

### 4.2 Loop B — Discovery Cycle (meant to run every 7 min via n8n, per-niche loop over 58
niches, each isolated so one niche's failure doesn't block another)
`POST /run-discovery-cycle` → `orchestrate.run_discovery_cycle()`

- **Mining (statistics, not ML)** — Mann-Whitney U test per declared taxonomy field
  (hook_type, format_tag, cta_type, caption_style, tone_category, voice_delivery_style,
  pacing_qualitative, delivery_mode, 22 boolean copy-technique flags, array/nested DNA
  fields) vs. each video's `ratio_to_median` (views ÷ that account's own median views —
  computed fresh per account via `percentile_cont` SQL, never cached). Minimum group size
  5 per side. **Benjamini-Hochberg FDR correction** applied across the whole batch (~50-400+
  tests at once) before anything counts as a real finding — this is non-optional; a real
  bug once produced 22/49 "significant" findings from pure chance/pseudo-replication before
  this was caught and fixed. **Pooled cross-niche exception** (Nov 14): mining can also run
  pooled across ALL niches at once safely, because the target (`ratio_to_median`) is already
  account-relative before niche enters the picture — real result: out of 413 pooled tests,
  exactly ONE survived BH correction (`cta_type='link_in_bio'` underperforms its account's
  own median by ~17%, p=2.6e-06, broad across 47 niches). NOT yet wired into the live
  scheduled cycle — currently a one-off manual script.
  - `learn/replication.py` exists, fully written, **but is dead code — never called by
    anything live.** The "pattern must hold on a held-out split" check the plans describe
    does not actually run in production.
- **Embed** — transcript embedding (Voyage `voyage-3.5`, free tier, runs automatically
  inside clustering) + visual embedding (Voyage `voyage-multimodal-3.5`, $0.60/billion
  pixels after a 150B/month free tier — deliberately split OUT of the automatic loop on
  Nov 11 into an opt-in manual backfill script, because the embedding backlog was wedging
  discovery cycles for 15-27+ minutes).
- **Cluster (ML — HDBSCAN)** — two independent channels, transcript and visual. As of Nov
  11, BOTH first run **supervised UMAP** (`umap.UMAP(n_components=5).fit_transform(vectors,
  y=performance_ratios)`) to warp the embedding space toward performance-predictive
  structure BEFORE HDBSCAN clusters it — an upgrade over the older "cluster blind, test
  after" design. Each resulting cluster validated with the same Mann-Whitney U +
  BH-correction discipline as mining. Track record: **25 validated insights from transcript
  clustering (strongest channel), 4 from visual clustering (weakest — real reason is data
  volume, not a bad method: a larger 369-video visual-only test DID find 2 significant
  clusters).**
  - **The fusion experiment (real, run once, verdict: invalidated).** 70 videos with both
    embedding types tested 3 ways: transcript-only found 4 clusters/3 significant;
    visual-only found 2/0; fused (concatenated 2048-dim) found 2/0 — fusion was WORSE than
    either standalone signal, diluting the strong transcript signal rather than adding to
    it. Decision: keep the two pipelines separate; revisit only once visual clustering is
    independently reliable, and try a weighted (not flat-concatenated) combination if
    revisited.
- **Anomaly detection (ML — IsolationForest, niche-scoped)** — flags multivariate outliers
  (reach/engagement/likes/comments/shares together), no prior hypothesis needed. Wired in,
  has run against real data, zero production insights deployed from it yet.
- **Performance tiers (ML — KMeans, forced k=2-3, niche-scoped)** — ordinal top/avg/low
  buckets for dashboard reporting, a different job from HDBSCAN's open-ended discovery.
- **Niche-scoping rule governing all of the above**: mining/clustering/anomaly/tiering all
  produce *comparative* claims, which only mean anything within a peer group — so all are
  mandatorily niche-scoped, with the one carved-out exception (pooled mining, above) because
  its target is already account-relativized before niche enters the picture.

### 4.3 Loop C — Training Cycle (meant to run every 4 hours via n8n)
`POST /run-training-cycle` → `orchestrate.run_training_cycle()`
- Fetches pooled training rows across ALL niches (niche kept as one categorical feature,
  deliberately NOT niche-scoped — unlike mining/clustering, see §6 for why this split is
  correct and intentional, not an inconsistency).
- Builds a feature vector merging 3 independently-optional embedding blocks (hook-text via
  sentence-transformers, transcript + visual via the already-computed Voyage vectors) plus
  engineered/categorical features. Every embedding feature surfaced in importance output
  gets a human-readable interpretation (keyword contrast for text, shot-metadata contrast
  for visual) — never an opaque numbered PCA component.
- Trains **RandomForestRegressor + GradientBoostingRegressor + MLPRegressor** on the
  identical feature matrix — three independent "second opinions," not an ensemble average;
  disagreement is meant to be flagged for human review, not silently averaged away.
- **THE SINGLE MOST IMPORTANT HONEST FINDING IN THE WHOLE PROJECT**: a real leak-safe 80/20
  train/test split was added Nov 13 (there was NONE before that — "the model predicts
  performance" had been assumed, never checked). Real result on 3,663 rows / 58 niches:
  `held_out_r2 = {rf: -0.048, gb: -0.051, mlp: 0.002, ensemble: -0.010}`. **Near-zero or
  negative R² means the model currently predicts no better than always guessing the
  training-set mean** — despite feature importances looking plausible on their face
  (hook-text embedding ~24%, niche ~19%). This was true before the validation code existed
  too; nobody had checked. The validation method itself is confirmed sound (the same split
  recovers R²>0.3 on a clean synthetic injected signal). **Any `predicted_score` this model
  produces today should be read as exploratory, not a reliable forecast** — and the project
  deliberately keeps it that way: it's written to `content_items.predicted_score` purely
  observationally, never gates or blocks publishing.
- Saved via `model_persistence.py` (joblib) to `data/models/pooled_predictor.joblib` (+
  `.meta.json` with `held_out_r2`/`held_out_mae`/`n_test_rows`/niches-represented). 8 stale
  per-niche `.joblib` files also sit in `data/models/` — leftover from an earlier
  per-niche architecture, superseded, never cleaned up (dead weight on disk).

### 4.4 The part nobody scheduled — content generation (100% manual)
`scripts/... → run_batch.run_batch()` — **not in `server.py`'s routes, not in
`orchestrate.py`, not wired to any n8n workflow, not in any launchd plist.** This is the
ONLY place the trained model from Loop C actually gets used to inform new content, and a
human has to remember to run it by hand.

1. **Write** (`graphs/write_ig_static.py`, LangGraph) — fixed node sequence:
   `load_playbook → ideate_angles ($) → generate_variants ($) → self_critique ($, cheap
   tier) → [loop: regenerate_failed → self_critique] until pass or a 3-attempt ceiling →
   finalize`. The playbook is a human-authored, versioned rubric (hooks/format/social-proof/
   claims rules) — **NOT** a live automatic pull of the latest mining/clustering insights
   from Postgres. The bridge that would make that automatic (a planned 4-agent LangGraph
   supervisor — Data Engineer / General Marketing Analyst / Greenbabe Analyst / PM — reading
   `insights_external` and writing dated "hypothesis journal" briefs) is **designed but not
   built**; today a human reads insights and decides by hand whether to act on them.
2. **Eval gate** — this is the `self_critique` node inside the SAME Write graph (not a
   separate graph). Claude, given the campaign brief's real facts as reference data (not
   instructions, specifically so it checks CLAIMS not just tone — an earlier version passed
   invented statistics before this fix), judges pass/fail. If the playbook's `claims` rule
   is active, ANY unsupported claim the judge lists auto-rejects the variant even if the
   judge's own `passes` field said true (a deterministic override on top of LLM judgment).
   A separate deterministic golden-set harness (`eval/harness.py`, must_include/must_avoid
   string checks) exists too, but it's an offline prompt-validation tool, not the live gate.
3. **Design** (`graphs/design_ig_static.py`, LangGraph) — Pillow rendering, deterministic:
   `select_template → place_headline_and_body → brand_consistency_check → render_png`. No
   image-gen model — pure code/template rendering. `brand_consistency_check` is currently
   just "correct canvas size," not a real brand-kit check (no formal brand kit encoded yet).
4. **Score** — the Phase-5 predictor's ONLY real consumer in the live pipeline: runs the
   trained model (if one exists) against the finished variant, writes `predicted_score`,
   purely observational (see the honest R²≈0 finding above — this is the right call given
   that).
5. **Persist** — `insert_content_item()` into Postgres, `status='draft'`.
6. **Publish — still a human, manual, unresolved step.** 5 real generated images exist in
   `data/assets/` as of the last check, `status='draft'`, and **Dylan has not yet decided
   which image to post or handed over posting access/intent.** This is intentionally a human
   decision point per project design, not a bug.

### 4.5 Side systems not part of the live loop at all
- **`okn_mirror/`** — a full, deliberate, line-for-line port of a third-party analytics
  tool (CyberSystema's `okn-analytics`: 8 rule-based analysis modules + 14 sklearn ML
  models), built for a real side-by-side comparison against Qualume's own approach. Only
  ever invoked by two manual comparison scripts. Several of Qualume's own modules
  (`ensemble_models.py`, `performance_tiers.py`, `anomaly_detection.py`) cite it in code
  comments as the pattern they ported FROM — but it is confirmed zero live import; a
  reference/benchmark sitting in the repo, not a pipeline stage.
- **`eval/compare_retry_benefit.py`** — a one-off cost/benefit analysis of whether the
  self-critique retry loop is worth its extra API calls. Not scheduled.

---

## 5. DATA MODEL — EVERY TABLE, WHAT IT'S FOR

Postgres 17, raw SQL throughout (psycopg2, no ORM — every query is hand-written on purpose).
23 migrations applied as of this writing (`src/qualume/db/migrations/001` through `023`).

**Core tables (Phase 0, founding schema):**
- `content_items` — id, workflow_type, platform, status, batch_id, playbook_version_used,
  prompt_versions_used (JSON), lane (owned|external), created_at, published_at, asset
  url(s); later gained `predicted_score`, `niche`, `grounding_refs` (JSONB, links a piece to
  the specific external video / insights that inspired it), carousel/media-kind fields.
- `creative_dna` — one row per owned content_item, structured DNA fields.
- `performance_snapshots` — append-only event log (views/likes/saves/comments/shares/
  follows_gained/retention per content_item per timestamp — never updated in place).
- `ad_performance` — spend, CPM, CPC, ROAS, attribution_source, conversions.
- `experiments` — batch_id, hypothesis, explore_exploit_ratio, variant_list, workflow_type,
  outcome. (This is the real, already-designed mechanism meant for testing an
  externally-sourced hypothesis against owned data — see §15 Mode A/B.)
- `insights` → later **split into `insights_external` and `insights_owned`** (Phase 5
  design, migration 010) — same shape (tier, effect_size, sample_size, p_value,
  supporting_data_refs, applies_to_workflow_type, applies_to_segment JSONB,
  state_history JSON log) but structurally separated by trust level: external-mined
  findings ("this worked for other accounts") are capped at a lower trust ceiling even at
  `accepted` tier than owned-mined findings ("this works for OUR account").
- `playbooks` — workflow_type, version, rubric_json, generated_at, source_insight_ids,
  approved_by, approved_at.
- `eval_runs` — stage, golden_set_version, prompt_version, score, pass/fail, run_at.

**External/read-engine tables:**
- `watched_accounts` — the TikTok/IG accounts being tracked; gained `niche` (migration 015)
  and `watchlist_type` (migration 003: competitor / cross_niche / aspirational / emerging /
  format_specific).
- `external_content_items` — raw ingested video/post metadata, structurally separate from
  owned content. Gained `local_video_path` (004), content_type (017), meta_ads fields (018),
  carousel/media_kind support for Instagram + TikTok slideshows (022, 023).
- `external_performance_snapshots` — same append-only discipline as owned.
- `external_creative_dna` — the external-content mirror of `creative_dna`, went through 4
  schema revisions (005→006→007→013, adding presenters and other fields) as the real
  annotation schema matured against real Gemini output; also gained `coverage_warning` (008)
  and `validation_error` (009) tracking for honest annotation-quality signals.
- `external_copy_analysis` (011) — the 22 boolean sales-technique flags + `technique_sequence`
  (012).
- `transcript_embeddings` (014), `visual_embeddings` (016), `hook_visual_embeddings` (021,
  window-only extraction around the hook) — one row per video per embedding type, joined
  back by content item id.
- `creative_dna_feature_registry` (designed, see §15) — tracks candidate DNA fields through
  a `proposed → trial → stable → deprecated` lifecycle, so new measured dimensions can be
  tried cheaply (in a JSONB `extended_features` blob) before earning a real typed column —
  **designed in the Part 5 architecture doc, not yet confirmed built as an actual migration**
  (not found in the migrations list above; flag this gap if Muse starts building from this
  doc — may need to be added as part of local-migration work).

**Pydantic contracts** (`src/qualume/models/contracts.py`) are the typed boundary between
every pipeline stage — a stage receiving something that doesn't validate fails loud
immediately, never silently coerces (principle #2 in §3).

---

## 6. FULL STATISTICAL/ML METHOD INVENTORY (every real method, every honest result)

| Stage | Method | Library | Job | Niche-scoped? | Real result |
|---|---|---|---|---|---|
| Mining | Mann-Whitney U test | scipy.stats | declared-taxonomy features vs. performance | Yes (pooled exception when target pre-relativized) | 12 validated insights to date; pooled run found 1 survivor of 413 tests (`link_in_bio` CTA underperforms 17%, p=2.6e-06) |
| Mining | Benjamini-Hochberg FDR correction | custom | control false-discovery rate across a batch of 50-400+ simultaneous tests | applies within each batch | Non-optional — a real bug once produced 22/49 "significant" findings from pure chance/pseudo-replication before this was caught |
| Clustering | Supervised UMAP (y-informed) | umap-learn | warp embedding space toward performance-predictive structure BEFORE clustering | Yes | Real upgrade shipped Nov 11; quantitative before/after comparison on real data still pending |
| Clustering | HDBSCAN | scikit-learn | unsupervised structural discovery, labels genuine outliers as noise rather than forcing structure | Yes | 25 validated insights from transcript clustering (strongest channel), 4 from visual (weakest — data-volume limited, not method-limited) |
| Clustering validation | Mann-Whitney U (in-cluster vs. outside) | scipy.stats | validate each cluster's performance difference | Yes | Same BH-correction discipline as mining |
| Baseline | `ratio_to_median` (percentile_cont SQL) | Postgres | account-relative performance normalization — the target for every test above | per-account by construction | Computed fresh at query time, never cached/stale |
| Anomaly detection | IsolationForest | scikit-learn | multivariate outlier flagging, no prior hypothesis | Yes | Operational, run against real data, zero production insights deployed from it |
| Performance tiering | KMeans (k=2-3, forced) | scikit-learn | ordinal top/avg/low bucketing for dashboards | Yes | Operational, distinct job from HDBSCAN |
| Prediction | RandomForest + GradientBoosting + MLP ensemble | scikit-learn | forecast a NEW draft's likely performance (not a hypothesis test) | No — pooled, niche as a feature | **Held-out R² ≈ {rf: -0.048, gb: -0.051, mlp: 0.002, ensemble: -0.010} — predicts no better than guessing the mean.** Honest, real, confirmed-not-a-bug finding. |
| Prediction validation | 80/20 leak-safe train/test split | scikit-learn | honest held-out accuracy measurement | n/a | Added Nov 13 as a fix for a real gap (there was previously NO train/test split at all) |
| Write/Eval gate | LLM-as-judge (Claude, structured output) | langchain-anthropic | self-critique pass/fail + unsupported-claims extraction | n/a | Deterministic claims-override on top of LLM judgment; tested on 15 briefs, 100% pass after retry loop |

**One more real number worth carrying forward — per-niche variance (Nov 3, 2026, pre-dates
the pooled architecture, in-sample only, NOT held-out)**: before the pooled predictor
existed, 7 large niches were each trained as their own separate model (in-sample R², read
with that caveat): fitness/workout (n=344, R²=0.43-0.45), women's health (n=337,
R²=0.58-0.59, dominated by a transcript-embedding axis), food/cooking (n=149,
R²=0.59-0.61), mom-tok/parenting (n=132, R²=0.53-0.54), small business (n=62,
R²=0.51-0.52), general health (n=58, R²=0.63-0.64), menopause (n=57, R²=0.46-0.49,
dominated by a visual-embedding axis). This is a genuinely large real spread (0.43 to 0.64,
roughly a 50% relative difference) — meaning the later pooled model's near-zero held-out R²
(above) may partly reflect real niche-specific heterogeneity that a one-size-fits-all
pooled model is fighting, not just noise. Important caveat stated explicitly in the
project's own record: these are IN-SAMPLE numbers from BEFORE the leak-safe held-out
methodology existed — nobody has re-run a real held-out check per-niche, so it's not yet
known whether these numbers would also collapse toward zero under the same honest
validation that exposed the pooled model's real accuracy. Flagged as the most direct next
experiment if the pooled model's poor accuracy is ever revisited.

**The pooled-vs-niche-scoped rule, stated plainly** (this is the single most important
architectural rule in the whole ML layer, and the one most likely to get re-litigated
incorrectly by someone new to the project): mining, clustering, anomaly detection, and
performance tiering all produce **comparative** claims ("this hook type does better," "this
video is an outlier") — a comparison is only meaningful within a peer group, so these are
mandatorily niche-scoped. Prediction models predict a target (`ratio_to_median`) that is
**already** account-relative before niche enters the picture, so pooling them (with niche as
one more categorical feature) is correct, not an inconsistency — it lets RandomForest borrow
statistical strength across niches instead of each niche being stuck with its own
data-starved model (most niches individually sit well under the ~50-row floor needed to
train anything).

**Embedding architecture rule** (same section): don't blindly fuse high-dimensional
embedding spaces. The real fusion experiment (§4.2) showed concatenation dilutes the
stronger signal. The adopted architecture is three **independent** PCA-reduced spaces
(10 dims each, 30 total) concatenated only AFTER independent reduction, each with its own
interpretability technique (keyword contrast for text, shot-metadata contrast for visual) —
tested on real data, not assumed.

---

## 7. INFRASTRUCTURE STACK — three layers, often confused

1. **OrbStack** — a lightweight macOS hypervisor providing the Docker engine (NOT Docker
   itself — it's what *runs* Docker's engine on a Mac). Configured `cpu=2`, `memory_mib=2048`
   (tuned down Nov 14 from 8/4096 after real resource-contention incidents). If OrbStack is
   off, everything is dark — it's the power switch for all infra. **Confirmed not running as
   of this session (2026-12-22)** — `docker compose ps` failed with no daemon socket found.
2. **Docker Compose** (`docker-compose.yml`) — defines two services:
   - `postgres:17` — capped at 1 CPU / 1024MB per-container (added Nov 19, after the
     container alone hit 150-175% CPU and 95%+ CPU solo, refusing Hermes's own outbound
     HTTPS calls — the per-container cap, not just OrbStack's VM-level cap, was needed to
     stop ONE container eating the whole VM allocation).
   - `n8n:latest` — capped at 0.5 CPU / 512MB. Self-hosted (NOT n8n.cloud) — separate
     auth mechanism (internal owner account in the `qualume_n8n_data` Docker volume, no
     basic-auth env vars). `restart: unless-stopped` on both — auto-restarts across an
     OrbStack reboot unless someone explicitly `docker stop`'d it.
3. **n8n workflows** (the actual scheduling layer) — three were built and verified working
   (Annotation every 20 min, Discovery every 7 min, Training every 4 hr), calling a small
   local Python HTTP server (`src/qualume/server.py`, port 8420) via
   `host.docker.internal` rather than n8n's own Code node (which runs inside n8n's
   container, with no access to this project's venv/Postgres driver/`.env` — the local
   server keeps all real logic in the ONE already-correct Python environment). **All three
   workflows are currently DEACTIVATED** — this has been true since 2026-11-11/14, blocked
   at the time on a tool-approval gate for an n8n API call that was never resolved, and
   nothing in the session log since shows this being revisited.
4. **launchd** — `com.qualume.orchestration-server.plist` runs the Python server as a user
   service (survives logout/crash/restart via `RunAtLoad=true KeepAlive=true`, confirmed
   live by SIGKILL-and-watch-relaunch testing) — but does NOT survive the Mac sleeping
   (launchd doesn't wake the machine). This exact gap is why the project has long planned
   dedicated always-on hardware (see §13).
5. **Real cost model** (verified Nov 8-9): Gemini annotation ~$0.0046/video (paid tier).
   Voyage transcript embedding: free (200M tokens/mo free tier, nowhere near it). Voyage
   visual embedding: $0.60/billion pixels after 150B/month free — the one-time backlog cost
   to clear ~21K videos was estimated $200-380. Claude: $0 in the continuous ingestion loop
   (only `run_batch.py`'s manual generation calls it).
6. **Known OrbStack failure modes** (both hit for real, both have documented fixes):
   - **Resource starvation**: when load average vastly exceeds CPU core count and swap is
     nearly exhausted, macOS kernel starves ALL outbound HTTPS handshakes (Hermes, curl,
     everything) system-wide — not an API outage. Fix: kill the CPU hogs.
   - **Network extension livelock**: OrbStack's macOS network extension can wedge under
     sustained load — outbound port 443 gets ACTIVELY REFUSED (not timed out), while DNS/
     ping still work fine. Fix: full `orb stop` / `orb start` (~2 min), which reinitializes
     the extension.
   - A preventive LaunchAgent (`com.qualume.orbstack-deprioritize.plist`) runs every 15s
     applying `taskpolicy -b` to the OrbStack Helper process so it can never again win a
     CPU-scheduling fight against Hermes/host processes even while legitimately busy.

---

## 8. TOOL DIVISION OF LABOR

| Tool | Role | Does NOT do |
|---|---|---|
| **Hermes** (this chat/agent) | Orchestrator, planner, decision-maker, account/credential gatekeeper, cross-session memory (`session-context.md`) | Write large features end-to-end by hand — delegates substantial coding |
| **Claude Code** | Heavy coding executor — implements features, writes/runs tests (full TDD cycles), refactors, git ops | Make account/credential decisions, publish to real social accounts, relax deliberately-conservative gates to make tests pass faster |
| **n8n** | Scheduling + integration plumbing ONLY — cron-like triggers, calling the local HTTP server | Contains zero reasoning/business logic by design |
| **LangGraph** | The actual reasoning pipelines (Write, Design graphs; Learn-engine graphs planned, not built) — part of Qualume ITSELF, runs independent of whether Hermes/Claude Code are even open | — |
| **Claude API (Anthropic)** | The model underneath both LangGraph's pipeline calls and Claude Code's own coding ability — not a separate orchestration layer | Anthropic only serves model inference, not general compute/hosting |
| **Postgres** | State/memory — every table the whole system reads/writes | — |
| **Gemini** | The ONE deliberate, scoped exception to "Claude only" — video-watching annotation ONLY, because it has native audio+video fusion Claude lacked at the time | Used nowhere else in the project |
| **Mini PC / future hardware** | Hosting target — where Postgres + schedulers + pollers are meant to run unattended 24/7 | — |

**Standard workflow for new coding work**: Hermes resolves open decisions/scoping →
delegates to Claude Code (print mode for self-contained tasks, interactive+tmux for
iterative ones, always pointed at `workdir=~/qualume` so `CLAUDE.md` auto-loads) → Claude
Code implements with TDD → Hermes verifies independently (reads the diff, re-runs tests,
checks real data — Claude Code's self-report of "done" is not itself proof) → Hermes
updates `roadmap-master.md`/`session-context.md`.

---

## 9. REAL CURRENT NUMBERS (dated — these are the last VERIFIED figures found in the
session log; nothing has run since, so they should still be approximately current, but
confirm live via a DB query before trusting them for a real decision)

- **21,885-21,893 videos downloaded** (varies slightly by exact session cited).
- **~3,792-3,800 annotated (~17% coverage)** — THE real bottleneck everything downstream
  starves on. Poll+download have been paused since Nov 1, so this backlog is NOT growing,
  but it also isn't shrinking without someone restarting annotation.
- **58-65 distinct niches** in `watched_accounts` (exact count drifted across sessions as
  the watchlist grew); of those, roughly **30 clear the 40-video clustering floor**, ~12 are
  close (20-39 annotated), ~24 are far below (<20, effectively dead weight at current
  volume).
- **41+ total insights produced** (25 transcript clustering, 12 mining, 4 visual clustering)
  as of the Nov 11 audit; pooled mining added 1 more high-confidence cross-niche finding
  Nov 14.
- **Pooled predictor: 3,663 training rows, 58 niches, held-out R² ≈ 0** (see §6 — the
  single most load-bearing honest finding in the project).
- **5 real generated IG static images exist**, `status='draft'`, zero published.
- **Zero owned performance data** — no published greenbabe post has ever accumulated a
  real `performance_snapshots` row.
- **Disk usage**: `data/raw_videos/` alone is **202GB** — flagged multiple sessions ago as
  an open item, never acted on. This matters directly for any local-hosting migration (see
  §16) — whatever hardware/storage Muse and Hermes plan needs to accommodate this, or a
  decision to prune/archive it.
- **n8n workflows active: 0 of 3-4** (all deactivated).
- **OrbStack/Docker: not running** as of this session (2026-12-22) — confirmed live, not
  assumed.
- Full automated test suite: last confirmed clean run was **520 passed, 0 failed**
  (~27 min runtime) as of mid-November; has very likely grown since (new Instagram/
  slideshow, pooled-mining, hook-visual-embedding work landed after that count).

---

## 10. WHAT'S FULLY BUILT & PROVEN vs. BUILT-BUT-UNVALIDATED vs. NOT STARTED

**Fully built, tested, and live-verified (real data, not mocks):**
- TikTok reading engine (yt-dlp, no login, dedup-insert, idempotency-tested)
- Gemini video annotation → structured `CreativeDNA`, schema-validated
- Mining (Mann-Whitney + BH correction) — real findings produced
- Transcript + visual clustering (HDBSCAN + supervised UMAP) — real findings produced
- Anomaly detection, performance tiering — running, no deployed insights yet
- Write engine (LangGraph, playbook-driven ideation + generation + self-critique retry loop)
- Eval gate (claims-override judge)
- Design engine (Pillow static rendering, deterministic, render-determinism tested)
- Model persistence (save/load trained predictors instead of retraining from scratch)
- Batch runner (`run_batch.py`): Write → Eval → Design → Score → Persist, end to end
- n8n + local HTTP server scheduling infrastructure (built, verified working when active —
  currently just deactivated)

**Built, but explicitly flagged as unvalidated / honestly non-functional:**
- The pooled performance predictor — real held-out R²≈0, documented and accepted as a
  current limitation, not hidden
- Visual clustering — real signal exists but thin (4 insights) purely due to data volume
- `learn/replication.py` — fully written, never actually called by anything live
- `okn_mirror/` — a full parallel analytics port, never wired into production, comparison-
  only

**Designed in detail but NOT built at all (Part 5's real "Learn" loop as originally
envisioned):**
- Live retrieval of mined insights INTO the Write engine's ideation step (`
  gather_inspiration_node` — designed, not built; today Write uses only the static
  human-authored playbook, not a live query against `insights_owned`/`insights_external`)
- `insights_owned` actually being populated from real published-content performance
  (impossible until something is actually published)
- The "winning-traits checklist" creation-time mechanism (concrete, action-worded,
  growing checklist fed directly into generation — see §15)
- Explore/exploit ratio ("the accordion") — a real unused field (`experiments
  .explore_exploit_ratio`) with a designed policy, never implemented
- The ad hoc "SQL Analyst" sub-agent for on-demand statistical questions with covariates
- Feature discovery (open-ended "what dimension differs between top and bottom performers
  that we're not capturing yet" sub-step)
- `creative_dna_feature_registry` table — designed, not confirmed as an actual applied
  migration
- Synthetic-audience pre-flight scoring (persona panel) — not started at all
- Second content workflow (TikTok/Reels video Design engine) — not started at all
- Instagram reading/scraping of OTHER accounts — blocked on an explicit, still-open
  account-risk decision (see §12)
- Instagram Graph API setup for greenbabe's OWN account (needed for real automated
  publishing + official analytics) — not started, no urgency until a post is actually
  published manually first

---

## 11. KNOWN STRUCTURAL GAPS, DEAD CODE, TECHNICAL DEBT (ranked by real impact, per the
project's own Nov 11 audit)

A. **Annotation coverage (17%) gates almost everything downstream.** Clustering/mining/
   training all starve for data regardless of algorithm quality. Poll+download are paused
   so the backlog won't grow, but ~18K already-downloaded videos sit unannotated right now.
B. **Clustering sorts blind to performance, tests after** (partially addressed by the Nov
   11 supervised-UMAP upgrade — worth re-auditing whether this moved the needle once real
   before/after cluster-quality data exists).
C. **The trained predictor was never accuracy-checked until Nov 13 — and when checked, it
   failed.** `predicted_score` should be treated as exploratory, not a real forecast, until
   this improves.
D. **THE BIGGEST STRUCTURAL GAP, stated as bluntly as the project's own docs state it**:
   steps "Write → Eval → Design → Score" — the entire payoff of everything else — is 100%
   manual, wired to nothing automated. Loops A-C run unattended (when active) every few
   minutes to 4 hours; the one piece that turns insight into actual content requires a
   human to remember to run a script.
E. 8 stale per-niche model files + the full `okn_mirror` port + an orphaned
   `replication.py` sit in the repo as real dead weight/dead code — harmless but worth a
   cleanup pass separate from any feature work.
F. **No separate test database** — tests write directly into the real dev Postgres,
   cleaned up manually per-test; has caused at least two real stray-fixture-row pollution
   incidents (one from a SIGKILL'd pytest run that skipped `finally` cleanup blocks).
   Flagged repeatedly across sessions as a fix that's never actually been done.
C2. **Zero cross-validation anywhere**, flagged repeatedly across many sessions as the
   single most load-bearing open ML item — every R²/importance/correlation number from
   every embedder (text/transcript/visual) is currently in-sample-adjacent at best (the
   80/20 split helps for the final ensemble number, but a full k-fold CV with fresh
   embedder fits per fold has never been built).
G. **202GB of raw video on disk**, never addressed — a real capacity-planning input for
   any hardware Muse/Hermes plan together (see §16).
H. **No LLM-judge layer for the deterministic eval harness** (`eval/harness.py` is
   string-matching only — `must_include`/`must_avoid`), flagged as Phase-0 debt from the
   very start of the project, still not built.

---

## 12. OPEN DECISIONS BLOCKING SPECIFIC FUTURE WORK (unresolved, not forgotten)

1. **Instagram scraping account.** IG requires a logged-in session for ANY content view,
   even public posts (confirmed live, not assumed). Using greenbabe directly risks the real
   business account getting flagged. Options: separate scraping-only account / use
   greenbabe and accept the risk / skip IG reading entirely. **Not decided.** Blocks ALL
   Instagram-reading-of-other-accounts work (note: this is distinct from Instagram
   ingestion of greenbabe's OWN content/slideshows, which DID ship Nov 19 — see migration
   022/023 and the `instagram-and-tiktok-slideshow-ingestion-nov19-2026` reference).
2. **Hosting hardware timing and final choice** — see §13, this is now itself a live open
   question with a real internal conflict in the project's own docs that needs resolving
   with Muse/Dylan before building further.
3. **n8n workflow reactivation** — blocked since Nov 11 on an unresolved tool-approval
   gate; carried forward, unresolved, across at least 3 subsequent sessions. Needs an
   explicit decision before anything in Loops A-C runs unattended again.
4. **Whether/how to re-run the 21K-video annotation backlog** — real Gemini API cost
   implication the user should explicitly sign off on before it runs unattended (flagged
   Nov 9, still open).
5. **Which of the 5 existing draft images to actually publish first** — a genuinely human
   creative/business decision, not a technical blocker.

---

## 13. HOSTING HISTORY — AND A REAL CONFLICT TO RESOLVE WITH MUSE

This matters enough to call out explicitly rather than silently pick one, since the two
source documents disagree and Dylan should weigh in before Muse/Hermes build further.

**`roadmap-master.md`'s "locked decision" (written 2026-10-10, never updated since):**
> Hosting target: **Raspberry Pi 5 (8GB)**, favored over cloud VPS for two reasons: (1) cost
> — ~$110 one-time + ~$1/mo electricity vs. ~$5-6/mo forever cloud, breakeven ~18-20 months;
> (2) **residential IP is less likely to be detected/blocked by TikTok/Instagram anti-bot
> systems** than a datacenter/VPS IP range. **Not yet purchased** — still running on the
> Mac as of that writing.

**The `mini-pc-task-tracker` Hermes skill (confirmed entries dated Nov 19 and later,
explicitly superseding this):**
> Dylan is planning/building a dedicated always-on **mini PC (N100 CPU, 8-16GB RAM
> target spec)**... explicit reason N100 was chosen **over a Raspberry Pi 5**: spare
> CPU/RAM headroom for local ML workloads (Whisper transcription, embedding generation) as
> Qualume's needs grow, which the Pi doesn't have. Confirmed use cases already assigned to
> this box: (1) Qualume TikTok/Instagram ingestion & polling (residential IP, same
> anti-bot rationale as the Pi decision carries over), (2) Qualume's always-on Docker/
> Postgres/n8n host (replacing OrbStack, which is macOS-only and goes down when the Mac
> sleeps), (3) future local ML compute headroom, plus several OTHER non-Qualume workloads
> now also planned for this same box (a trading agent, local transcription/dictation via
> Yogurt, job-search tooling, more).

**The honest read, for Muse:** the Raspberry Pi decision was real and reasoned at the time,
but has been superseded in practice by a broader architecture decision (shared-use N100
mini PC, not a Qualume-dedicated Pi) that was never written back into `roadmap-master.md`.
**Nothing has actually been purchased yet for either option** — as of this writing Qualume
still runs entirely on Dylan's Mac via OrbStack, and that Mac-hosted setup is **currently
not even running** (OrbStack confirmed down this session). This is the single most
concrete, most "ready to act on" decision point for the Muse+Hermes local-hosting planning
Dylan wants to do next: confirm the mini PC (N100) as the real target (it appears to already
be the de facto decision across multiple other projects, not just Qualume), size it
correctly against real constraints (202GB of existing video data; Qualume's own OrbStack
VM was tuned down to 2 CPU/2GB specifically because more caused real resource-starvation
incidents — a shared multi-project box needs headroom well beyond that), and write the
actual migration plan (copy `docker-compose.yml` + `.env`, rotate secrets, don't reuse the
Mac's literally, verify `docker compose up` brings up an identical stack, point the n8n
schedule at the new host, set up Tailscale or another remote-access path, and set up
automated off-device Postgres backups — a single mini PC's SD card/SSD holding all
accumulated insight history with zero backup is a real, flagged, unaddressed risk).

---

## 14. THE FULL ROADMAP (every Part, current status — condensed from
`plans/roadmap-master.md`, which remains the canonical/living version; this is a snapshot)

- **Part 1 — Foundation (Phase 0): ✅ DONE.** Docker/Postgres/n8n stood up, core schema,
  contracts, model-tiering, eval-harness skeleton, v0 seeded playbook (explicitly tagged
  `tier: proposed, source: external_field_notes` — honest about being unvalidated).
  Remaining debt: separate test DB (not done), LLM-judge eval layer (not done).
- **Part 2 — Reading Engine: TikTok: ✅ mostly done, 🔁 needs scheduling.** Watchlist
  management, ingestion, idempotent polling all built/tested/live-verified. Still open:
  real scheduling (n8n built but deactivated), hashtag/trend-page support, rate-limit
  backoff, poller-health monitoring/alerting.
- **Part 3 — Reading Engine: Instagram (other accounts): ⛔ BLOCKED** on the account-risk
  decision (§12 item 1). (Greenbabe's OWN content ingestion did ship separately, Nov 19.)
- **Part 4 — Write + Design Engine: IG Statics: 🚧 mostly done, publish step paused.**
  Write/Design/eval-gate/batch-runner/manual-performance-entry all built and tested. Manual
  publish step intentionally paused on a human decision (which image, posting access).
  Instagram Graph API setup for the OWN account, and real brand-kit templates, not started
  (no urgency until something is actually published).
- **Part 5 — Learn Engine: ⬜ the real "learning" part, mostly NOT started as originally
  designed**, despite a lot of adjacent statistical work existing. See the detailed
  breakdown in §10 above and the full design doc
  (`plans/learn-engine-idea-sourcing-architecture.md`) for exactly what "done" would look
  like — multimodal annotation exists; pattern mining exists in a different shape than
  this doc originally specified (t-test/chi-squared-first was the plan; Mann-Whitney +
  HDBSCAN is what actually got built, which is a reasonable real-world adaptation, not a
  deviation to worry about); playbook authoring (compiling accepted insights into a
  reviewable diff that patches the Hermes skill AND the DB) is NOT built; the live-retrieval
  bridge into `ideate_angles` is NOT built.
- **Part 6 — Synthetic Audience Scoring: ⬜ NOT STARTED.**
- **Part 7 — Explore/Exploit Formalization: ⬜ NOT STARTED** (field exists, unused).
- **Part 8 — Second Content Workflow (TikTok/Reels video): ⬜ NOT STARTED.**
- **Part 9 — Infrastructure Maturity: ⬜ mostly NOT STARTED.** Pi/mini-PC migration (see
  §13), remote access (Tailscale recommended, not set up), automated off-device backups
  (not set up — real risk), health monitoring/alerting (not set up), scheduling surviving
  reboots (partially — launchd handles crash/logout, not Mac sleep).
- **Part 10 — Cross-cutting engineering hygiene: 🔁 ONGOING.** Keep session-context
  updated, keep versioning discipline, keep the test suite green, keep test-fixture
  cleanup disciplined, re-verify live model IDs/API behavior periodically.

**The roadmap's own suggested next-order-of-operations (as last written, not re-litigated
here):** (1) populate the real TikTok watchlist further — already unblocked; (2) decide
scheduling mechanism and wire the poller up for real (n8n exists, just needs reactivating);
(3) resolve the Instagram account decision or explicitly defer it; (4) build/continue the
annotation pass against accumulated external data — this is genuinely where "reading"
starts turning into "learning"; (5) in parallel, publish one of the 5 existing draft images
so owned performance data starts accumulating at all; (6) hardware migration whenever
convenient (not a hard blocker for anything except the residential-IP benefit); (7) pattern
mining + playbook authoring once there's enough real data to mine something meaningful
from; (8) second workflow (video) only once the statics loop has proven itself end-to-end
with at least one real playbook update driven by real data.

---

## 15. IDEAS FOR FUTURE BUILDS — explicitly flagged as unvalidated hypotheses, not
architecture (appendix-tier, mostly from `learn-engine-idea-sourcing-architecture.md` and
`v2-engineering-plan.md`'s Appendix A — carry the SAME honesty discipline the project
applies everywhere else: these enter at `tier: proposed`, never hard-coded as accepted)

- **Mode A idea-sourcing**: once a niche/watchlist has ≥20 analyzed videos (a deliberate
  floor), rank by real performance within scope, select a genuine top performer, and feed
  its real structural `CreativeDNA` (not its literal content) into `ideate_angles` as
  grounding — "write an original angle for OUR product that applies the same structural
  pattern" — retrieval-augmented ideation, not copying.
- **Mode B idea-sourcing**: a live, per-brief filtered query against `insights_owned`/
  `insights_external` (`applies_to_segment` matching, ranked by effect_size/sample_size/
  recency) feeding `ideate_angles` directly — replacing today's playbook-only prompt with
  "here's grounding evidence, invent angles that apply what's actually been observed to
  work." Deliberately a live query, not a periodically-regenerated static summary document
  (a real design pivot made same-day during the original planning session, reasoned through
  explicitly — a flat doc can't rank/filter per-brief the way a structured table can).
- **The "winning-traits checklist"** (adapted from a single operator's podcast anecdote,
  explicitly flagged as unverified/hypothesis-to-test, not research): instead of a
  post-hoc gate, a literal growing checklist of concrete, action-worded traits observed in
  common across real winners (`insights_owned, tier: accepted`) fed directly into
  `ideate_angles`/`generate_variants` as explicit "make sure you do this" instructions for
  the NEXT batch — "+2 items per hundred," each item traceable to the specific insight that
  produced it, each tracked for its own pass-rate after being added.
- **Explore/exploit cycling ("the accordion")**: same podcast-sourced hypothesis — widen
  exploration when a focus area's evidence is thin, narrow to exploit once effect size/
  sample size start strengthening (not yet fully proven), reset to explore once exploit
  gains flatten. Maps onto the already-existing but unused `experiments
  .explore_exploit_ratio` field.
- **Feature discovery sub-step**: periodically ask a model "here are the top-20 and
  bottom-20 performing videos in this niche — what dimension differs that we're NOT
  currently capturing in the DNA schema?" — open-ended difference-spotting distinct from
  correlation mining (which needs features to already exist as columns). New candidate
  features land cheaply in a JSONB blob first, only promoted to a real typed column once
  real `utility_score`/sample size justify it.
- **An ad hoc "SQL Analyst" sub-agent** (reusing a LangGraph pattern this project already
  understands from early research — curate question → inject schema → generate query →
  safety-check → execute → explain in plain language) for on-demand statistical questions
  needing covariates the scheduled miner can't handle alone (e.g., "does pacing matter
  independent of video length and niche" — needs real regression with controls, not a
  single per-feature test).
- **Regression as a deliberate later upgrade** to the mining layer, once there's enough
  volume to control for confounders simultaneously (explicitly NOT needed on day one —
  simple per-feature tests first, by design).
- **pgvector** for semantic (not just tag-based) insight retrieval — deliberately NOT
  installed yet (confirmed absent from the `postgres:17` image as configured); the
  project's own stated principle is "don't build ahead of need" — only add this once
  tag-based `applies_to_segment` filtering proves too coarse at real volume.
- From the Appendix-A field notes (two YouTube creators' informal case studies, explicitly
  labeled unverified hypotheses, NOT requirements): content that doesn't read as "an ad"
  may outperform direct-response-formula ads; saves/follows may be more predictive leading
  indicators than raw views; the real hook is often visual/on-screen in the first seconds
  rather than the spoken line (an annotation pipeline that only transcribes audio would
  systematically miss this — this is part of why Qualume's annotation deliberately captures
  `visual_hook_description` as its own field); batch generation as an explicit hook×body
  matrix per session; layering a third-party ad-attribution tool since platform-native
  attribution is known-unreliable; competitor content as a secondary, lower-weighted signal
  (this is structurally what the external/owned insight-table split already supports).

---

## 16. WHAT QUALUME NEEDS FROM A LOCAL-HOSTING MIGRATION, CONCRETELY

For Muse and Hermes to actually plan and walk Dylan through this together, here's the
concrete checklist a migration needs to satisfy, derived directly from what's documented
above (not invented):

1. **Target hardware decision resolved** — confirm N100 mini PC vs. any other option (see
   §13's flagged conflict) before buying/building anything.
2. **Storage sizing** — must accommodate at least the existing 202GB `data/raw_videos/`
   (unless a prune/archive decision is made first) plus headroom for continued ingestion
   if poll/download is ever un-paused, plus Postgres's own data volume, plus the joblib
   model artifacts (~59MB currently, will grow).
3. **CPU/RAM sizing informed by real incident history, not guesswork** — Qualume's own
   OrbStack VM was deliberately tuned DOWN to 2 CPU/2GB after real resource-starvation and
   network-extension-livelock incidents at higher allocations; a shared multi-project box
   (this mini PC is meant to also host a trading agent, local transcription, job-search
   tooling, etc. per the `mini-pc-task-tracker` skill) needs real per-workload resource caps
   (Docker Compose `deploy.resources.limits`, the same pattern already proven on this Mac)
   rather than assuming headroom.
4. **Docker Engine native on Linux** (no OrbStack needed on non-Mac hardware) + systemd for
   boot-survival, replacing launchd.
5. **Migrate `.env`** — new secrets, do NOT reuse the Mac's literally; rotate the Postgres
   password at minimum.
6. **Verify `docker compose up` brings up an identical stack** on the new hardware before
   trusting it with anything.
7. **Re-point n8n's schedule** at the new host's server endpoint, and actually resolve the
   long-blocked reactivation decision (open since Nov 11) as part of this move, not
   separately.
8. **Remote access** — Tailscale (previously recommended, never set up) or equivalent, so
   Dylan can check on/administer the box without physical access.
9. **Automated off-device Postgres backups** (`pg_dump` to cloud storage or another
   machine) — currently a real, flagged, unaddressed risk (a single device's storage
   holding all accumulated insight history with zero backup).
10. **Health monitoring/alerting** — even a lightweight Hermes cron job pinging the new
    host's Postgres/poller, so a silently-broken pipeline doesn't go unnoticed for days
    (flagged as not yet built).
11. **Residential IP benefit only applies if poll/download is actually un-paused** —
    confirm whether Dylan wants to resume TikTok/IG ingestion at all before treating the
    anti-bot IP argument as load-bearing for hardware choice.
12. **Decide the annotation backlog's fate as part of this move** — 18K already-downloaded,
    unannotated videos sitting on disk is itself a real cost/time decision (see §12 item 4)
    that a hosting migration is a natural moment to revisit, not defer again.

---

## 17. QUICK-REFERENCE COMMANDS (for whoever's hands-on-keyboard next)

```bash
# Project root
cd ~/qualume

# Start the Docker stack (after confirming OrbStack/Docker itself is running)
export PATH="$HOME/.orbstack/bin:$PATH"
docker compose up -d
docker compose ps

# Run tests (always before AND after any change) — do NOT run the full suite just to
# check one small thing; see qualume-pipeline-orchestration skill's cost-discipline rules
cd ~/qualume && uv run pytest tests/ -v          # full suite, ~20-30 min
uv run pytest tests/test_X.py -v                  # scoped, use this by default

# Watchlist management
uv run python -m qualume.manage_watchlist add tiktok <handle>
uv run python -m qualume.manage_watchlist list

# Manual pipeline runs (nothing is scheduled right now — everything below is by hand)
uv run python -m qualume.poll_tiktok_watchlist
uv run python -m qualume.run_batch --brief "<product/topic>" --goal "<goal>" --count 5

# Orchestration server (needed for n8n to call anything)
uv run python -m qualume.server
curl http://localhost:8420/health

# launchd management (macOS-only, replaced by systemd on future Linux hardware)
launchctl list | grep qualume
launchctl load ~/Library/LaunchAgents/com.qualume.orchestration-server.plist
launchctl unload ~/Library/LaunchAgents/com.qualume.orchestration-server.plist

# n8n UI (self-hosted, not n8n.cloud)
open http://localhost:5678
# If login is lost: docker exec qualume-n8n n8n user-management:reset
```

---

## 18. LOCAL AI / LOCAL-INFERENCE — THE BIGGER PICTURE (added 2026-12-22, second pass)

Dylan asked for this section specifically because the local-hosting conversation has grown
beyond Qualume alone: there's now a real, already-running local-AI tool (Yogurt) on this
Mac, a running list of OTHER workloads slated for the same future mini PC, and a body of
general "how local AI actually works" knowledge (hardware sizing, quantization, the current
open-weight model landscape) that Muse needs to reason about alongside Qualume's own
specific needs. This section is that full picture, compiled the same way as the rest of
this doc — from real installed artifacts, Hermes skills, and a live web check of the
current model landscape, not assumption.

### 18.1 What's ALREADY running fully local on this Mac today: Yogurt

**Yogurt** (installed 2026-12-19) is an open-source, fully-local replacement for both
**Wispr Flow** (hold-key dictation) and **Jamie** (meeting transcription/summarization) —
it replaces two previously cloud-dependent tools with one local stack. Confirmed via direct
inspection of `~/Library/Application Support/Yogurt/models` — **4.7GB total**, five real
model files, all running on-device via whisper.cpp/llama.cpp/sherpa-onnx-style local
inference engines, nothing sent to a cloud API:

| Job | Model | Format/Quant | Role |
|---|---|---|---|
| Transcription/dictation (primary) | NVIDIA Parakeet TDT 0.6B v3 | Q8 GGUF (`ggml-parakeet-tdt-0.6b-v3-q8_0.bin`) | English speech-to-text for dictation and meetings |
| Summaries / "Ask about meetings" | Google Gemma 4 E4B Instruct | Q3_K_S GGUF (`gemma-4-E4B-it-Q3_K_S.gguf`) | Local LLM that reads a completed transcript and writes the meeting summary / answers follow-up questions about it |
| Meeting search | EmbeddingGemma 300M | Q8 | Semantic search/retrieval across stored meeting notes/transcripts |
| Speaker separation | NVIDIA NeMo TitaNet Large | — | Distinguishes speakers after a meeting when recording a room or mixed audio |
| Fallback speech-to-text | Whisper base | Q5_1 GGUF | Fallback for languages/cases Parakeet doesn't cover |

**Why this matters for the local-hosting conversation**: every one of these five models runs
on the Mac's own CPU/RAM every time Dylan dictates or records a meeting — real, measurable
resource contention with whatever else is running at that moment (Qualume backfills, Claude
Code sessions, browser tabs). This is the exact same resource-contention problem that
already justified moving Qualume's ingestion/Docker/n8n host off the Mac (see §13). Moving
Yogurt to dedicated hardware would mean: meeting transcription/summarization happens in the
background without touching the Mac's performance during a live meeting; the dictation
hotkey stays responsive even when the Mac is under heavy load from something else; and (an
open, untested question, not a confirmed capability) if Yogurt has or gains a
companion/MCP mode, a dedicated always-on box could potentially catch audio/calls
initiated from a different device on the same network — worth validating before assuming
it works, not something to promise as already true.

**Predecessor tooling note**: the `local-transcription` Hermes skill (and its
`openwhispr-setup-quirks.md`/`mini-pc-use-cases.md` reference files) was written around an
earlier, simpler local tool — **OpenWhispr**, Parakeet 0.6B only, no Gemma/EmbeddingGemma/
TitaNet layer. Yogurt is confirmed to supersede it (same resource-contention logic, richer
model stack) — that skill is now partially stale and due an update once the mini PC
migration is actually underway (flagging here so Muse/Hermes don't miss it; not fixed in
this pass since it's a minor doc-hygiene item, not blocking).

### 18.2 The full "why a dedicated local machine helps" case — consolidated

Pulling together everything already reasoned through across Qualume, Yogurt, and the other
mini-PC-flagged workloads, the concrete benefits of moving things off the Mac onto
dedicated always-on hardware are:

1. **Removes the "is my Mac awake" dependency.** launchd (Mac service manager) survives
   logout and even a crash, but NOT the Mac sleeping — a laptop that sleeps overnight
   silently kills every scheduled job running on it. This is the single biggest reason
   Qualume's own n8n/Docker/Postgres stack needs to move (§13).
2. **Eliminates resource contention between unrelated workloads.** Every CPU-hungry task
   on the SAME machine (Yogurt's Gemma/Parakeet inference, Qualume's ffmpeg/embedding
   backfills, a live Claude Code session, OrbStack itself) competes for the same finite
   RAM/CPU — this has caused REAL documented incidents already (OrbStack Helper hitting
   150-175% CPU and refusing Hermes's own outbound HTTPS calls; swap thrashing dropping
   LLM generation from ~40 tok/s to 0.06 tok/s when an 8GB machine was overloaded, see
   §18.4). A dedicated box means Yogurt transcribing a meeting never competes with a
   Qualume backfill or a live coding session for the same cores.
3. **Avoids datacenter-IP blocking for scraping workloads.** TikTok/Instagram anti-bot
   systems are more likely to flag a cloud VPS/datacenter IP range than a residential one —
   directly relevant to Qualume's TikTok/IG ingestion specifically (this was the original,
   still-valid reasoning behind the Raspberry Pi idea in §13, which carries over to
   whatever hardware is actually chosen).
4. **Lower ongoing cost than cloud hosting for always-on workloads**, once there's real
   24/7 compute need across MULTIPLE projects, not just one — a shared mini PC amortizes
   its cost across Qualume + Yogurt + the trading agent + whatever else lands on the list,
   versus paying for N separate always-on cloud instances.
5. **Headroom for growing local-ML needs that the Mac shouldn't carry.** Qualume's own
   roadmap already names this explicitly as the reason an N100-class box (not a cheaper
   Raspberry Pi) was chosen — spare CPU/RAM for local Whisper transcription and embedding
   generation as needs grow (§13's hosting-decision discussion). Yogurt's local inference is
   a second, now very concrete instance of exactly that same need, not a hypothetical one.
6. **Remote accessibility without keeping a laptop open or physically present.** Once
   Tailscale (or equivalent) is set up (still not done — flagged open in §13/§16), Dylan can
   check on/administer any of these systems from anywhere, independent of whether the Mac
   itself is open.
7. **One consistent home for all "should just always be running" tooling**, instead of each
   new automation idea defaulting to "runs on my Mac until I notice it stopped." This
   consolidation is itself the value — it turns "did my Mac sleep and kill this" into a
   solved problem once, for everything, rather than a recurring per-project worry.

### 18.3 The FULL mini-PC workload list (not just Qualume — every confirmed use, in order
added, per the `mini-pc-task-tracker` Hermes skill)

1. **Qualume TikTok/Instagram ingestion & polling (24/7)** — residential-IP scraping,
   avoids datacenter-IP anti-bot blocks (Oct 10, 2026).
2. **Qualume's always-on Docker/Postgres/n8n host** — replaces OrbStack (Mac-only
   convenience layer) with native Docker Engine + `docker compose`, removing the
   Mac-sleep/OrbStack-stall dependency (Nov 19, 2026).
3. **Future local-ML compute headroom** — the explicit reason N100 was chosen over a
   Raspberry Pi 5: spare CPU/RAM for local Whisper transcription and embedding generation
   as Qualume's needs grow (Nov 19, 2026).
4. **Dedicated local transcription/dictation node** — originally scoped as OpenWhispr,
   now superseded in practice by Yogurt's richer stack (see §18.1) — full local voice
   dictation, meeting transcription, and ad-hoc audio-file transcription (e.g. TikTok video
   transcripts) without tying up the Mac (Nov 28, 2026; Yogurt entry added Dec 19, 2026).
5. **Trading agent (Alpaca paper trading)** — move the regime-hybrid paper-trading agent's
   daily research/decision cycle off the Mac so its 20-day/30-trade promotion-gate window
   keeps accumulating data unattended even when the Mac is off (Nov 28, 2026).
6. **Job applier** — automated job-application bot/workflow. **Not yet scoped** — platforms,
   qualification logic, and relationship to item 8 below all still need clarifying before
   building.
7. **Ancestry search** — genealogy/family-tree research tool or automation. **Not yet
   scoped at all** — no prior discussion found beyond the confirmed intent to build it here.
8. **Job finder** — automated job/internship-posting discovery. **Not yet scoped**, and
   flagged as likely overlapping with (a) an existing internship/job-posting scanner
   automation already logged separately (Google Sheet + company list + Google/LinkedIn/
   Indeed search, started Oct 17 2026) and (b) item 6 above — needs a clarifying
   conversation before treating these as 2-3 separate builds vs. one.

**Explicit scope note for Muse**: items 6-8 are confirmed INTENDED for this hardware but
have zero design/architecture behind them yet — they shouldn't be treated as "ready to
build," just "known to be headed this way eventually." Qualume (1-3) and the
transcription node (4) are the only items with real, detailed specs behind them right now;
the trading agent (5) has its own separate, detailed skill
(`trading-agent-mvp`) if more detail is needed on it specifically.

### 18.4 Hardware sizing — the real math (from the `local-inference-hardware-planning`
Hermes skill, with a real documented failure case worth internalizing before buying
anything)

**Core rule: GGUF file size ≠ required RAM.** Real usage = model weights + KV cache (10-50%
of model size, scales with context length) + buffers (1-5%) + OS/other apps (1-4GB). Rule
of thumb: **safe RAM ≥ (model file size × 1.5) + 2GB.**

**Swap thrashing is a hard cliff, not a gradual slowdown.** Once (model + KV cache + other
apps) exceeds ~70% of physical RAM, generation speed doesn't degrade gracefully — it falls
off a cliff. A REAL documented incident from this project's own hardware-planning skill:
an M3 MacBook Air with 8GB unified RAM, running a ~5GB Q4_K_M model alongside Chrome (4
tabs) + OrbStack + Claude Helper, hit 73MB free physical RAM / 17.8GB of 18GB swap in use /
load average 72 — and generation dropped from an expected ~40 tok/s to **0.06 tok/s, a
670× slowdown** (354 seconds for 20 tokens). **Lesson, stated plainly in that skill: 8GB is
not a viable baseline for any model 7B+ the moment anything else is also running.**

**Quick reference (quantized model RAM needs, idle vs. with a browser open):**

| Model class | Recommended quant | File size | RAM idle | RAM w/ browser |
|---|---|---|---|---|
| 7B | Q4_K_M | 4.1GB | 7-8GB | 10-11GB |
| 8B | Q4_K_M | 4.6GB | 8-9GB | 11-12GB |
| 14B | Q4_K_M | 8.6GB | 13-14GB | 16-17GB |
| 35B | Q4_K_M | 20.0GB | 30-32GB | not viable on consumer hardware |

**RAM decision tree**: 8GB → 7B Q4_K_M only, close everything else, NOT RECOMMENDED as a
real baseline. 16GB → 7B Q5_K_M or 8B Q4_K_M with a browser open, MINIMUM for serious use.
24GB → 14B Q4_K_M or 8B Q5_K_M comfortably, RECOMMENDED. 32GB+ → 14B Q5_K_M or 35B Q3_K_M,
GOOD.

**Mini PC options actually benchmarked in that skill** (prices/specs as cited there — verify
current pricing before buying): a **Beelink S12 Pro** (i7-1355U, 16GB DDR5, ~$300) handles
7B Q4_K_M at 5-8 tok/s but can't realistically run 14B. A **Mac mini M4** (24GB unified,
~$600) comfortably handles 8B Q5_K_M (15-20 tok/s) and 14B Q4_K_M (8-12 tok/s). An **Intel
NUC 12 Pro** (i7-1360P, 32GB DDR5, ~$800) handles 14B Q5_K_M at 10-15 tok/s. None of these
were cross-checked against the N100 spec already chosen for the mini-PC project (§13/§18.3)
— **this is a real gap Muse should help close**: the N100 is a lower-power/lower-core-count
chip than any of the above x86 options, and its real multi-model-concurrent-workload
capacity (Qualume's Docker/Postgres/n8n stack + Yogurt's 5 local models + whatever a
job-finder/trading-agent adds) has not actually been benchmarked against these tables —
only asserted as "should be fine" in planning discussion. **Recommend validating this with
a real benchmark before committing to final RAM/CPU specs**, not assuming the N100 choice
automatically clears the bar these tables imply for running Yogurt's Gemma-4-E4B tier model
concurrently with everything else.

**No GPU needed for anything currently planned** — Yogurt's models and Qualume's local
embedding work are all CPU-viable at the sizes involved (sub-5B params, heavily quantized);
this only becomes a real question if a future workload wants a 14B+ model at real-time
interactive speed.

### 18.5 Local serving stacks available — llama.cpp vs. vLLM, which applies where

Two different serving stacks are already documented in Hermes skills, solving different
problems — worth being explicit about which one(s) actually apply to this project's real
future needs, since they're easy to conflate:

- **llama.cpp** (`llama-cpp` skill) — the right tool here. CPU-first, GGUF-quantized,
  single-user or light-concurrency, runs well on Apple Silicon AND x86 CPUs without a GPU,
  has a built-in OpenAI-compatible server (`llama-server`) and can pull models directly from
  Hugging Face by repo+quant tag (`llama-server -hf <repo>:<QUANT>`). This is what Yogurt
  already uses under the hood, and what any future mini-PC-hosted LLM work (job finder's
  own reasoning, a local playbook-authoring assistant, etc.) should default to, given the
  CPU-only/no-discrete-GPU hardware already chosen.
- **vLLM** (`serving-llms-vllm` skill) — built for production-scale GPU serving
  (PagedAttention, continuous batching, 100+ req/sec throughput) on NVIDIA/AMD/Intel GPUs.
  **Not a fit for the current hardware plan** (no discrete GPU anywhere in scope) — flagged
  here only so Muse doesn't suggest it by default; it would only become relevant if a future
  decision adds real GPU hardware to the stack, which nothing currently planned requires.

### 18.6 The open-weight model landscape, as of this writing (Dec 2026) — grounded via a
live web check, not assumed from stale training knowledge

A quick live search (Dec 2026) confirms the open-weight landscape has moved fast since
this project's earlier hardware-planning skill was written (which still cites generic
"7B/8B/14B/35B Llama3/Qwen3" class models as its reference point) — worth updating Muse's
mental model with current names, even though the underlying RAM/quantization MATH in
§18.4 is unaffected (quantization arithmetic doesn't change with new model releases):

- **Best-overall local pick cited across multiple current sources**: **Qwen3/3.5/3.6**
  family (Alibaba) — Apache 2.0 licensed (fully permissive commercially), strong reasoning/
  coding/multilingual support, available at sizes from ~8B up through 70B+, which makes it
  the most flexible single family to standardize on across very different hardware (an 8B
  quant fits an 8-16GB box; larger quants target bigger hardware if that's ever added).
- **Best small/edge-tier pick**: **Microsoft Phi-4-mini** (3.8B, MIT licensed, 128K
  context) — explicitly the "best low-resource model" pick in current rankings, relevant if
  the mini PC ever needs to run something smaller/cheaper than even Yogurt's current
  Gemma-4-E4B tier alongside everything else.
- **Google's Gemma family** (what Yogurt already uses, Gemma 4 E4B specifically) — current
  rankings describe **Gemma 4 12B/27B** as the "best laptop-friendly serious model," strong
  multimodal support, 128K context, Apache 2.0 — Yogurt's choice of the Gemma family is
  consistent with what's independently ranked well right now, not an outlier choice.
- **Meta's Llama 4** family — strongest at extremely long context (Llama 4 Scout cited at
  up to 10M tokens) but needs real GPU-class hardware to use that context productively;
  not a fit for this project's CPU-only mini-PC plan at the sizes that would matter.
- **DeepSeek V4** and **GLM-5** (Zhipu AI) — repeatedly cited as the strongest OPEN models
  overall right now, closing most of the gap to closed frontier models on benchmarks — but
  at parameter counts (and in DeepSeek's case, architecture) that assume real multi-GPU
  server hardware, not relevant to anything currently planned for the mini PC.
- **Mistral** (Mistral Small 3.1, Apache 2.0, 128K, multimodal) — repeatedly cited as the
  strongest "enterprise permissive-license" pick; a reasonable alternative to Qwen if
  Dylan ever wants a second local-model family for comparison (Qualume's own
  architecture-tradeoffs discipline of "test both, don't assume one is strictly better" —
  §6 of this doc — applies here too if it's ever worth comparing).
- **Licensing matters for any commercial use** (Qualume IS a commercial project, greenbabe
  is a real business): Qwen, Gemma, Mistral Small, and DeepSeek's models are the
  commonly-cited fully-permissive options (Apache 2.0 / MIT) as of this check; some other
  strong performers (Mistral Large's newest "Mistral Ecosystem Open-Weight License," some
  Kimi/Meta Muse releases) carry attribution or service-offering restrictions worth reading
  closely before using them for anything Qualume-generated-content-adjacent.

**Practical takeaway for Muse/Hermes planning together**: nothing here changes Qualume's
own architecture decision to stay Claude-API-only (plus the one scoped Gemini exception for
video annotation, §4.1) — that's a cloud-API choice made for quality/reliability reasons,
separate from this local-inference discussion. Where local open-weight models DO become
directly relevant to the local-hosting plan: (a) Yogurt already runs one (Gemma 4 E4B) for
free, local summarization; (b) if any future mini-PC workload (job finder, ancestry search,
a local playbook-authoring assistant) wants its own local LLM rather than calling a paid
API, Qwen3-family via llama.cpp at a quant sized per §18.4's tables is the best-supported,
most likely starting point given this project's already-chosen CPU-only hardware path.

### 18.7 What Dylan's own "Data & AI" course covers on this topic — go read it directly,
don't rely on a summary (corrected 2026-12-22, same session)

**Correction note, stated explicitly because it matters**: an earlier version of this
section was written from `~/qualume/Claude outputs/course-overhaul-prompt.md` alone — a
planning BRIEF, not the live course — and it was wrong in a material way (it marked
"generative AI for content pipelines" as `[Missing]`; it's actually built). Rather than
replace one paraphrase with another (which risks losing/distorting detail a second time),
**Muse should read the live repo directly**: `github.com/Dylangagliordi/data-ai-course-bundle`
(public, `main` branch). Specific files worth Muse's direct attention for this
conversation, by exact path (fetch via `raw.githubusercontent.com/Dylangagliordi/
data-ai-course-bundle/main/<path>`):

- `modules/m32-6.html` — generative AI for images/video/voice: how diffusion actually
  works, a per-medium good-at/bad-at table, and a real cost-per-USABLE-asset model.
  **Directly load-bearing for the TikTok-edit-generator conversation** (§20 below).
- `modules/m32-7.html` — generated-media rights/disclosure/platform-risk checklist. Also
  directly load-bearing for §20 — any system remixing winning sounds/formats needs this.
- `modules/m32-4.html` and `modules/m32-5.html` — a fully-built router → SQL-analyst →
  ETL-analyst "data agent" pattern (guardrails enforced in CODE, not the prompt: read-only
  DB user, dry-run-before-apply, named failure modes with a guard for each). This is
  nearly exactly the "ad hoc SQL Analyst sub-agent" Qualume's own
  `learn-engine-idea-sourcing-architecture.md` (§15) proposed and never built — a working
  reference pattern worth reusing rather than re-deriving.
- `topics/local-ai.json` — real but thinner than the brief implied: covers open weights,
  VRAM/memory math, quantization, LoRA, and (deep tier only) post-training/RLHF methods.
  No actual multi-machine "local AI cluster" walkthrough exists despite that phrase
  appearing in the brief — don't expect the course to already contain a setup guide.
- `topics/marketing.json` — a `"content engine"` foundation module already scoped
  (ad metrics, break-even ROAS, cohorts, LTV) — the course's own version of "how do you run
  an AI-assisted content pipeline for a brand," worth checking before building the edit-
  generator's content-engine logic from zero.

Fetching these directly guarantees Muse sees the exact source text, not a second-hand
paraphrase — which matters most for m32-6/m32-7 given how directly they apply to §20.

### 18.8 How all of this intersects with Qualume specifically

To tie this section back to the main doc: Qualume's own local-compute surface area is
currently narrow but real — local `sentence-transformers` embeddings for hook-text (already
running, CPU-only, cheap), and the Voyage API calls for transcript/visual embeddings
(cloud, not local). Nothing in Qualume today actually requires local LLM inference — Write/
Design/annotation are all cloud API calls (Claude, Gemini) by deliberate choice (quality
over cost at today's volume). **The place local open-weight models could plausibly enter
Qualume's own roadmap** (not committed, worth flagging as a real option for the Muse+Hermes
planning session): the planned-but-unbuilt "ad hoc SQL Analyst sub-agent" and "feature
discovery" sub-steps (§15) are exactly the kind of frequent, cheap, structured-output-heavy
calls that a local Qwen3-class model via llama.cpp could plausibly handle instead of a paid
Claude call, IF the mini PC has the spare cycles — but this is speculative, not scoped, and
shouldn't be built before the much more load-bearing open items (annotation backlog,
predictor accuracy, the 100%-manual generation step) are addressed first.

---

## 19. HANDOFF TO MUSE — what happens next

Per Dylan's plan: this document goes to Muse alongside a companion document Muse will
produce describing everything already planned/discussed on the Hermes+Muse side for local
hosting. Once both documents exist, the explicit next steps are:
1. Hermes and Muse cross-reference both documents, reconcile any conflicts (the Raspberry
   Pi vs. N100 hosting-decision conflict flagged in §13 is the clearest known example —
   there may be others once Muse's own document is available).
2. Jointly produce a concrete, step-by-step local-machine setup guide — covering hardware
   acquisition, OS install, Docker Engine setup, migrating Qualume's `docker-compose.yml`/
   `.env`/secrets, re-pointing n8n's schedule, deploying Yogurt (or its underlying model
   stack) to the new box, and setting up the remaining unaddressed infra gaps (remote
   access, automated backups, health monitoring) called out in §13/§16.
3. Walk Dylan through executing that guide together, rather than handing him a plan to
   execute alone — this mirrors the same "deliver validated manual output first, automate
   after confidence gained" approach already used throughout Qualume itself.

---

*End of document. This is a point-in-time compilation (2026-12-22) of real project state
pulled directly from primary sources — plans, code, migrations, session logs, and skills —
not from memory or assumption. The canonical LIVING documents for anyone continuing this
project are still `~/qualume/plans/roadmap-master.md` (task tracker) and
`~/qualume/docs/session-context.md` (dated session log, read the TOP entry first) — this
file is a snapshot/briefing derived from them for Muse's benefit, not a replacement for
them.*
