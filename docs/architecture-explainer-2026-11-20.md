# Qualume: Accurate Architecture Explainer (as of 2026-11-20)

This is a corrected, code-verified version of the "Phase 1-7" pitch. It keeps the
good narrative structure but fixes claims that don't match what's actually built,
and adds the statistical methods the pitch skipped entirely (Benjamini-Hochberg
correction, the mining/clustering split, anomaly detection, performance tiering,
the ensemble predictor, and its real held-out accuracy).

Sources verified directly: `src/qualume/learn/*.py`, `src/qualume/graphs/*.py`,
`src/qualume/eval/*.py`, `src/qualume/db/*.py`, `spikes/001-fusion-embedding-
clustering/README.md`, `docs/session-context.md`, and the `qualume-pipeline-
orchestration` / `qualume-architecture-tradeoffs` / `qualume-clustering-
supervised-learning-workflow` / `qualume-langgraph-agents` skill references.

## The one-sentence correction up front

The pitch describes one continuous pipeline. The real system is **three automated
loops feeding a database, plus one entirely manual loop that turns that database
into content** — and as of the last verified session, the automated loops'
scheduler (n8n) has all workflows deactivated pending your approval, so right now
none of it is running unattended. This isn't a flaw to hide; it's the honest
current state, and it's arguably the most interesting fact about the system's
actual maturity.

---

## Phase 1 — Collect

Tools: n8n (scheduler, currently deactivated), yt-dlp, Python

Same as the pitch: n8n is meant to fire a Python script on a cadence. That script
calls `yt-dlp`, which mimics a browser, finds the real video stream URL for each
TikTok account on the watchlist, and downloads the file plus metadata (caption,
account, post date) to `data/raw_videos/`.

Correction: this stage (poll + download) has been intentionally PAUSED since
Nov 1 via an env flag (`QUALUME_PAUSE_INGESTION=true`) — downloads were
outrunning annotation's ability to process them, so new collection was stopped
until the backlog drains. As of the last verified count: **21,885 videos
downloaded, only ~3,800 (17%) annotated.** Collection is not the bottleneck here;
annotation throughput is.

## Phase 1 → 2 — The handoff

Unchanged from the pitch. The script reads the new video file as raw bytes
(`open("video.mp4", "rb")`), builds a message (video bytes + a text prompt), and
hands it to the annotation stage.

## Phase 2 — Annotate

Tools: Gemini (video-only), LangChain, Pydantic

Correction on scope: this project is **Claude-only everywhere except this one
stage**. Gemini is used specifically and only for `gemini_watcher.py`'s video
annotation, because Gemini has native audio+video understanding and Claude at
the time did not. That's a deliberate, scoped exception, not "we use two AI
providers throughout."

LangChain's real role here (verified by reading `pick_llm.py` and every call
site) is smaller than the pitch implies — it is NOT a general "connector layer"
doing heavy lifting everywhere. Its actual value:
- `pick_llm(tier)` — a thin router that returns a configured Gemini or Anthropic
  model object depending on a `low`/`medium`/`high` tier string.
- `.with_structured_output(PydanticModel)` — a real convenience: Gemini and
  Claude expose structured-output differently under the hood, and this call
  abstracts that difference away.
- `.text` property — abstracts over the fact that Claude returns a plain string
  and Gemini returns a list of content blocks. A real bug (`.content` vs
  `.text`) was caught specifically because of this abstraction.
Everything else heavy (DB queries, Voyage embedding calls, HDBSCAN, yt-dlp) is a
direct library call, not LangChain.

Pydantic's role matches the pitch exactly: Gemini's raw text response is forced
into a typed contract (`src/qualume/models/contracts.py`). Missing field or wrong
type → the pipeline fails loud immediately rather than passing bad data downstream.

## Phase 3 — Store

Tools: Postgres 17, Docker (via OrbStack on macOS)

Matches the pitch. Two real, enforced design rules, confirmed in `CLAUDE.md` and
the schema:
1. Owned content (`content_items`, `creative_dna`) and external/scraped content
   (`external_content_items`, `external_performance_snapshots`) are structurally
   separate tables — never conflated, different trust levels.
2. Performance data is append-only: every poll inserts a NEW snapshot row, never
   updates an old one. Full time-series preserved, not just "current value."

One infra correction: OrbStack is not Docker — it's the macOS hypervisor that
*runs* Docker's engine. Docker Compose is the layer defining what containers
exist (Postgres, n8n). n8n is a third, separate layer on top — a scheduler
running *inside* a container, and it's the one that's currently fully
deactivated. All three layers being "up" is necessary but not sufficient for
anything to run automatically; a specific n8n workflow also has to be toggled
Active.

## Phase 4 — Mine & Cluster (the real statistical core)

This is where the pitch compresses the most ground. In reality there are TWO
independent statistical approaches running in parallel, not one:

### 4a. Declared-taxonomy mining (hypothesis-driven, not embedding-based)

For a fixed allow-list of known annotation fields (`hook_type`, `format_tag`,
`cta_type`, `caption_style`, `tone_category`, `voice_delivery_style`,
`pacing_qualitative`, `delivery_mode`, plus boolean copy-technique flags and
array/nested DNA fields), the system asks: "do videos WITH this value perform
differently than videos WITHOUT it?"

Statistical method: **Mann-Whitney U test** (non-parametric — makes no normality
assumption, appropriate for a skewed performance-ratio metric with a small real
sample), comparing the group with the attribute vs. the group without it, on each
video's `ratio_to_median` (see Phase 4c below for what that is). Minimum group
size of 5 on both sides before a test even runs.

Critical method the pitch never mentions: **Benjamini-Hochberg false discovery
rate correction.** A single mining pass tests ~50 features at once. At a flat
p<0.05 per test, 50 independent tests would produce 2-3 "significant" findings
from pure chance alone — this isn't hypothetical, it's exactly the shape of a
real bug this project caught earlier (22/49 "significant" findings, implausibly
high, traced to a pseudo-replication bug). BH correction doesn't ask "did this
one test clear 5%?" — it asks "is this p-value small enough GIVEN how many tests
ran in the same batch?" Every mining/clustering pass in production runs its raw
p-values through BH before anything is reported as a real finding.

**Pooled cross-niche exception** (Nov 14 addition): mining is normally
mandatory niche-scoped (see 4e below) — but the pooled version is safe here
specifically because the target itself (`ratio_to_median`) is already
account-relative BEFORE niche enters the picture, so pooling the significance
test doesn't reintroduce a cross-niche apples-to-oranges problem. Real production
result from this: out of 413 pooled tests, exactly ONE survived BH correction —
`cta_type='link_in_bio'` videos underperform their account's own median by ~17%
(p=2.6e-06), broadly across 47 niches, not concentrated in one. This was
invisible to per-niche mining because most niches had too few `link_in_bio`
videos individually to reach significance — pooling gave it statistical power
per-niche mining couldn't.

### 4b. Unbiased embedding-based discovery (what the pitch calls "Cluster")

This is the part the pitch describes, and it matches reasonably well, with
one real upgrade it's missing. For each video:
1. **Transcript embedding**: hook/topic/format text → Voyage `voyage-3.5` →
   1024-dim vector. Free tier.
2. **Visual embedding**: raw video frames → Voyage `voyage-multimodal-3.5` →
   1024-dim vector. Paid ($0.60/billion pixels after a 150B/month free tier).
Both are stored independently in Postgres, joined back to the source row by
content item ID.

Clustering: **HDBSCAN**, not k-means, chosen specifically because it doesn't
require picking a cluster count upfront and because it labels genuine outliers
as noise (-1) instead of forcing every point into some cluster — fabricating
structure that isn't there would be worse than finding fewer, more honest
clusters.

The real upgrade the pitch misses: as of Nov 11, clustering doesn't run HDBSCAN
on raw embeddings anymore. It runs **supervised UMAP first** —
`umap.UMAP(n_components=5).fit_transform(vectors, y=performance_ratios)` — which
warps the embedding space using each video's already-known performance ratio
BEFORE HDBSCAN ever sees it. Videos that share a trait which *consistently*
correlates with performance get pulled together; videos whose shared trait has
erratic performance get pushed apart. HDBSCAN then clusters this warped space.
The pitch's "cluster then test for performance difference" describes the OLDER
(pre-Nov-11) design — current production folds performance signal in earlier.

After clustering, each resulting group is still validated the same way: Mann-
Whitney U comparing in-cluster vs. outside-cluster `ratio_to_median`, same
BH-correction discipline as the mining pass.

### 4c. What "performance" actually means here (the baseline)

Every statistical test above operates on one number per video:
`ratio_to_median = this_video's_views / this_account's_own_median_views`.
Computed fresh per account from ALL of that account's snapshotted videos (not
cached — recomputed at test time so it can never silently go stale). This is
the account-relative normalization both the pitch and the real code insist on:
a 2K-follower account's "good" video and a 5M-follower account's "good" video
are judged against their own respective baselines, never against each other's
raw view counts.

### 4d. The fusion experiment (matches the pitch closely — verified, real)

Real spike (`spikes/001-fusion-embedding-clustering/`), 70 videos with both
transcript and visual embeddings, HDBSCAN at `min_cluster_size=5` run three ways:

| Approach   | clusters found | significant (p<0.05) |
|------------|-----------------|------------------------|
| transcript only | 4 | 3 |
| visual only | 2 | 0 |
| fused (concat, 2048-dim) | 2 | 0 |

Verdict: INVALIDATED. Fusion was worse than either standalone signal, not just
worse than the stronger one — concatenating a weak signal (visual, at this
volume) onto a strong one (transcript) diluted the strong one rather than adding
to it. A separate, larger visual-only run (369 videos) DID find 2 significant
clusters, confirming visual signal is real, just needs more volume to surface
on its own. Decision: keep both pipelines separate; revisit fusion only once
visual clustering is independently reliable, and try a weighted combination
(scaled by each signal's own recent standalone performance) rather than flat
concatenation if it's revisited.

### 4e. Two more unsupervised methods the pitch never mentions

- **IsolationForest anomaly detection** (niche-scoped, mandatory): flags
  multivariate statistical outliers across reach/engagement/likes/comments/
  shares together, with no prior hypothesis needed — genuinely different job
  from the hypothesis-driven mining above.
- **KMeans performance tiering** (niche-scoped, forced k=2-3): buckets videos
  into ordinal top/avg/low performance bands for dashboard-style reporting.
  Different job from HDBSCAN's open-ended structural discovery — this is a
  fixed-size ranked summary, not discovery.

### 4f. The niche-scoping rule governing all of 4a-4e

Mining, clustering, anomaly detection, and performance tiering all produce
**comparative claims** ("this hook type does better," "this video is an
outlier") — and a comparison is only meaningful within a peer group. All four
are therefore mandatorily niche-scoped (run separately per niche), with the
one exception in 4a (pooled mining is safe only because the target is already
account-relativized before niche enters the picture).

## Phase 5 — Predict (a different job from mining/clustering, not mentioned in the pitch at all)

Tools: scikit-learn (RandomForestRegressor + GradientBoostingRegressor +
MLPRegressor), pooled across niches

This is a genuinely separate statistical job from everything in Phase 4.
Mining/clustering answer "is X associated with Y" (interpretable, p-value
attached). Prediction answers "how well will THIS specific draft do" — a raw
forecast, not a hypothesis test.

Architecture: unlike mining/clustering, the predictor is **pooled across all
niches, with niche itself as one more categorical input feature** — not
niche-scoped. This is deliberate and justified differently than 4f: the
target (`ratio_to_median`) is already account-relative before niche enters the
picture, so RandomForest's own splits can learn real niche-specific
interactions natively, instead of every niche being stuck with its own tiny,
separately-trained, data-starved model (most niches individually sit well
under the 50-row floor needed to train anything).

Feature vector merges three independently-optional embedding blocks (each
None-safe if that embedding doesn't exist for a given video yet) plus
engineered/categorical features:
- hook-text embeddings (sentence-transformers, fit live, not Voyage)
- transcript embeddings (reads the already-computed Voyage vectors from 4b)
- visual embeddings (same, reads the already-computed Voyage vectors)
Every embedding feature surfaced in feature-importance output is given a
human-readable interpretation (keyword contrast for text-based axes, shot-
metadata contrast for the visual axis) — never an opaque numbered PCA
component.

Three models trained on the identical feature matrix, treated as independent
second opinions rather than one model replacing another — agreement across
RF/GB/MLP on what matters is corroborating signal; disagreement is flagged
for a human to look at, not silently averaged away.

**The honest, important finding the pitch is missing entirely**: as of the
last verified training run (3,663 rows, 58 niches), a real leak-safe 80/20
train/test split was added and the held-out numbers are:
```
held_out_r2:  rf=-0.048, gb=-0.051, mlp=0.002, ensemble=-0.010
```
Near-zero or negative R² means the model currently predicts **no better than
always guessing the training-set mean** — despite feature importances looking
sensible on their face (hook-text embedding ~24%, niche ~19%). This was true
before the validation code existed too; nobody had checked. It's a real,
current finding about this feature set/target combination at this data
volume, not a bug in the validation itself (the same split recovers R²>0.3 on
a clean synthetic injected signal in testing, so the measurement method is
sound). Until this improves, any "predicted score" this model produces should
be read as exploratory, not a reliable forecast.

## Phase 6 — Generate

Tools: Claude, LangGraph, versioned playbook

The real LangGraph Write engine (`graphs/write_ig_static.py`) is a fixed node
sequence, not a loose "pulls cluster patterns and builds a prompt" description:

```
load_playbook -> ideate_angles -> generate_variants -> self_critique
                                                          |      ^
                             (route_after_critique)       |      |
                                                          v      |
                              finalize <---- or ---- regenerate_failed
```

Correction on what actually feeds the prompt: in the current build, the Write
engine's instructions come from a **versioned playbook rubric** — a
human-authored, versioned set of rules about what good Greenbabe content looks
like (hooks/format/social-proof/claims sections) — not a live, automatic pull
of the latest cluster/mining insights from Postgres. The bridge the pitch
implies ("LangGraph pulls the top-performing cluster patterns ... builds a
prompt for Claude") is a planned mechanism (a four-agent LangGraph supervisor —
Data Engineer / General Marketing Analyst / Greenbabe Analyst / PM — that reads
`insights_external` and writes dated "hypothesis journal" briefs), not yet the
live automatic feed this phrasing suggests. Right now that bridge is manual by
design: the Analyst's output is a brief, a human decides whether to act on it,
creates the content by hand if so, and logs the real outcome back after 7+ days
— the system is deliberately NOT auto-executing insights into content yet.

Model tiering is real and matches "Claude only" from `CLAUDE.md`: `pick_llm
("medium")` (Sonnet-tier) for angle ideation and copy generation,
`pick_llm("low")` (Haiku-tier) for the cheap self-critique pass. Prompts are
versioned (`PROMPT_VERSION`, `RETRY_PROMPT_VERSION`, `CRITIQUE_PROMPT_VERSION`
constants) and every judged attempt — pass or fail — is appended to a JSONL log
so retry-loop benefit can be measured, not assumed.

## Phase 7 — Eval Gate

Tools: Claude, LangGraph, playbook, brief facts

This matches the pitch's spirit closely but it's not a separate second graph —
it's the `self_critique` node inside the SAME Write graph above, using the cheap
Claude tier as judge. Two things the pitch doesn't mention:
1. The judge is given the campaign brief's actual facts as reference data (not
   instructions) specifically so it can check CLAIMS, not just vibe/tone — an
   earlier version of this judge passed invented statistics and fabricated
   product features because it was only checking tone against the rubric.
2. When the playbook's `claims` rule is active, ANY unsupported claim the judge
   lists rejects the variant automatically, even if the judge's own `passes`
   field said true — a deterministic override on top of the LLM's judgment, not
   a pure LLM vote.
Failed variants get regenerated (same angle, judge's notes injected as feedback)
up to a hard ceiling of 3 judged attempts; anything still failing after that is
dropped and never reaches Design. A separate, deterministic golden-set harness
(`eval/harness.py`, must_include/must_avoid string checks) exists too, but it's
a prompt-validation tool for iterating on prompts offline, not the live runtime
gate.

## Phase 8 — Render

Tools: Pillow

Matches the pitch closely. `select_template -> place_headline_and_body ->
brand_consistency_check -> render_png`, deterministic by design (same input
always produces the same output — tested directly), zero API cost, no
image-gen model involved. `brand_consistency_check` is a minimal automated
sanity check (correct canvas size, not a single flat color meaning nothing was
actually drawn) — not yet a real brand-kit check, since there isn't a formal
brand kit encoded yet.

One real step after render the pitch never mentions: a **scoring step**
immediately after Design runs the Phase 5 predictor (if a trained model exists)
against the finished variant and writes a `predicted_score` onto the
`content_items` row. This is **observational only** — it does not gate
publishing and does not auto-reject low-scoring variants. Given Phase 5's honest
near-zero held-out accuracy right now, that's the right call.

## The structural truth the pitch's "one line" summary hides

Three loops run (or are meant to run) unattended, scheduled via n8n:
- **Annotation cycle** (~20 min cadence): poll → download → annotate (Gemini,
  paid) → classify. Currently poll/download paused; annotation is the real
  bottleneck (17% coverage of 21,885 downloaded videos).
- **Discovery cycle** (~7 min cadence, per-niche): the entire Phase 4 (mining +
  embedding + clustering + anomaly detection + tiering).
- **Training cycle** (~4 hr cadence): the entire Phase 5 predictor retrain.

Generation → Eval Gate → Render → Score (Phases 6-8, `run_batch.py`) is **not
wired into any of the above.** It is not in `server.py`'s routes, not in
`orchestrate.py`, not in any n8n workflow. A human has to remember to run it by
hand. The three automated loops exist entirely to inform a step that currently
requires a human to trigger. And as of the last verified check, all n8n
workflows are deactivated pending your explicit approval to reactivate them —
so right now, none of the three automated loops are actually running either;
everything in this system currently runs only when someone runs a script by
hand.

---

## Full statistical/ML method inventory (everything used, by phase)

| Phase | Method | Library | Job | Niche-scoped? |
|---|---|---|---|---|
| 4a | Mann-Whitney U test | scipy.stats | declared-taxonomy mining (hook_type, cta_type, etc. vs performance) | Yes (pooled exception when target pre-relativized) |
| 4a | Benjamini-Hochberg FDR correction | custom | control false-discovery rate across a batch of ~50-400+ tests | applies within each batch |
| 4b | Supervised UMAP (dim reduction, y-informed) | umap-learn | warp embedding space toward performance-predictive structure before clustering | Yes |
| 4b | HDBSCAN | scikit-learn | unsupervised structural clustering on embeddings | Yes |
| 4b | Mann-Whitney U test | scipy.stats | validate each cluster's performance difference | Yes |
| 4c | Median / ratio-to-median | plain SQL percentile_cont | account-relative performance baseline, the target for every test above | per-account by construction |
| 4e | IsolationForest | scikit-learn | unsupervised multivariate anomaly/outlier flagging | Yes |
| 4e | KMeans (k=2-3) | scikit-learn | ordinal performance-tier bucketing for dashboards | Yes |
| 5 | RandomForestRegressor | scikit-learn | primary performance predictor | No — pooled w/ niche as feature |
| 5 | GradientBoostingRegressor | scikit-learn | second-opinion predictor, same feature matrix | No — pooled |
| 5 | MLPRegressor | scikit-learn | third-opinion predictor (weakest at this data scale, still independent) | No — pooled |
| 5 | 80/20 train/test split + R²/MAE | scikit-learn | honest held-out accuracy measurement (real finding: ~0 right now) | n/a |
| 6/7 | LLM-as-judge (Claude, structured output) | langchain-anthropic | self-critique eval gate, pass/fail + unsupported-claims extraction | n/a |

## Where the real doc lives

This file: `~/qualume/docs/architecture-explainer-2026-11-20.md`. Project-level
living docs for ongoing status: `~/qualume/docs/session-context.md` (read the
TOP entry first, newest-first log) and `~/qualume/plans/roadmap-master.md`.
