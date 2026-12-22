
# HERMES → MUSE — FULL KNOWLEDGE COMPILATION (2026-12-22)

**What this is.** Dylan asked me (Hermes) to compile everything I know — from direct
project work, installed Hermes skills, and verified live research — into one document to
hand to Muse, so Muse and I start the TikTok-edit-generator design conversation from the
same factual floor instead of two partial pictures. This is NOT a plan for the new system
— Dylan was explicit that the plan itself should come from first principles once both
sides' knowledge is pooled. This is the raw material: what's actually built, what's
actually true about local AI/hardware, what tooling already exists in this environment,
and my own early read of how the pieces might fit — clearly marked as a hypothesis, not a
decision.

**Architecture decision already made this session (confirmed directly by Dylan, not
assumed):** the TikTok-edit-generator system Muse described is a **new, separate system —
its own repo, its own database — but hosted on the SAME local machine as Qualume once that
machine exists.** It is explicitly NOT a Qualume module, and NOT a separate cloud VM
split from Hermes's own local presence — Muse's two prompts floated a VM+Tailscale split
with Muse running remotely and Hermes running on the local PC; Dylan has not confirmed that
specific split as final, only confirmed "new system, same box" as the hosting answer. Keep
these as two separate open questions when reasoning about this: (1) new-system-vs-Qualume-
module is SETTLED (new system, same machine); (2) exactly how Muse and Hermes talk to each
other post-setup (Tailscale, shared MCP, something else) is NOT yet settled — treat Muse's
VM framing as a proposal to evaluate, not a confirmed design.

**Primary sources, for Muse to read directly rather than rely on this doc alone**: Qualume's
full codebase/plans/docs are public at `github.com/Dylangagliordi/content-engine` (confirmed
public this session, confirmed pushed — including this doc's companion,
`qualume-full-architecture-overview-for-muse-2026-12-22.md`, and this doc itself, both in
`docs/`). Dylan's course is public at `github.com/Dylangagliordi/data-ai-course-bundle`.
Per Dylan's explicit instruction this session ("don't condense anything... leave out the
part Muse could see itself on GitHub"), the companion Qualume doc's course-coverage section
(§18.7) was rewritten to point at exact file paths rather than re-paraphrase them, since an
earlier paraphrase was found to contain a real error (sourced from a stale planning brief,
not the live repo). This doc (Part C) still lists Hermes-skill tooling details directly
(reddrix, yt-dlp/social-video-metrics) because those live ONLY in Hermes's skill store, not
in any repo Muse could otherwise read — same asymmetric-retention logic as the companion
doc's §few-exclusive skill references.

---

## PART A — QUALUME, CONDENSED (full detail is a separate 88KB doc, this is the floor)

Full detail: `~/qualume/docs/qualume-full-architecture-overview-for-muse-2026-12-22.md`
(already being sent to Muse separately per Dylan's plan). Condensed here so this doc stands
alone for anyone who hasn't read that one yet:

- **What it is**: an AI content-creation + learning engine for a real Instagram account
  ("greenbabe"). Four pillars: READ (ingest TikTok/competitor content + eventually owned
  performance), LEARN (annotate → mine/cluster → tier insights), WRITE (LangGraph-driven
  copy generation from a playbook), DESIGN (Pillow-rendered static image assets).
- **Real, honest state**: the learning loops (ingest/annotate/mine/cluster/predict) are
  real, tested, and have produced real statistical findings against real TikTok data. The
  actual content-GENERATION step is 100% manual, never automated. Zero pieces of owned
  content have ever been published. As of this session, the entire Docker/Postgres/n8n
  stack is NOT RUNNING (OrbStack confirmed down).
- **A real, concrete cautionary incident worth internalizing before designing the new
  system's niche/account-scoping**: when Qualume's watchlist grew from 2→114 accounts
  across 10+ niches, BOTH mining and transcript clustering collapsed to zero findings —
  transcript clustering specifically went from 3 significant clusters at n=70 (homogeneous,
  2 accounts) to 0 significant clusters at n=565 (pooled across 6+ niches), with 81% of
  videos collapsing into one undifferentiated blob (p=0.54, pure noise). Root cause
  confirmed: pooling heterogeneous content lets topic/niche vocabulary dominate the
  embedding space over structural patterns (hook type, pacing) — adding MORE data made this
  WORSE, not better, because confidence in niche-based clusters increased, not confidence in
  cross-niche structural patterns. The fix was per-niche-scoped mining/clustering (now
  the permanent architecture, see §6). Visual embeddings, notably, did NOT suffer this
  problem — a 248-video cross-niche visual cluster stayed significant (p=0.001) even pooled,
  because visual aesthetics (lighting, composition) are more universal across content
  domains than transcript/narrative structure. **Direct implication for the TikTok-edit-
  generator**: if "winning edit" or "winning sound" discovery ever pools across niches
  before structure is understood, expect the same collapse — scope by niche/content-type
  first, prove signal exists, only then consider deliberate, tested pooling (see the
  pooled-mining-safety methodology in §15.2).
- **The TikTok ingestion lane that already works, specifically**: `yt-dlp`, no login
  required, confirmed live against real TikTok accounts — per-account polling AND
  playlist-style profile/hashtag bulk pulls (`extract_flat` mode returns every video
  id/url on a profile without opening each one; a full per-video pass afterward gets real
  metrics). ~21,885 videos downloaded this way to date, ~17% annotated (Gemini-based video
  annotation — the real bottleneck, not ingestion). This exact mechanism is the most
  directly reusable piece for a TikTok-edit-tracking system — see Part D.
- **What's explicitly NOT built in Qualume that the edit-generator idea will also need**:
  sound/audio-track-level tracking (Qualume's `external_content_items` stores an audio
  track NAME as metadata but has no sound-ID/sound-popularity tracking mechanism at all —
  this is a real gap, not something to assume exists), hashtag/trend-page polling (designed,
  confirmed technically possible via the same yt-dlp playlist mechanism, never actually
  built), and any video-EDITING/assembly capability (Design engine today only renders
  static Pillow images — there is zero video-assembly code anywhere in the codebase).
- **The data-model discipline worth carrying over** (proven out over months of real use,
  not theoretical): owned vs. external content structurally separate tables, never
  conflated; performance data append-only (never UPDATE, always INSERT a new snapshot);
  every mined "insight" tiered `proposed → testing → accepted → retired` with a minimum
  sample size/significance bar before it's trusted; Benjamini-Hochberg correction whenever
  testing many features/attributes at once (a real bug once produced 22/49 false
  "significant" findings before this was added — worth building this discipline in from
  day one for the new system rather than relearning it the hard way).
- **Statistical methods proven to work on exactly this kind of data** (TikTok-video-level
  creative attributes vs. performance): Mann-Whitney U test (non-parametric, handles skewed
  view-count ratios, small samples) for "does trait X correlate with performance," HDBSCAN
  (not k-means — labels genuine outliers as noise instead of forcing structure) for
  open-ended discovery of what groups of videos share, supervised UMAP (fold the
  performance signal into the embedding BEFORE clustering) as a real upgrade that improved
  cluster quality. All niche/peer-group-scoped — a "this edit style is winning" claim only
  makes sense within a comparable peer group (same niche, or same sound, or same account
  tier), exactly the same reasoning that governs Qualume's "niche-scoping rule."
- **A real, cautionary finding worth internalizing before building ANY predictive model for
  the new system**: Qualume's own performance-prediction model (RandomForest/
  GradientBoosting/MLP predicting how well a new draft will do) was never accuracy-checked
  for months, and when it finally was (an honest 80/20 held-out split), its real accuracy
  was ~0 — no better than guessing the average. The lesson: build the held-out validation
  FIRST, alongside the model, not after — and report accuracy honestly even if it's bad.

---

## PART B — LOCAL AI / LOCAL-INFERENCE, FULL KNOWLEDGE (from Hermes skills + verified
live research this session)

### B.1 Hardware sizing — the real math

**Core rule: GGUF file size ≠ required RAM.** Real usage = model weights + KV cache (10-50%
of model size, scales with context length) + buffers (1-5%) + OS/other apps (1-4GB).
**Rule of thumb: safe RAM ≥ (model file size × 1.5) + 2GB.**

**Swap thrashing is a cliff, not a slope.** Once (model + KV cache + other apps) exceeds
~70% of physical RAM, generation speed doesn't degrade gracefully — it collapses. REAL
documented incident: an M3 MacBook Air, 8GB unified RAM, running a ~5GB Q4_K_M model
alongside Chrome+OrbStack+Claude Helper, hit 73MB free RAM / 17.8GB of 18GB swap used /
load average 72 — generation dropped from an expected ~40 tok/s to **0.06 tok/s, a 670×
slowdown**. **8GB is not a viable baseline for any 7B+ model the moment anything else is
also running.**

**Quick reference table (quantized model RAM needs):**

| Model class | Recommended quant | File size | RAM idle | RAM w/ browser open |
|---|---|---|---|---|
| 7B | Q4_K_M | 4.1GB | 7-8GB | 10-11GB |
| 8B | Q4_K_M | 4.6GB | 8-9GB | 11-12GB |
| 14B | Q4_K_M | 8.6GB | 13-14GB | 16-17GB |
| 35B | Q4_K_M | 20.0GB | 30-32GB | not viable on consumer HW |

**RAM decision tree**: 8GB → 7B Q4_K_M only, everything else closed, NOT a real baseline.
16GB → 7B Q5_K_M or 8B Q4_K_M with a browser, MINIMUM for serious use. 24GB → 14B Q4_K_M
or 8B Q5_K_M comfortably, RECOMMENDED. 32GB+ → 14B Q5_K_M or 35B Q3_K_M, GOOD.

**Benchmarked mini PC options** (specs/prices as last checked, verify current pricing):
Beelink S12 Pro (i7-1355U, 16GB DDR5, ~$300) → 7B Q4_K_M at 5-8 tok/s, can't realistically
run 14B. Mac mini M4 (24GB unified, ~$600) → 8B Q5_K_M at 15-20 tok/s, 14B Q4_K_M at
8-12 tok/s. Intel NUC 12 Pro (i7-1360P, 32GB DDR5, ~$800) → 14B Q5_K_M at 10-15 tok/s.
**The N100 spec already chosen for Dylan's planned mini PC has NOT been cross-benchmarked
against any of these tables** — it's a lower-power/lower-core-count chip than all three
above, and its real capacity to run Qualume's Docker/Postgres/n8n stack + Yogurt's 5 local
models (see B.4) + whatever the new TikTok-edit system needs, all concurrently, is
currently ASSERTED in planning discussion, not benchmarked. Flagging this as a real open
risk for Muse to weigh in on, not a settled fact.

**No GPU needed for anything currently scoped** across any project (Qualume, Yogurt, the
mini-PC plan) — everything in scope so far is sub-5B-param, heavily quantized, CPU-viable.
A GPU only becomes relevant if a future decision wants a 14B+ model at real-time
interactive speed.

### B.2 Serving stacks: llama.cpp vs vLLM

- **llama.cpp** — the right tool for this project's hardware reality. CPU-first,
  GGUF-quantized, runs on Apple Silicon AND x86 CPUs with no GPU required, built-in
  OpenAI-compatible server (`llama-server`), can pull models directly from Hugging Face by
  repo+quant tag (`llama-server -hf <repo>:<QUANT>`). This is what Yogurt already uses
  under the hood.
- **vLLM** — built for production GPU serving (PagedAttention, continuous batching,
  100+ req/sec). **Not a fit for anything currently planned** — no discrete GPU anywhere in
  scope across Qualume, Yogurt, or the mini-PC plan. Only becomes relevant if a future
  decision adds real GPU hardware.

### B.3 Current open-weight model landscape (live-checked Dec 2026, not from stale
training knowledge)

- **Qwen3/3.5/3.6 family (Alibaba)** — repeatedly cited as the single best overall local
  pick right now. **Apache 2.0** (fully permissive commercially — matters, since both
  Qualume/greenbabe and a TikTok-content business are commercial uses). Strong reasoning/
  coding/multilingual, available from ~8B through 70B+ — the most flexible single family to
  standardize on across very different hardware.
- **Microsoft Phi-4-mini** — 3.8B, **MIT licensed**, 128K context — the "best low-resource"
  pick, relevant for anything needing to run alongside a lot of other concurrent local load.
- **Google Gemma 4** (what Yogurt already runs, specifically the E4B tier) — Apache 2.0,
  128K context, multimodal, cited as the "best laptop-friendly serious model" in current
  rankings — Yogurt's choice is independently well-supported, not an outlier.
- **Meta Llama 4** (Scout, up to 10M token context) — needs real GPU-class hardware to use
  that context productively; not a fit for CPU-only mini-PC plans.
- **DeepSeek V4 / GLM-5 (Zhipu)** — cited as the strongest OPEN models overall, closing
  most of the gap to closed frontier models — but assume real multi-GPU server hardware;
  not relevant to anything currently scoped for local hardware here.
- **Mistral Small 3.1** — Apache 2.0, 128K, multimodal — the other commonly-cited
  "enterprise permissive license" pick, a reasonable second family to compare against Qwen.
- **Licensing is a real commercial consideration, not pedantry**: Qwen/Gemma/Mistral
  Small/DeepSeek are the commonly-cited fully-permissive (Apache 2.0/MIT) options as of
  this check. Some strong performers (Mistral Large's newest license, some Kimi/Meta "Muse"
  releases) carry attribution or service-offering restrictions worth reading closely before
  using for anything that touches commercial content generation.

### B.4 Abliterated / uncensored / fine-tuned model variants — what's actually out there

"Abliterated" models have refusal behavior surgically removed at the WEIGHT level (not a
system prompt jailbreak — the actual activation directions responsible for refusal are
identified and ablated from the model). Same RAM/hardware requirements as their base model
— abliteration doesn't change parameter count or quantization math. Discovery pattern:
Hugging Face search `?search=abliterated&apps=llama.cpp`; a well-known community source is
`mradermacher`'s repos (e.g. `mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF`). Before
downloading any specific one: check the repo's file tree API for which quantizations
actually exist, confirm a Q4_K_M or Q3_K_M variant is present (smaller download), and size
it with the same RAM tables as the base model.

**The broader landscape of "restriction baked in or not" worth naming explicitly for
Muse**, since Dylan asked specifically about this spectrum:
- **Base/instruct models as released by the lab** (Qwen3-Instruct, Gemma-4-it, Llama-4-
  Instruct, etc.) — carry whatever safety/refusal tuning the lab applied during
  post-training (RLHF-style alignment). This is the "restrictions baked in" end.
- **Abliterated variants** — community-produced, refusal-ablated versions of the SAME
  base weights, widely available on Hugging Face for most popular open families. Not
  official, not lab-endorsed, but a real and common category.
- **Fine-tunes for a specific behavior/domain** — distinct from abliteration; a fine-tune
  adjusts the model toward a narrower task/style (e.g., a roleplay-tuned Mistral variant, a
  coding-specialized Qwen variant) and may or may not also be abliterated — these are
  independent axes, not the same thing.
- **"Clean" / no-special-treatment base models** — some open releases (notably some
  DeepSeek and GLM releases, per current community discussion) ship with comparatively
  lighter refusal tuning out of the box relative to Western-lab instruct releases, without
  being formally "abliterated" — this is a real, observed pattern in the current
  landscape, not a guarantee about any specific release; verify per-model, don't assume
  from the lab's general reputation.
- **Practical note for Muse's planning**: nothing currently scoped (Qualume, Yogurt, the
  mini-PC plan) has an actual use case that requires an abliterated model — this section
  exists because Dylan asked for the full landscape of options to exist as known context,
  not because a specific need has been identified. If the TikTok-edit-generator's content
  work (joke-writing, storyline generation from Reddit research) runs into refusal
  friction with a stock instruct model on legitimately benign content (e.g., over-cautious
  refusal on edgy-but-not-actually-harmful humor), that's the concrete trigger to revisit
  this section with a specific model choice — not something to pre-solve speculatively now.

### B.5 Current local-AI reality check on THIS machine

**Yogurt** (installed 2026-12-19) — a fully local replacement for Wispr Flow (dictation)
+ Jamie (meeting transcription/summary). Confirmed via direct file inspection,
4.7GB total at `~/Library/Application Support/Yogurt/models`:
- NVIDIA Parakeet TDT 0.6B v3 (Q8 GGUF) — primary transcription/dictation
- Google Gemma 4 E4B Instruct (Q3_K_S GGUF) — meeting summaries / "ask about meetings"
- EmbeddingGemma 300M (Q8) — semantic meeting search
- NVIDIA NeMo TitaNet Large — speaker diarization
- Whisper base (Q5_1 GGUF) — fallback STT

All run via llama.cpp/whisper.cpp-style local inference, zero cloud calls. This is real,
measurable CPU/RAM load on the Mac every time Dylan dictates or records — the same
resource-contention argument that already justified moving Qualume's Docker/Postgres/n8n
stack off the Mac applies here too.

### B.6 The full mini-PC workload list (everything currently slated for shared local
hardware, not just the two projects directly relevant to this conversation)

1. Qualume TikTok/Instagram ingestion & polling (residential IP, avoids datacenter-IP
   anti-bot blocks)
2. Qualume's always-on Docker/Postgres/n8n host (replaces Mac-only OrbStack)
3. Future local-ML compute headroom (the explicit reason an N100-class box was chosen over
   a cheaper Raspberry Pi)
4. Dedicated local transcription/dictation node (originally scoped as OpenWhispr, now
   superseded by Yogurt's richer stack)
5. Trading agent (Alpaca paper trading) — daily cycle needs to run even when the Mac's off
6. Job applier (not yet scoped)
7. Ancestry search (not yet scoped)
8. Job finder (not yet scoped, likely overlaps with an existing separate internship-scanner
   automation)
9. **NEW, per this session**: the TikTok-edit-generator system Muse is designing — new
   repo/DB, same machine, per the architecture decision at the top of this doc.

**Real hardware-sizing implication for Muse**: this is now NINE workloads sharing one
box, several with genuine, non-trivial local-ML inference needs (Yogurt's 5-model stack,
Qualume's embedding work, and whatever the edit-generator needs for transcription/
embedding/clustering of TikTok content). The N100-vs-real-capacity question flagged in B.1
gets more urgent, not less, with a 9th workload added. Recommend treating a real benchmark
(not just spec-sheet reasoning) as a prerequisite before finalizing hardware, not an
afterthought.

---

## PART C — TOOLING ALREADY AVAILABLE IN THIS ENVIRONMENT, SPECIFIC TO TIKTOK + REDDIT

### C.1 TikTok data access — verified, working, in this exact environment today

- **`yt-dlp`** (Hermes skill: `social-video-metrics`) — confirmed live: single-video
  metadata pulls AND bulk account/hashtag pulls both work on TikTok with NO login
  required. Bulk pattern: pass a profile URL (`https://www.tiktok.com/@username`) with
  `extract_flat: True` to get every video id/url fast (no per-video open), then a second
  full `extract_info()` pass per URL only for videos you actually want full metrics on
  (flat mode has no view/like counts). The exact same playlist mechanism works for TikTok
  **hashtag pages** — confirmed technically, per Qualume's own research, though never
  actually built into a live pipeline there.
- **Known real-world flakiness, not a systemic blocker**: per-video "IP blocked" errors
  happen intermittently even on a working setup (one video in three failed while two
  succeeded seconds apart in the same run, per Qualume's own live testing) — build for
  catch/skip/continue, not retry-forever or treat-as-fatal.
- **Instagram is fundamentally different and harder**: unauthenticated yt-dlp pulls on IG
  return "sent an empty media response" for ANY post, even genuinely public current
  content — confirmed, not a stale-test-URL artifact. Requires real logged-in session
  cookies to read anything, carrying real ToS/account-flagging risk. IG's official Graph
  API does NOT solve this either — it only exposes insights for accounts YOU own/admin,
  never a competitor's or arbitrary creator's content. If the edit-generator ever wants
  IG-sourced edits (not just TikTok), this is the same open account-risk decision Qualume
  itself has had sitting unresolved for months (see Part A) — not a new problem to solve
  from scratch, but also not yet solved there either.
- **Sound/audio-track tracking — a real, confirmed gap, not yet built anywhere**: neither
  Qualume nor any Hermes skill currently has a mechanism for tracking WHICH sound a video
  uses as a first-class trackable entity (sound popularity over time, which edits use a
  given sound, etc.) — Qualume stores an audio track name as flat metadata only. Muse's own
  stated idea ("watching the sounds the most popular edits are made off of") needs this
  built from scratch; it is not something to assume Qualume already does.
- **Other TikTok access options surveyed previously (per Muse's own prompt, not
  independently re-verified by me this session)**: `TikTokApi` (a more feature-rich but
  less battle-tested Python wrapper than yt-dlp in Qualume's own experience) and a
  self-hosted TikTok MCP server — worth Muse detailing further since Muse apparently
  already surveyed these; I have no first-hand verification of either beyond what's in
  Muse's prompt, flagging that honestly rather than treating it as confirmed.

### C.2 Reddit research — verified, working, in this exact environment today

- **`reddrix`** (Hermes skill: `reddrix-scraping`) — a Python async library (Camoufox/
  Playwright-backed), NO Reddit API key or login needed. Two modes: `standard` (scrape a
  specific subreddit/user/post, with real sort/time filtering) and `keyword_search`
  (site-wide, relevance-ranked, ignores sort/time filters, faster per call — the best way
  to discover relevant threads across subreddits you don't already know to target). Output
  includes verbatim post/comment text, permalinks, scores, dates, subreddit, author — real
  ground-truth text for mining storylines/jokes/lore, not paraphrased.
- **Real limitations worth knowing before Muse designs around this**: no "sort by most
  comments" option (approximate via `keyword_search` relevance or filter `top_all_time`
  results by `numComments` client-side); no subreddit-restriction operator inside
  `keyword_search` (plain keywords only); some seemingly-obvious subreddits are banned
  (`r/Botox`, `r/looksmaxxing` confirmed banned — check before assuming a 0-result scrape
  means "nothing relevant," not "this sub doesn't exist/is banned"); sessions should run
  serialized, not parallel (Reddit may rate-limit concurrent sessions from one IP, and
  Camoufox itself is heavy).
- **This is directly the mechanism Muse's own prompt describes needing** ("pull your Reddit
  research to help us make new TikTok edits... based on certain storylines in the niche
  that are funny or have aura") — already proven, already working, no new tooling needed
  to start this half of the system.

---

## PART D — REAL, BATTLE-TESTED ENGINEERING PATTERNS (from a full pass through every
Qualume incident/design file Hermes holds — genuinely reusable for a NEW similar system,
not Qualume-specific trivia)

Dylan asked for a full pass through all ~64 dated reference files behind
`qualume-pipeline-orchestration`/`qualume-architecture-tradeoffs` (only 4 had been sampled
before). This section captures everything from that full pass judged to have real transfer
value to the TikTok-edit-generator build or to local-infra planning — narrow one-off bug
fixes specific to Qualume's exact codebase (e.g. one audio-file-extension edge case) are
deliberately left out as noise, per Dylan's own "useful or potentially useful" standard.

### D.1 Optional-parameter threading — the proven way to add a scoping dimension

When Qualume needed to add niche-scoping to an already-deep call stack (mining → helper →
helper → DB write), the pattern that worked, verified across 19 files/829 insertions:
every function in the stack takes the new dimension as an **optional** parameter
(default `None`), and only the LOWEST-level query actually filters on it (via SQL
WHERE/JOIN, never by loading everything then filtering in Python). Every intermediate
function just passes the parameter through unchanged. This keeps every existing caller
working unmodified (`niche=None` → old global behavior) while making the new scoped
behavior available everywhere with zero duplicated logic. **Directly applicable**: the
new TikTok-edit system will almost certainly need the same shape — scoping by niche, by
sound ID, by account-tier, maybe by content-type — and this is the proven way to add each
one without a rewrite. Two sharp pitfalls to avoid (both hit for real in Qualume): (1) a
NULL-unsafe SQL comparison (`WHERE niche = %s` silently fails to match anything when the
parameter is NULL — needs an explicit `IS NULL` branch); (2) a parameter that's threaded
through 4 of 5 layers then silently dropped at the last write, so the DB row loses the
scoping tag it needs to be queried back later.

### D.2 Tracer-bullet TDD for new pipeline stages — don't design the whole thing upfront

When building a brand-new multi-stage capability (Qualume's case: visual embeddings), the
pattern that worked was one end-to-end vertical slice per test, not a full design document
written before any code. Real sequence: (1) a failing test for frame-count-selection logic
→ reveals the real distribution of `cuts_per_min` in actual data, informing the formula;
(2) a failing test for frame extraction from a REAL video file → reveals the actual video
dimensions and that in-memory PIL extraction works, no disk writes needed; (3) a failing
test that hits the REAL embedding API (not mocked) → reveals the API's actual output shape
is one vector per video, not one per frame (a real surprise vs. the docs); (4) a failing
test for DB storage/dedup → mirrors an existing table's pattern rather than inventing a new
one; (5) only at the end, a test comparing the new embedding's clustering quality against
an existing signal → reveals a genuine, non-obvious finding (fusing two embedding types
made results WORSE, not better — see D.4). Each bullet's real result changed the next
bullet's design. **Directly applicable**: building TikTok-edit sound/trait detection from
scratch should follow the same discipline — one small real-data-backed test per stage,
not a complete architecture speced out before any code touches real TikTok content.

### D.3 Audit-driven planning — trace real execution before scoping new work

Before scoping any "improve the system" plan, Qualume's most valuable sessions did a full
execution-path AUDIT first: grep for actual call sites (not assumed ones) from the real
entry points (`server.py`, `orchestrate.py`) down through every function, confirm which
modules are genuinely dead code (written, tested, never imported anywhere live — this
happened THREE separate times in Qualume's history: `replication.py`, the entire
`okn_mirror/` port, and 8 stale per-niche model files), and pull real numbers from the DB
rather than trusting memory or an old doc. The single biggest finding this discipline
produced: an architecture that LOOKED complete (three automated loops running) was
structurally broken because the one step that mattered most (content generation) was
wired to nothing. No amount of algorithm tuning inside the three working loops would ever
have surfaced that gap — only tracing the full execution path did. **Directly applicable**:
before the Muse+Hermes team scopes the TikTok-edit-generator's build order, do this same
audit pass on whatever gets built — trace what's actually wired together vs. what merely
exists, don't assume a component is "done" just because its own tests pass.

### D.4 Embedding fusion: tested, real negative result — don't concatenate blindly

A real, controlled experiment (70 real videos with both transcript AND visual embeddings)
tested three configurations: transcript-only (4 clusters, 3 significant), visual-only
(2 clusters, 0 significant), and naive concatenation/fusion (2 clusters, 0 significant —
WORSE than either alone). The weaker signal (visual, at that data volume) diluted the
stronger signal (transcript) rather than adding to it. The adopted fix: keep embedding
sources in independent, separately-reduced spaces (PCA to a small dimension per source)
and only combine AFTER each is independently interpretable — never flat-concatenate raw
high-dimensional embeddings from different modalities and hope the model sorts it out.
**Directly applicable**: if the TikTok-edit system ever wants to combine "what the edit
looks like" + "what sound it uses" + "what the Reddit-sourced story is about" into one
signal, test each combination strategy against real data before trusting a fused result —
this exact mistake is easy to repeat with three signal sources instead of two.

### D.5 Account-relative / peer-relative baseline normalization — the core statistical trick

Every single statistical claim in Qualume ("this trait wins," "this cluster underperforms")
is computed against each content source's OWN median, never a global or cross-source raw
number. Formula: `ratio_to_median = this_item's_metric / this_account's_own_median_metric`,
computed fresh via a live SQL `percentile_cont` query (never cached — a new performance
snapshot should immediately affect the baseline, not require a separate invalidation step).
Rationale, stated plainly: a 5M-follower account's "good" video and a 2K-follower account's
"good" video are fundamentally incomparable in raw terms; the ratio isolates "did THIS
content do better or worse than normal for whoever made it," which is the only honestly
comparable unit across sources of wildly different scale. This is also the exact mechanism
that makes POOLING safe for some analyses and unsafe for others (§6's niche-scoping rule) —
once a metric is already peer-relativized, pooling the relativized number across peer
groups is a different, often-safe question from pooling the RAW number (which is never
safe). **Directly applicable**: the TikTok-edit-generator's entire "which edit/sound/
account is winning" concept needs exactly this same normalization from day one — comparing
raw view counts across accounts of different sizes would make every downstream finding
meaningless, exactly as it did for Qualume before this was built in.

### D.6 TF-IDF term-lift analysis — a free, zero-ML technique for "which words/phrases win"

A genuinely valuable technique identified (but only partially adopted) from a third-party
reference system: for every word/phrase appearing in hook text (or any text field), compute
`lift = median(engagement_ratio for items containing the term) / median(engagement_ratio
for items NOT containing it) - 1`. Zero machine learning required — a groupby and a median,
nothing more. Real example outputs from this exact technique: "question" hooks showed +1.2x
lift in a fitness niche (questions get 20% more engagement); "discount" language showed
-0.4x lift in the same niche (discount language cut engagement 40%). This is a DIRECT,
human-readable complement to embedding-based signal ("this abstract direction matters" vs.
"the literal words 'should I' and 'when' matter") — genuinely orthogonal information, cheap
to compute, no model training or API cost. Caveats worth keeping: terms with under ~5
occurrences are noise, not signal; correlation is not causation (a already-successful
creator may simply use different words, not the words causing success); word/phrase
popularity drifts over months, so this needs periodic re-computation, not a one-time run.
**Directly applicable, very concretely**: this is close to exactly the mechanism needed to
answer "which specific jokes/phrases/story-beats actually correlate with a winning edit,"
a core piece of what Dylan described wanting from the Reddit-research-to-edit-generator
connection — a cheap, interpretable first pass before reaching for anything fancier.

### D.7 Binary content-type classification — a cheap, reusable annotation pattern

When Qualume needed to distinguish "selling" vs. "organic" TikTok content (mixing them
collapsed clustering signal, same mechanism as D.0/the niche-collapse incident), the
solution was deliberately NOT a complex multi-category taxonomy — just one binary question
("does this video explicitly ask the viewer to buy something?"), classified via a cheap LLM
call that reuses text ALREADY extracted during annotation (zero extra API cost, zero extra
video-watching). Verified live against real content with a clear discriminating test case
(a video with an explicit discount code correctly classified as selling despite being
otherwise similar in format to organic videos around it) — confirming the classifier
actually discriminates rather than defaulting to one answer. **Directly applicable**: the
TikTok-edit-generator will likely want its own cheap binary/small-category classifications
(e.g., "is this edit meme-format or storytelling-format," "is this a reaction edit or an
original") — the lesson is to keep these simple, binary-first, and reuse already-extracted
text rather than re-watching video for every new classification axis.

### D.8 Adaptive frame sampling — don't use a fixed frame rate for video embedding

A real, evidence-based formula for how many video frames to sample for embedding, rather
than a fixed rate: `frame_count = min(30, max(1, 5 + int(cuts_per_minute)))` — a baseline
of 5 frames even for zero-edit content, scaling up with real editing intensity (more cuts
per minute = more visual information per second = more frames needed), capped at 30 to
bound cost. This avoids two real failure modes: a fixed-fps approach wastes frames on a
slow talking-head video and MISSES edits on fast-cut content; a fixed frame-count approach
is nonsense at both extremes (10 frames from a 1-second video, 10 frames from a 30-second
video). The window-only variant (extract from just the first ~2 seconds, not the whole
video) cuts embedding cost roughly 50x for a small, deliberate information loss (misses rare
mid-video hook changes) — a real, quantified cost/benefit trade Qualume made explicitly.
**Directly applicable**: literally the same problem exists for embedding TikTok edits by
visual/editing style — reuse this formula and the window-only cost-reduction trick rather
than re-deriving it.

### D.9 "Honest metrics, never fabricate" — the Meta Ads case study

When Qualume wanted paid-ad performance data (impressions, spend, reach) from Meta's public
Ad Library, live verification confirmed Meta does NOT publish these for ordinary US
commercial ads (only for political/issue ads, a different regulatory regime). Third-party
"ad spy" tools that claim to show these numbers are, confirmed by inspecting their actual
methodology, INFERRING them from the same public fields Qualume could read directly (ad
start date, how many creative variants exist) — not retrieving real data. The deliberate
choice made: track the real, honestly-observable proxies instead of buying someone else's
unverifiable inference — ad longevity (days still running = a real survivorship signal,
since media buyers kill underperforming ads fast) and `ads_using_creative` count (Meta DOES
publish this — more variants scaled = real signal of advertiser confidence). **Directly
applicable, and likely to recur**: TikTok's own public API/scraping surface will have
similar gaps (e.g., no reliable public sound-ID-level popularity metric, no reliable
public completion-rate data) — when a desired metric isn't actually available, the Qualume
precedent is to find a real, honestly-observable proxy and say so explicitly, never to
quietly substitute a plausible-sounding fabricated number.

### D.10 Silent pipeline failure — the single most costly bug class, and its universal fix

The worst incident in Qualume's history (72+ hours of complete, undetected silence) traced
to one root cause: a blocking network call (video download, or an LLM API call) with NO
client-side timeout. A single stalled response hangs a worker thread FOREVER, with no
exception ever raised — and if that hang happens to occur before a `finally: lock.release()`
is reached, the orchestration lock stays held permanently, silently rejecting every future
scheduled run with a 409 "already running" response that looks like healthy contention, not
a dead pipeline. This happened TWICE independently (once for yt-dlp downloads, once for
every LLM provider call) before the general lesson was internalized: **every single
blocking I/O call anywhere in a pipeline — network, subprocess, DB — needs an explicit
timeout**, full stop, no exceptions, and every resource-holding operation (locks especially)
must release in a `finally` block that fires regardless of which exception path is taken.
The monitoring lesson that goes with it: health checks that only verify "is the process
alive" are not sufficient — the real check needs to be "did real work happen recently"
(e.g., `SELECT max(created_at) FROM <table>` compared against a reasonable staleness
threshold), since a process can stay alive and "healthy" for days while making zero
progress. **Directly applicable, non-negotiable for the new system**: bake explicit
timeouts into every external call from day one (a 4-6x-typical-latency rule of thumb
worked well in practice), and build staleness-based health checks, not just liveness checks.

### D.11 Test-mocking discipline for multi-stage pipelines — mock everything external, every time

A real, repeated bug class (hit at least twice independently in Qualume's test suite):
when a new stage is added to a multi-stage orchestrated pipeline, EVERY existing test that
exercises the full pipeline must be updated to mock the new stage's external dependencies
too — not just the new stage's own dedicated tests. Missing this caused entire test suites
to silently make REAL API calls (burning real Gemini/Claude budget) and REAL DB queries on
every single test run, for about a week before being noticed, because the tests still
reported "passing" (slow, not failing) rather than erroring. Fix pattern: before trusting
any test file that calls a top-level orchestration function, explicitly verify (don't
assume) that every external dependency the function transitively calls is mocked —
grep for the stage names, confirm a `@patch` exists for each. A second related bug, also
hit for real: if a route table captures a function OBJECT at import time into a module-level
dict (`ROUTES = {"/x": real_function}`), `unittest.mock.patch("module.real_function")`
does NOT redirect calls made through that captured reference — the dict still holds the
pre-patch object. Fix: resolve functions by NAME via `globals()` at call time, not by
capturing the object at import time, whenever a route/dispatch table is involved.
**Directly applicable**: build this discipline into the new system's test suite from the
start, since it's exactly the kind of mistake that silently costs real money and goes
undetected for a week if not caught immediately.

### D.12 Provider response-shape gotcha — a concrete multi-provider LLM lesson

A real, silently-corrupting bug: Anthropic's Claude and Google's Gemini return their text
response in genuinely different Python object shapes under LangChain — Claude's `.content`
is a plain string, Gemini's `.content` is a list of `ContentBlock` objects. Code that
assumed `.content` was always a string worked perfectly against Claude, then silently stored
garbled, unparseable text (`"[ContentBlock(text='...', ...)]"`) into the database the moment
calls were routed to Gemini instead — tests passed throughout because the test mocks only
ever mimicked Claude's shape. The fix: always use LangChain's provider-agnostic `.text`
property (works correctly on both), never `.content` directly; and when mocking LLM
responses in tests, mock `.text` explicitly (or use a real `AIMessage` object) rather than
a raw dict shape, so the test actually exercises the real accessor path. A second real,
non-obvious discovery worth keeping: Gemini's free-tier quota is tracked PER MODEL NAME, not
pooled across an account — meaning two different Gemini models can each independently have
their own full 500-requests/day allowance, which is the opposite of how Anthropic's
single pooled credit balance works. **Directly applicable**: if the new system ever uses
more than one LLM provider (plausible — Gemini for video, Claude/GPT for text/story work,
maybe a local model per §18), budget for this exact class of provider-shape bug up front
and use provider-agnostic accessors from day one rather than discovering the hard way.

### D.13 Real embedding/clustering timing benchmarks — useful for capacity planning

Real, measured wall-clock numbers worth keeping as a planning reference for any new
TikTok-video-embedding pipeline: text/transcript clustering on a single ~344-video niche
took ~35-40 minutes end to end, almost entirely consumed by sequential Voyage API call
latency (~6 seconds per call, not local compute — HDBSCAN itself finishes in ~10 seconds).
Visual clustering on a ~9,000-video pooled backlog took ~65-80 minutes, split across
ffmpeg frame extraction (~15-20 min) and the Voyage multimodal API calls (~45-60 min) — again
dominated by network/API latency, not local CPU. **Directly applicable for planning the
TikTok-edit-generator's embedding pipeline**: expect per-video API-latency-bound costs in
this same rough order of magnitude (seconds, not milliseconds, per video per embedding
call) when sizing how long a watchlist/discovery sweep will realistically take, and plan
concurrency/scheduling around API latency being the real bottleneck, not local compute.

### D.14 LangChain's real, narrow role — don't over-adopt a framework

A direct, honest assessment after auditing every actual LangChain call site in Qualume: the
framework's genuine value here is narrow — a thin provider-routing wrapper
(`pick_llm(tier)`), the `.with_structured_output()` convenience (both Claude and Gemini
support structured output, but via different native APIs; LangChain abstracts the
difference), and the `.text` property discussed in D.12. Every other piece of real work
(Voyage embedding calls, Postgres queries, yt-dlp polling, HDBSCAN clustering) is a direct
library call, NOT routed through LangChain. The explicit conclusion: keep LangChain for
these specific, real abstraction wins; don't reach for it as a general-purpose "AI
framework" for everything, since most of the actual engineering value in a system like this
comes from direct, well-understood library calls. **Directly applicable**: when
Muse/Hermes scope the new system's own LLM-calling code, borrow this same narrow-adoption
philosophy rather than building a heavier framework-dependent architecture than the problem
actually requires.

### D.15 Session-cost checkpoint discipline — a concrete process pattern worth reusing

A real, measured problem (one single agent session burned 200K+ tokens / ~$86 over
one sitting) led to a concrete, reusable discipline: before starting open-ended work, have
a SCOPED plan with a stated token/cost budget (not "improve the system," which is
unbounded); checkpoint roughly every 15-20 tool calls or at natural task boundaries by
glancing at real cost-so-far and comparing against the budget; prefer cheap verification
(a single SQL `SELECT`, reading an existing doc, a `session_search` for prior findings)
over expensive verification (triggering a live multi-minute pipeline run "to see what
happens," running a full test suite when a single narrow test file would answer the same
question). The single biggest lever identified was NOT model choice (cheap vs. expensive
model routing moved cost by <10%) — it was session scope and knowing when to stop and hand
off via a written resume note rather than continuing on momentum past the point the planned
work was actually done. **Directly applicable**: this exact discipline should govern how
Hermes and Muse jointly execute the TikTok-edit-generator build, especially since it will
likely involve its own real API costs (TikTok/Reddit scraping, LLM calls for story/joke
analysis) that can balloon the same way Qualume's did without this discipline.

---

## PART E — LOCAL INFRASTRUCTURE INCIDENT CATALOG (directly load-bearing for the Muse+Hermes
local-hosting migration planning — four DISTINCT real failure modes hit on THIS exact
Mac+OrbStack setup, each with its own diagnostic signature; knowing these BEFORE choosing/
sizing new hardware is worth more than any spec-sheet comparison)

Dylan's local-hosting plan explicitly includes moving Qualume's Docker/Postgres/n8n stack
(and now possibly a chunk of the TikTok-edit-generator's own infra) onto new hardware. These
are the real failure modes that hardware/OS choice needs to survive or mitigate — not
theoretical risks, each happened for real on this exact Mac.

### E.1 Resource starvation (the most common of the four)

**Signature**: `APIConnectionError` on BOTH primary and fallback LLM providers
simultaneously (ruling out a single-provider outage). `curl` to the SAME endpoint from the
SAME machine succeeds instantly once diagnosed. Root cause: when system load average
vastly exceeds core count (observed: 50+ on an 8-core Mac) and swap is nearly saturated
(observed: 9GB/10GB used), the macOS kernel cannot reliably schedule outbound TLS
handshakes for ANY process — not an API-specific problem, a host-wide one. **Trigger**:
running too many CPU-heavy things concurrently (a backfill script at full concurrency +
a full test suite + normal background load all at once). **Fix**: kill the CPU-heavy
processes; load drops immediately, APIs work again within seconds. **Prevention**: never
run a bulk backfill-type script at full concurrency while anything else heavy is also
running; halve a backfill's concurrency relative to the live pipeline's normal setting.

### E.2 Network-extension livelock (rarer, easy to misdiagnose as E.1)

**Signature**: looks identical to E.1 at first (APIConnectionError on all providers) but
the real smoking gun is different: `nc -zv <api-host> 443` returns "Connection refused"
(an ACTIVE refusal/RST packet) rather than a timeout, while `ping` to the same host
succeeds fine — DNS and the network path are healthy, only outbound TLS port 443 is being
refused. The hypervisor's (OrbStack's) macOS network extension — a system-level traffic
interceptor — gets stuck in a livelock under sustained load, independent of whether overall
system load looks high or normal. **Fix**: killing CPU hogs does NOT fix this one (that's
the tell it's E.2, not E.1) — requires a full stop/restart of the hypervisor itself (~1-2
min) to reinitialize the network extension. **A real incident showed both can happen
back-to-back in the same session** — fixing E.1 (killing CPU hogs, load dropping to normal)
can still leave E.2 active underneath, so always check BOTH signatures (refused vs.
timeout) before declaring the problem solved.

### E.3 Transport-layer hang on the database container specifically (distinct from E.1/E.2)

**Signature**: a long-running test suite or pipeline hangs specifically at a database
operation — `psql`/the app's DB connection pool stalls, `docker ps` itself also becomes
slow/unresponsive (not instant), while the database's own query log shows nothing actually
executing (confirmed via `pg_stat_activity` showing no real queries, just stuck connection
attempts). This is a hypervisor-VM-level socket stall specific to the containerized
database's forwarded port, not a slow query, not a deadlock, not resource exhaustion (E.1)
or network-extension refusal (E.2) — ruled out by checking native (non-containerized)
Postgres on a different port, which stays responsive throughout. **Fix**: same full
hypervisor restart as E.2, but the mechanism is different (container port-forwarding state
corruption, not the network extension). **Real, non-obvious follow-on effect worth
planning for**: the FIRST test/pipeline run immediately after a recovery restart runs
2-3x slower than baseline for 30-60 minutes (VM/container cache cold-start) — this is
normal warm-up, not a second hang; don't kill-and-retry prematurely if progress is visibly
advancing, just slowly.

### E.4 Backfill-induced resource exhaustion crashing the hypervisor outright (distinct —
caused by TOO MUCH allocated resource, not too little)

**Signature**: the Docker socket itself vanishes mid-run, the database becomes completely
unreachable (`connection refused`, not a hang), and the user-visible symptom is the whole
Mac becoming "incredibly slow" during a bulk script run. Root cause, confirmed: the
hypervisor VM and the HOST's own script processes (ffmpeg, embedding API clients, etc.)
compete for the exact same physical CPU cores and RAM — allocating the VM "all available"
resources doesn't help the host, and running a heavy concurrent host-side script while the
VM also needs headroom for its own database connection pool causes OS-level scheduler
thrashing severe enough to crash the VM's container runtime outright. **Fix, now a
permanent/standing config, not a one-time workaround**: (1) cap the hypervisor VM itself to
a MINORITY of host resources (confirmed-working setting: 2 of 8 CPU cores, 2GB of RAM, not
"as much as available") — this reserves real headroom for host-side scripts; (2) separately
cap bulk/backfill-type scripts to HALF the concurrency used by the always-on live pipeline
(e.g., live pipeline at concurrency=4 → backfill scripts at concurrency=2) — a backfill
finishing 2x slower but never crashing the host beats a backfill that's faster but takes the
whole system down. **Directly load-bearing for the mini-PC hardware decision**: this
incident is WHY Qualume's own hypervisor is deliberately capped well below its host's real
capacity — any new hardware plan (shared across Qualume + Yogurt + a new TikTok-edit system
+ whatever else) needs the same discipline: per-workload resource caps, not "give everything
all available resources and hope."

### E.5 Database schema migrations under live load — a related, more mundane lock-contention
pattern (not a crash, but a real "why is this hanging" trap)

Running an `ALTER TABLE`-style migration against a database that has an always-on service
actively querying it causes the migration to queue behind the live service's locks — and
every NEW query arriving after the migration queued gets stuck behind THAT, cascading into
what looks like a total hang but is actually normal Postgres lock-queue behavior, not a bug.
**Fix pattern, directly reusable**: set an explicit short `lock_timeout` (e.g. 2 seconds) on
the migration's own connection so it fails FAST and retries with exponential backoff instead
of silently joining the queue for hours; separately, proactively check for and kill any
`idle in transaction` connections older than a few minutes before assuming the live service
itself is the blocker (a real incident found a 14-HOUR-old idle-in-transaction connection
left over from an earlier failed migration attempt was the actual root blocker, not the
live service at all). **Directly applicable**: the new system's own database will need
schema migrations too, and this exact retry-with-backoff + stale-connection-check pattern
is the proven, low-risk way to apply them without an all-or-nothing choice between
"risk a multi-hour hang" and "take the whole service down to migrate."

### E.6 Real cost model — concrete numbers for budgeting the new system's cloud-API spend

Qualume's actual, measured cost structure (useful as a reference point, not a direct
transfer, since the new system's exact API mix will differ): Gemini video annotation at
$0.0046/video once past the free tier's hard 500-requests/day wall (a HARD quota wall, not
a rate limit — no amount of request batching or concurrency gets around it; the only fix is
linking real billing, which unlocks ~150,000 requests/day); Voyage embeddings effectively
free at the volumes Qualume operates at (a 150-billion-pixel/month free tier that a ~21K
video visual-embedding backlog only consumed a fraction of — real one-time cost to clear
that entire backlog was $200-380, a genuinely material but bounded one-time spend, not an
ongoing cost); Anthropic/Claude on a prepaid pay-as-you-go credit model that can silently
hit $0 mid-pipeline-run with no advance warning unless a pre-flight balance check is added.
**Directly applicable budgeting lesson for the new system**: identify EVERY external API's
quota model before building around it (hard daily request wall vs. pay-as-you-go credit vs.
large free tier) since each needs a different defensive pattern (pre-flight balance checks
for pay-as-you-go; accepting/budgeting for the wall or paying to remove it for hard quotas),
and build a real cost-tracking habit from day one rather than discovering a credit
exhaustion mid-run the way Qualume did at least twice.

---

## PART F — MY OWN EARLY SYNTHESIS (hypothesis for Muse to react to, explicitly NOT a
decision — Dylan asked us to think from first principles together, this is my opening
contribution to that conversation, not a proposal to rubber-stamp)

Looking at Qualume's proven architecture pattern (Read → Learn → Write → Design, each a
separately-testable pillar sharing one DB) against what Dylan actually described wanting
(a winning-edit generator, tracked three ways: chosen accounts, winning sounds, raw
discovery of new accounts/edits — fed by Reddit research for storylines/jokes/aura moments
— producing a scripted edit using a proven sound + proven editing style + a story that
actually lands, explicitly NOT AI-invented content), a few things seem worth putting on the
table for Muse to push back on or build on:

1. **The three TikTok discovery modes Dylan named (account-based, sound-based,
   open-discovery) are structurally different data problems, not three settings on one
   knob.** Account-based tracking is what Qualume already does (watchlist + poll). Sound-
   based tracking needs a NEW first-class entity (a sound/audio-track table with its own
   popularity time-series, and a many-to-many join to videos using it) that doesn't exist
   anywhere yet. Open-discovery (finding winning edits from accounts never seen before)
   is closer to a trending/hashtag-page sweep than an account watchlist — also not built
   anywhere yet, though technically straightforward via the same yt-dlp mechanism.
2. **"What makes an edit win" and "what's a good story/joke for this niche" are two
   genuinely separate statistical/research jobs**, matching Qualume's own hard-won lesson
   that clustering/mining (pattern discovery) and prediction (forecasting a specific
   draft's performance) are different jobs needing different validation — Dylan's own
   instinct that "they both can do both" and shouldn't be force-split into two silos is
   worth taking seriously, but the UNDERLYING mechanics (structured TikTok-trait mining via
   Mann-Whitney/HDBSCAN vs. open-ended Reddit text research for storylines) are different
   enough in kind that they likely still want separate pipelines feeding ONE shared
   decision layer, rather than one pipeline trying to do both — this mirrors exactly how
   Qualume's Learn engine (structured mining) and the (designed-but-unbuilt) Reddit-style
   "ad hoc Analyst" sub-agent were always meant to be separate, cooperating pieces.
3. **Dylan's explicit instruction that the edit shouldn't read as "AI generated" — it
   should be grounded in a real winning edit, a real winning sound, and a real researched
   story/joke, with AI only helping assemble/sharpen it** — maps very directly onto
   Qualume's own "Mode A vs Mode B" idea-sourcing design (grounding generation in a
   SPECIFIC real high-performing example's structure, not inventing from a vibe) and onto
   the course's own m32-6 finding that generated media is good at "variations of a proven
   concept" and bad at "a genuinely novel, specific, correct creation from nothing." This
   is a real, repeated pattern across every piece of prior knowledge pooled here — worth
   treating as a design principle for the new system from day one, not just Qualume's.
4. **The course's data-agent router pattern (m32-4/m32-5: classify request →
   specialist → guardrails in code, never in the prompt alone) is a strong candidate shape**
   for the "watch TikTok, watch Reddit, answer questions, propose an edit script" system —
   a router deciding "is this a sound-trend query, an account-watch update, a Reddit-
   storyline search, or an edit-script request," each handled by its own specialist with
   its own guardrails, rather than one do-everything agent.
5. **Phasing**: Dylan explicitly wants to stop before actual video editing/assembly (that's
   the deliberate last phase). Mapped onto Qualume's own pillar language, the phases before
   that line up roughly as: READ (ingest via accounts/sounds/discovery, both TikTok and
   Reddit), LEARN (annotate/transcribe/embed/cluster TikTok edits for winning traits; mine
   Reddit for storylines/jokes/aura moments relevant to the niche), and a new
   "SCRIPT/CHOOSE" stage that picks a proven sound + proven edit-style + a real researched
   story/joke and produces a script/plan for the edit — stopping exactly there, with actual
   video assembly as a deliberately separate, later phase (where Dylan explicitly wants a
   little advance research done now, but not built).

None of this is meant as a final answer — it's meant to give Muse something concrete to
agree with, correct, or replace once both documents are in hand.

---

## PART G — OPEN QUESTIONS FOR MUSE (things I genuinely don't know / can't verify from
my side, worth Muse's direct input)

1. What did Muse's own prior survey of `TikTokApi` and the self-hosted TikTok MCP server
   actually find — reliability, rate limits, cost, maintenance burden — compared to the
   yt-dlp path already proven out in Qualume? I have no first-hand data on either beyond
   Muse's own prompt text.
2. What's the actual current state/design of Muse's Reddit research so far — has Muse
   already scraped/compiled anything concrete (specific niches, specific storylines/jokes
   found), or is reddrix-style tooling itself the next step?
3. What does Muse know about the Hermes↔Muse connection mechanism (Tailscale + MCP, or
   something else) that I should treat as already-decided vs. still-proposed? I have zero
   prior session history on this specific topic from my side (checked, found nothing) —
   treating it as entirely Muse's area of knowledge until told otherwise.
4. Does Muse have a concrete opinion yet on sound-ID tracking — is there a known, reliable
   way to extract/identify "this video uses sound X" at scale from TikTok's public data
   without login, or is this itself an open technical risk?
5. On the core merge question Dylan raised ("I'm not exactly sure how the Qualium and the
   Reddit stuff will connect... I think we would build some sort of merged system, not just
   Qualium for the traits and Reddit for the ideas") — does Muse have a stronger opinion
   than my Part D speculation on where the real seam between "TikTok trait-mining" and
   "Reddit story-mining" should sit?

---

*End of document. Compiled 2026-12-22 by Hermes from direct project inspection (Qualume's
own codebase/docs/skills, live-verified this session), a FULL pass through all ~64 dated
reference files behind the `qualume-pipeline-orchestration` and `qualume-architecture-
tradeoffs` Hermes skills (not a sample — every file was read; Parts D and E above are the
distilled output of that full pass), installed Hermes skills
(local-inference-hardware-planning, llama-cpp, serving-llms-vllm, local-transcription,
reddrix-scraping, social-video-metrics, mini-pc-task-tracker), a live web check of the
current open-weight model landscape, and the live-verified current state of Dylan's
Data & AI course repository. Everything stated as "confirmed" or "verified" was checked
directly this session or in the course of building Qualume itself, not assumed. Everything
in Part F is explicitly flagged as early synthesis/hypothesis, not settled design.*
