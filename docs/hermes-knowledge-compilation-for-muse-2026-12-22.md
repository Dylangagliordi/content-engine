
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

## PART D — MY OWN EARLY SYNTHESIS (hypothesis for Muse to react to, explicitly NOT a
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

## PART E — OPEN QUESTIONS FOR MUSE (things I genuinely don't know / can't verify from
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
own codebase/docs/skills, live-verified this session), installed Hermes skills
(local-inference-hardware-planning, llama-cpp, serving-llms-vllm, local-transcription,
reddrix-scraping, social-video-metrics, mini-pc-task-tracker), a live web check of the
current open-weight model landscape, and the live-verified current state of Dylan's
Data & AI course repository. Everything stated as "confirmed" or "verified" was checked
directly this session or in the course of building Qualume itself, not assumed. Everything
in Part D is explicitly flagged as early synthesis/hypothesis, not settled design.*
