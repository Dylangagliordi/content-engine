# Qualume (Quality Volume) — Architecture, Phase by Phase

## Phase 1 — Collect
Tools: n8n, yt-dlp

n8n is a workflow automation tool — a no-code scheduler that sits in the
background and fires the pipeline on a cadence (every hour, every day,
whatever's set). When it triggers, it runs a Python script. That script calls
yt-dlp — an open-source library built for downloading video content from
platforms like TikTok and YouTube. It mimics what a browser does: navigates to
the TikTok account pages on the watchlist, intercepts the network requests,
finds the actual video stream URL TikTok is serving, and downloads the file.
The videos and their metadata — caption, account name, post date — save to a
folder on the server. At this point it's just files sitting in a directory.

## Phase 1 → 2 — The handoff
The Python script doesn't stop after the download. After yt-dlp finishes, the
same script looks at that folder, finds the new video file that just landed,
and reads it into memory as bytes — raw binary data (`open("video.mp4", "rb")`).
Now the video is a Python object the code can work with. It constructs a
message — the video bytes plus a text prompt describing what to extract — and
passes that to LangChain.

## Phase 2 — Annotate
Tools: Gemini, LangChain, Pydantic

Gemini is the one deliberate exception to an otherwise Claude-only stack —
used specifically and only for this step, because it's multimodal: it was
trained to understand video and audio directly, not just text. It watches the
video frames and returns a written breakdown: hook type, content format,
topic, pacing.

LangChain's job here is a thin router (`pick_llm`) that picks the right model
for a given tier (cheap vs. capable) and hands back a consistent interface, so
the same calling code works whether it's talking to Gemini or Claude. It also
handles structured-output formatting (so a Pydantic schema can be handed
straight to either model) and smooths over the fact that Claude and Gemini
return responses in different shapes.

Pydantic then takes Gemini's raw text response and tries to parse it into a
structured object with defined fields and types. This enforces a contract —
instead of Gemini returning data in different shapes depending on the day,
Pydantic forces it into the same structure every time. If a required field is
missing or the wrong type, the pipeline throws an error immediately rather
than silently passing bad data downstream.

## Phase 3 — Store
Tools: Postgres, Docker, SQL

That validated Pydantic object gets written to Postgres — one row per video,
every field a column that can be queried — via a plain, hand-written SQL
`INSERT` statement. There's no ORM layer translating Python objects into
queries automatically; every read and write in this project is a real SQL
statement someone wrote on purpose. Postgres is the database; Docker runs it
without a manual install.

Two design choices matter here: scraped competitor content and owned
(Greenbabe) content live in structurally separate tables — the system never
confuses "what I observed" with "what I own." And performance data is
append-only — rows are only ever added, never updated or deleted, so there's
a full history of everything the system has ever seen and produced, not just
a current snapshot.

## Phase 4 — Learn from the data (three independent analyses, same source data)

**Important structural point:** from here, three separate statistical
approaches all read from the SAME Postgres data independently. None of them
feeds into the others — they are not a staircase where one builds on the
last. Each is its own lens, and each has a different track record so far.

Tools: Python, SQL, scipy, scikit-learn, Voyage embeddings, HDBSCAN, UMAP

### 4a. Mining — "does this known trait matter?"
For a fixed set of already-labeled fields from annotation (hook type, CTA
type, caption style, and similar), the system asks a direct question: do
videos WITH this value perform differently than videos without it? The
heavy lifting for "every video's performance, account-relativized" happens
directly in a SQL query — a `percentile_cont(0.5) WITHIN GROUP (ORDER BY
views)` call computes each account's own median views inside Postgres
itself, not in Python. Every video's performance is converted to a ratio
against that median (views ÷ that account's own median views), so a small
account's "good" video is judged against its own baseline, never against a
bigger account's raw numbers.

The test is a **Mann-Whitney U test** — a non-parametric test that makes no
assumption about normal distribution, which matters because view-count
ratios are skewed and sample sizes are small. Because a single pass tests
dozens of fields at once, results go through **Benjamini-Hochberg
correction** before anything is called a real finding — at a flat "p < 0.05"
per test, that much testing produces a few "significant" results by pure
chance (a real early run surfaced 22 of 49 fields as "significant," which
was obviously too high). BH correction asks whether a result is strong
enough given how many tests ran in the same batch, not just whether it
cleared 5% alone. One real bug this project hit and fixed: the SQL query
originally matched every snapshot/annotation version for a video instead of
just the latest one, silently duplicating videos and corrupting every
p-value — fixed with a subquery that pins each query to the single latest
row per video.

**Track record: 12 validated findings so far.**

### 4b. Clustering — "what structure exists that we didn't think to look for?"
Separately, each video gets two independent embeddings — numeric vectors
representing meaning rather than keywords. A transcript embedding, built
from the annotation text, and a visual embedding, built directly from video
frames, each 1024 dimensions. Both are stored against the same video and
pulled back out with a SQL query — optionally filtered down to one niche
at a time via a `JOIN` against the accounts table, since clustering across
unrelated niches would mix audiences that can't honestly be compared.

**HDBSCAN** groups those vectors — chosen over k-means because it doesn't
require deciding a cluster count upfront, and because it's willing to label
a video as "noise" rather than force it into a cluster it doesn't belong
in. Before HDBSCAN runs, each video's performance ratio is folded into its
embedding through a reduction step called **UMAP** — this warps the space
so videos sharing a trait that consistently predicts performance get pulled
together, and videos whose shared trait has inconsistent performance get
pushed apart, before clustering even starts. Each resulting cluster is then
validated with the same Mann-Whitney U test (inside the cluster vs.
outside it), under the same correction discipline as mining.

**Track record: 25 validated findings from transcript clustering (the
strongest channel overall), 4 from visual clustering (weakest — but the
honest reason is data volume, not a bad method: a larger 369-video
visual-only test did find 2 significant clusters vs. near-zero at smaller
n).**

**The fusion experiment.** With 70 videos that had both embedding types, three
versions were tested: transcript alone, visual alone, and a fused vector
(the two concatenated together). Transcript alone found 4 clusters, 3
significant. Visual alone collapsed into one big undifferentiated group,
zero significant. Fused was worse than either — an even bigger blob, still
zero significant clusters: the weaker visual signal diluted the stronger
transcript signal rather than adding to it. Decision: keep the two
pipelines separate; revisit fusion only once visual clustering is reliably
strong on its own, and try weighting each signal by its own recent strength
rather than flat concatenation if it's revisited.

### 4c. Prediction — "how will THIS specific draft do?"
This is a different question from either of the above, built on its own
feature pipeline, not on mining's or clustering's output. It goes straight
back to the raw annotation fields and the same two embeddings (plus a third,
a hook-text embedding), builds its own feature vector from scratch, and
trains three regression models on it — Random Forest as the primary model,
with Gradient Boosting and an MLP neural network as independent second
opinions on the same data.

**Track record: not working yet.** Measured on real held-out data the
models never saw during training, accuracy is at or below zero across all
three models — meaning the model currently predicts no better than
guessing the average every time. The feature-importance rankings it
produces (hook-text embedding ~24%, niche ~19%, etc.) look plausible on
their face, but a plausible-looking ranking from a model that doesn't
actually predict anything isn't validated signal — it just hasn't been
checked until now. Any score this model produces today should be read as
exploratory, not reliable.

**Summary so far:** clustering has produced the most validated findings
(29 total), mining is a solid second (12), and prediction — despite
surfacing "feature importance" numbers — has not yet demonstrated it works.

## Phase 5 — Generate
Tools: Claude, LangGraph, versioned playbook, SQL

LangGraph is a framework built on top of LangChain for multi-step reasoning
pipelines — a sequence of AI calls with logic and state between them, instead
of one prompt. The Write engine runs a fixed sequence: load the current
playbook — pulled with a simple SQL `SELECT ... ORDER BY generated_at DESC
LIMIT 1` to get the most recent version — generate several distinct content
angles, draft copy for each one, then run a self-critique pass (next phase)
before anything is finalized.

Claude writes original Instagram post copy for Greenbabe, instructed by a
versioned playbook — a human-authored rubric describing what good Greenbabe
content looks like (hooks, format, social proof, claims rules). The prompts
themselves are versioned in the codebase, so every iteration is traceable:
exactly which prompt version produced which output, so it can be improved
deliberately over time. The link between what Phase 4 discovers and what
gets written here is, by design, a human-reviewed step: findings get turned
into a brief a person decides whether to act on, not an automatic feed
straight into the generation prompt.

## Phase 6 — Eval Gate
Tools: Claude, playbook, brief facts

Before anything is usable, the same Write pipeline runs a self-critique step:
Claude reviews the generated copy against the playbook — this time acting as
a critic, not the writer that produced it. It's given the actual facts from
the content brief (product, offer, constraints) as reference data, not
instructions, specifically so it can flag any invented statistic, feature, or
testimonial that isn't actually stated anywhere. Claude returns a pass/fail
with reasoning; any unsupported claim fails the copy outright, even if the
overall tone passed. A failed variant gets regenerated with the critique's
notes folded in and re-checked, up to a capped number of attempts, before
being dropped if it still doesn't pass. This separation — one call writes, a
separate call judges — is deliberate, so the model can't just approve its own
work. Nothing publishes autonomously; there's a human checkpoint built into
the system by design.

## Phase 7 — Render
Tools: Pillow

Approved copy gets handed to Pillow — a Python image processing library. The
text string is placed onto an image template, with font, sizing, and layout
handled programmatically, and the result is saved as a PNG. No design tool
involved — the finished post comes entirely out of code. A final step scores
the rendered post using the Phase 4c predictor, when a trained model is
available — but that score is informational only; it doesn't gate or block
publishing, which matches the honest state of that model's current accuracy.

---

## The full flow in one line

n8n triggers Python → Python runs yt-dlp → video saves to disk → Python
reads it into memory → LangChain sends it to Gemini → Gemini annotates it →
Pydantic validates the structure → a SQL `INSERT` stores it in Postgres →
three independent analyses query that same data with SQL and run their own
statistics on top of it (mining, clustering, prediction) → validated
mining/clustering findings inform a human-reviewed brief → LangGraph prompts
Claude to write against a versioned playbook (itself fetched with SQL) → a
separate Claude call evaluates the copy against that playbook and the
brief's real facts → Pillow renders the final image → the predictor scores
it for reference only.
